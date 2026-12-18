"""Search a folder of videos by text: ingest once, keep the index on disk, serve a search page.

Entry point: `python ops/demo_server.py --videos <folder>`.
"""

from __future__ import annotations

import fcntl
import functools
import hashlib
import ipaddress
import json
import os
import re
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
from cv_edge_sdk.ingest.opencv_source import OpenCvVideoSource
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ov_analytics.adapters import (
    BaseEmbeddingEncoder,
    BaseOpenVocabGrounder,
    OmDetTurboGrounder,
    Owlv2Adapter,
    Siglip2Encoder,
)
from ov_analytics.adapters.omdet_support import omdet_unavailable_reason
from ov_analytics.api import ServiceState, create_app
from ov_analytics.api.server import run_server
from ov_analytics.index import SemanticVideoIndex
from ov_analytics.pipeline import HotPathPipeline
from ov_analytics.schemas import (
    ObjectnessRecoveryConfig,
    PipelineConfig,
    VocabCompetitionConfig,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INDEX_ROOT = PROJECT_ROOT / "data/demo-index"
VIDEO_SUFFIXES = frozenset({".mp4", ".m4v", ".mov", ".mkv", ".avi", ".webm"})
# What the detector looks for while indexing. 15 prompts fit in one OWLv2 call.
DEFAULT_PROMPTS = (
    "person",
    "car",
    "bus",
    "truck",
    "motorcycle",
    "bicycle",
    "dog",
    "cat",
    "horse",
    "cow",
    "bird",
    "boat",
    "airplane",
    "train",
    "animal",
)
SCORE_THRESHOLD = 0.22
GROUNDER_CHOICES = ("owlv2", "omdet-turbo")
# Bump when the same settings would index different rows, so existing indexes are rebuilt.
# 2: indexing switched to `PipelineConfig.for_open_vocab_search`.
# 3: that profile takes vocabulary competition (fewer false boxes under prompts that are not in a
#    video), so the same settings index different rows.
_MANIFEST_VERSION = 3
# Camera id prefix of a video's new rows while it is being re-indexed. `scan_videos` skips
# dot-paths, so no video can have such an id.
_STAGING_PREFIX = ".reindexing/"


class IndexBusyError(RuntimeError):
    """Another process holds the lock on the index directory."""


class IndexFolderMismatchError(RuntimeError):
    """The index directory was built from a different videos folder."""


@contextmanager
def lock_index_dir(index_dir: Path) -> Iterator[None]:
    """Hold an exclusive, non-blocking flock on `index_dir` (created if missing)."""
    index_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(index_dir, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise IndexBusyError(
                f"another demo run is already using {index_dir}; stop it first"
            ) from exc
        yield
    finally:
        os.close(fd)


def _is_utf8(path: Path) -> bool:
    try:
        str(path).encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


@dataclass(frozen=True, slots=True)
class IngestReport:
    ingested: list[str] = field(default_factory=list)
    reused: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)


def index_dir_for(videos_dir: Path) -> Path:
    """Index location for a folder: under the repo's gitignored `data/`, never in the folder."""
    resolved = videos_dir.expanduser().resolve()
    digest = hashlib.sha1(os.fsencode(resolved)).hexdigest()[:10]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", resolved.name) or "videos"
    return INDEX_ROOT / f"{slug}-{digest}"


def open_index(index_dir: Path, *, embedding_dim: int = 768) -> SemanticVideoIndex:
    index_dir.mkdir(parents=True, exist_ok=True)
    return SemanticVideoIndex(
        index_dir / "index.sqlite3", embedding_dim=embedding_dim, max_entries=None
    )


def scan_videos(videos_dir: Path, *, log: Callable[[str], None] = print) -> dict[str, Path]:
    """Videos under `videos_dir`, keyed by relative path (the `cam_id` in query results)."""
    found: dict[str, Path] = {}
    for path in sorted(videos_dir.rglob("*")):
        relative = path.relative_to(videos_dir)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
            # Such names arrive with surrogate escapes, and cv2 segfaults when given one.
            if not _is_utf8(path):
                log(f"skipping {str(path)!r}: the file name is not valid UTF-8, please rename it")
                continue
            found[relative.as_posix().strip()] = path
    return found


def _file_signature(path: Path) -> dict[str, int] | None:
    """Size and mtime of `path`, or None if it is gone."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _save_manifest(
    path: Path,
    videos_dir: str,
    settings: dict[str, Any],
    videos: dict[str, Any],
    stale: dict[str, Any],
) -> None:
    """`videos` are indexed with `settings`; `stale` are still served from an earlier indexing."""
    tmp = path.with_name(path.name + ".tmp")
    content = {"videos_dir": videos_dir, "settings": settings, "videos": videos, "stale": stale}
    tmp.write_text(json.dumps(content, indent=2), "utf-8")
    os.replace(tmp, path)


def _is_video_error(exc: Exception) -> bool:
    """True for failures caused by one file's content.

    Everything else (model loading or inference, VRAM, CUDA, the database) would hit the next
    video too and aborts the run.
    """
    if isinstance(exc, AppError):
        return exc.code_str.startswith("CV_INGEST_") or exc.code_str == "CV_GROUND_003"
    return isinstance(exc, (ValueError, ArithmeticError, cv2.error))


def _ingest_video(
    cam_id: str,
    path: Path,
    index: SemanticVideoIndex,
    *,
    grounder: BaseOpenVocabGrounder,
    encoder: BaseEmbeddingEncoder,
    prompts: Sequence[str],
    make_config: Callable[..., PipelineConfig] = PipelineConfig.for_open_vocab_search,
) -> int:
    """Run the Tier 1 pipeline over one file, synchronously, and return the frames read."""
    source = OpenCvVideoSource(path, cam_id=cam_id)
    source.open()
    config = make_config(cam_id=cam_id, embedding_dim=encoder.dim, store_thumbnails=True)
    pipeline = HotPathPipeline(
        config, grounder=grounder, encoder=encoder, index=index, publish_jpeg=False
    )
    try:
        summary = pipeline.run_source(source, prompts, score_threshold=SCORE_THRESHOLD)
    finally:
        pipeline.close()
        source.close()
    return summary.frames_read


def ingest_folder(
    videos_dir: Path,
    index_dir: Path,
    index: SemanticVideoIndex,
    *,
    encoder: BaseEmbeddingEncoder,
    make_grounder: Callable[[], BaseOpenVocabGrounder],
    prompts: Sequence[str],
    make_config: Callable[..., PipelineConfig] = PipelineConfig.for_open_vocab_search,
    detector: str = "owlv2",
    log: Callable[[str], None] = print,
) -> IngestReport:
    """Bring `index` in line with the videos in `videos_dir`.

    A video is skipped if the manifest says it was fully indexed with these settings and its size
    and mtime have not changed. A video that has to be indexed again keeps serving its old rows
    until its new ones are complete, so an interrupted run leaves every video searchable. Rows of
    removed videos, and rows left half written by an interrupted first indexing, are deleted.
    `make_grounder` is only called if there is work, and before anything is deleted, so a detector
    that cannot load leaves the index as it was.
    """
    manifest_path = index_dir / "manifest.json"
    settings = {
        "version": _MANIFEST_VERSION,
        "prompts": list(prompts),
        "score_threshold": SCORE_THRESHOLD,
        "encoder": str(getattr(encoder, "model_id", "")),
        # Search only serves embeddings of the loaded revision.
        "encoder_revision": getattr(encoder, "revision", None),
    }
    if detector != "owlv2":
        # Absent for the default, so indexes built before this option existed stay valid.
        settings["detector"] = detector
    folder = str(videos_dir.expanduser().resolve())
    manifest = _load_manifest(manifest_path)
    owner = manifest.get("videos_dir")
    if owner is None:
        # The manifest is written before the first row, so rows without one are not ours.
        if index.camera_ids():
            raise IndexFolderMismatchError(
                f"{index_dir} already contains an index that this demo did not create; "
                "pass an empty --index-dir"
            )
    elif owner != folder:
        raise IndexFolderMismatchError(
            f"{index_dir} holds the index of {owner}, not {folder}; "
            "pass another --index-dir or delete this one"
        )
    recorded: dict[str, Any] = dict(manifest.get("videos", {}))
    same_settings = manifest.get("settings") == settings
    complete: dict[str, Any] = {**dict(manifest.get("stale", {})), **recorded}
    current = scan_videos(videos_dir, log=log)
    done = {
        cam: recorded[cam]
        for cam, path in current.items()
        if same_settings and cam in recorded and recorded[cam].get("file") == _file_signature(path)
    }
    stale = {cam: complete[cam] for cam in current if cam in complete and cam not in done}
    pending = [cam for cam in current if cam not in done]
    grounder = make_grounder() if pending else None

    report = IngestReport(reused=sorted(done))
    for cam in index.camera_ids():
        if cam in done or cam in stale:
            continue
        index.delete_camera(cam)
        if cam not in current and not cam.startswith(_STAGING_PREFIX):
            report.removed.append(cam)
    _save_manifest(manifest_path, folder, settings, done, stale)

    def _drop_old_rows(cam: str) -> None:
        if stale.pop(cam, None) is not None:
            index.delete_camera(cam)
            _save_manifest(manifest_path, folder, settings, done, stale)

    if grounder is None:
        return report
    for number, cam in enumerate(pending, start=1):
        path = current[cam]
        log(f"[{number}/{len(pending)}] indexing {cam} ...")
        signature = _file_signature(path)
        if signature is None:
            _drop_old_rows(cam)
            report.failed[cam] = "file was removed"
            log("      skipped: file was removed")
            continue
        replacing = cam in stale
        target = _STAGING_PREFIX + cam if replacing else cam
        # Old rows of a file that has changed describe frames that no longer exist.
        file_changed = replacing and stale[cam].get("file") != signature
        started = time.monotonic()
        try:
            frames = _ingest_video(
                target,
                path,
                index,
                grounder=grounder,
                encoder=encoder,
                prompts=prompts,
                make_config=make_config,
            )
        except Exception as exc:
            if not _is_video_error(exc):
                raise
            index.delete_camera(target)
            if file_changed:
                _drop_old_rows(cam)
            reason = str(exc) if isinstance(exc, AppError) else f"{type(exc).__name__}: {exc}"
            report.failed[cam] = reason
            log(f"      skipped: {reason}")
            continue
        if frames == 0:
            if file_changed:
                _drop_old_rows(cam)
            report.failed[cam] = "no decodable frames"
            log("      skipped: no decodable frames")
            continue
        if not path.exists():
            index.delete_camera(target)
            _drop_old_rows(cam)
            report.failed[cam] = "file was removed while it was being indexed"
            log("      skipped: file was removed while it was being indexed")
            continue
        if replacing:
            index.replace_camera(target, cam)
            stale.pop(cam)
        done[cam] = {"file": signature, "frames": frames}
        _save_manifest(manifest_path, folder, settings, done, stale)
        report.ingested.append(cam)
        log(f"      {frames} frames in {time.monotonic() - started:.1f} s")
    return report


_PAGE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Find the moment</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 1000px; margin: 2rem auto;
           padding: 0 1rem; color: #1a1a1a; }
    h1 { font-size: 1.3rem; }
    form { display: flex; gap: 8px; }
    input { flex: 1; padding: 8px; font-size: 1rem; border: 1px solid #999; border-radius: 6px; }
    button { padding: 8px 16px; font-size: 1rem; border: 0; border-radius: 6px;
             background: #1f5fd1; color: #fff; cursor: pointer; }
    .muted { color: #666; font-size: .85rem; }
    #results { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
               gap: 12px; margin-top: 1rem; }
    figure { margin: 0; border: 1px solid #ddd; border-radius: 8px; overflow: hidden; }
    figure img { width: 100%; height: 160px; object-fit: contain; background: #111;
                 display: block; }
    figcaption { padding: 8px; font-size: .82rem; line-height: 1.45; overflow-wrap: anywhere; }
  </style>
</head>
<body>
  <h1>Find the moment</h1>
  <form id="form">
    <input id="query" placeholder="Describe what to look for, e.g. a brown dog" autofocus />
    <button>Search</button>
  </form>
  <p class="muted" id="library"></p>
  <p id="status" role="status"></p>
  <div id="results"></div>
  <script>
    const $ = id => document.getElementById(id);
    const clock = ms => {
      const t = Math.round(ms / 100) / 10, m = Math.floor(t / 60);
      return m + ':' + (t - 60 * m).toFixed(1).padStart(4, '0');
    };
    const line = (parent, tag, text) => {
      const el = document.createElement(tag);
      el.textContent = text;
      parent.append(el, document.createElement('br'));
    };
    fetch('/api/demo/library').then(r => r.json()).then(lib => {
      $('library').textContent = lib.videos.length + ' video(s), ' + lib.observations +
        ' indexed crops. Only objects the detector found for these labels are searchable: ' +
        lib.prompts.join(', ') + '.';
    });
    $('form').addEventListener('submit', async event => {
      event.preventDefault();
      const text = $('query').value.trim();
      if (!text) return;
      $('status').textContent = 'Searching...';
      $('results').replaceChildren();
      const res = await fetch('/api/v1/query', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({query_text: text, top_k: 12, deduplicate_tracks: true})
      });
      const data = await res.json();
      if (!res.ok) { $('status').textContent = data.message || JSON.stringify(data); return; }
      $('status').textContent = data.matches.length
        ? 'Closest tracks, best first. Search always returns the nearest ones, ' +
          'even if nothing really matches.'
        : 'The index has no objects to search.';
      for (const m of data.matches) {
        const card = document.createElement('figure');
        const img = document.createElement('img');
        img.src = '/api/v1/observations/thumbnail?uid=' + encodeURIComponent(m.uid);
        img.alt = m.class_label;
        const cap = document.createElement('figcaption');
        line(cap, 'b', m.cam_id);
        line(cap, 'span', clock(m.track_t_start_ms ?? m.t_start_ms) + ' - ' +
                          clock(m.track_t_end_ms ?? m.t_end_ms));
        line(cap, 'span', 'best match at ' + clock(m.t_start_ms) +
                          (m.frame_idx === null ? '' : ' (frame ' + m.frame_idx + ')'));
        line(cap, 'span', m.class_label + ', cosine ' + m.raw_cosine.toFixed(3));
        card.append(img, cap);
        $('results').append(card);
      }
    });
  </script>
</body>
</html>
"""


def _is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def create_folder_app(state: ServiceState, *, prompts: Sequence[str], host: str) -> FastAPI:
    """The standard service app plus a search page at `/`, for a server bound to `host`."""
    app = create_app(state)
    if _is_loopback(host):
        # Without this a web page can read the index through DNS rebinding.
        app.add_middleware(
            TrustedHostMiddleware,
            allowed_hosts=["localhost", "127.0.0.1", "::1", "[::1]", host],
            www_redirect=False,
        )

    @app.get("/", response_class=HTMLResponse)
    def page() -> str:
        return _PAGE_HTML

    @app.get("/api/demo/library")
    def library() -> dict[str, Any]:
        return {
            "videos": state.index.camera_ids(),
            "observations": state.index.observation_count(),
            "prompts": list(prompts),
        }

    return app


def run(
    videos_dir: Path,
    *,
    host: str,
    port: int,
    prompts: Sequence[str] = DEFAULT_PROMPTS,
    index_dir: Path | None = None,
    detector: str = "owlv2",
) -> int:
    videos_dir = videos_dir.expanduser().resolve()
    if not videos_dir.is_dir():
        print(f"error: {videos_dir} is not a folder")
        return 2
    if not _is_utf8(videos_dir):
        print(f"error: the folder path {str(videos_dir)!r} is not valid UTF-8, please rename it")
        return 2
    if not scan_videos(videos_dir, log=lambda _msg: None):
        scan_videos(videos_dir)  # say why, if files were skipped
        print(f"error: no {'/'.join(sorted(VIDEO_SUFFIXES))} files in {videos_dir}")
        return 2
    index_dir = index_dir_for(videos_dir) if index_dir is None else index_dir.expanduser().resolve()
    print(f"videos: {videos_dir}\nindex:  {index_dir}")
    try:
        with lock_index_dir(index_dir):
            return _index_and_serve(
                videos_dir, index_dir, host=host, port=port, prompts=prompts, detector=detector
            )
    except (IndexBusyError, IndexFolderMismatchError) as exc:
        print(f"error: {exc}")
        return 2


_FALLBACK_NOTE = "an index built with another detector is rebuilt in full"


def resolve_detector(requested: str, *, log: Callable[[str], None] = print) -> str:
    """`requested`, or `"owlv2"` with a one-line warning if OmDet-Turbo cannot run here."""
    if requested not in GROUNDER_CHOICES:
        raise ValueError(f"unknown detector {requested!r}; choose one of {GROUNDER_CHOICES}")
    if requested == "omdet-turbo":
        reason = omdet_unavailable_reason()
        if reason is not None:
            log(f"warning: {reason}; indexing with OWLv2 instead ({_FALLBACK_NOTE})")
            return "owlv2"
    return requested


def choose_grounder(
    requested: str, *, log: Callable[[str], None] = print
) -> tuple[Owlv2Adapter | OmDetTurboGrounder, Callable[..., PipelineConfig], str]:
    """The detector, its pipeline profile and its name, falling back to the OWLv2 search profile.

    OmDet-Turbo is loaded here, not when the first video is indexed, so that a missing `timm` or
    checkpoint, a load failure or CUDA running out of memory is a warning and OWLv2 instead of an
    error halfway through a folder. OWLv2 itself is still loaded lazily.
    """
    detector = resolve_detector(requested, log=log)
    if detector == "omdet-turbo":
        omdet = OmDetTurboGrounder()
        try:
            log("loading OmDet-Turbo ...")
            omdet.load()
        except Exception as exc:
            omdet.unload()
            log(
                f"warning: OmDet-Turbo could not be loaded ({type(exc).__name__}: "
                f"{str(exc).splitlines()[0][:120]}); indexing with OWLv2 instead ({_FALLBACK_NOTE})"
            )
        else:
            # It reports no objectness and no margin, so objectness recovery would admit nothing
            # and vocabulary competition has nothing to read.
            return (
                omdet,
                functools.partial(
                    PipelineConfig.for_open_vocab_search,
                    objectness_recovery=ObjectnessRecoveryConfig(enabled=False),
                    vocab_competition=VocabCompetitionConfig(enabled=False),
                ),
                "omdet-turbo",
            )
    return Owlv2Adapter(), PipelineConfig.for_open_vocab_search, "owlv2"


def _index_and_serve(
    videos_dir: Path,
    index_dir: Path,
    *,
    host: str,
    port: int,
    prompts: Sequence[str],
    detector: str = "owlv2",
) -> int:
    grounder, make_config, detector = choose_grounder(detector)
    encoder = Siglip2Encoder(batch_size=8)

    def _make_grounder() -> Owlv2Adapter | OmDetTurboGrounder:
        print(f"loading {'OmDet-Turbo' if detector == 'omdet-turbo' else 'OWLv2'} ...")
        grounder.load()
        if not grounder.device.startswith("cuda"):
            print("warning: no CUDA device visible, indexing on the CPU will be very slow")
        return grounder

    index: SemanticVideoIndex | None = None
    try:
        print("loading SigLIP 2 (first run downloads ~1.5 GB) ...")
        encoder.load()
        index = open_index(index_dir)
        report = ingest_folder(
            videos_dir,
            index_dir,
            index,
            encoder=encoder,
            make_grounder=_make_grounder,
            prompts=prompts,
            make_config=make_config,
            detector=detector,
        )
        grounder.unload()
        print(
            f"index ready: {len(report.ingested)} indexed now, {len(report.reused)} reused, "
            f"{len(report.removed)} removed, {len(report.failed)} skipped"
        )
        for cam, reason in report.failed.items():
            print(f"  skipped {cam}: {reason}")
        state = ServiceState(
            cam_id="folder-demo",
            index=index,
            text_encoder=encoder,
            live_hub=LiveFrameHub(),
            manage_lifecycle=False,
        )
        print(f"\nopen http://{host}:{port}  (Ctrl+C to stop)\n", flush=True)
        run_server(
            create_folder_app(state, prompts=prompts, host=host),
            host=host,
            port=port,
            log_level="warning",
        )
    except KeyboardInterrupt:
        print("\ninterrupted; finished videos stay indexed")
        return 130
    finally:
        grounder.unload()
        encoder.unload()
        if index is not None:
            index.close()
    return 0
