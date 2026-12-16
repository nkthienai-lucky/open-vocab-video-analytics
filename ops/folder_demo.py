"""Search a folder of videos by text: ingest once, keep the index on disk, serve a search page.

Entry point: `python ops/demo_server.py --videos <folder>`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cv_edge_sdk.ingest.opencv_source import OpenCvVideoSource
from cv_edge_sdk.observability.errors import AppError
from cv_edge_sdk.runtime.live_hub import LiveFrameHub
from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from ov_analytics.adapters import (
    BaseEmbeddingEncoder,
    BaseOpenVocabGrounder,
    Owlv2Adapter,
    Siglip2Encoder,
)
from ov_analytics.api import ServiceState, create_app
from ov_analytics.api.server import run_server
from ov_analytics.index import SemanticVideoIndex
from ov_analytics.pipeline import HotPathPipeline
from ov_analytics.schemas import PipelineConfig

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
_MANIFEST_VERSION = 1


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


def scan_videos(videos_dir: Path) -> dict[str, Path]:
    """Videos under `videos_dir`, keyed by relative path (the `cam_id` in query results)."""
    found: dict[str, Path] = {}
    for path in sorted(videos_dir.rglob("*")):
        relative = path.relative_to(videos_dir)
        if any(part.startswith(".") for part in relative.parts):
            continue
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
            found[relative.as_posix().strip()] = path
    return found


def _file_signature(path: Path) -> dict[str, int]:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else {}


def _save_manifest(path: Path, settings: dict[str, Any], videos: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"settings": settings, "videos": videos}, indent=2), "utf-8")
    os.replace(tmp, path)


def _ingest_video(
    cam_id: str,
    path: Path,
    index: SemanticVideoIndex,
    *,
    grounder: BaseOpenVocabGrounder,
    encoder: BaseEmbeddingEncoder,
    prompts: Sequence[str],
) -> int:
    """Run the Tier 1 pipeline over one file, synchronously, and return the frames read."""
    source = OpenCvVideoSource(path, cam_id=cam_id)
    source.open()
    config = PipelineConfig.for_open_vocab(
        cam_id=cam_id, embedding_dim=encoder.dim, store_thumbnails=True
    )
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
    log: Callable[[str], None] = print,
) -> IngestReport:
    """Bring `index` in line with the videos in `videos_dir`.

    A video is skipped if the manifest says it was fully indexed with these settings and its size
    and mtime have not changed. Rows of every other video (changed, removed, or left half written
    by an interrupted run) are deleted first. `make_grounder` is only called if there is work.
    """
    manifest_path = index_dir / "manifest.json"
    settings = {
        "version": _MANIFEST_VERSION,
        "prompts": list(prompts),
        "score_threshold": SCORE_THRESHOLD,
        "encoder": str(getattr(encoder, "model_id", "")),
    }
    manifest = _load_manifest(manifest_path)
    recorded: dict[str, Any] = (
        dict(manifest.get("videos", {})) if manifest.get("settings") == settings else {}
    )
    current = scan_videos(videos_dir)
    done = {
        cam: recorded[cam]
        for cam, path in current.items()
        if cam in recorded and recorded[cam].get("file") == _file_signature(path)
    }
    report = IngestReport(reused=sorted(done))
    for cam in index.camera_ids():
        if cam not in done:
            index.delete_camera(cam)
            if cam not in current:
                report.removed.append(cam)
    _save_manifest(manifest_path, settings, done)

    pending = [cam for cam in current if cam not in done]
    if not pending:
        return report
    grounder = make_grounder()
    for number, cam in enumerate(pending, start=1):
        path = current[cam]
        signature = _file_signature(path)
        log(f"[{number}/{len(pending)}] indexing {cam} ...")
        started = time.monotonic()
        try:
            frames = _ingest_video(
                cam, path, index, grounder=grounder, encoder=encoder, prompts=prompts
            )
        except AppError as exc:
            if not exc.code_str.startswith("CV_INGEST_"):
                raise
            index.delete_camera(cam)
            report.failed[cam] = exc.message
            log(f"      skipped: {exc.message}")
            continue
        if frames == 0:
            report.failed[cam] = "no decodable frames"
            log("      skipped: no decodable frames")
            continue
        done[cam] = {"file": signature, "frames": frames}
        _save_manifest(manifest_path, settings, done)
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


def create_folder_app(state: ServiceState, *, prompts: Sequence[str]) -> FastAPI:
    """The standard service app plus a search page at `/`."""
    app = create_app(state)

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
) -> int:
    videos_dir = videos_dir.expanduser().resolve()
    if not videos_dir.is_dir():
        print(f"error: {videos_dir} is not a folder")
        return 2
    if not scan_videos(videos_dir):
        print(f"error: no {'/'.join(sorted(VIDEO_SUFFIXES))} files in {videos_dir}")
        return 2
    index_dir = index_dir_for(videos_dir) if index_dir is None else index_dir.expanduser().resolve()
    print(f"videos: {videos_dir}\nindex:  {index_dir}")

    encoder = Siglip2Encoder(batch_size=8)
    grounder = Owlv2Adapter()

    def _make_grounder() -> Owlv2Adapter:
        print("loading OWLv2 (first run downloads ~620 MB) ...")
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
            create_folder_app(state, prompts=prompts), host=host, port=port, log_level="warning"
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
