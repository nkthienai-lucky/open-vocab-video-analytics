"""SemanticVideoIndex wrapping VectorGallery(dim=768) and SQLiteWalConnection."""

from __future__ import annotations

import json
import math
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import numpy as np
from cv_edge_sdk.observability.logging import StructuredLogger, get_logger
from cv_edge_sdk.reid.gallery import GalleryHit, VectorGallery

from ov_analytics.errors import OV_ERROR_REGISTRY, ov_error
from ov_analytics.runtime.sqlite_wal import SQLiteWalConnection
from ov_analytics.schemas import (
    NaturalLanguageQuery,
    QueryMatch,
    TrackMaskRecord,
    VlmVerificationOutput,
)

_LEADING_ARTICLE = re.compile(r"^(?:a|an|the)\s+")


def _mean_of_best_per_track(hits: Sequence[GalleryHit], best_n: int) -> list[GalleryHit]:
    """One hit per track: its best observation, scored by the mean of its `best_n` best cosines."""
    by_track: dict[tuple[str, str], list[GalleryHit]] = {}
    for hit in hits:
        by_track.setdefault((hit.camera_id, hit.global_id), []).append(hit)
    out: list[GalleryHit] = []
    for track_hits in by_track.values():
        track_hits.sort(key=lambda h: (-h.sim, h.uid))
        top = track_hits[:best_n]
        out.append(replace(top[0], sim=sum(h.sim for h in top) / len(top)))
    return out


def calibrated_sigmoid_score(
    cos_sim: float,
    logit_scale: float = 10.0,
    logit_bias: float = -2.0,
) -> float:
    """Compute numerically stable SigLIP-style calibrated score in [0.0, 1.0]."""
    z = float(logit_scale) * float(cos_sim) + float(logit_bias)
    if not math.isfinite(z):
        raise ov_error(
            "CV_QUERY_002",
            f"Non-finite calibration logit computed from cos_sim={cos_sim!r}",
        )
    z = max(-60.0, min(60.0, z))
    return 1.0 / (1.0 + math.exp(-z))


_DDL_SCRIPT = """
CREATE TABLE IF NOT EXISTS tracks (
    track_uid TEXT PRIMARY KEY,
    track_id INTEGER NOT NULL,
    cam_id TEXT NOT NULL,
    class_label TEXT NOT NULL,
    first_ts_ms INTEGER NOT NULL,
    last_ts_ms INTEGER NOT NULL,
    observation_count INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS observations (
    uid TEXT PRIMARY KEY,
    track_uid TEXT NOT NULL,
    frame_idx INTEGER NOT NULL,
    ts_ms INTEGER NOT NULL,
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    x2 REAL NOT NULL,
    y2 REAL NOT NULL,
    conf REAL NOT NULL,
    class_label TEXT,
    embedding BLOB,
    encoder_model TEXT,
    encoder_revision TEXT,
    thumbnail BLOB,
    recovered INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS index_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT
);
CREATE TABLE IF NOT EXISTS mask_events (
    event_id TEXT PRIMARY KEY,
    track_uid TEXT NOT NULL,
    frame_idx INTEGER NOT NULL,
    ts_ms INTEGER NOT NULL,
    size_h INTEGER NOT NULL,
    size_w INTEGER NOT NULL,
    rle_json TEXT NOT NULL,
    j_score REAL,
    f_score REAL
);
CREATE TABLE IF NOT EXISTS vlm_verifications (
    event_id TEXT PRIMARY KEY,
    verified INTEGER NOT NULL,
    confidence REAL NOT NULL,
    reasoning TEXT NOT NULL,
    attrs_json TEXT NOT NULL,
    created_ts_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_obs_track_ts ON observations (track_uid, ts_ms);
CREATE INDEX IF NOT EXISTS idx_obs_ts ON observations (ts_ms);
CREATE INDEX IF NOT EXISTS idx_tracks_cam_ts ON tracks (cam_id, last_ts_ms);
CREATE INDEX IF NOT EXISTS idx_mask_ts ON mask_events (ts_ms);
CREATE INDEX IF NOT EXISTS idx_vlm_ts ON vlm_verifications (created_ts_ms);
"""


# L2-normalized embeddings are persisted as little-endian float16 (2 bytes per dimension).
_EMBEDDING_BLOB_DTYPE = np.dtype("<f2")


def encoder_identity(encoder: object) -> tuple[str, str | None] | None:
    """`(model_id, revision)` an encoder reports for itself, or None if it reports no model id."""
    model = getattr(encoder, "model_id", None)
    if not isinstance(model, str) or not model.strip():
        return None
    revision = getattr(encoder, "revision", None)
    clean_revision = revision.strip() if isinstance(revision, str) and revision.strip() else None
    return model.strip(), clean_revision


def _track_uid(cam_id: str, track_id: int, run_id: int) -> str:
    """Storage key of a track. Run 0 keeps the original `cam:track` form."""
    suffix = "" if run_id == 0 else f"~{run_id}"
    return f"{cam_id}:{track_id}{suffix}"


def _track_scope(track_uid: str) -> tuple[str, int]:
    """Inverse of `_track_uid` for the parts that define a stream clock: `(cam_id, run_id)`."""
    cam_id, _, tail = track_uid.rpartition(":")
    return cam_id, int(tail.partition("~")[2] or 0)


def _gallery_global_id(track_uid: str) -> str:
    """Gallery `global_id` is the track component of the storage key: `7` or `7~2`."""
    return track_uid.rpartition(":")[2]


def _embedding_to_blob(embedding: np.ndarray) -> bytes:
    vec = np.asarray(embedding, dtype=np.float64)
    return (vec / np.linalg.norm(vec)).astype(_EMBEDDING_BLOB_DTYPE).tobytes()


@dataclass(frozen=True, slots=True)
class ObservationBatchItem:
    """Validated observation payload for single-transaction batch indexing."""

    track_id: int
    cam_id: str
    class_label: str
    frame_idx: int
    ts_ms: int
    bbox_xyxy: tuple[float, float, float, float]
    conf: float
    embedding: np.ndarray
    # JPEG of the pixels `embedding` was computed from, if the caller wants to show the hit later.
    thumbnail_jpeg: bytes | None = None
    # The detection behind this observation was only used because of objectness recovery.
    recovered: bool = False


class SemanticVideoIndex:
    """Thread-safe semantic vector gallery + SQLite WAL metadata store.

    Tracker IDs restart with every process, so track keys include a run id. A run is the writing
    session of one `SemanticVideoIndex` instance: two instances never share tracks, but pipelines
    that share one instance (including one recreated on it) share its run, and their track IDs
    for the same camera can still collide.
    """

    def __init__(
        self,
        db_path: Path | str,
        *,
        embedding_dim: int = 768,
        max_entries: int | None = 10_000,
        siglip_logit_scale: float = 10.0,
        siglip_logit_bias: float = -2.0,
        gallery_backend: Literal["auto", "rust", "python"] = "auto",
        retention_max_observations: int | None = None,
        lexical_boost: float = 0.0,
        lexical_logit_boost: float = 0.0,
        track_aggregation: Literal["max", "top3_mean"] = "max",
        wal_checkpoint_interval: int = 500,
        logger: StructuredLogger | None = None,
    ) -> None:
        """Open or create an index at `db_path`.

        `lexical_boost` adds to the calibrated probability of hits whose label appears verbatim
        in the query. Calibrated SigLIP 2 probabilities are often below 0.01, so even a small
        value outranks every unboosted hit; `lexical_logit_boost` adds to the logit instead, and
        matches the label without its leading article. `track_aggregation` sets how a track is
        scored in `deduplicate_tracks` queries: by its best observation, or by the mean cosine
        of its three best.
        """
        if isinstance(embedding_dim, bool) or embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {embedding_dim}")
        if (
            isinstance(siglip_logit_scale, bool)
            or not math.isfinite(siglip_logit_scale)
            or siglip_logit_scale <= 0.0
        ):
            raise ValueError(f"siglip_logit_scale must be finite > 0, got {siglip_logit_scale!r}")
        if isinstance(siglip_logit_bias, bool) or not math.isfinite(siglip_logit_bias):
            raise ValueError(f"siglip_logit_bias must be finite, got {siglip_logit_bias!r}")
        if retention_max_observations is not None and (
            isinstance(retention_max_observations, bool)
            or not isinstance(retention_max_observations, int)
            or retention_max_observations < 1
        ):
            raise ValueError(
                "retention_max_observations must be strict int >= 1 when set, got "
                f"{retention_max_observations!r}"
            )
        if (
            isinstance(lexical_boost, bool)
            or not isinstance(lexical_boost, (int, float))
            or not math.isfinite(lexical_boost)
            or not (0.0 <= float(lexical_boost) <= 0.25)
        ):
            raise ValueError(f"lexical_boost must be finite in [0.0, 0.25], got {lexical_boost!r}")
        if (
            isinstance(lexical_logit_boost, bool)
            or not isinstance(lexical_logit_boost, (int, float))
            or not math.isfinite(lexical_logit_boost)
            or not (0.0 <= float(lexical_logit_boost) <= 20.0)
        ):
            raise ValueError(
                f"lexical_logit_boost must be finite in [0.0, 20.0], got {lexical_logit_boost!r}"
            )
        if lexical_boost > 0.0 and lexical_logit_boost > 0.0:
            raise ValueError("set lexical_boost or lexical_logit_boost, not both")
        if track_aggregation not in ("max", "top3_mean"):
            raise ValueError(
                f"track_aggregation must be 'max' or 'top3_mean', got {track_aggregation!r}"
            )
        if (
            isinstance(wal_checkpoint_interval, bool)
            or not isinstance(wal_checkpoint_interval, int)
            or wal_checkpoint_interval < 0
        ):
            raise ValueError(
                f"wal_checkpoint_interval must be int >= 0, got {wal_checkpoint_interval!r}"
            )

        self._dim = int(embedding_dim)
        self._calibration: tuple[float, float] = (
            float(siglip_logit_scale),
            float(siglip_logit_bias),
        )
        self._retention_max_observations = retention_max_observations
        self._lexical_boost = float(lexical_boost)
        self._lexical_logit_boost = float(lexical_logit_boost)
        self._track_aggregation: Literal["max", "top3_mean"] = track_aggregation
        self._wal_checkpoint_interval = int(wal_checkpoint_interval)
        self._batch_write_ops = 0
        # Allocated on first write, so read-only sessions do not consume a run.
        self._run_id: int | None = None
        self._max_entries = max_entries
        self._logger = logger if logger is not None else get_logger("semantic_index")
        # Embedding space served by this index: (model_id, revision), set by bind_encoder().
        self._encoder_key: tuple[str, str | None] | None = None
        self._max_rowid_at_open = 0
        self._lock = threading.RLock()
        self._gallery = VectorGallery(
            dim=self._dim,
            max_entries=max_entries,
            part_layout="half_split",
            backend=gallery_backend,
            registry=OV_ERROR_REGISTRY,
        )
        self._db = SQLiteWalConnection(db_path, registry=OV_ERROR_REGISTRY)
        with self._lock:
            # sqlite3.executescript() implicitly issues COMMIT first, so call outside transaction().
            try:
                self._db.executescript(_DDL_SCRIPT)
                self._migrate_locked()
                row = self._db.fetchone("SELECT COALESCE(MAX(rowid), 0) FROM observations")
                self._max_rowid_at_open = int((row or (0,))[0])
                self._rehydrate_gallery_locked()
                self._sync_counts_locked()
            except BaseException:
                self._db.close()
                raise

    def _migrate_locked(self) -> None:
        with self._db.transaction():
            columns = {str(r[1]) for r in self._db.fetchall("PRAGMA table_info(observations)")}
            if "class_label" not in columns:
                self._db.execute("ALTER TABLE observations ADD COLUMN class_label TEXT")
            if "embedding" not in columns:
                self._db.execute("ALTER TABLE observations ADD COLUMN embedding BLOB")
            if "encoder_model" not in columns:
                self._db.execute("ALTER TABLE observations ADD COLUMN encoder_model TEXT")
            if "encoder_revision" not in columns:
                self._db.execute("ALTER TABLE observations ADD COLUMN encoder_revision TEXT")
            if "thumbnail" not in columns:
                self._db.execute("ALTER TABLE observations ADD COLUMN thumbnail BLOB")
            if "recovered" not in columns:
                self._db.execute(
                    "ALTER TABLE observations ADD COLUMN recovered INTEGER NOT NULL DEFAULT 0"
                )
            if self._db.fetchone("SELECT 1 FROM index_runs LIMIT 1") is None:
                has_rows = self._db.fetchone(
                    """
                    SELECT 1 WHERE EXISTS (SELECT 1 FROM tracks)
                        OR EXISTS (SELECT 1 FROM observations)
                        OR EXISTS (SELECT 1 FROM mask_events)
                    """
                )
                if has_rows is not None:
                    # Rows written before run scoping existed own run 0.
                    self._db.execute("INSERT INTO index_runs DEFAULT VALUES")

    def bind_encoder(self, model_id: str, revision: str | None = None) -> None:
        """Declare which encoder's embeddings this index serves and stores.

        Persisted rows from another model or revision, and rows from earlier sessions that
        recorded no model, are dropped from search with a logged warning (they stay on disk).
        `revision=None` means "not known" and matches any revision of `model_id`. Binding a
        conflicting encoder to an already bound index raises `CV_QUERY_002`.
        """
        with self._lock:
            bound = self._encoder_key
            if bound is not None:
                model, known_revision = bound
                if model_id != model or (
                    revision is not None
                    and known_revision is not None
                    and revision != known_revision
                ):
                    raise ov_error(
                        "CV_QUERY_002",
                        (
                            f"Index is bound to encoder '{model}' (revision {known_revision}); "
                            f"refusing to mix in '{model_id}' (revision {revision})"
                        ),
                    )
                if revision is None or revision == known_revision:
                    return
            self._encoder_key = (model_id, revision)
            self._gallery.clear()
            self._rehydrate_gallery_locked()

    def _servable_filter_locked(self) -> tuple[str, tuple[Any, ...], str] | None:
        """SQL predicate over `o` for rows in the served embedding space, or None for all rows."""
        if self._encoder_key is not None:
            model, revision = self._encoder_key
            # Unstamped rows written after open belong to this session's own writers.
            sql = """(
                (o.encoder_model = ? AND (? IS NULL OR o.encoder_revision IS NULL
                                          OR o.encoder_revision = ?))
                OR (o.encoder_model IS NULL AND o.rowid > ?)
            )"""
            params: tuple[Any, ...] = (model, revision, revision, self._max_rowid_at_open)
            return sql, params, f"{model} (revision {revision})"

        # Unbound: still never mix spaces. Serve whatever produced the newest embedding.
        newest = self._db.fetchone(
            """
            SELECT encoder_model, encoder_revision FROM observations
            WHERE embedding IS NOT NULL ORDER BY rowid DESC LIMIT 1
            """
        )
        if newest is None:
            return None
        model, revision = newest
        if model is None:
            return "o.encoder_model IS NULL", (), "unknown"
        sql = """(o.encoder_model = ? AND (? IS NULL OR o.encoder_revision IS NULL
                                           OR o.encoder_revision = ?))"""
        return sql, (model, revision, revision), f"{model} (revision {revision})"

    def _rehydrate_gallery_locked(self) -> None:
        servable = self._servable_filter_locked()
        if servable is None:
            return
        predicate, params, served = servable
        skipped = self._db.fetchall(
            f"""
            SELECT COALESCE(o.encoder_model, 'unknown'), o.encoder_revision, COUNT(*)
            FROM observations AS o
            WHERE o.embedding IS NOT NULL AND NOT COALESCE({predicate}, 0)
            GROUP BY 1, 2
            """,
            params,
        )
        if skipped:
            detail = "; ".join(f"{m} (revision {r}): {n}" for m, r, n in skipped)
            self._logger.warning(
                f"Not serving persisted embeddings from a different encoder [{detail}]; "
                f"serving {served}"
            )
        max_entries = self._max_entries
        rows = self._db.fetchall(
            f"""
            SELECT o.uid, o.track_uid, t.cam_id, COALESCE(o.class_label, t.class_label),
                   o.ts_ms, o.embedding
            FROM observations AS o
            JOIN tracks AS t ON t.track_uid = o.track_uid
            WHERE o.embedding IS NOT NULL AND {predicate}
            ORDER BY o.rowid DESC
            LIMIT ?
            """,
            (*params, -1 if max_entries is None else int(max_entries)),
        )
        expected_bytes = self._dim * _EMBEDDING_BLOB_DTYPE.itemsize
        for uid, track_uid, cam_id, class_label, ts_ms, blob in reversed(rows):
            if len(blob) != expected_bytes:
                stored_dim = len(blob) // _EMBEDDING_BLOB_DTYPE.itemsize
                raise ov_error(
                    "CV_QUERY_002",
                    (
                        f"Persisted embedding for '{uid}' has dim={stored_dim}, "
                        f"index was opened with dim={self._dim}"
                    ),
                    details={"expected_dim": self._dim, "stored_dim": stored_dim},
                )
            self._gallery.upsert(
                uid=str(uid),
                global_id=_gallery_global_id(str(track_uid)),
                camera_id=str(cam_id),
                class_label=str(class_label),
                t_start_ms=int(ts_ms),
                t_end_ms=int(ts_ms),
                emb=np.frombuffer(blob, dtype=_EMBEDDING_BLOB_DTYPE).astype(np.float32),
                part_vis=(1.0, 1.0),
            )

    def _current_run_id_locked(self) -> int:
        if self._run_id is None:
            with self._db.transaction():
                cur = self._db.execute("INSERT INTO index_runs DEFAULT VALUES")
                run_id = int(cur.lastrowid or 1) - 1
            self._run_id = run_id
        return self._run_id

    def _sync_counts_locked(self) -> None:
        self._track_count = int((self._db.fetchone("SELECT COUNT(*) FROM tracks") or (0,))[0])
        self._obs_count = int((self._db.fetchone("SELECT COUNT(*) FROM observations") or (0,))[0])
        self._mask_event_count = int(
            (self._db.fetchone("SELECT COUNT(*) FROM mask_events") or (0,))[0]
        )
        self._vlm_count = int(
            (self._db.fetchone("SELECT COUNT(*) FROM vlm_verifications") or (0,))[0]
        )

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def calibration(self) -> tuple[float, float]:
        """Return active SigLIP calibration `(logit_scale, logit_bias)` atomically."""
        return self._calibration

    @property
    def _logit_scale(self) -> float:
        return self._calibration[0]

    @property
    def _logit_bias(self) -> float:
        return self._calibration[1]

    def set_calibration(self, logit_scale: float, logit_bias: float) -> None:
        """Update SigLIP calibration parameters after lazy encoder weight load."""
        if (
            isinstance(logit_scale, bool)
            or not isinstance(logit_scale, (int, float))
            or not math.isfinite(logit_scale)
            or logit_scale <= 0.0
        ):
            raise ValueError(f"logit_scale must be finite > 0, got {logit_scale!r}")
        if (
            isinstance(logit_bias, bool)
            or not isinstance(logit_bias, (int, float))
            or not math.isfinite(logit_bias)
        ):
            raise ValueError(f"logit_bias must be finite, got {logit_bias!r}")
        new_cal = (float(logit_scale), float(logit_bias))
        if new_cal == self._calibration:
            return
        with self._lock:
            self._calibration = new_cal

    @property
    def gallery_backend_name(self) -> str:
        return self._gallery.backend_name

    def __len__(self) -> int:
        with self._lock:
            return len(self._gallery)

    def query_journal_mode(self) -> str:
        with self._lock:
            return self._db.query_journal_mode()

    def track_count(self) -> int:
        with self._lock:
            return self._track_count

    def observation_count(self) -> int:
        with self._lock:
            return self._obs_count

    def mask_event_count(self) -> int:
        with self._lock:
            return self._mask_event_count

    def record_mask_event(
        self,
        *,
        event_id: str,
        cam_id: str,
        record: TrackMaskRecord,
        run_id: int | None = None,
    ) -> str:
        """Persist a TrackMaskRecord (MaskRLE + J/F metadata) into SQLite WAL.

        `record.track_id` belongs to this session's run by default. Pass `QueryMatch.run_id`
        as `run_id` to attach a mask to a track written by an earlier run.
        """
        if run_id is not None and (
            isinstance(run_id, bool) or not isinstance(run_id, int) or run_id < 0
        ):
            raise ValueError(f"run_id must be a non-negative int, got {run_id!r}")
        if not isinstance(event_id, str):
            raise TypeError(f"event_id must be str, got {type(event_id).__name__}")
        if not isinstance(cam_id, str):
            raise TypeError(f"cam_id must be str, got {type(cam_id).__name__}")
        clean_event = event_id.strip()
        clean_cam = cam_id.strip()
        if not clean_event:
            raise ValueError("event_id must not be blank")
        if not clean_cam:
            raise ValueError("cam_id must not be blank")
        rle_json = json.dumps(record.mask_rle.model_dump())
        size_h, size_w = record.mask_rle.size_hw

        with self._lock:
            owner_run = self._current_run_id_locked() if run_id is None else run_id
            track_uid = _track_uid(clean_cam, int(record.track_id), owner_run)
            with self._db.transaction():
                exists = self._db.fetchone(
                    "SELECT 1 FROM mask_events WHERE event_id = ?", (clean_event,)
                )
                self._db.execute(
                    """
                    INSERT OR REPLACE INTO mask_events (
                        event_id, track_uid, frame_idx, ts_ms,
                        size_h, size_w, rle_json, j_score, f_score
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_event,
                        track_uid,
                        int(record.frame_idx),
                        int(record.ts_ms),
                        int(size_h),
                        int(size_w),
                        rle_json,
                        float(record.j_score) if record.j_score is not None else None,
                        float(record.f_score) if record.f_score is not None else None,
                    ),
                )
            if exists is None:
                self._mask_event_count += 1
        return clean_event

    def _validate_embedding_shape(self, embedding: np.ndarray) -> np.ndarray:
        arr = np.asarray(embedding)
        if arr.dtype == np.bool_ or arr.ndim != 1 or arr.shape[0] != self._dim:
            raise ov_error(
                "CV_QUERY_002",
                f"Embedding shape {arr.shape} does not match index dim=({self._dim},)",
                details={"expected_dim": self._dim, "actual_shape": list(arr.shape)},
            )
        if not np.isfinite(arr).all():
            raise ov_error(
                "CV_QUERY_002",
                "Embedding contains NaN or Inf values",
                details={"expected_dim": self._dim},
            )
        if float(np.linalg.norm(arr.astype(np.float64))) < 1e-6:
            raise ov_error(
                "CV_QUERY_002",
                "Embedding norm must be non-zero",
                details={"expected_dim": self._dim},
            )
        return arr

    def upsert_observation(
        self,
        *,
        track_id: int,
        cam_id: str,
        class_label: str,
        frame_idx: int,
        ts_ms: int,
        bbox_xyxy: tuple[float, float, float, float],
        conf: float,
        embedding: np.ndarray,
    ) -> str:
        """Index a tracked observation into VectorGallery and SQLite WAL atomically."""
        return self.upsert_observations_batch(
            [
                ObservationBatchItem(
                    track_id=track_id,
                    cam_id=cam_id,
                    class_label=class_label,
                    frame_idx=frame_idx,
                    ts_ms=ts_ms,
                    bbox_xyxy=bbox_xyxy,
                    conf=conf,
                    embedding=embedding,
                )
            ]
        )[0]

    def upsert_observations_batch(self, items: Sequence[ObservationBatchItem]) -> list[str]:
        """Atomically index multiple track observations in a single SQLite WAL transaction."""
        if not items:
            return []

        emb_arrs = [self._validate_embedding_shape(item.embedding) for item in items]

        with self._lock:
            run_id = self._current_run_id_locked()
            validated: list[tuple[str, str, ObservationBatchItem, np.ndarray]] = []
            for item, emb_arr in zip(items, emb_arrs, strict=True):
                track_uid = _track_uid(item.cam_id, item.track_id, run_id)
                validated.append((track_uid, f"{track_uid}:{item.frame_idx}", item, emb_arr))
            obs_uids = [obs_uid for _track_uid_, obs_uid, _item, _emb_arr in validated]
            obs_delta = 0
            trk_delta = 0
            evicted_uids: list[str] = []
            trk_deleted = 0
            with self._db.transaction():
                seen_new_tracks: set[str] = set()
                for track_uid, obs_uid, item, emb_arr in validated:
                    exists = self._db.fetchone(
                        "SELECT 1 FROM observations WHERE uid = ?",
                        (obs_uid,),
                    )
                    inc_obs = 0 if exists is not None else 1
                    obs_delta += inc_obs
                    if track_uid not in seen_new_tracks:
                        trk_exists = self._db.fetchone(
                            "SELECT 1 FROM tracks WHERE track_uid = ?",
                            (track_uid,),
                        )
                        if trk_exists is None:
                            seen_new_tracks.add(track_uid)
                            trk_delta += 1
                    x1, y1, x2, y2 = item.bbox_xyxy
                    self._db.execute(
                        """
                        INSERT INTO tracks (
                            track_uid, track_id, cam_id, class_label,
                            first_ts_ms, last_ts_ms, observation_count
                        ) VALUES (?, ?, ?, ?, ?, ?, 1)
                        ON CONFLICT(track_uid) DO UPDATE SET
                            class_label = excluded.class_label,
                            first_ts_ms = MIN(tracks.first_ts_ms, excluded.first_ts_ms),
                            last_ts_ms = MAX(tracks.last_ts_ms, excluded.last_ts_ms),
                            observation_count = tracks.observation_count + ?
                        """,
                        (
                            track_uid,
                            int(item.track_id),
                            item.cam_id,
                            item.class_label,
                            int(item.ts_ms),
                            int(item.ts_ms),
                            inc_obs,
                        ),
                    )
                    self._db.execute(
                        """
                        INSERT OR REPLACE INTO observations (
                            uid, track_uid, frame_idx, ts_ms, x1, y1, x2, y2, conf,
                            class_label, embedding, encoder_model, encoder_revision, thumbnail,
                            recovered
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            obs_uid,
                            track_uid,
                            int(item.frame_idx),
                            int(item.ts_ms),
                            float(x1),
                            float(y1),
                            float(x2),
                            float(y2),
                            float(item.conf),
                            item.class_label,
                            _embedding_to_blob(emb_arr),
                            *(self._encoder_key or (None, None)),
                            item.thumbnail_jpeg,
                            1 if item.recovered else 0,
                        ),
                    )
                evicted_uids, trk_deleted = self._enforce_observation_retention_sql_locked(
                    projected_obs=self._obs_count + obs_delta
                )

            self._obs_count = max(0, self._obs_count + obs_delta - len(evicted_uids))
            self._track_count = max(0, self._track_count + trk_delta - trk_deleted)
            self._batch_write_ops += 1
            if (
                self._wal_checkpoint_interval > 0
                and self._batch_write_ops % self._wal_checkpoint_interval == 0
            ):
                self._db.execute("PRAGMA wal_checkpoint(PASSIVE)")

            evicted_set = set(evicted_uids)
            if evicted_uids:
                self._gallery.delete_by_uids(evicted_uids)
            for track_uid, obs_uid, item, emb_arr in validated:
                if obs_uid in evicted_set:
                    continue
                self._gallery.upsert(
                    uid=obs_uid,
                    global_id=_gallery_global_id(track_uid),
                    camera_id=item.cam_id,
                    class_label=item.class_label,
                    t_start_ms=int(item.ts_ms),
                    t_end_ms=int(item.ts_ms),
                    emb=emb_arr,
                    part_vis=(1.0, 1.0),
                )
        return obs_uids

    def _enforce_observation_retention_sql_locked(
        self, *, projected_obs: int | None = None
    ) -> tuple[list[str], int]:
        if self._retention_max_observations is None:
            return [], 0
        total_obs = projected_obs if projected_obs is not None else self._obs_count
        excess = total_obs - self._retention_max_observations
        if excess <= 0:
            return [], 0
        # Prune down by a bounded below-cap slack so large DBs avoid DELETE per frame.
        slack = min(50, self._retention_max_observations // 10)
        to_delete = min(total_obs, excess + slack)
        rows = self._db.fetchall(
            # Insertion order, not ts_ms: a video source restarts ts_ms at 0 when it reopens.
            "SELECT uid FROM observations ORDER BY rowid ASC LIMIT ?",
            (to_delete,),
        )
        old_uids = [str(r[0]) for r in rows]
        if not old_uids:
            return [], 0
        for start in range(0, len(old_uids), 500):
            chunk = old_uids[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            self._db.execute(
                f"DELETE FROM observations WHERE uid IN ({placeholders})",
                chunk,
            )
        trk_cur = self._db.execute(
            """
            DELETE FROM tracks
            WHERE NOT EXISTS (
                SELECT 1 FROM observations WHERE observations.track_uid = tracks.track_uid
            )
            """
        )
        return old_uids, max(0, int(trk_cur.rowcount or 0))

    def _expired_by_stream_time_locked(self, cutoff_ts_ms: int) -> tuple[list[str], list[str]]:
        """Return `(observation uids, mask event ids)` that `prune_older_than` may delete.

        Every run has its own stream clock, so rows are judged per (camera, run): a row expires
        if `ts_ms < cutoff_ts_ms` and it was inserted before the first retained row of its table
        in that scope. The one exception is a camera's newest run that has not reached the
        cutoff yet while an earlier run still retains rows: its clock only just started.
        """
        tables = [
            self._db.fetchall(f"SELECT {key}, track_uid, ts_ms FROM {table} ORDER BY rowid ASC")
            for table, key in (("observations", "uid"), ("mask_events", "event_id"))
        ]
        reached: set[tuple[str, int]] = set()
        newest_run: dict[str, int] = {}
        expired_per_table: list[dict[tuple[str, int], list[str]]] = []
        for rows in tables:
            kept_here: set[tuple[str, int]] = set()
            expired: dict[tuple[str, int], list[str]] = {}
            for key, track_uid, ts_ms in rows:
                scope = _track_scope(str(track_uid))
                cam_id, run_id = scope
                newest_run[cam_id] = max(newest_run.get(cam_id, run_id), run_id)
                if int(ts_ms) >= cutoff_ts_ms:
                    kept_here.add(scope)
                elif scope not in kept_here:
                    expired.setdefault(scope, []).append(str(key))
            reached |= kept_here
            expired_per_table.append(expired)

        def _clock_just_started(scope: tuple[str, int]) -> bool:
            cam_id, run_id = scope
            return (
                scope not in reached
                and run_id == newest_run[cam_id]
                and any(c == cam_id and r < run_id for c, r in reached)
            )

        obs_uids, mask_ids = (
            [
                key
                for scope, keys in expired.items()
                if not _clock_just_started(scope)
                for key in keys
            ]
            for expired in expired_per_table
        )
        return obs_uids, mask_ids

    def _delete_in_chunks_locked(self, table: str, key: str, values: Sequence[str]) -> int:
        deleted = 0
        for start in range(0, len(values), 500):
            chunk = list(values[start : start + 500])
            placeholders = ",".join("?" for _ in chunk)
            cur = self._db.execute(f"DELETE FROM {table} WHERE {key} IN ({placeholders})", chunk)
            deleted += max(0, int(cur.rowcount or 0))
        return deleted

    def prune_older_than(
        self,
        cutoff_ts_ms: int,
        *,
        checkpoint_wal: bool = False,
    ) -> dict[str, int]:
        """Evict gallery entries and purge SQLite records strictly older than cutoff_ts_ms.

        `ts_ms` on observations and mask events is stream time, which restarts at 0 when a source
        reopens, so the cutoff is applied per (camera, run); see
        `_expired_by_stream_time_locked`. VLM verifications carry their own `created_ts_ms` clock.

        Known limit: a source reconnect *within* one run does not start a new scope. Rows written
        after it are not pruned, however small their `ts_ms`, for as long as an earlier row of the
        same camera and run with `ts_ms >= cutoff_ts_ms` is retained. Count-based retention
        (`retention_max_observations`) is unaffected. Lifting this needs a persisted per-reconnect
        segment id.
        """
        if isinstance(cutoff_ts_ms, bool) or not isinstance(cutoff_ts_ms, int) or cutoff_ts_ms < 0:
            raise ValueError(f"cutoff_ts_ms must be non-negative int, got {cutoff_ts_ms!r}")
        with self._lock:
            with self._db.transaction():
                obs_uids, mask_ids = self._expired_by_stream_time_locked(cutoff_ts_ms)
                obs_del = self._delete_in_chunks_locked("observations", "uid", obs_uids)
                mask_del = self._delete_in_chunks_locked("mask_events", "event_id", mask_ids)
                vlm_cur = self._db.execute(
                    "DELETE FROM vlm_verifications WHERE created_ts_ms < ?",
                    (cutoff_ts_ms,),
                )
                trk_cur = self._db.execute(
                    """
                    DELETE FROM tracks
                    WHERE last_ts_ms < ?
                      AND NOT EXISTS (
                          SELECT 1 FROM observations WHERE observations.track_uid = tracks.track_uid
                      )
                    """,
                    (cutoff_ts_ms,),
                )
                vlm_del = max(0, int(vlm_cur.rowcount or 0))
                trk_del = max(0, int(trk_cur.rowcount or 0))
            self._obs_count = max(0, self._obs_count - obs_del)
            self._mask_event_count = max(0, self._mask_event_count - mask_del)
            self._vlm_count = max(0, self._vlm_count - vlm_del)
            self._track_count = max(0, self._track_count - trk_del)
            gallery_evicted = int(self._gallery.delete_by_uids(obs_uids)) if obs_uids else 0
            if checkpoint_wal:
                self._db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            return {
                "gallery": gallery_evicted,
                "observations": obs_del,
                "tracks": trk_del,
                "mask_events": mask_del,
                "vlm_verifications": vlm_del,
            }

    @staticmethod
    def _build_sorted_matches(
        hits: Sequence[Any],
        *,
        min_calibrated_score: float,
        logit_scale: float,
        logit_bias: float,
        query_lower: str = "",
        lexical_boost: float = 0.0,
        lexical_logit_boost: float = 0.0,
    ) -> list[QueryMatch]:
        matches: list[QueryMatch] = []
        boost_enabled = (lexical_boost > 0.0 or lexical_logit_boost > 0.0) and bool(query_lower)
        for hit in hits:
            bias = logit_bias
            add_to_probability = 0.0
            if boost_enabled:
                lbl = str(hit.class_label).strip().lower()
                if lexical_logit_boost > 0.0:
                    lbl = _LEADING_ARTICLE.sub("", lbl, count=1)
                if lbl and re.search(rf"(?<!\w){re.escape(lbl)}(?!\w)", query_lower):
                    bias += lexical_logit_boost
                    add_to_probability = lexical_boost
            cal = calibrated_sigmoid_score(hit.sim, logit_scale=logit_scale, logit_bias=bias)
            if add_to_probability > 0.0:
                cal = min(1.0, cal + add_to_probability)
            if cal < min_calibrated_score:
                continue
            track_part, _, run_part = str(hit.global_id).partition("~")
            matches.append(
                QueryMatch(
                    uid=hit.uid,
                    track_id=int(track_part),
                    run_id=int(run_part or 0),
                    cam_id=hit.camera_id,
                    class_label=hit.class_label,
                    t_start_ms=hit.t_start_ms,
                    t_end_ms=hit.t_end_ms,
                    raw_cosine=hit.sim,
                    calibrated_score=cal,
                )
            )
        matches.sort(key=lambda m: (-m.calibrated_score, -m.raw_cosine, m.uid))
        return matches

    @staticmethod
    def _deduplicate_by_track(matches: list[QueryMatch], top_k: int) -> list[QueryMatch]:
        deduped: list[QueryMatch] = []
        seen_tracks: set[tuple[int, str, int]] = set()
        for match in matches:
            key = (match.run_id, match.cam_id, match.track_id)
            if key in seen_tracks:
                continue
            seen_tracks.add(key)
            deduped.append(match)
            if len(deduped) >= top_k:
                break
        return deduped

    def camera_ids(self) -> list[str]:
        """Sorted ids of the cameras (or files) that have at least one indexed track."""
        with self._lock:
            rows = self._db.fetchall("SELECT DISTINCT cam_id FROM tracks ORDER BY cam_id")
        return [str(r[0]) for r in rows]

    def delete_camera(self, cam_id: str) -> int:
        """Delete every track, observation and mask event of `cam_id`, across all runs.

        Returns the number of observations deleted.
        """
        with self._lock:
            with self._db.transaction():
                owned = "SELECT track_uid FROM tracks WHERE cam_id = ?"
                rows = self._db.fetchall(
                    f"SELECT uid FROM observations WHERE track_uid IN ({owned})", (cam_id,)
                )
                uids = [str(r[0]) for r in rows]
                self._db.execute(f"DELETE FROM mask_events WHERE track_uid IN ({owned})", (cam_id,))
                self._db.execute(
                    f"DELETE FROM observations WHERE track_uid IN ({owned})", (cam_id,)
                )
                self._db.execute("DELETE FROM tracks WHERE cam_id = ?", (cam_id,))
            self._sync_counts_locked()
            if uids:
                self._gallery.delete_by_uids(uids)
        return len(uids)

    def replace_camera(self, source_cam_id: str, target_cam_id: str) -> None:
        """Atomically make the rows of `source_cam_id` the only rows of `target_cam_id`.

        Deletes everything indexed under `target_cam_id` and renames everything under
        `source_cam_id` to it, in one transaction: a reader or a crash sees either the old rows
        or the new ones. With nothing under `source_cam_id` this just deletes the target.
        """
        if source_cam_id == target_cam_id:
            raise ValueError("source_cam_id and target_cam_id must differ")
        with self._lock:
            with self._db.transaction():
                owned = "SELECT track_uid FROM tracks WHERE cam_id = ?"
                for table in ("mask_events", "observations"):
                    self._db.execute(
                        f"DELETE FROM {table} WHERE track_uid IN ({owned})", (target_cam_id,)
                    )
                self._db.execute("DELETE FROM tracks WHERE cam_id = ?", (target_cam_id,))
                rows = self._db.fetchall(
                    "SELECT track_uid, track_id FROM tracks WHERE cam_id = ?", (source_cam_id,)
                )
                for old_uid, track_id in rows:
                    old = str(old_uid)
                    new = _track_uid(target_cam_id, int(track_id), _track_scope(old)[1])
                    self._db.execute(
                        """
                        UPDATE observations SET track_uid = ?, uid = ? || substr(uid, ?)
                        WHERE track_uid = ?
                        """,
                        (new, new, len(old) + 1, old),
                    )
                    self._db.execute(
                        "UPDATE mask_events SET track_uid = ? WHERE track_uid = ?", (new, old)
                    )
                    self._db.execute(
                        "UPDATE tracks SET track_uid = ?, cam_id = ? WHERE track_uid = ?",
                        (new, target_cam_id, old),
                    )
            self._sync_counts_locked()
            self._gallery.clear()
            self._rehydrate_gallery_locked()

    def get_thumbnail(self, uid: str) -> bytes | None:
        """JPEG stored with observation `uid`, or None. Never substitutes another observation."""
        with self._lock:
            row = self._db.fetchone("SELECT thumbnail FROM observations WHERE uid = ?", (uid,))
        if row is None or row[0] is None:
            return None
        return bytes(row[0])

    def _with_observation_details_locked(self, matches: list[QueryMatch]) -> list[QueryMatch]:
        """Attach frame, box and track span to the final matches (at most `top_k` rows)."""
        if not matches:
            return matches
        placeholders = ",".join("?" for _ in matches)
        rows = self._db.fetchall(
            f"""
            SELECT o.uid, o.frame_idx, o.x1, o.y1, o.x2, o.y2, t.first_ts_ms, t.last_ts_ms,
                   o.conf, o.recovered
            FROM observations AS o
            JOIN tracks AS t ON t.track_uid = o.track_uid
            WHERE o.uid IN ({placeholders})
            """,
            [m.uid for m in matches],
        )
        by_uid = {str(r[0]): r for r in rows}
        out: list[QueryMatch] = []
        for match in matches:
            row = by_uid.get(match.uid)
            if row is None:
                out.append(match)
                continue
            out.append(
                match.model_copy(
                    update={
                        "frame_idx": int(row[1]),
                        "bbox_xyxy": (float(row[2]), float(row[3]), float(row[4]), float(row[5])),
                        "track_t_start_ms": int(row[6]),
                        "track_t_end_ms": int(row[7]),
                        "conf": float(row[8]),
                        "recovered": bool(row[9]),
                    }
                )
            )
        return out

    def query(
        self,
        q: NaturalLanguageQuery,
        query_embedding: np.ndarray,
    ) -> list[QueryMatch]:
        """Search VectorGallery using full L2 cosine and calibrate SigLIP scores."""
        emb_arr = self._validate_embedding_shape(query_embedding)
        allowed_cams = [q.cam_id] if q.cam_id is not None else None
        with self._lock:
            logit_scale, logit_bias = self._calibration
            gallery_len = len(self._gallery)
            if gallery_len == 0:
                return []
            need_overfetch = (
                q.deduplicate_tracks or self._lexical_boost > 0.0 or self._lexical_logit_boost > 0.0
            )
            fetch_k = min(max(q.top_k * 5, 25), gallery_len) if need_overfetch else q.top_k
            aggregate = q.deduplicate_tracks and self._track_aggregation == "top3_mean"
            if aggregate:
                # A track's mean needs all of its observations, so there is no partial fetch.
                fetch_k = gallery_len
            hits = self._gallery.search(
                emb_arr,
                top_k=fetch_k,
                allowed_camera_ids=allowed_cams,
                min_t_ms=q.min_t_ms,
                max_t_ms=q.max_t_ms,
                min_sim=-1.0,
                part_vis_q=(1.0, 1.0),
            )
            if aggregate:
                hits = _mean_of_best_per_track(hits, best_n=3)
            query_lower = q.query_text.strip().lower()
            matches = self._build_sorted_matches(
                hits,
                min_calibrated_score=q.min_calibrated_score,
                logit_scale=logit_scale,
                logit_bias=logit_bias,
                query_lower=query_lower,
                lexical_boost=self._lexical_boost,
                lexical_logit_boost=self._lexical_logit_boost,
            )
            if not q.deduplicate_tracks:
                return self._with_observation_details_locked(matches[: q.top_k])
            deduped = self._deduplicate_by_track(matches, q.top_k)
            # If one track dominated the bounded over-fetch, expand once to full gallery.
            if not aggregate and len(deduped) < q.top_k and len(hits) == fetch_k < gallery_len:
                full_hits = self._gallery.search(
                    emb_arr,
                    top_k=gallery_len,
                    allowed_camera_ids=allowed_cams,
                    min_t_ms=q.min_t_ms,
                    max_t_ms=q.max_t_ms,
                    min_sim=-1.0,
                    part_vis_q=(1.0, 1.0),
                )
                full_matches = self._build_sorted_matches(
                    full_hits,
                    min_calibrated_score=q.min_calibrated_score,
                    logit_scale=logit_scale,
                    logit_bias=logit_bias,
                    query_lower=query_lower,
                    lexical_boost=self._lexical_boost,
                    lexical_logit_boost=self._lexical_logit_boost,
                )
                deduped = self._deduplicate_by_track(full_matches, q.top_k)
            return self._with_observation_details_locked(deduped)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def vlm_verification_count(self) -> int:
        with self._lock:
            return self._vlm_count

    def record_vlm_verification(
        self,
        *,
        output: VlmVerificationOutput,
        created_ts_ms: int,
    ) -> str:
        """Persist a VlmVerificationOutput into SQLite WAL vlm_verifications table."""
        if (
            isinstance(created_ts_ms, bool)
            or not isinstance(created_ts_ms, int)
            or created_ts_ms < 0
        ):
            raise ValueError(f"created_ts_ms must be non-negative int, got {created_ts_ms!r}")
        attrs_json = json.dumps(list(output.detected_attributes))
        with self._lock:
            with self._db.transaction():
                exists = self._db.fetchone(
                    "SELECT 1 FROM vlm_verifications WHERE event_id = ?",
                    (output.event_id,),
                )
                self._db.execute(
                    """
                    INSERT OR REPLACE INTO vlm_verifications (
                        event_id, verified, confidence, reasoning, attrs_json, created_ts_ms
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        output.event_id,
                        1 if output.verified else 0,
                        float(output.confidence),
                        output.reasoning,
                        attrs_json,
                        int(created_ts_ms),
                    ),
                )
            if exists is None:
                self._vlm_count += 1
        return output.event_id

    def get_vlm_verification(self, event_id: str) -> VlmVerificationOutput | None:
        """Fetch a persisted VlmVerificationOutput by event_id, returning None if absent."""
        if not isinstance(event_id, str):
            raise TypeError(f"event_id must be str, got {type(event_id).__name__}")
        clean_id = event_id.strip()
        if not clean_id:
            raise ValueError("event_id must not be blank")
        with self._lock:
            row = self._db.fetchone(
                """
                SELECT event_id, verified, confidence, reasoning, attrs_json
                FROM vlm_verifications
                WHERE event_id = ?
                """,
                (clean_id,),
            )
        if row is None:
            return None
        raw_verified = row[1]
        if (
            isinstance(raw_verified, bool)
            or not isinstance(raw_verified, int)
            or raw_verified not in (0, 1)
        ):
            raise ov_error(
                "CV_VLM_003",
                f"Corrupted SQLite verified value {raw_verified!r} for event_id={clean_id}",
            )
        try:
            attrs_loaded = json.loads(str(row[4]))
        except json.JSONDecodeError as exc:
            raise ov_error(
                "CV_VLM_003",
                f"Corrupted SQLite attrs_json for event_id={clean_id}: {exc}",
            ) from exc
        if not isinstance(attrs_loaded, list):
            raise ov_error(
                "CV_VLM_003",
                f"Expected JSON list in attrs_json for event_id={clean_id}",
            )
        attrs = tuple(str(item) for item in attrs_loaded)
        return VlmVerificationOutput(
            event_id=str(row[0]),
            verified=bool(raw_verified),
            confidence=float(row[2]),
            reasoning=str(row[3]),
            detected_attributes=attrs,
        )
