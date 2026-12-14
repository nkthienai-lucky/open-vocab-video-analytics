"""Unified video source factory preferring NVDEC hardware decode with OpenCV fallback."""

from __future__ import annotations

from pathlib import Path

from cv_edge_sdk.ingest import FFmpegNvdecSource, OpenCvVideoSource, VideoSourceProtocol
from cv_edge_sdk.observability.logging import StructuredLogger

from ov_analytics.errors import OV_ERROR_REGISTRY


def create_video_source(
    source_uri: str | Path,
    *,
    cam_id: str | None = None,
    prefer_nvdec: bool = True,
    target_size: tuple[int, int] | None = None,
    rtsp_timeout_us: int = 5_000_000,
    logger: StructuredLogger | None = None,
) -> VideoSourceProtocol:
    """Create a VideoSourceProtocol preferring FFmpeg NVDEC with automatic CPU OpenCV fallback."""
    if prefer_nvdec:
        return FFmpegNvdecSource(
            source_uri,
            cam_id=cam_id,
            target_size=target_size,
            rtsp_timeout_us=rtsp_timeout_us,
            allow_cpu_fallback=True,
            logger=logger,
            registry=OV_ERROR_REGISTRY,
        )
    return OpenCvVideoSource(
        source_uri,
        cam_id=cam_id,
        target_size=target_size,
        logger=logger,
        registry=OV_ERROR_REGISTRY,
    )
