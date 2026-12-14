"""Open-Vocabulary Video Analytics, Video Mask Tracking & Small VLM Distillation."""

from __future__ import annotations

import os

# Must be configured prior to importing cv2 / VideoCapture.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|timeout;5000000")

__version__ = "0.1.0"
