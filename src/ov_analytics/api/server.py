"""uvicorn entry point for the service."""

from __future__ import annotations

import uvicorn
from fastapi import FastAPI

# uvicorn waits for open responses forever by default. MJPEG streams end themselves on a signal,
# but one blocked in send() because its client stopped reading can only be cancelled.
GRACEFUL_SHUTDOWN_TIMEOUT_SEC = 5


def run_server(app: FastAPI, *, host: str, port: int, log_level: str = "info") -> None:
    """Serve `app` until SIGINT/SIGTERM."""
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level=log_level,
        timeout_graceful_shutdown=GRACEFUL_SHUTDOWN_TIMEOUT_SEC,
    )
