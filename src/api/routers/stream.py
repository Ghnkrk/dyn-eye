"""Image stream control: start/stop watching the inbox, live counts, and releasing clusters."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

from src.api.services import stream_service

router = APIRouter(prefix="/api/v2/stream", tags=["stream"])


@router.get("/status")
def get_status():
    return stream_service.status()


@router.post("/start")
def start():
    started = stream_service.intake.start()
    return {"message": "Stream started" if started else "Stream is already running"}


@router.post("/stop")
def stop():
    """Stops filtering and starting batches; a discovery run in progress finishes."""
    stopped = stream_service.intake.stop()
    return {"message": "Stream stopped" if stopped else "Stream was not running"}


@router.post("/start-over")
def start_over():
    """Set the stream's history aside, so counts start at zero and images can be fed again."""
    try:
        aside = stream_service.trigger.start_over()
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"message": f"Starting over. Earlier images are in data/stream_history/{aside.name}" if aside
            else "The stream has no history yet"}


@router.post("/release-clusters")
def release_clusters():
    """Let the next batch replace the current clusters even though some have no name."""
    released = stream_service.trigger.release_clusters()
    return {"message": "The next batch may replace the current clusters" if released
            else "No cluster is waiting for a name"}
