"""The API process's single image stream: intake + automatic discovery."""
from __future__ import annotations

from src.api.services import pipeline_service
from src.pipeline.stream_intake import StreamIntake
from src.pipeline.stream_trigger import BatchTrigger

intake = StreamIntake()
trigger = BatchTrigger(intake, launch=pipeline_service.run_stream_batch)
intake.after_pass = trigger.tick


def status() -> dict:
    return {**intake.status(), "discovery": trigger.status()}
