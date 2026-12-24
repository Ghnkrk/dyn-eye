"""
Automatic discovery for the image stream.

Unknown images collect in the stream's queue. Once there are enough, or the
oldest has waited long enough, one batch goes through the discovery pipeline.

A discovery run replaces the clusters of the run before it. Named clusters are
saved permanently (label_store.py), so the next batch only waits until every
current cluster has a name, or until the user releases them.

Each batch keeps its images in data/stream/batches/<id>/ next to a batch.json.
If a run fails, or the process dies during one, its images return to the queue.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import config as cfg
from src.pipeline.orchestrator import ManifestPoller
from src.pipeline.stream_intake import StreamIntake, fine_tune_running, stream_dir
from src.utils import LogStream, get_logger, list_images, load_json, save_json

log = get_logger("stream_trigger")

SPECIAL_CLUSTERS = {"noise", "unassigned"}  # leftovers of clustering, not defects to name


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read(path: Path) -> dict:
    try:
        return load_json(path)
    except (OSError, json.JSONDecodeError):
        return {}


def _discovery_running() -> bool:
    graph = sys.modules.get("src.pipeline.graph")  # not imported -> nothing is running here
    lock = getattr(graph, "_run_lock", None)
    return bool(lock and lock.locked())


class BatchTrigger:
    """`launch(folder)` runs discovery on a folder of unknown images and returns its final state."""

    def __init__(self, intake: StreamIntake, launch: Callable[[str], dict]):
        self._intake = intake
        self._launch = launch
        self._thread: threading.Thread | None = None
        self._recovered = False
        self._retry_at = 0.0           # monotonic time before which a failed run is not retried
        self._error: str | None = None
        self._batch: dict | None = None
        self._last_logged: str | None = None

    # ── May a batch start? ───────────────────────────────────

    @staticmethod
    def _released_path() -> Path:
        return stream_dir("released.json")

    def _clusters_in_use(self) -> str | None:
        """What would be lost if the current clusters were replaced now, or None."""
        manifest = _read(cfg.CLUSTERS_DIR / "cluster_manifest.json")
        clusters = {
            name: entry for name, entry in manifest.get("clusters", {}).items()
            if name not in SPECIAL_CLUSTERS and list_images(cfg.CLUSTERS_DIR / name)
        }
        unnamed = [entry for entry in clusters.values() if not entry.get("defect_name")]
        if not unnamed or _read(self._released_path()).get("signature") == ManifestPoller.labels_signature():
            return None
        suggested = sum(1 for entry in unnamed if entry.get("suggested_name"))
        one = len(unnamed) == 1
        return f"{len(unnamed)} of {len(clusters)} clusters still {'needs' if one else 'need'} a name" + (
            f" ({suggested} just {'needs' if suggested == 1 else 'need'} confirming)" if suggested else "")

    def decide(self) -> tuple[str, str]:
        """(state, reason). A batch starts only in state "ready"."""
        if self._running():
            return "running", f"Discovery is running on {len(self._batch['images'])} images"
        queue = self._intake.queued()
        waited = 0.0
        if queue:
            waited = (datetime.now(timezone.utc) - datetime.fromisoformat(queue[0]["at"])).total_seconds() / 60
        if len(queue) < cfg.STREAM_BATCH_SIZE and not (
            len(queue) >= cfg.STREAM_MIN_BATCH and waited >= cfg.STREAM_MAX_WAIT_MINUTES
        ):
            reason = f"{len(queue)} of {cfg.STREAM_BATCH_SIZE} unknown images queued"
            if len(queue) >= cfg.STREAM_MIN_BATCH:
                reason += f". Starts anyway in {max(1, round(cfg.STREAM_MAX_WAIT_MINUTES - waited))} min"
            return "collecting", reason
        if time.monotonic() < self._retry_at:
            minutes = (self._retry_at - time.monotonic()) / 60
            return "retrying", f"The last run failed, next try in {max(1, round(minutes))} min. {self._error.rstrip('.')}"
        if fine_tune_running():
            return "held", "A fine-tune is running"
        if _discovery_running():
            return "held", "Another discovery run is in progress"
        in_use = self._clusters_in_use()
        if in_use:
            return "held", in_use
        return "ready", f"{len(queue)} images are ready for discovery"

    def release_clusters(self) -> bool:
        """
        Let the next batch replace the current clusters although some have no name.
        Named ones are kept; nothing is deleted until that batch starts. False if
        nothing was waiting for a name.
        """
        if not self._clusters_in_use():
            return False
        save_json({"signature": ManifestPoller.labels_signature(), "at": _now()}, self._released_path())
        LogStream.emit("Stream: current clusters released; the next batch may replace them",
                       level="info", source="stream")
        return True

    def start_over(self) -> Path | None:
        """Forget the stream's history (see StreamIntake.start_over)."""
        if self._running():
            raise RuntimeError("Wait for the current discovery run to finish")
        self.recover()
        aside = self._intake.start_over()
        self._retry_at, self._error = 0.0, None
        return aside

    # ── Running a batch ──────────────────────────────────────

    def _running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def recover(self) -> None:
        """
        Return the images of a batch that was cut off by a crash or restart. Runs once:
        at backend start-up, so the queue is right before the stream is started again.
        """
        if self._recovered:
            return
        for info_path in stream_dir("batches").glob("*/batch.json"):
            info = _read(info_path)
            if info.get("status") == "running":
                n = self._intake.give_back(info_path.parent)
                save_json({**info, "status": "interrupted", "finished_at": _now()}, info_path)
                log.warning(f"Batch {info_path.parent.name} was interrupted: {n} images are back in the queue")
        self._recovered = True

    def tick(self) -> None:
        """Start a batch if one is due. Called by the intake after every look at the inbox."""
        self.recover()
        state, reason = self.decide()
        if state == "ready":
            self._last_logged = None
            self._begin()
        elif state == "held" and reason != self._last_logged:  # say it once, not every second
            self._last_logged = reason
            LogStream.emit(f"Stream: the next batch is waiting. {reason}", level="warning", source="stream")

    def _begin(self) -> None:
        names = [e["name"] for e in self._intake.queued()[: cfg.STREAM_BATCH_MAX]]
        folder = stream_dir("batches") / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)
        # Written before any image moves, so a crash at any point can be undone
        self._batch = {"id": folder.name, "status": "running", "images": names, "started_at": _now()}
        save_json(self._batch, folder / "batch.json")
        self._batch["images"] = self._intake.take(names, folder)
        LogStream.emit(f"Stream: starting discovery on {len(self._batch['images'])} unknown images",
                       level="step", source="stream")
        self._thread = threading.Thread(target=self._run, args=(folder,), name="stream-batch", daemon=True)
        self._thread.start()

    def _run(self, folder: Path) -> None:
        try:
            result = self._launch(str(folder))
            errors = result.get("errors") or []
        except Exception as e:
            result, errors = {}, [str(e)]

        batch = {**self._batch, "finished_at": _now(), "run_id": result.get("run_id")}
        if errors:
            self._intake.give_back(folder)
            self._error = str(errors[-1])
            self._retry_at = time.monotonic() + cfg.STREAM_RETRY_MINUTES * 60
            batch.update(status="failed", error=self._error)
            LogStream.emit(f"Stream: discovery failed, its images are back in the queue ({self._error})",
                           level="error", source="stream")
        else:
            self._error = None
            again = [
                name for name in (Path(a["image_path"]).name for a in result.get("vlm_annotations", []) if a.get("error"))
                if self._intake.count_vlm_failure(name) < cfg.STREAM_VLM_ATTEMPTS
            ]
            self._intake.give_back(folder, again)
            batch.update(status="done", clusters=result.get("num_clusters", 0), returned_to_queue=again)
            LogStream.emit(
                f"Stream: batch done, {batch['clusters']} clusters found"
                + (f"; {len(again)} images the VLM could not read are queued again" if again else ""),
                level="info", source="stream",
            )
        save_json(batch, folder / "batch.json")
        self._batch = batch

    # ── Status ───────────────────────────────────────────────

    def status(self) -> dict:
        state, reason = self.decide()
        finished = sorted(stream_dir("batches").glob("*/batch.json"), reverse=True)
        last = _read(finished[0]) if finished else None
        return {
            "state": state,
            "reason": reason,
            "needs_names": self._clusters_in_use() is not None,
            "batch_size": cfg.STREAM_BATCH_SIZE,
            "min_batch": cfg.STREAM_MIN_BATCH,
            "max_wait_minutes": cfg.STREAM_MAX_WAIT_MINUTES,
            "last_batch": last and {**last, "images": len(last["images"])},
        }
