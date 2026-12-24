"""
Streaming intake: watch an inbox folder and filter each image as it arrives.

    data/stream/inbox/       drop images here (camera, copy, or the demo feeder)
    data/stream/known/       YOLO recognised it -> kept as replay data for fine-tuning
    data/stream/queue/       unknown -> waiting for discovery
    data/stream/batches/     unknown images a discovery run has taken (stream_trigger.py)
    data/stream/duplicates/  same picture as an earlier one
    data/stream/rejected/    not a readable image
    data/stream/ledger.jsonl what happened to each image; the last line for a name counts

An image is moved first and written to the ledger second. If the process dies
in between, start-up finds a file that is not where the ledger says and puts it
back, so nothing is lost or counted twice.

Images are never deleted. The inbox is polled, because file-change events do not
reach a Docker container through a Windows folder mount. Writers that cannot
write a file in one go should use a temporary extension (.part) and rename.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

import config as cfg
from src.utils import LogStream, get_logger, list_images

log = get_logger("stream_intake")

ROUTES = {"known": "known", "unknown": "queue", "duplicate": "duplicates", "rejected": "rejected"}
MAX_CONSECUTIVE_FAILURES = 3  # give up on this pass: the model, not the image, is the problem


def stream_dir(name: str) -> Path:
    return cfg.STREAM_DIR / name


def _ledger_path() -> Path:
    return cfg.STREAM_DIR / "ledger.jsonl"


def read_ledger() -> list[dict]:
    """The latest entry of every handled image, in order of arrival. A half-written line is ignored."""
    try:
        lines = _ledger_path().read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    entries: dict[str, dict] = {}
    for line in lines:
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            log.warning("Skipped an unreadable ledger line")
            continue
        entries[entry["name"]] = entry  # an update keeps the image's place in the order
    return list(entries.values())


def replay_records() -> list[dict]:
    """Known stream images with confident detections, in the known_replay.json format."""
    return [
        {"image_path": str(stream_dir("known") / e["name"]), "detections": e["replay"]}
        for e in read_ledger()
        if e["route"] == "known" and e.get("replay")
    ]


def fine_tune_running() -> bool:
    """True while this process is fine-tuning (the GPU is needed for training)."""
    agent = sys.modules.get("src.retraining.agent")  # not imported -> nothing is training here
    lock = getattr(agent, "_run_lock", None)
    return bool(lock and lock.locked())


class DuplicateFilter:
    """
    Spots re-sent pictures: the same bytes (any time), or the same picture
    re-saved (within the last cfg.STREAM_DUPLICATE_WINDOW accepted images).

    Steel surfaces look so alike that whole-image similarity would drop images
    whose only difference is a small defect. So two images count as the same
    only when no small region differs by more than cfg.STREAM_DUPLICATE_DIFF.
    """

    def __init__(self):
        self._hashes: set[str] = set()
        self._recent: deque[np.ndarray] = deque(maxlen=cfg.STREAM_DUPLICATE_WINDOW)

    @staticmethod
    def _signature(image: np.ndarray) -> np.ndarray:
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return cv2.resize(grey, (512, 256), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _region_diff(a: np.ndarray, b: np.ndarray) -> float:
        """Largest mean difference over the 8x8 regions of two signatures."""
        return float(cv2.resize(cv2.absdiff(a, b).astype(np.float32), (64, 32), interpolation=cv2.INTER_AREA).max())

    def load(self, hashes, recent_files: list[Path]) -> None:
        """Restore what earlier runs had seen: every hash, and the most recent pictures."""
        self._hashes = set(hashes)
        self._recent.clear()
        for path in recent_files[-self._recent.maxlen:]:
            try:
                image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            except OSError:
                continue
            if image is not None:
                self._recent.append(self._signature(image))

    def seen_bytes(self, digest: str) -> bool:
        return digest in self._hashes

    def seen_picture(self, image: np.ndarray) -> bool:
        sig = self._signature(image)
        return any(self._region_diff(sig, other) <= cfg.STREAM_DUPLICATE_DIFF for other in self._recent)

    def remember(self, digest: str, image: np.ndarray) -> None:
        self._hashes.add(digest)
        self._recent.append(self._signature(image))


class YoloRouter:
    """Known/unknown routing with the deployed model, kept loaded between images."""

    def __init__(self):
        self._model = None
        self._model_file: tuple | None = None
        self._loaded: str | None = None
        self._names: set[str] = set()
        self._crop_index: list[tuple[str, str]] = []

    @staticmethod
    def _current() -> tuple[tuple, set[str], str]:
        from src.features.known_defects_registry import get_known_defect_names

        stat = Path(cfg.YOLO_MODEL_PATH).stat()  # FileNotFoundError -> reported in status()
        model_file = (stat.st_mtime_ns, stat.st_size)
        names = {n.lower() for n in get_known_defect_names()}
        rule = [model_file, sorted(names), cfg.YOLO_CONFIDENCE_THRESHOLD, cfg.STREAM_MATCH_KNOWN_CROPS]
        return model_file, names, hashlib.sha256(json.dumps(rule).encode()).hexdigest()[:12]

    def version(self) -> str:
        """Identifies the filter: changes with the deployed model or the known-class list."""
        return self._current()[2]

    def refresh(self) -> None:
        """Load the deployed model and known classes, if they changed since the last call."""
        from src.pipeline.nodes.yolo_inference import _build_known_crop_index

        model_file, names, version = self._current()
        if version == self._loaded:
            return
        if model_file != self._model_file:
            from ultralytics import YOLO

            self._model = YOLO(str(cfg.YOLO_MODEL_PATH))
            self._model_file = model_file
            log.info("Stream filter loaded the deployed model")
        self._names = names
        self._crop_index = _build_known_crop_index(names) if cfg.STREAM_MATCH_KNOWN_CROPS else []
        self._loaded = version

    def __call__(self, name: str, image: np.ndarray) -> dict:
        from src.pipeline.nodes.yolo_inference import classify_result, replay_detections

        conf = cfg.YOLO_CONFIDENCE_THRESHOLD
        result = self._model.predict(source=image, conf=conf, verbose=False)[0]
        record = classify_result(Path(name), result, self._names, self._crop_index, conf)
        return {
            "route": record["classified_as"],
            "detections": [
                {"class_name": d["class_name"], "confidence": d["confidence"]} for d in record["detections"]
            ],
            "by_filename": any(d["class_id"] == -99 for d in record["detections"]),
            "replay": replay_detections(record, self._names),
        }


class StreamIntake:
    """
    `router` decides one image: (name, image) -> {"route": "known" | "unknown", ...}.
    `after_pass` is called by the worker after every look at the inbox.
    """

    def __init__(self, router: Callable[[str, np.ndarray], dict] | None = None):
        self._router = router or YoloRouter()
        self.after_pass: Callable[[], None] | None = None
        self._work_lock = threading.Lock()   # one operation on the stream folders at a time
        self._state_lock = threading.Lock()  # counters read by status()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._opened = False
        self._pending: dict[str, tuple[int, int]] = {}  # inbox file -> (size, mtime) at the last look
        self._counts: Counter = Counter()
        self._stems: set[str] = set()
        self._unknown: dict[str, dict] = {}  # ledger entries of unknown images, by name
        self._duplicates = DuplicateFilter()
        self._accepted: list[dict] | None = None  # ledger entries still to load into the duplicate filter
        self._error: str | None = None
        self._last_image_at: str | None = None

    # ── Start-up / recovery ──────────────────────────────────

    def _open(self) -> None:
        """Load the ledger and put misplaced files back where it says they belong."""
        for name in ("inbox", "batches", *ROUTES.values()):
            stream_dir(name).mkdir(parents=True, exist_ok=True)
        entries = read_ledger()

        # Finish a line cut short by a crash, so the next entry starts on its own line
        ledger = _ledger_path()
        if ledger.exists() and ledger.stat().st_size and not ledger.read_bytes().endswith(b"\n"):
            with ledger.open("a", encoding="utf-8") as f:
                f.write("\n")

        with self._state_lock:
            self._counts = Counter(e["route"] for e in entries)
            self._counts["by_filename"] = sum(1 for e in entries if e.get("by_filename"))
            self._last_image_at = max((e["at"] for e in entries), default=None)
        self._stems = {Path(e["name"]).stem for e in entries}
        self._unknown = {e["name"]: e for e in entries if e["route"] == "unknown"}
        self._accepted = [e for e in entries if e["route"] in ("known", "unknown")]

        home = {e["name"]: ROUTES[e["route"]] for e in entries}
        moved = 0
        for folder in ROUTES.values():
            for path in list_images(stream_dir(folder)):
                if home.get(path.name) == folder:
                    continue
                target = stream_dir(home.get(path.name, "inbox")) / path.name
                n = 1
                while target.exists():  # a different file already has this name: treat it as new
                    target = stream_dir("inbox") / f"{path.stem}_{n}{path.suffix}"
                    n += 1
                os.replace(path, target)
                moved += 1
        if moved:
            log.warning(f"Put back {moved} image(s) from an interrupted run")
        self._opened = True

    def _ensure_open(self) -> None:
        """Call with the work lock held."""
        if not self._opened:
            self._open()

    def _load_recent_pictures(self) -> None:
        if self._accepted is None:
            return
        in_batches = {p.name: p for p in stream_dir("batches").glob("*/*")}
        files = []
        for e in self._accepted:
            path = stream_dir(ROUTES[e["route"]]) / e["name"]
            files.append(path if path.exists() else in_batches.get(e["name"], path))
        self._duplicates.load((e["sha256"] for e in self._accepted), files)
        self._accepted = None

    # ── Ledger ───────────────────────────────────────────────

    def _write(self, entry: dict, previous: dict | None = None) -> None:
        """Append an entry (replacing `previous` for the same image) and update the counters."""
        with _ledger_path().open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        with self._state_lock:
            for e, step in ((previous, -1), (entry, 1)):
                if e:
                    self._counts[e["route"]] += step
                    self._counts["by_filename"] += step * bool(e.get("by_filename"))
            if previous is None:
                self._last_image_at = entry["at"]
        self._unknown.pop(entry["name"], None)
        if entry["route"] == "unknown":
            self._unknown[entry["name"]] = entry

    def _record(self, path: Path, digest: str, route: str, **details) -> None:
        """Move a new image to its folder, then write it to the ledger."""
        # The dataset export tells images apart by file stem, so stems must stay unique
        stem, n = path.stem, 1
        while stem in self._stems:
            stem = f"{path.stem}_{digest[:8]}" + (f"_{n}" if n > 1 else "")
            n += 1
        target = stream_dir(ROUTES[route]) / f"{stem}{path.suffix}"
        os.replace(path, target)
        self._stems.add(stem)
        self._write({
            "name": target.name, "original_name": path.name, "route": route, "sha256": digest,
            "at": datetime.now(timezone.utc).isoformat(), **details,
        })

    # ── One pass over the inbox ──────────────────────────────

    def _ready_files(self) -> list[Path]:
        """Inbox images whose size has not changed since the last look (finished copying)."""
        now, ready = {}, []
        for path in list_images(stream_dir("inbox")):
            try:
                st = path.stat()
            except OSError:
                continue
            now[path.name] = (st.st_size, st.st_mtime_ns)
            if self._pending.get(path.name) == now[path.name] and st.st_size > 0:
                ready.append(path)
        self._pending = now
        return ready

    def _filter_version(self) -> str:
        return self._router.version() if hasattr(self._router, "version") else ""

    def _refresh_router(self) -> None:
        if hasattr(self._router, "refresh"):
            self._router.refresh()

    def _handle(self, path: Path, version: str) -> str:
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if self._duplicates.seen_bytes(digest):
            self._record(path, digest, "duplicate")
            return "duplicate"
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            self._record(path, digest, "rejected")
            return "rejected"
        if self._duplicates.seen_picture(image):
            self._record(path, digest, "duplicate")
            return "duplicate"
        decision = self._router(path.name, image)
        self._record(path, digest, **decision, filter=version)
        self._duplicates.remember(digest, image)
        return decision["route"]

    def process_once(self) -> Counter:
        """Handle every image that has finished arriving. Returns how many went where."""
        with self._work_lock:
            self._ensure_open()
            done: Counter = Counter()
            ready = self._ready_files()
            if not ready:
                if not self._pending:
                    self._error = None  # whatever failed is no longer in the inbox
                return done
            self._load_recent_pictures()  # reads images, so only once there is work to do
            version = self._filter_version()
            self._refresh_router()

            error, failures = None, 0
            for path in ready:
                if self._stop.is_set() or fine_tune_running():
                    break
                try:
                    done[self._handle(path, version)] += 1
                    failures = 0
                except (PermissionError, FileNotFoundError):
                    continue  # still being written, or taken away: look again next pass
                except Exception as e:  # stays in the inbox and is retried
                    error, failures = f"{path.name}: {e}", failures + 1
                    log.error(f"Could not process {path.name}: {e}")
                    if failures >= MAX_CONSECUTIVE_FAILURES:
                        break
            self._error = error

        if done:
            LogStream.emit(
                "Stream: " + ", ".join(f"{n} {route}" for route, n in done.items()) + f" (queue: {self.queue_size()})",
                level="info", source="stream", data=dict(done),
            )
        return done

    # ── The queue of unknown images ──────────────────────────

    @staticmethod
    def queue_size() -> int:
        return len(list_images(stream_dir("queue")))

    def queued(self) -> list[dict]:
        """
        Ledger entries of the images in the queue, longest waiting first. Does not
        wait for the worker: filtering a large backlog must not block the dashboard.
        """
        if not self._opened:
            with self._work_lock:
                self._ensure_open()
        entries = [self._unknown.get(p.name) for p in list_images(stream_dir("queue"))]
        return sorted((e for e in entries if e), key=lambda e: e["at"])

    def recheck_queue(self) -> int:
        """
        Filter queued images again after a new model or class list was deployed.
        Images the new model recognises leave the queue. Returns how many did.
        """
        version = self._filter_version()
        stale = [e for e in self.queued() if e.get("filter") != version]
        if not stale:
            return 0
        now_known = 0
        with self._work_lock:
            self._refresh_router()
            for entry in stale:
                if self._stop.is_set() or fine_tune_running():
                    break
                path = stream_dir("queue") / entry["name"]
                image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                updated = {**entry, **self._router(entry["original_name"], image), "filter": version}
                if updated["route"] != "unknown":
                    os.replace(path, stream_dir(ROUTES[updated["route"]]) / entry["name"])
                    now_known += 1
                self._write(updated, previous=entry)
        LogStream.emit(
            f"Stream: checked {len(stale)} queued image(s) with the updated model, {now_known} now known",
            level="info", source="stream",
        )
        return now_known

    def take(self, names: list[str], folder: Path) -> list[str]:
        """Move queued images into a batch folder. Returns the ones that could be moved."""
        taken = []
        with self._work_lock:
            for name in names:
                try:
                    os.replace(stream_dir("queue") / name, folder / name)
                    taken.append(name)
                except OSError as e:  # e.g. open in an image viewer: it can go with the next batch
                    log.warning(f"Could not take {name} from the queue: {e}")
        return taken

    def give_back(self, folder: Path, names: list[str] | None = None) -> int:
        """Return a batch's images (default: all of them) to the queue."""
        with self._work_lock:
            paths = [p for p in list_images(folder) if names is None or p.name in names]
            for path in paths:
                os.replace(path, stream_dir("queue") / path.name)
        return len(paths)

    def count_vlm_failure(self, name: str) -> int:
        """Note that the VLM gave no answer for an image. Returns how often that has happened."""
        with self._work_lock:
            entry = self._unknown[name]
            updated = {**entry, "vlm_failures": entry.get("vlm_failures", 0) + 1}
            self._write(updated, previous=entry)
        return updated["vlm_failures"]

    # ── Background worker ────────────────────────────────────

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                if not fine_tune_running():
                    self.process_once()
                    self.recheck_queue()
                if self.after_pass:
                    self.after_pass()
            except Exception as e:  # e.g. model file missing; keep watching
                if str(e) != self._error:
                    log.error(f"Stream intake: {e}")
                self._error = str(e)
            self._stop.wait(cfg.STREAM_POLL_SECONDS)

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> bool:
        """Start watching the inbox. Returns False if it was already running."""
        if self.is_running():
            return False
        self._stop.clear()
        self._error = None
        with self._work_lock:
            self._open()
        self._thread = threading.Thread(target=self._loop, name="stream-intake", daemon=True)
        self._thread.start()
        LogStream.emit("Stream intake started", level="step", source="stream")
        return True

    def stop(self) -> bool:
        """Stop after the current image. Waiting images stay where they are."""
        if not self.is_running():
            return False
        self._stop.set()
        self._thread.join(timeout=30)
        LogStream.emit("Stream intake stopped", level="step", source="stream")
        return True

    def start_over(self) -> Path | None:
        """
        Forget what the stream has seen, so the same images can be fed again.
        Handled images move to data/stream_history/<time>/; the inbox stays, and so
        do batches, because the current clusters may still need their images.
        Returns the history folder, or None if there was nothing to set aside.
        """
        if self.is_running():
            raise RuntimeError("Stop the stream first")
        with self._work_lock:
            self._ensure_open()
            if not _ledger_path().exists():
                return None
            aside = cfg.DATA_DIR / "stream_history" / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            aside.mkdir(parents=True)
            for name in ROUTES.values():
                os.replace(stream_dir(name), aside / name)
            os.replace(_ledger_path(), aside / _ledger_path().name)  # last: until then a retry is possible
            self._duplicates = DuplicateFilter()
            self._error = None
            self._open()
        LogStream.emit(f"Stream: starting over, earlier images are in {aside.name}", level="info", source="stream")
        return aside

    # ── Status ───────────────────────────────────────────────

    def status(self) -> dict:
        if not self._opened:
            with self._work_lock:
                self._ensure_open()
        with self._state_lock:
            counts, last = Counter(self._counts), self._last_image_at
        running = self.is_running()
        return {
            "state": "paused" if running and fine_tune_running() else "running" if running else "stopped",
            "received": sum(counts[r] for r in ROUTES),
            "known": counts["known"],
            "known_by_filename": counts["by_filename"],
            "unknown": counts["unknown"],
            "duplicates": counts["duplicate"],
            "rejected": counts["rejected"],
            "queued": self.queue_size(),
            "waiting": len(list_images(stream_dir("inbox"))),
            "last_image_at": last,
            "error": self._error,
            # Relative to the project folder: in Docker the absolute path only exists in the container
            "inbox": os.path.relpath(stream_dir("inbox"), cfg.PROJECT_ROOT).replace(os.sep, "/"),
        }
