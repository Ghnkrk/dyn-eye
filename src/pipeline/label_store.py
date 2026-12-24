"""
Permanent store of human-named defect labels.

    data/labels/labels.json   one record per labelled box
    data/labels/images/       the full source images, copied
    data/labels/crops/<run>/  the crops, copied

Every discovery run replaces the clusters, and an upload replaces the input
images. Labels therefore live here, with their own copies of the images, and
every fine-tune trains on all of them. A class that is too small to train on
keeps growing across runs until it has cfg.LLM_MIN_CROPS_PER_CLASS labels.

keep_labels() mirrors the clusters on disk: call it whenever they were edited
and before anything replaces them. Labels of earlier runs only change through
rename_class().
"""
from __future__ import annotations

import hashlib
import json
import shutil
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import config as cfg
from src.utils import get_logger, list_images, resolve_project_path, save_json

log = get_logger("label_store")

_lock = threading.RLock()
SAME_BOX_IOU = 0.5  # boxes on one image overlapping more than this mark the same defect


def _path(name: str) -> Path:
    return cfg.LABELS_DIR / name


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def _read_cluster_file(path: Path) -> dict:
    """Unlike labels.json, a damaged cluster file only means there is nothing to save."""
    try:
        return _read(path)
    except json.JSONDecodeError as e:
        log.error(f"{path.name} is damaged and was ignored: {e}")
        return {}


def load() -> list[dict]:
    """Records: class_name, image, sha256, box [cx, cy, w, h] (0-1), run_id, crop, at."""
    return _read(_path("labels.json")).get("labels", [])


def _save(labels: list[dict]) -> None:
    cfg.LABELS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _path("labels.tmp")
    tmp.write_text(json.dumps({"labels": labels}, indent=1), encoding="utf-8")
    tmp.replace(_path("labels.json"))


def image_path(label: dict) -> Path:
    return _path("images") / label["image"]


def crop_path(label: dict) -> Path:
    return _path("crops") / label["run_id"] / label["crop"]


def _iou(a: list[float], b: list[float]) -> float:
    def side(i):
        return max(0.0, min(a[i] + a[i + 2] / 2, b[i] + b[i + 2] / 2) - max(a[i] - a[i + 2] / 2, b[i] - b[i + 2] / 2))
    shared = side(0) * side(1)
    return shared / (a[2] * a[3] + b[2] * b[3] - shared) if shared else 0.0


def _store_image(source: Path, labels: list[dict]) -> tuple[str, str]:
    """Copy an image into the store, once per content. Returns (file name, sha256)."""
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    names = {r["sha256"]: r["image"] for r in labels}
    if digest in names:
        return names[digest], digest
    name = source.name
    if source.stem in {Path(n).stem for n in names.values()}:  # another picture with the same name
        name = f"{source.stem}_{digest[:8]}{source.suffix}"
    _path("images").mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, _path("images") / name)
    return name, digest


def keep_labels(named: dict[str, str] | None = None) -> dict:
    """
    Save the labels of the current named clusters ({cluster: class}; default: the
    manifest's). Repeating it only applies what changed since.

    Returns {"kept": labels of this run, "without_image": crops that cannot be
    kept because their source image is gone}.
    """
    manifest = _read_cluster_file(cfg.CLUSTERS_DIR / "cluster_manifest.json")
    run_id = manifest.get("run_id") or "unknown"
    if named is None:
        if not manifest:
            return {"kept": 0, "without_image": 0}
        named = {n: c["defect_name"] for n, c in manifest.get("clusters", {}).items() if c.get("defect_name")}

    with _lock:
        labels = load()
        before = {r["crop"]: r for r in labels if r["run_id"] == run_id}
        others = [r for r in labels if r["run_id"] != run_id]
        sources = _read_cluster_file(cfg.DATA_DIR / "crop_to_source.json")
        now = datetime.now(timezone.utc).isoformat()
        current: list[dict] = []
        missing = 0

        for cluster, class_name in named.items():
            for crop in list_images(cfg.CLUSTERS_DIR / cluster):
                record = before.get(crop.name)
                if record is None:
                    info = sources.get(crop.stem, {})
                    box = info.get("bbox_normalized")
                    source = Path(resolve_project_path(info.get("source_image")) or "?")
                    if not source.is_file():
                        source = cfg.INPUT_IMAGES_DIR / source.name
                    if not box or not source.is_file():
                        missing += 1
                        continue
                    image, digest = _store_image(source, others + current)
                    record = {"image": image, "sha256": digest, "box": box, "run_id": run_id, "crop": crop.name}
                    crop_path(record).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(crop, crop_path(record))
                if record.get("class_name") != class_name:
                    record = {**record, "class_name": class_name, "at": now}
                current.append(record)

        # The same defect named again in a later run: the latest decision counts
        new_boxes: dict[str, list] = {}
        for r in current:
            new_boxes.setdefault(r["sha256"], []).append(r["box"])
        others = [
            r for r in others
            if not any(_iou(r["box"], box) > SAME_BOX_IOU for box in new_boxes.get(r["sha256"], []))
        ]
        if others + current != labels:
            _save(others + current)
    if missing:
        log.warning(f"{missing} named crops can't be kept: their source images no longer exist")
    return {"kept": len(current), "without_image": missing}


# ── Which classes can be trained on ──────────────────────────

def class_counts() -> dict[str, int]:
    return dict(sorted(Counter(r["class_name"] for r in load()).items()))


def earlier_counts() -> dict[str, int]:
    """Labels per class from earlier runs: the ones rename_class() can change."""
    current_run = _read_cluster_file(cfg.CLUSTERS_DIR / "cluster_manifest.json").get("run_id")
    return dict(sorted(Counter(r["class_name"] for r in load() if r["run_id"] != current_run).items()))


def waiting_classes(known: list[str] | None = None) -> dict[str, int]:
    """
    New classes with too few labels to train on yet, with their counts. Classes
    the detector already knows, or that an external dataset covers, never wait.
    """
    import yaml

    from src.features.known_defects_registry import get_known_defect_names

    covered = set(get_known_defect_names() if known is None else known)
    for data_yaml in cfg.EXTERNAL_DATASETS_DIR.glob("*/data.yaml"):
        names = (yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}).get("names", [])
        covered |= set(names.values() if isinstance(names, dict) else names)
    return {c: n for c, n in class_counts().items() if c not in covered and n < cfg.LLM_MIN_CROPS_PER_CLASS}


def describe_waiting(waiting: dict[str, int]) -> str:
    return ", ".join(f"{c} ({n} of {cfg.LLM_MIN_CROPS_PER_CLASS})" for c, n in waiting.items())


def last_trained_at() -> str:
    """When the last successful fine-tune read the labels ("" if there was none)."""
    latest = ""
    for path in cfg.PIPELINE_RUNS_DIR.glob("retrain_*.json"):
        try:
            steps = _read(path).get("steps", {})
        except json.JSONDecodeError:  # being written right now
            continue
        if steps.get("train_yolo", {}).get("status") == "success":
            latest = max(latest, steps.get("export_annotations", {}).get("start_time") or "")
    return latest


def new_labels() -> dict[str, int]:
    """Labels per class that a fine-tune could use now and the last one did not."""
    waiting, since = waiting_classes(), last_trained_at()
    return dict(sorted(Counter(
        r["class_name"] for r in load() if r["class_name"] not in waiting and r["at"] > since
    ).items()))


# ── Corrections ──────────────────────────────────────────────

def rename_class(old: str, new: str | None) -> int:
    """
    Rename a class on labels of earlier runs, or forget those labels (new=None).
    Returns how many labels changed. Clusters still on the Clusters page keep
    the name they have there.
    """
    from src.features import cluster_registry as creg

    manifest_path = cfg.CLUSTERS_DIR / "cluster_manifest.json"
    manifest = _read_cluster_file(manifest_path)
    current_run = manifest.get("run_id")
    new = (new or "").strip() or None
    now = datetime.now(timezone.utc).isoformat()
    changed = 0
    with _lock:
        labels = []
        for r in load():
            if r["class_name"] == old and r["run_id"] != current_run:
                changed += 1
                if new is None:
                    continue
                r = {**r, "class_name": new, "at": now}
            labels.append(r)
        if changed:
            _save(labels)
    # Names of earlier clusters are suggested for similar new ones: stop suggesting the old name
    suggesting = [c for c in manifest.get("clusters", {}).values() if c.get("suggested_name") == old]
    for cluster in suggesting:
        cluster["suggested_name"] = new
    if suggesting:
        save_json(manifest, manifest_path)
    for fp in creg.load()["fingerprints"]:
        if fp.get("label") == old:
            creg.set_label(fp["id"], new)
    return changed
