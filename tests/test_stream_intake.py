"""Streaming intake: routing, duplicates, unfinished files, crash recovery, replay export."""
import json
import shutil

import cv2
import numpy as np
import pytest

from src.pipeline import stream_intake as si


def _picture(seed, size=(500, 1000)):
    """A steel-like grey surface with one dark defect whose place depends on the seed."""
    rng = np.random.default_rng(seed)
    img = np.full((*size, 3), 150, np.uint8)
    x, y = int(rng.integers(50, size[1] - 100)), int(rng.integers(50, size[0] - 100))
    img[y:y + 40, x:x + 40] = 60
    return img


def _drop(name, img, quality=95):
    si.stream_dir("inbox").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(si.stream_dir("inbox") / name), img, [cv2.IMWRITE_JPEG_QUALITY, quality])


def _route_by_name(name, image):
    known = name.startswith("k")
    det = [{"class_name": "rust", "bbox_xywhn": [0.5, 0.5, 0.1, 0.1]}] if known else []
    return {"route": "known" if known else "unknown", "detections": [], "by_filename": False, "replay": det}


def _names(folder):
    return sorted(p.name for p in si.stream_dir(folder).iterdir())


def _settle(intake):
    """The first look only notes file sizes; the second handles files that stopped changing."""
    first = intake.process_once()
    return first + intake.process_once()


@pytest.fixture
def intake(sandbox):
    return si.StreamIntake(router=_route_by_name)


def test_routes_known_and_unknown(intake):
    for i, name in enumerate(["k1.jpg", "u1.jpg", "u2.jpg"]):
        _drop(name, _picture(i))
    assert _settle(intake) == {"known": 1, "unknown": 2}
    assert _names("known") == ["k1.jpg"] and _names("queue") == ["u1.jpg", "u2.jpg"] and _names("inbox") == []
    s = intake.status()
    assert (s["received"], s["known"], s["unknown"], s["queued"], s["state"]) == (3, 1, 2, 2, "stopped")


def test_waits_until_a_file_stops_growing(intake):
    _drop("u1.jpg", _picture(1))
    path = si.stream_dir("inbox") / "u1.jpg"
    whole = path.read_bytes()
    path.write_bytes(whole[:2000])
    assert not intake.process_once()
    path.write_bytes(whole)              # still copying at the second look
    assert not intake.process_once()
    assert intake.process_once() == {"unknown": 1}
    (si.stream_dir("inbox") / "u2.jpg.part").write_bytes(whole)  # temporary names are never touched
    assert not _settle(intake)


def test_drops_same_file_and_resaved_picture_but_keeps_small_differences(intake):
    img = _picture(1)
    _drop("u1.jpg", img)
    _settle(intake)
    shutil.copy(si.stream_dir("queue") / "u1.jpg", si.stream_dir("inbox") / "copy.jpg")
    _drop("resaved.jpg", img, quality=70)
    small_defect = img.copy()
    small_defect[430:445, 900:915] = 60  # 15 px mark: invisible to a whole-image comparison
    _drop("small.jpg", small_defect)
    assert _settle(intake) == {"duplicate": 2, "unknown": 1}
    assert _names("queue") == ["small.jpg", "u1.jpg"]
    assert len(_names("duplicates")) == 2  # set aside, not deleted


def test_unreadable_image_is_set_aside(intake):
    _drop("u1.jpg", _picture(1))
    (si.stream_dir("inbox") / "bad.jpg").write_bytes(b"not an image")
    assert _settle(intake) == {"rejected": 1, "unknown": 1}
    assert _names("rejected") == ["bad.jpg"]


def test_same_name_different_picture_keeps_both(intake):
    for seed in (1, 2):
        _drop("cam.jpg", _picture(seed))
        _settle(intake)
    stems = [n.rsplit(".", 1)[0] for n in _names("queue")]
    assert len(set(stems)) == 2  # the dataset export tells images apart by stem


def test_queue_counts_and_duplicates_survive_a_restart(intake):
    for i in range(4):
        _drop(f"{'k' if i == 0 else 'u'}{i}.jpg", _picture(i))
    _settle(intake)
    before = intake.status()

    restarted = si.StreamIntake(router=_route_by_name)
    assert restarted.status() == before
    shutil.copy(si.stream_dir("queue") / "u1.jpg", si.stream_dir("inbox") / "again.jpg")
    _drop("resaved.jpg", _picture(2), quality=70)  # recent pictures are remembered too
    assert _settle(restarted) == {"duplicate": 2}


def test_crash_between_move_and_ledger_loses_nothing(intake):
    for i in range(3):
        _drop(f"u{i}.jpg", _picture(i))
    _settle(intake)
    ledger = si.stream_dir("ledger.jsonl")
    lines = ledger.read_text().splitlines()
    ledger.write_text("\n".join(lines[:2]) + "\n" + lines[2][:25])  # died while writing the third entry

    restarted = si.StreamIntake(router=_route_by_name)
    s = restarted.status()
    assert (s["unknown"], s["queued"], s["waiting"]) == (2, 2, 1)
    assert _settle(restarted) == {"unknown": 1}
    s = si.StreamIntake(router=_route_by_name).status()
    assert (s["unknown"], s["queued"], s["waiting"]) == (3, 3, 0)


def test_model_failure_keeps_images_and_recovers(sandbox):
    broken = {"on": True}

    def router(name, image):
        if broken["on"]:
            raise RuntimeError("CUDA out of memory")
        return _route_by_name(name, image)

    intake = si.StreamIntake(router=router)
    for i in range(5):
        _drop(f"u{i}.jpg", _picture(i))
    assert not _settle(intake)
    assert len(_names("inbox")) == 5 and "out of memory" in intake.status()["error"]
    broken["on"] = False
    assert intake.process_once() == {"unknown": 5}
    assert intake.status()["error"] is None


def test_pauses_while_fine_tuning(intake, monkeypatch):
    _drop("u1.jpg", _picture(1))
    monkeypatch.setattr(si, "fine_tune_running", lambda: True)
    assert not _settle(intake) and _names("inbox") == ["u1.jpg"]
    monkeypatch.setattr(si, "fine_tune_running", lambda: False)
    assert intake.process_once() == {"unknown": 1}


def test_worker_start_and_stop(intake, monkeypatch):
    import time

    monkeypatch.setattr(si.cfg, "STREAM_POLL_SECONDS", 0.02)
    assert intake.start() and not intake.start()  # second start is a no-op
    _drop("u1.jpg", _picture(1))
    deadline = time.time() + 5
    while intake.status()["queued"] < 1 and time.time() < deadline:
        time.sleep(0.02)
    assert intake.status()["state"] == "running" and intake.status()["queued"] == 1
    assert intake.stop() and not intake.stop()
    assert intake.status()["state"] == "stopped"


def test_known_stream_images_are_replayed_in_fine_tuning(intake, sandbox):
    from src.pipeline.orchestrator import AnnotationMapper

    for i, name in enumerate(["k1.jpg", "k2.jpg", "u1.jpg"]):
        _drop(name, _picture(i))
    _settle(intake)
    sandbox.KNOWN_REPLAY_JSON.write_text(json.dumps([]))  # a discovery run rewrites this file
    r = AnnotationMapper().map_cluster_labels_to_yolo({}, ["rust"])
    assert r["replay_images"] == 2
    names = {p.name for p in (sandbox.YOLO_DATASET_DIR / "images").rglob("*.jpg")}
    assert names == {"k1.jpg", "k2.jpg"}
