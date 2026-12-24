"""Automatic discovery on queued stream images: when it starts, waits, retries and recovers."""
import json
from pathlib import Path

import pytest
from test_stream_intake import _drop, _names, _picture, _route_by_name, _settle

from src.pipeline import stream_intake as si
from src.pipeline import stream_trigger as st


class Launcher:
    """Stands in for the discovery pipeline: records each batch and writes its clusters."""

    def __init__(self, cfg):
        self.cfg, self.batches, self.result = cfg, [], {}

    def __call__(self, folder):
        self.batches.append(sorted(p.name for p in Path(folder).glob("*.jpg")))
        if self.result.get("errors"):
            return self.result
        _clusters(self.cfg, {"cluster_000": None}, run_id=f"r{len(self.batches)}")
        return {"run_id": f"r{len(self.batches)}", "num_clusters": 1, **self.result}


def _clusters(cfg, names, run_id="r1"):
    for name in names:
        (cfg.CLUSTERS_DIR / name).mkdir(parents=True, exist_ok=True)
        (cfg.CLUSTERS_DIR / name / "crop.jpg").write_bytes(b"x")
    (cfg.CLUSTERS_DIR / "cluster_manifest.json").write_text(json.dumps(
        {"run_id": run_id, "clusters": {n: {"defect_name": d} for n, d in names.items()}}))


def _feed(intake, first, count, known=()):
    for i in range(first, first + count):
        _drop(f"{'k' if i in known else 'u'}{i:02d}.jpg", _picture(i))
    _settle(intake)


@pytest.fixture
def stream(sandbox, monkeypatch):
    monkeypatch.setattr(sandbox, "STREAM_BATCH_SIZE", 4)
    monkeypatch.setattr(sandbox, "STREAM_BATCH_MAX", 5)
    intake = si.StreamIntake(router=_route_by_name)
    launch = Launcher(sandbox)
    return intake, st.BatchTrigger(intake, launch), launch


def _tick(trigger):
    trigger.tick()
    if trigger._thread:
        trigger._thread.join(timeout=10)


def test_starts_at_batch_size_with_unknown_images_only(stream):
    intake, trigger, launch = stream
    _feed(intake, 0, 4, known={1})
    _tick(trigger)
    assert launch.batches == [] and trigger.decide()[0] == "collecting"
    _feed(intake, 4, 4)
    _tick(trigger)
    assert launch.batches == [["u00.jpg", "u02.jpg", "u03.jpg", "u04.jpg", "u05.jpg"]]  # longest waiting, at most 5
    assert _names("queue") == ["u06.jpg", "u07.jpg"]
    assert intake.status()["unknown"] == 7  # taking images from the queue does not change the totals


def test_rare_defects_do_not_wait_forever(stream, sandbox, monkeypatch):
    intake, trigger, launch = stream
    _feed(intake, 0, 2)
    monkeypatch.setattr(sandbox, "STREAM_MAX_WAIT_MINUTES", 0)
    _tick(trigger)
    assert launch.batches == []  # fewer than the 3 a cluster needs
    _feed(intake, 2, 1)
    _tick(trigger)
    assert len(launch.batches[0]) == 3


def test_next_batch_waits_until_every_cluster_is_named(stream, sandbox):
    intake, trigger, launch = stream
    _feed(intake, 0, 4)
    _tick(trigger)
    _feed(intake, 10, 4)
    _clusters(sandbox, {"cluster_000": "dent", "cluster_001": None, "noise": None})
    _tick(trigger)
    assert len(launch.batches) == 1 and trigger.decide() == ("held", "1 of 2 clusters still needs a name")
    path = sandbox.CLUSTERS_DIR / "cluster_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["clusters"]["cluster_001"]["suggested_name"] = "scratch"
    path.write_text(json.dumps(manifest))
    _tick(trigger)
    assert len(launch.batches) == 1 and "(1 just needs confirming)" in trigger.decide()[1]  # a suggestion is not a name
    assert trigger.status()["needs_names"]
    _clusters(sandbox, {"cluster_000": "dent", "cluster_001": "scratch", "noise": None})
    _tick(trigger)
    assert len(launch.batches) == 2


def test_release_lets_the_next_batch_replace_clusters_once(stream, sandbox):
    intake, trigger, launch = stream
    assert not trigger.release_clusters()  # nothing to release
    _clusters(sandbox, {"cluster_000": None, "noise": None}, run_id="old")
    _feed(intake, 0, 4)
    assert trigger.release_clusters()
    assert (sandbox.CLUSTERS_DIR / "cluster_000" / "crop.jpg").exists()  # nothing deleted by releasing
    _tick(trigger)
    assert len(launch.batches) == 1
    _feed(intake, 10, 4)
    _tick(trigger)
    assert len(launch.batches) == 1  # the release does not cover the new clusters


def test_failed_run_returns_images_and_pauses(stream, sandbox, monkeypatch):
    intake, trigger, launch = stream
    launch.result = {"errors": ["VLM annotation failed for 4/4 images"]}
    _feed(intake, 0, 4)
    _tick(trigger)
    assert len(_names("queue")) == 4
    state, reason = trigger.decide()
    assert state == "retrying" and "VLM annotation failed" in reason
    _tick(trigger)
    assert len(launch.batches) == 1
    launch.result, trigger._retry_at = {}, 0
    _tick(trigger)
    assert len(launch.batches) == 2 and trigger.status()["last_batch"]["status"] == "done"


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_batch_cut_off_by_a_crash_is_run_again(stream, sandbox):
    intake, trigger, launch = stream
    _feed(intake, 0, 4)

    def dies(folder):
        raise SystemExit  # the thread ends without any clean-up

    crashed = st.BatchTrigger(intake, dies)
    crashed.tick()
    crashed._thread.join(timeout=10)
    assert _names("queue") == []

    restarted = si.StreamIntake(router=_route_by_name)
    trigger = st.BatchTrigger(restarted, launch)
    trigger.recover()  # at backend start-up, before anyone starts the stream
    assert restarted.status()["queued"] == 4
    assert trigger.status()["last_batch"]["status"] == "interrupted"
    _tick(trigger)
    assert launch.batches == [["u00.jpg", "u01.jpg", "u02.jpg", "u03.jpg"]]
    assert restarted.status()["unknown"] == 4


def test_backend_startup_recovers_an_interrupted_batch(sandbox, monkeypatch):
    """Through the real app start-up, so a mistake there cannot go unnoticed."""
    from fastapi.testclient import TestClient

    from src.api import main
    from src.api.services import stream_service

    intake = si.StreamIntake(router=_route_by_name)
    _feed(intake, 0, 3)
    batch = si.stream_dir("batches") / "b1"
    batch.mkdir(parents=True)
    names = intake.take(["u00.jpg", "u01.jpg", "u02.jpg"], batch)
    st.save_json({"id": "b1", "status": "running", "images": names, "started_at": st._now()}, batch / "batch.json")
    fresh = si.StreamIntake(router=_route_by_name)
    monkeypatch.setattr(stream_service, "intake", fresh)
    monkeypatch.setattr(stream_service, "trigger", st.BatchTrigger(fresh, launch=lambda folder: {}))
    monkeypatch.setattr(main, "init_db", lambda: None)
    monkeypatch.setattr(main.db_sync, "sync_all", lambda session: None)
    with TestClient(main.app) as client:
        status = client.get("/api/v2/stream/status").json()
    assert status["queued"] == 3 and status["discovery"]["last_batch"]["status"] == "interrupted"


def test_images_the_vlm_fails_on_are_tried_three_times(stream, sandbox, monkeypatch):
    intake, trigger, launch = stream
    monkeypatch.setattr(sandbox, "STREAM_MAX_WAIT_MINUTES", 0)
    monkeypatch.setattr(sandbox, "STREAM_MIN_BATCH", 1)
    launch.result = {"vlm_annotations": [{"image_path": "x/u01.jpg", "error": "no answer"}, {"image_path": "x/u02.jpg"}]}
    _feed(intake, 0, 4)
    for _ in range(5):
        _tick(trigger)
        trigger.release_clusters()
    assert launch.batches[1:] == [["u01.jpg"], ["u01.jpg"]]
    assert intake.status()["unknown"] == 4 and _names("queue") == []


def test_starting_over_accepts_the_same_images_again(stream, sandbox):
    intake, trigger, launch = stream
    assert trigger.start_over() is None  # nothing to set aside yet
    _feed(intake, 0, 5, known={4})
    _tick(trigger)
    _feed(intake, 0, 5, known={4})
    assert intake.status()["duplicates"] == 5

    aside = trigger.start_over()
    assert intake.status()["received"] == 0 and si.replay_records() == []
    assert len(list(aside.rglob("*.jpg"))) == 6                         # known + duplicates, not deleted
    assert len(list(si.stream_dir("batches").rglob("*.jpg"))) == 4      # the current clusters' images stay
    trigger.release_clusters()
    _feed(intake, 0, 5, known={4})
    _tick(trigger)
    assert intake.status()["duplicates"] == 0 and len(launch.batches) == 2


def test_starting_over_is_refused_while_the_stream_works(stream, sandbox, monkeypatch):
    intake, trigger, _ = stream
    monkeypatch.setattr(intake, "is_running", lambda: True)
    with pytest.raises(RuntimeError, match="Stop the stream"):
        trigger.start_over()
    monkeypatch.setattr(trigger, "_running", lambda: True)
    with pytest.raises(RuntimeError, match="discovery run"):
        trigger.start_over()


def test_a_discovery_run_that_gave_up_is_reported_as_failed(sandbox, monkeypatch):
    from src.api.services import pipeline_service
    from src.pipeline import graph

    monkeypatch.setattr(pipeline_service, "_resync_after_run", lambda *a, **k: None)
    monkeypatch.setattr(graph, "run_discovery_pipeline",
                        lambda **k: {"run_id": "r1", "errors": ["VLM annotation failed for 8/8 images"]})
    assert pipeline_service.run_stream_batch("folder")["errors"] == ["VLM annotation failed for 8/8 images"]
    status = pipeline_service.get_status()["discovery"]
    pipeline_service.reset_status()
    assert status["status"] == "failed" and "8/8" in status["error"]


def test_status_does_not_wait_for_a_long_filtering_pass(sandbox):
    import threading

    busy, finish = threading.Event(), threading.Event()

    def slow_router(name, image):
        if name == "u01.jpg":
            busy.set()
            finish.wait(10)
        return _route_by_name(name, image)

    intake = si.StreamIntake(router=slow_router)
    trigger = st.BatchTrigger(intake, launch=lambda folder: {})
    worker = threading.Thread(target=_feed, args=(intake, 0, 3))
    worker.start()
    assert busy.wait(10)
    seen = []
    reader = threading.Thread(target=lambda: seen.append((intake.status()["queued"], trigger.status()["state"])))
    reader.start()
    reader.join(timeout=3)
    finish.set()
    worker.join(timeout=10)
    assert seen == [(1, "collecting")]


def test_queue_is_filtered_again_after_a_new_model(sandbox):
    class Router:
        knows, loaded = "k", None

        def version(self):
            return self.knows

        def refresh(self):
            self.loaded = self.knows

        def __call__(self, name, image):
            known = name[0] in self.loaded
            return {"route": "known" if known else "unknown", "detections": [], "by_filename": False,
                    "replay": [{"class_name": "dent", "bbox_xywhn": [.5, .5, .1, .1]}] if known else []}

    router = Router()
    intake = si.StreamIntake(router=router)
    for i, name in enumerate(["k1.jpg", "d1.jpg", "u1.jpg"]):
        _drop(name, _picture(i))
    _settle(intake)
    assert intake.recheck_queue() == 0
    router.knows = "kd"  # deployed a model that learned "d"
    assert intake.recheck_queue() == 1
    assert _names("known") == ["d1.jpg", "k1.jpg"] and _names("queue") == ["u1.jpg"]
    assert len(si.replay_records()) == 2
    s = si.StreamIntake(router=router).status()  # and the ledger agrees after a restart
    assert (s["received"], s["known"], s["unknown"], s["waiting"]) == (3, 2, 1, 0)


def test_pre_routed_discovery_skips_yolo_and_keeps_replay(sandbox, tmp_path, monkeypatch):
    from src.pipeline.nodes.yolo_inference import yolo_inference_node

    monkeypatch.setattr(sandbox, "UNKNOWN_DEFECTS_JSON", tmp_path / "unknown.json")
    sandbox.KNOWN_REPLAY_JSON.write_text("[1]")
    (tmp_path / "batch").mkdir()
    (tmp_path / "batch" / "a.jpg").write_bytes(b"x")
    (tmp_path / "batch" / "batch.json").write_text("{}")
    r = yolo_inference_node({"input_images_dir": str(tmp_path / "batch"), "pre_routed": True})
    assert [Path(p).name for p in r["unknown_image_paths"]] == ["a.jpg"] and r["known_image_paths"] == []
    assert sandbox.KNOWN_REPLAY_JSON.read_text() == "[1]"


def test_dataset_versioning_without_git_when_dvc_folder_is_empty(tmp_path, monkeypatch):
    """The Docker case: .dvc is a freshly mounted, empty volume and there is no .git."""
    import os
    import sys

    from src.retraining.tools import dvc_version

    monkeypatch.setenv("PATH", str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
    monkeypatch.setattr(dvc_version.cfg, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(dvc_version.cfg, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(dvc_version.cfg, "DVC_GIT_COMMIT", False)
    (tmp_path / ".dvc").mkdir()
    (tmp_path / "data" / "yolo").mkdir(parents=True)
    (tmp_path / "data" / "yolo" / "a.txt").write_text("x")
    r = dvc_version.version_dataset(str(tmp_path / "data" / "yolo"))
    assert r["success"], r["error"]
    assert (tmp_path / "data" / "yolo.dvc").exists()
