"""'Your input is needed' items: detection, clearing, dismiss and snooze."""
import json

import pytest


@pytest.fixture
def att(sandbox):
    from src.api.services import attention_service
    return attention_service


def _manifest(sandbox, clusters, run_id="r1"):
    for name in clusters:
        (sandbox.CLUSTERS_DIR / name).mkdir(parents=True, exist_ok=True)
    (sandbox.CLUSTERS_DIR / "cluster_manifest.json").write_text(json.dumps(
        {"run_id": run_id, "clusters": {n: {"defect_name": d} for n, d in clusters.items()}}))


def _keys(att):
    return [i["key"].split(":")[0] for i in att.items()]


def test_nothing_needed_on_an_empty_system(att):
    assert att.items() == []


def test_unnamed_clusters_block_until_named(att, sandbox):
    _manifest(sandbox, {"cluster_000": None, "cluster_001": "scratch", "noise": None})
    items = att.items()
    assert items[0]["key"] == "clusters-unnamed:r1" and items[0]["severity"] == "blocking"
    assert items[0]["title"].startswith("1 defect cluster")  # noise is never counted

    _manifest(sandbox, {"cluster_000": "dent", "cluster_001": "scratch"})
    assert "clusters-unnamed" not in _keys(att)


def test_ready_to_finetune_until_a_fine_tune_succeeds_on_the_labels(att, sandbox):
    def fine_tune(name, start, status):
        (sandbox.PIPELINE_RUNS_DIR / f"retrain_{name}.json").write_text(json.dumps({"steps": {
            "export_annotations": {"status": "success", "start_time": start}, "train_yolo": {"status": status}}}))

    def labels(count):
        sandbox.LABELS_DIR.mkdir(exist_ok=True)
        (sandbox.LABELS_DIR / "labels.json").write_text(json.dumps({"labels": [
            {"class_name": "dent", "at": "2026-01-02T00:00:00+00:00"}] * count}))

    labels(sandbox.LLM_MIN_CROPS_PER_CLASS - 1)
    assert "ready-to-finetune" not in _keys(att)  # a fine-tune would leave this class out
    labels(sandbox.LLM_MIN_CROPS_PER_CLASS)
    assert "ready-to-finetune" in _keys(att)
    fine_tune("1", "2026-01-01T00:00:00+00:00", "success")  # before the labels existed
    fine_tune("2", "2026-01-03T00:00:00+00:00", "failed")
    assert "ready-to-finetune" in _keys(att)
    fine_tune("3", "2026-01-04T00:00:00+00:00", "success")
    assert "ready-to-finetune" not in _keys(att)


def test_stream_reminders(att, sandbox, monkeypatch):
    from src.api.services import stream_service

    _manifest(sandbox, {"cluster_000": None, "cluster_001": None})
    path = sandbox.CLUSTERS_DIR / "cluster_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["clusters"]["cluster_001"]["suggested_name"] = "dent"
    path.write_text(json.dumps(manifest))
    assert "1 looks like an earlier defect and only needs confirming" in att.items()[0]["detail"]
    assert "stream" not in att.items()[0]["detail"]

    monkeypatch.setattr(stream_service.intake, "is_running", lambda: True)
    monkeypatch.setattr(stream_service.intake, "queue_size", lambda: 23)
    monkeypatch.setattr(stream_service.trigger, "decide", lambda: ("held", "2 clusters need a name"))
    assert "waiting for this with 23 images" in att.items()[0]["detail"]
    monkeypatch.setattr(stream_service.trigger, "decide", lambda: ("retrying", "The last run failed (API key not valid)"))
    problem = next(i for i in att.items() if i["key"].startswith("stream-problem"))
    assert problem["severity"] == "blocking" and "API key" in problem["detail"]


def test_registered_model_waits_for_deploy_decision(att, sandbox):
    reg = {"current": "v1", "versions": [
        {"version_id": "v1", "version_num": 1, "status": "deployed"},
        {"version_id": "v2_x", "version_num": 2, "status": "registered", "metrics": {"map50": 0.12}},
    ]}
    (sandbox.MODELS_DIR / "registry.json").write_text(json.dumps(reg))
    item = att.items()[0]
    assert item["key"] == "model-awaiting-deploy:v2_x" and item["severity"] == "blocking"
    assert "0.120" in item["detail"]


def test_failed_and_advisor_not_ready_runs(att, sandbox):
    (sandbox.PIPELINE_RUNS_DIR / "20260101_000000.json").write_text(json.dumps({"steps": {
        "vlm_annotation": {"step_name": "vlm_annotation", "status": "failed", "error": "429"}}}))
    (sandbox.PIPELINE_RUNS_DIR / "retrain_1.json").write_text(json.dumps({"steps": {
        "llm_advisor": {"status": "success", "metadata": {"should_train": False, "reason": "too few crops"}}}}))
    by_key = {i["key"]: i for i in att.items()}
    assert by_key["run-failed:20260101_000000"]["detail"] == "429"
    assert by_key["advisor-not-ready:retrain_1"]["detail"] == "too few crops"


def test_dismiss_hides_until_situation_changes_and_snooze_expires(att, sandbox):
    _manifest(sandbox, {"cluster_000": None}, run_id="r1")
    att.dismiss("clusters-unnamed:r1")
    assert "clusters-unnamed" not in _keys(att)

    _manifest(sandbox, {"cluster_000": None}, run_id="r2")  # a new discovery run raises it again
    assert "clusters-unnamed" in _keys(att)

    att.dismiss("clusters-unnamed:r2", snooze_minutes=60)
    assert "clusters-unnamed" not in _keys(att)
    state = json.loads((sandbox.DATA_DIR / "attention_state.json").read_text())
    state["clusters-unnamed:r2"]["until"] = "2000-01-01T00:00:00+00:00"  # snooze over
    (sandbox.DATA_DIR / "attention_state.json").write_text(json.dumps(state))
    assert "clusters-unnamed" in _keys(att)
    assert "clusters-unnamed:r1" not in json.loads((sandbox.DATA_DIR / "attention_state.json").read_text())
