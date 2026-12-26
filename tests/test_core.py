from pathlib import Path
import json

import numpy as np
import pytest
from langgraph.graph import END


# ── cluster fingerprint registry ─────────────────────────────

def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_registry_match_is_one_to_one(sandbox):
    from src.features import cluster_registry as creg

    reg = {"fingerprints": [creg.new_fingerprint(_unit([1, 0, 0]), 5)]}
    # two new clusters both close to the single fingerprint: only the closer one may inherit it
    centroids = {0: _unit([1, 0.05, 0]), 1: _unit([1, 0.2, 0])}
    matched = creg.match_centroids(centroids, reg, threshold=0.3)
    assert list(matched) == [0]


def test_registry_threshold_and_label_roundtrip(sandbox):
    from src.features import cluster_registry as creg

    fp = creg.new_fingerprint(_unit([1, 0, 0]), 3)
    creg.save({"fingerprints": [fp]})
    assert creg.match_centroids({0: _unit([0, 1, 0])}, creg.load(), 0.3) == {}  # too far

    assert creg.set_label(fp["id"], "  scratch ")
    assert creg.get_label(fp["id"]) == "scratch"
    assert creg.set_label(fp["id"], "")  # clearing
    assert creg.get_label(fp["id"]) is None
    assert not creg.set_label("nope", "x")


def test_registry_migrates_missing_ids(sandbox):
    from src.features import cluster_registry as creg

    sandbox.CLUSTERS_DIR.mkdir(parents=True, exist_ok=True)
    sandbox.CLUSTER_REGISTRY_PATH.write_text(json.dumps({"fingerprints": [{"centroid": [1, 0]}]}))
    assert creg.load()["fingerprints"][0]["id"]


# ── manifest: stable identity + valid boxes ──────────────────

def test_normalize_box():
    from src.pipeline.nodes.manifest_save import _normalize_box

    assert _normalize_box([100, 200, 300, 600]) == pytest.approx([0.4, 0.2, 0.4, 0.2])
    assert _normalize_box([-50, -50, 2000, 2000]) == pytest.approx([0.5, 0.5, 1.0, 1.0])  # clamped
    assert _normalize_box([500, 500, 500, 900]) is None  # zero height
    assert _normalize_box([900, 100, 100, 200]) is None  # inverted
    assert _normalize_box([]) is None


def test_manifest_suggests_names_from_fingerprint_not_folder_name(sandbox):
    from src.pipeline.nodes.manifest_save import _save_cluster_manifest

    d = sandbox.CLUSTERS_DIR / "cluster_000"
    d.mkdir(parents=True)
    (d / "a.jpg").write_bytes(b"x")
    # an OLD manifest names cluster_000 "wrong_name" — it must not leak into the new run
    (sandbox.CLUSTERS_DIR / "cluster_manifest.json").write_text(
        json.dumps({"clusters": {"cluster_000": {"defect_name": "wrong_name"}}}))
    _save_cluster_manifest(
        "r1", {0: str(d)}, [], cluster_fingerprints={0: "fp1"}, inherited_labels={},
    )
    m = json.loads((sandbox.CLUSTERS_DIR / "cluster_manifest.json").read_text())
    assert m["clusters"]["cluster_000"]["defect_name"] is None
    assert m["clusters"]["cluster_000"]["suggested_name"] is None
    assert m["clusters"]["cluster_000"]["fingerprint_id"] == "fp1"

    _save_cluster_manifest(
        "r2", {0: str(d)}, [], cluster_fingerprints={0: "fp1"}, inherited_labels={0: "scratch"},
    )
    m = json.loads((sandbox.CLUSTERS_DIR / "cluster_manifest.json").read_text())
    assert m["clusters"]["cluster_000"]["suggested_name"] == "scratch"
    assert m["clusters"]["cluster_000"]["defect_name"] is None  # a person has to confirm it


# ── graph: gating + cleanup ──────────────────────────────────

def test_gate_routing():
    from src.pipeline.graph import _gate

    g = _gate("next", "items", "items")
    assert g({"items": [1]}) == "next"
    assert g({"items": []}) == END
    assert g({}) == END
    assert g({"items": [1], "errors": ["boom"]}) == END


def test_clean_previous_run_keeps_registry(sandbox):
    from src.pipeline.graph import _clean_previous_run

    (sandbox.CROPS_DIR / "c.jpg").write_bytes(b"x")
    cl = sandbox.CLUSTERS_DIR
    (cl / "cluster_000").mkdir(parents=True)
    (cl / "cluster_000" / "a.jpg").write_bytes(b"x")
    (cl / "cluster_manifest.json").write_text("{}")
    sandbox.CLUSTER_REGISTRY_PATH.write_text('{"fingerprints": []}')
    sandbox.CLUSTER_TUNING_CACHE_PATH.write_text("{}")

    _clean_previous_run()

    assert sandbox.CLUSTER_REGISTRY_PATH.exists() and sandbox.CLUSTER_TUNING_CACHE_PATH.exists()
    assert not (cl / "cluster_000").exists() and not (cl / "cluster_manifest.json").exists()
    assert not any(sandbox.CROPS_DIR.iterdir())


def test_run_lock_rejects_concurrent_runs():
    import src.pipeline.graph as g

    assert g._run_lock.acquire(blocking=False)
    try:
        with pytest.raises(RuntimeError):
            g.run_discovery_pipeline()
    finally:
        g._run_lock.release()


# ── yolo fallback matching ───────────────────────────────────

def test_known_crop_match_is_exact_on_stem():
    from src.pipeline.nodes.yolo_inference import _match_known_crop

    idx = [("rust", "img1_crop_0000"), ("dent", "img10")]
    assert _match_known_crop("img1", idx) == "rust"
    assert _match_known_crop("img10", idx) == "dent"
    assert _match_known_crop("img", idx) is None
    assert _match_known_crop("img100", idx) is None


# ── YOLO label export ────────────────────────────────────────

def _make_clusters(sandbox, n=10, cluster="c_000"):
    (sandbox.CLUSTERS_DIR / cluster).mkdir(parents=True, exist_ok=True)
    cmap = {}
    for i in range(n):
        img = sandbox.INPUT_IMAGES_DIR / f"im{i}.jpg"
        img.write_bytes(f"photo {i}".encode())  # images are told apart by content
        (sandbox.CLUSTERS_DIR / cluster / f"im{i}_crop_0000.jpg").write_bytes(b"x")
        cmap[f"im{i}_crop_0000"] = {"source_image": str(img), "bbox_normalized": [.5, .5, .2, .2]}
    (sandbox.DATA_DIR / "crop_to_source.json").write_text(json.dumps(cmap))


def _label_lines(sandbox):
    return [line for p in (sandbox.YOLO_DATASET_DIR / "labels").rglob("*.txt")
            for line in p.read_text().splitlines()]


def test_export_is_idempotent_and_splits(sandbox):
    import yaml
    from src.pipeline.orchestrator import AnnotationMapper

    _make_clusters(sandbox)
    m = AnnotationMapper()
    for _ in range(3):
        r = m.map_cluster_labels_to_yolo({"c_000": "scratch"}, ["rust"])

    assert r["total_mapped"] == 10
    assert len(_label_lines(sandbox)) == 10  # not 30
    assert len(list((sandbox.YOLO_DATASET_DIR / "images" / "val").iterdir())) >= 1
    y = yaml.safe_load((sandbox.YOLO_DATASET_DIR / "data.yaml").read_text())
    assert y["val"] == "images/val" and y["names"] == ["rust", "scratch"] and y["nc"] == 2


def test_tiny_dataset_validates_on_train(sandbox, monkeypatch):
    import yaml
    from src.pipeline.orchestrator import AnnotationMapper

    monkeypatch.setattr(sandbox, "LLM_MIN_CROPS_PER_CLASS", 1)
    _make_clusters(sandbox, n=3)
    AnnotationMapper().map_cluster_labels_to_yolo({"c_000": "scratch"}, ["rust"])
    y = yaml.safe_load((sandbox.YOLO_DATASET_DIR / "data.yaml").read_text())
    assert len(_label_lines(sandbox)) == 3 and y["val"] == "images/train"


def test_replay_adds_known_classes_without_overriding_new_labels(sandbox, monkeypatch):
    from src.pipeline.orchestrator import AnnotationMapper

    monkeypatch.setattr(sandbox, "LLM_MIN_CROPS_PER_CLASS", 1)
    _make_clusters(sandbox, n=6)
    known = sandbox.INPUT_IMAGES_DIR / "known0.jpg"
    known.write_bytes(b"x")
    clash = sandbox.INPUT_IMAGES_DIR / "im0.jpg"  # also in replay: the new label must win
    sandbox.KNOWN_REPLAY_JSON.write_text(json.dumps([
        {"image_path": str(known), "detections": [{"class_name": "Rust", "bbox_xywhn": [.3, .3, .1, .1]}]},
        {"image_path": str(clash), "detections": [{"class_name": "rust", "bbox_xywhn": [.9, .9, .1, .1]}]},
    ]))
    r = AnnotationMapper().map_cluster_labels_to_yolo({"c_000": "scratch"}, ["rust"])

    assert r["replay_images"] == 1
    lines = _label_lines(sandbox)
    assert any(line.startswith("0 0.300000") for line in lines)  # replayed old class (idx 0 = rust)
    assert not any(line.startswith("0 0.900000") for line in lines)  # clash ignored
    assert r["total_mapped"] == 6  # replay is not counted as new labels


def test_models_own_labels_are_not_replayed_for_classes_people_labelled(sandbox, monkeypatch):
    from src.pipeline.orchestrator import AnnotationMapper

    monkeypatch.setattr(sandbox, "LLM_MIN_CROPS_PER_CLASS", 1)
    monkeypatch.setattr(sandbox, "REPLAY_BELOW_BOXES", 2)
    _make_clusters(sandbox, n=6)
    ds = sandbox.EXTERNAL_DATASETS_DIR / "original_classes"
    for sub in ("train/images", "train/labels"):
        (ds / sub).mkdir(parents=True)
    (ds / "data.yaml").write_text("names: [rust]")
    (ds / "train/images/r.jpg").write_bytes(b"x")
    (ds / "train/labels/r.txt").write_text("0 0.5 0.5 0.1 0.1\n0 0.2 0.2 0.1 0.1")
    records = []
    for name, cls in (("has_labels.jpg", "rust"), ("has_none.jpg", "dent")):
        (sandbox.INPUT_IMAGES_DIR / name).write_bytes(b"x")
        records.append({"image_path": str(sandbox.INPUT_IMAGES_DIR / name),
                        "detections": [{"class_name": cls, "bbox_xywhn": [.3, .3, .1, .1]}]})
    sandbox.KNOWN_REPLAY_JSON.write_text(json.dumps(records))

    r = AnnotationMapper().map_cluster_labels_to_yolo({"c_000": "scratch"}, ["dent", "rust"])
    sources = json.loads((sandbox.YOLO_DATASET_DIR / "sources.json").read_text())
    assert r["replay_images"] == 1 and sources["has_none"] == "replay" and "has_labels" not in sources


def test_external_dataset_is_remapped_by_name_and_keeps_its_split(sandbox):
    import yaml
    from src.pipeline.orchestrator import AnnotationMapper

    _make_clusters(sandbox, n=6)
    ext = sandbox.EXTERNAL_DATASETS_DIR / "rf"
    # External order differs from ours, and "crease" is a class we don't have yet
    (ext / "data.yaml").parent.mkdir(parents=True, exist_ok=True)
    (ext / "data.yaml").write_text(yaml.dump({"names": ["crease", "scratch", "rust"], "nc": 3}))
    for split, stem, cls in (("train", "rf_a_aug1", 0), ("train", "rf_b", 2), ("valid", "rf_c", 1)):
        (ext / split / "images").mkdir(parents=True, exist_ok=True)
        (ext / split / "labels").mkdir(parents=True, exist_ok=True)
        (ext / split / "images" / f"{stem}.jpg").write_bytes(b"x")
        (ext / split / "labels" / f"{stem}.txt").write_text(f"{cls} 0.5 0.5 0.1 0.1\n")
    (ext / "test" / "images").mkdir(parents=True)
    (ext / "test" / "images" / "rf_t.jpg").write_bytes(b"x")

    r = AnnotationMapper().map_cluster_labels_to_yolo({"c_000": "scratch"}, ["rust"])

    y = yaml.safe_load((sandbox.YOLO_DATASET_DIR / "data.yaml").read_text())
    assert y["names"] == ["rust", "scratch", "crease"]
    assert r["external_images"] == 3
    yolo = sandbox.YOLO_DATASET_DIR
    assert (yolo / "labels" / "train" / "rf_a_aug1.txt").read_text().startswith("2 ")  # crease
    assert (yolo / "labels" / "train" / "rf_b.txt").read_text().startswith("0 ")  # rust
    assert (yolo / "labels" / "val" / "rf_c.txt").read_text().startswith("1 ")  # scratch, kept in val
    assert not (yolo / "images" / "val" / "rf_a_aug1.jpg").exists()  # augmented copy never in val
    assert not list(yolo.rglob("rf_t*"))  # external test split left out
    sources = json.loads((yolo / "sources.json").read_text())
    assert sources["rf_b"] == "external:rf" and sources["im0"] == "cluster"


# ── orchestrator state ───────────────────────────────────────

def test_signature_changes_only_when_state_changes():
    from src.pipeline.orchestrator import AutonomousOrchestrator as O

    a = O._signature({"c0": "x"}, {"c0": 5})
    assert a == O._signature({"c0": "x"}, {"c0": 5})
    assert a != O._signature({"c0": "y"}, {"c0": 5})
    assert a != O._signature({"c0": "x"}, {"c0": 6})


# ── LLM reply parsing ────────────────────────────────────────

def test_llm_parse_json_handles_reasoning_and_fences():
    from src.utils.llm import parse_json

    assert parse_json('<think>maybe {"a": 0}</think>\n```json\n{"retrain": true}\n```') == {"retrain": True}
    assert parse_json('Sure! {"a": 1} hope that helps') == {"a": 1}
    with pytest.raises(Exception):
        parse_json("no json here")


# ── paths stored on another machine (Windows checkout <-> Docker /app) ──

def test_resolve_project_path_reanchors_foreign_paths(tmp_path, monkeypatch):
    import config as cfg
    from src.utils import resolve_project_path

    monkeypatch.setattr(cfg, "PROJECT_ROOT", tmp_path)
    model = tmp_path / "models" / "versions" / "best_v2.pt"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"x")

    assert resolve_project_path(r"C:\Users\me\dyn-eye\models\versions\best_v2.pt") == str(model)
    assert resolve_project_path("/app/models/versions/best_v2.pt") == str(model)
    assert resolve_project_path(str(model)) == str(model)                      # already valid
    assert resolve_project_path("/app/data/input_images/a.jpg") == str(tmp_path / "data" / "input_images" / "a.jpg")
    assert resolve_project_path("/elsewhere/file.txt") == "/elsewhere/file.txt"  # no anchor: unchanged
    assert resolve_project_path(None) == "" and resolve_project_path("") == ""


# ── test isolation ───────────────────────────────────────────

def test_no_test_can_reach_the_real_project_data(sandbox):
    """A test once overwrote the deployed model: every stored path must be redirected."""
    from src.db.session import engine
    from src.features import known_defects_registry as kdr
    from src.utils import get_logger

    real = [name for name, value in vars(sandbox).items() if isinstance(value, Path)
            and name != "PROJECT_ROOT" and value.is_relative_to(sandbox.PROJECT_ROOT)]
    assert real == []
    assert not kdr.REGISTRY_FILE.is_relative_to(sandbox.PROJECT_ROOT)
    assert not Path(engine.url.database).is_relative_to(sandbox.PROJECT_ROOT)
    for handler in get_logger("isolation").handlers:
        if hasattr(handler, "baseFilename"):
            assert not Path(handler.baseFilename).is_relative_to(sandbox.PROJECT_ROOT)


# ── model registry ───────────────────────────────────────────

def test_registry_lists_the_classes_in_the_model_file(sandbox, monkeypatch):
    """Classes learned from external data (crease) were missing, so a rollback forgot them."""
    from src.features import known_defects_registry as kdr
    from src.retraining import model_registry as mr

    names = [*sandbox.BASELINE_CLASSES, "crease"]
    monkeypatch.setattr(mr, "_classes_in_weights", lambda path: names)
    monkeypatch.setattr(mr.ModelRegistry, "_rebuild_faiss", lambda self, allowed_classes=None: {"success": True})
    weights = sandbox.MODELS_DIR / "trained.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_bytes(b"weights")

    registry = mr.ModelRegistry()
    entry = registry.register_version(str(weights), classes=["rolled_pit"])
    assert entry["classes"] == names

    entry["classes"] = list(sandbox.BASELINE_CLASSES)  # as stored by earlier versions
    assert registry.rollback(entry["version_id"])["success"]
    assert "crease" in entry["classes"] and "crease" in kdr.load_registry()["defect_classes"]


def test_registry_falls_back_when_the_model_file_is_unreadable(sandbox):
    from src.retraining import model_registry as mr

    weights = sandbox.MODELS_DIR / "broken.pt"
    weights.parent.mkdir(parents=True, exist_ok=True)
    weights.write_bytes(b"not a model")
    entry = mr.ModelRegistry().register_version(str(weights), classes=["rolled_pit"])
    assert entry["classes"] == ["rolled_pit", *sandbox.BASELINE_CLASSES]


# ── run history ──────────────────────────────────────────────

def test_run_cut_off_by_a_restart_is_not_shown_as_running(sandbox):
    from sqlmodel import select

    from src.db import sync
    from src.db.models import PipelineRun
    from src.db.session import get_session

    for run_id, last in {"cutoff": "running", "finished": "success"}.items():
        (sandbox.PIPELINE_RUNS_DIR / f"{run_id}.json").write_text(json.dumps(
            {"run_id": run_id, "steps": {"yolo_inference": {"status": "success"}, "vlm_annotation": {"status": last}}}))
    with get_session() as session:
        sync.sync_all_pipeline_runs(session)
        found = {r.run_id: r.status for r in session.exec(select(PipelineRun))}
    assert found["cutoff"] == "interrupted" and found["finished"] == "complete"


def test_training_does_not_leave_mlflow_autologging_on(sandbox, tmp_path, monkeypatch):
    """Ultralytics turns it on; left on, it logs every clustering fit and slows the next discovery run."""
    import mlflow
    import sklearn.cluster  # noqa: F401  (autolog only acts on libraries already loaded)
    import ultralytics
    from mlflow.utils.autologging_utils import autologging_is_disabled
    from src.retraining.tools import train_yolo as T

    class FailingYOLO:
        def __init__(self, *_):
            pass

        def add_callback(self, *_):
            pass

        def train(self, **_):
            mlflow.autolog()  # the call Ultralytics makes
            assert not autologging_is_disabled("sklearn")
            raise RuntimeError("out of memory")

    monkeypatch.setattr(ultralytics, "YOLO", FailingYOLO)
    monkeypatch.setattr(T, "YOLO", FailingYOLO, raising=False)
    base, data = tmp_path / "base.pt", tmp_path / "data.yaml"
    base.write_bytes(b"x")
    data.write_text("names: [a]")

    result = T.train_yolo(data_yaml=str(data), model_path=str(base), epochs=1)

    assert not result["success"] and "out of memory" in result["error"]
    assert autologging_is_disabled("sklearn")
