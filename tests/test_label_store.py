"""Human labels are permanent: they outlive the clusters and uploads they came from, and add up."""
import json
import shutil

import numpy as np
import pytest
import yaml

from src.pipeline import label_store as ls

BOXES = [[0.2, 0.2, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1], [0.8, 0.8, 0.1, 0.1]]


def _run(cfg, run_id, clusters):
    """Replace the clusters as a discovery run does. clusters: {name: (class, [(photo, box), ...])}"""
    for old in cfg.CLUSTERS_DIR.iterdir():
        if old.is_dir():
            shutil.rmtree(old)
    manifest, sources, n = {}, {}, 0
    for name, (class_name, items) in clusters.items():
        (cfg.CLUSTERS_DIR / name).mkdir(parents=True)
        for photo, box in items:
            image = cfg.INPUT_IMAGES_DIR / f"{photo}.jpg"
            if not image.exists():
                image.write_bytes(photo.encode())
            crop = f"{photo}_crop_{n:04d}"
            (cfg.CLUSTERS_DIR / name / f"{crop}.jpg").write_bytes(b"c")
            sources[crop] = {"source_image": str(image), "bbox_normalized": box}
            n += 1
        manifest[name] = {"defect_name": class_name}
    (cfg.CLUSTERS_DIR / "cluster_manifest.json").write_text(json.dumps({"run_id": run_id, "clusters": manifest}))
    (cfg.DATA_DIR / "crop_to_source.json").write_text(json.dumps(sources))


def _photos(prefix, count):
    return [(f"{prefix}{i}", BOXES[0]) for i in range(count)]


def _export(cfg, known=("rust",)):
    from src.pipeline.orchestrator import AnnotationMapper, ManifestPoller

    return AnnotationMapper().map_cluster_labels_to_yolo(ManifestPoller().check_named_clusters(), list(known))


def _dataset(cfg):
    """{image stem: [class name of each box]} as the detector would read the exported folder."""
    names = yaml.safe_load((cfg.YOLO_DATASET_DIR / "data.yaml").read_text())["names"]
    return {p.stem: [names[int(line.split()[0])] for line in p.read_text().splitlines()]
            for p in (cfg.YOLO_DATASET_DIR / "labels").rglob("*.txt")}


@pytest.fixture
def store(sandbox, monkeypatch, tmp_path):
    monkeypatch.setattr(sandbox, "LLM_MIN_CROPS_PER_CLASS", 4)
    monkeypatch.setattr(sandbox, "PIPELINE_RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr("src.features.known_defects_registry.get_known_defect_names", lambda: ["rust"])
    return sandbox


def test_labels_outlive_new_runs_and_deleted_source_images(store):
    _run(store, "r1", {"cluster_000": ("dent", _photos("a", 4)), "cluster_001": (None, _photos("x", 2))})
    assert ls.keep_labels() == {"kept": 4, "without_image": 0}
    for p in store.INPUT_IMAGES_DIR.iterdir():
        p.unlink()
    _run(store, "r2", {"cluster_000": ("scratch", _photos("b", 4))})
    r = _export(store)
    assert r["total_mapped"] == 8 and r["label_names"] == ["rust", "dent", "scratch"]
    data = _dataset(store)
    assert data["a0"] == ["dent"] and data["b0"] == ["scratch"] and "x0" not in data
    assert len(list((store.YOLO_DATASET_DIR / "images").rglob("a*.jpg"))) == 4


def test_small_classes_wait_without_blocking_others_and_add_up(store):
    from src.retraining.agent import _promote_named_crops_to_known
    from src.retraining.llm_advisor import _heuristic_fallback, collect_dataset_metadata

    shared = ("a0", BOXES[1])  # photo a0 shows a dent AND a scratch
    _run(store, "r1", {"cluster_000": ("dent", _photos("a", 5)), "cluster_001": ("scratch", [shared, ("s1", BOXES[0])])})
    r = _export(store)
    assert r["waiting_classes"] == {"scratch": 2} and r["label_names"] == ["rust", "dent"]
    # a0 is left out: training on it without the scratch box would teach "scratch = background"
    assert sorted(_dataset(store)) == ["a1", "a2", "a3", "a4"]
    meta = collect_dataset_metadata()
    assert meta["classes"] == {"dent": 5} and _heuristic_fallback(meta)["should_train"]
    _promote_named_crops_to_known()
    assert sorted(p.name for p in store.KNOWN_DEFECTS_DIR.iterdir()) == ["dent"]  # scratch may still be discovered

    _run(store, "r2", {"cluster_000": ("scratch", _photos("t", 2))})
    r = _export(store)
    assert r["waiting_classes"] == {} and r["total_mapped"] == 9
    assert sorted(_dataset(store)["a0"]) == ["dent", "scratch"]


def test_only_small_classes_explains_what_is_missing(store):
    from src.retraining.llm_advisor import collect_dataset_metadata, get_training_recommendation

    _run(store, "r1", {"cluster_000": ("scratch", _photos("s", 3))})
    rec = get_training_recommendation(collect_dataset_metadata())
    assert not rec["should_train"] and "scratch (3 of 4)" in rec["reason"]


def test_known_classes_never_wait(store):
    _run(store, "r1", {"cluster_000": ("rust", _photos("a", 1))})
    assert _export(store)["total_mapped"] == 1


def test_learning_a_class_does_not_change_the_meaning_of_old_label_files(store):
    """Regression: known classes are numbered alphabetically, so "crease" shifts all others."""
    _run(store, "r1", {"cluster_000": ("dent", _photos("a", 4))})
    _export(store, known=["rust"])
    labels = store.YOLO_DATASET_DIR / "labels"
    for name in ("train.cache", "val.cache"):
        (labels / name).write_text("old class numbers")
    (labels / "train" / "stray.txt").write_text("1 0.5 0.5 0.1 0.1\n")  # from before exports were recorded
    store.LABELS_DIR.rename(store.DATA_DIR / "gone")                    # and r1's labels are not exported again
    _run(store, "r2", {"cluster_000": ("dent", _photos("b", 4))})
    _export(store, known=["crease", "dent", "rust"])
    assert _dataset(store) == {f"b{i}": ["dent"] for i in range(4)}
    assert not list(labels.glob("*.cache"))  # YOLO would not notice that only class numbers changed
    assert (store.DATA_DIR / "yolo_dataset_set_aside" / "labels" / "train" / "stray.txt").exists()


def test_edits_to_the_current_clusters_are_followed(store):
    _run(store, "r1", {"cluster_000": ("dent", _photos("a", 3)), "cluster_001": ("scratch", _photos("b", 1))})
    ls.keep_labels()
    at = {r["crop"]: r["at"] for r in ls.load()}
    (store.CLUSTERS_DIR / "cluster_000" / "a0_crop_0000.jpg").unlink()  # dropped by the user
    manifest = json.loads((store.CLUSTERS_DIR / "cluster_manifest.json").read_text())
    manifest["clusters"]["cluster_001"]["defect_name"] = "crack"
    (store.CLUSTERS_DIR / "cluster_manifest.json").write_text(json.dumps(manifest))
    ls.keep_labels()
    assert ls.class_counts() == {"crack": 1, "dent": 2}
    assert all(r["at"] == at[r["crop"]] for r in ls.load() if r["class_name"] == "dent")  # unchanged = not "new"


def test_a_later_upload_with_the_same_file_name_does_not_swap_the_picture(store):
    _run(store, "r1", {"cluster_000": ("dent", [("cam", BOXES[0])])})
    ls.keep_labels()
    (store.INPUT_IMAGES_DIR / "cam.jpg").write_bytes(b"another photo")
    ls.keep_labels()
    assert ls.image_path(ls.load()[0]).read_bytes() == b"cam"
    _run(store, "r2", {"cluster_000": ("dent", [("cam", BOXES[0])])})
    ls.keep_labels()
    assert len({r["image"] for r in ls.load()}) == 2


def test_naming_the_same_defect_again_replaces_the_older_label(store):
    _run(store, "r1", {"cluster_000": ("dent", [("a", BOXES[0]), ("a", BOXES[1])])})
    ls.keep_labels()
    _run(store, "r2", {"cluster_000": ("scratch", [("a", [0.21, 0.2, 0.1, 0.1])])})
    ls.keep_labels()
    assert ls.class_counts() == {"dent": 1, "scratch": 1}  # the other box on the photo stays


def test_rename_and_forget_earlier_labels(store):
    from src.features import cluster_registry as creg

    creg.save({"fingerprints": [{**creg.new_fingerprint(np.ones(3), 3), "label": "Stratch"}]})
    _run(store, "r1", {"cluster_000": ("Stratch", _photos("a", 2))})
    ls.keep_labels()
    assert ls.rename_class("Stratch", "scratch") == 0  # still on the Clusters page: renamed there
    _run(store, "r2", {"cluster_000": ("dent", _photos("b", 1))})
    ls.keep_labels()
    assert creg.load()["fingerprints"][0]["label"] == "scratch"
    assert ls.rename_class("Stratch", "scratch") == 2
    assert ls.class_counts() == {"dent": 1, "scratch": 2}
    assert ls.rename_class("scratch", None) == 2 and ls.class_counts() == {"dent": 1}


def test_suggested_names_only_count_once_confirmed(store):
    from src.api.services import cluster_service

    _run(store, "r1", {"cluster_000": (None, _photos("a", 4))})
    path = store.CLUSTERS_DIR / "cluster_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["clusters"]["cluster_000"].update(suggested_name="Stratch", crops=[{"crop_file": "a0_crop_0000.jpg"}])
    path.write_text(json.dumps(manifest))
    assert ls.keep_labels()["kept"] == 0 and _export(store)["total_mapped"] == 0

    ls.rename_class("Stratch", "scratch")  # correcting the name also corrects open suggestions
    assert json.loads(path.read_text())["clusters"]["cluster_000"]["suggested_name"] == "scratch"
    cluster_service.name_clusters({"cluster_000": " scratch "})  # what the Confirm button sends
    assert ls.class_counts() == {"scratch": 4}


def test_clusters_are_listed_after_a_backend_restart(store, monkeypatch):
    import asyncio

    from src.api.routers.clusters import get_clusters
    from src.api.services import pipeline_service

    pipeline_service.reset_status()  # what a fresh process starts with
    assert asyncio.run(get_clusters())["clusters"] == []
    _run(store, "r1", {"cluster_000": (None, _photos("a", 2))})
    assert [c["name"] for c in asyncio.run(get_clusters())["clusters"]] == ["cluster_000"]
    monkeypatch.setattr(pipeline_service, "_clusters_ready", False)  # hidden while a run replaces them
    assert asyncio.run(get_clusters())["clusters"] == []


def test_upload_saves_labels_before_it_replaces_the_images(store):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.api.routers import images

    _run(store, "r1", {"cluster_000": ("dent", _photos("a", 2))})
    app = FastAPI()
    app.include_router(images.router)
    r = TestClient(app).post("/api/v2/images/upload", files=[("files", ("new.jpg", b"new", "image/jpeg"))])
    assert r.status_code == 200 and [p.name for p in store.INPUT_IMAGES_DIR.iterdir()] == ["new.jpg"]
    assert ls.class_counts() == {"dent": 2}


def test_discovery_saves_labels_first_and_stops_if_it_cannot(store, monkeypatch):
    from src.pipeline import graph

    monkeypatch.setattr(graph, "build_discovery_graph", lambda: type("G", (), {"invoke": lambda self, s: dict(s)})())
    _run(store, "r1", {"cluster_000": ("dent", _photos("a", 2))})

    def disk_full(labels):
        raise OSError("No space left on device")

    with monkeypatch.context() as m:
        m.setattr(ls, "_save", disk_full)
        with pytest.raises(OSError):
            graph.run_discovery_pipeline()
        assert (store.CLUSTERS_DIR / "cluster_000").exists()
    graph.run_discovery_pipeline()
    assert not (store.CLUSTERS_DIR / "cluster_000").exists() and ls.class_counts() == {"dent": 2}
