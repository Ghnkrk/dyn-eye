"""
Retraining Agent — LangGraph-Based with LLM Advisor

A LangGraph agent that orchestrates the post-labeling workflow:
  1. Export annotations from named clusters → YOLO format
  2. Validate YOLO dataset format
  3. Version dataset with DVC
  4. LLM Advisor → analyze dataset and recommend training config
  5. (Optional, user opt-in) Upsample minority classes with augmented copies
  6. Fine-tune YOLO model with LLM-recommended parameters
  6. Version and deploy model via MLflow
  7. Sync known-defects registry + rebuild FAISS

The LLM advisor step uses Gemini to intelligently decide whether
to train and with what hyperparameters.
"""
from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path

from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Any

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config as cfg
from src.utils import get_logger
from src.utils.metrics import MetricsTracker
from src.retraining.tools.dataset_validator import validate_yolo_dataset
from src.retraining.tools.dvc_version import version_dataset
from src.retraining.tools.train_yolo import train_yolo
from src.utils import resolve_project_path
from src.retraining.tools.upsample import load_settings, remove_augmented, upsample_dataset
from src.retraining.tools.mlflow_deploy import deploy_model
from src.retraining.llm_advisor import get_training_recommendation, collect_dataset_metadata
from src.retraining.model_registry import ModelRegistry
from src.features.known_defects_registry import (
    get_known_defect_names,
    register_from_yolo_model,
    register_from_data_yaml,
)
from src.features.faiss_index import FAISSIndexManager

log = get_logger("retraining_agent")


# ── Agent State ──────────────────────────────────────────────

class RetrainingState(TypedDict, total=False):
    # Input
    project_id: int              # (legacy field, unused)
    epochs: int
    imgsz: int
    batch_size: int
    freeze: int                  # user-supplied override (None = let LLM decide)
    base_model_path: str         # weights to fine-tune from (None = currently active model)
    upsample: bool               # user opted in to class-balancing upsampling
    upsample_target_ratio: float # fraction of the largest class to bring others up to

    # Export
    export_result: dict

    # Validation
    validation_result: dict

    # Versioning
    dvc_result: dict

    # LLM Advisor
    llm_recommendation: dict

    # Upsampling
    upsample_result: dict

    # Training
    training_result: dict

    # Deployment
    deploy_result: dict

    # Post-deploy sync
    sync_result: dict

    # Metadata
    run_id: str
    errors: list[str]


# ── Agent Nodes ──────────────────────────────────────────────

_metrics: MetricsTracker | None = None
_run_lock = threading.Lock()  # one retraining run at a time (dashboard + orchestrator)


def export_node(state: dict) -> dict:
    """Export named dashboard clusters to YOLO dataset format."""
    if _metrics:
        _metrics.start_step("export_annotations")

    try:
        from src.pipeline.orchestrator import ManifestPoller, AnnotationMapper
        import config as cfg

        # Drop the previous run's augmented copies so they are never versioned as real data
        remove_augmented()

        poller = ManifestPoller()
        named = poller.check_named_clusters()

        from src.pipeline import label_store
        if not named and not label_store.load():
            error = "No named clusters found in dashboard manifest. Please name at least one cluster in the dashboard before retraining."
            if _metrics:
                _metrics.fail_step("export_annotations", error)
            return {"errors": state.get("errors", []) + [error], "export_result": {}}

        mapper = AnnotationMapper()
        # Hot-read the registry (cfg.KNOWN_DEFECT_NAMES is an import-time snapshot)
        known_classes = list(get_known_defect_names())
        result = mapper.map_cluster_labels_to_yolo(
            cluster_labels=named,
            label_names=known_classes,
        )

        if result.get("total_mapped", 0) == 0:
            waiting = result.get("waiting_classes")
            error = (
                f"No class has enough labels to train on yet: {label_store.describe_waiting(waiting)}" if waiting
                else "No labels to train on: the source images of the named clusters no longer exist."
            )
            if _metrics:
                _metrics.fail_step("export_annotations", error)
            return {"errors": state.get("errors", []) + [error], "export_result": {}}

        if _metrics:
            _metrics.end_step("export_annotations", items_processed=result.get("total_mapped", 0))

        log.info(f"Export complete: {result}")
        return {"export_result": result}
    except Exception as e:
        if _metrics:
            _metrics.fail_step("export_annotations", str(e))
        return {"errors": state.get("errors", []) + [str(e)], "export_result": {}}


def validate_node(state: dict) -> dict:
    """Validate the exported YOLO dataset."""
    if _metrics:
        _metrics.start_step("validate_dataset")

    try:
        result = validate_yolo_dataset()
        if result["valid"]:
            if _metrics:
                _metrics.end_step("validate_dataset", items_processed=1)
            log.info("Dataset validation PASSED")
        else:
            error_msg = f"Validation failed: {result['errors'][:3]}"
            if _metrics:
                _metrics.fail_step("validate_dataset", error_msg)
            log.error(error_msg)
            return {
                "validation_result": result,
                "errors": state.get("errors", []) + [error_msg],
            }
        return {"validation_result": result}
    except Exception as e:
        if _metrics:
            _metrics.fail_step("validate_dataset", str(e))
        return {"errors": state.get("errors", []) + [str(e)], "validation_result": {}}


def version_dataset_node(state: dict) -> dict:
    """Version dataset using DVC."""
    if _metrics:
        _metrics.start_step("version_dataset")

    # Check if validation passed
    validation = state.get("validation_result", {})
    if not validation.get("valid", False):
        error = "Skipping versioning: dataset validation failed"
        if _metrics:
            _metrics.fail_step("version_dataset", error)
        return {"errors": state.get("errors", []) + [error], "dvc_result": {}}

    try:
        result = version_dataset()
        if result["success"]:
            if _metrics:
                _metrics.end_step("version_dataset", items_processed=1)
        else:
            if _metrics:
                _metrics.fail_step("version_dataset", result.get("error", "Unknown"))
        return {"dvc_result": result}
    except Exception as e:
        if _metrics:
            _metrics.fail_step("version_dataset", str(e))
        return {"errors": state.get("errors", []) + [str(e)], "dvc_result": {}}


def llm_advisor_node(state: dict) -> dict:
    """
    LLM Training Advisor node.

    Queries the Gemini LLM to analyze dataset metadata and determine:
      - Whether enough data exists to train
      - Optimal training hyperparameters
    """
    if _metrics:
        _metrics.start_step("llm_advisor")

    try:
        metadata = collect_dataset_metadata()
        recommendation = get_training_recommendation(metadata)

        if _metrics:
            _metrics.end_step("llm_advisor", items_processed=1,
                              should_train=bool(recommendation.get("should_train", True)),
                              reason=str(recommendation.get("reason", ""))[:500])

        log.info(
            f"LLM Advisor: should_train={recommendation['should_train']}, "
            f"reason={recommendation.get('reason', '')[:100]}"
        )

        return {"llm_recommendation": recommendation}

    except Exception as e:
        log.warning(f"LLM advisor failed, will use user-provided params: {e}")
        if _metrics:
            _metrics.fail_step("llm_advisor", str(e))
        # Don't block pipeline — use empty recommendation (falls back to defaults)
        return {"llm_recommendation": {"should_train": True, "config": {}, "reason": f"LLM unavailable: {e}"}}


def upsample_node(state: dict) -> dict:
    """
    Optional class-balancing upsampling (user opt-in), just before training.

    Writes augmented copies of train images that contain minority classes.
    When the user has not opted in, only reports whether the advisor
    recommended it.
    """
    from src.utils import LogStream

    if _metrics:
        _metrics.start_step("upsample_dataset")

    rec = state.get("llm_recommendation", {}) or {}
    # Settings come from the Upsampling page; a request can still force it on/off.
    settings = load_settings()
    enabled = settings["enabled"] if state.get("upsample") is None else bool(state["upsample"])
    if not enabled:
        if rec.get("recommend_upsampling"):
            LogStream.emit(
                "[Upsampling] The advisor recommends upsampling minority classes "
                f"({rec.get('upsampling_reason', '')}). Not applied because it is turned off; "
                "enable it on the Upsampling page for the next run.",
                level="warning", source="upsample",
            )
        if _metrics:
            _metrics.end_step("upsample_dataset", items_processed=0, enabled=False,
                              advisor_recommended=bool(rec.get("recommend_upsampling")))
        return {"upsample_result": {"enabled": False}}

    if rec and not rec.get("should_train", True):
        if _metrics:
            _metrics.end_step("upsample_dataset", items_processed=0, enabled=True,
                              skipped="advisor decided not to train")
        return {"upsample_result": {"enabled": True, "skipped": "advisor decided not to train"}}

    try:
        LogStream.emit("[Upsampling] Balancing classes in the training split...", level="step", source="upsample")
        result = upsample_dataset(
            target_ratio=state.get("upsample_target_ratio") or settings["target_ratio"],
            max_factor=settings["max_factor"],
            imbalance_threshold=settings["imbalance_threshold"],
            transforms=settings["transforms"],
            seed=settings["seed"],
        )
        result["enabled"] = True
        capped = (
            f". Capped at {result['max_factor']:g}x their original count: {result['capped_classes']}"
            if result["capped_classes"] else ""
        )
        LogStream.emit(
            f"[Upsampling] Added {result['generated_images']} augmented images. "
            f"Boxes per class: {result['before']} -> {result['after']}{capped}",
            level="info", source="upsample",
        )
        if _metrics:
            _metrics.end_step("upsample_dataset", items_processed=result["generated_images"],
                              enabled=True, before=result["before"], after=result["after"],
                              target_ratio=result["target_ratio"], capped_classes=result["capped_classes"])
        return {"upsample_result": result}
    except Exception as e:
        # Training still runs on the real data; the failure is visible in the run detail.
        remove_augmented()
        log.error(f"Upsampling failed, training on the original data: {e}")
        LogStream.emit(f"[Upsampling] Failed ({e}); training on the original data instead.",
                       level="error", source="upsample")
        if _metrics:
            _metrics.fail_step("upsample_dataset", str(e))
        return {"upsample_result": {"enabled": True, "error": str(e)}}


def train_node(state: dict) -> dict:
    """Fine-tune YOLO model with LLM-recommended or user-specified params."""
    if _metrics:
        _metrics.start_step("train_yolo")

    # Check LLM recommendation
    rec = state.get("llm_recommendation", {})
    if rec and not rec.get("should_train", True):
        reason = rec.get("reason", "LLM advised against training")
        log.warning(f"LLM advises against training: {reason}")
        if _metrics:
            _metrics.fail_step("train_yolo", reason)
        return {
            "training_result": {
                "success": False,
                "model_path": "",
                "metrics": {},
                "error": f"LLM advisor: {reason}",
                "llm_recommendation": rec,
            }
        }

    # Merge: user params → LLM config → config defaults
    llm_cfg = rec.get("config", {}) if rec else {}

    # User-specified params override LLM
    epochs = state.get("epochs") or llm_cfg.get("epochs", cfg.YOLO_TRAIN_EPOCHS)
    imgsz  = state.get("imgsz")  or llm_cfg.get("imgsz",  cfg.YOLO_TRAIN_IMGSZ)
    batch  = state.get("batch_size") or llm_cfg.get("batch", cfg.YOLO_TRAIN_BATCH)
    # freeze: user wins → LLM → None (train_yolo will use config default)
    freeze_user = state.get("freeze")
    freeze = freeze_user if freeze_user is not None else llm_cfg.get("freeze")

    try:
        result = train_yolo(
            model_path=resolve_project_path(state.get("base_model_path")) or None,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            # Pass LLM-recommended hyperparameters
            lr0=llm_cfg.get("lr0"),
            lrf=llm_cfg.get("lrf"),
            momentum=llm_cfg.get("momentum"),
            weight_decay=llm_cfg.get("weight_decay"),
            warmup_epochs=llm_cfg.get("warmup_epochs"),
            patience=llm_cfg.get("patience"),
            optimizer=llm_cfg.get("optimizer"),
            cos_lr=llm_cfg.get("cos_lr"),
            freeze=freeze,   # user override already merged above
            augment=llm_cfg.get("augment"),
            mosaic=llm_cfg.get("mosaic"),
            mixup=llm_cfg.get("mixup"),
            degrees=llm_cfg.get("degrees"),
            translate=llm_cfg.get("translate"),
            scale=llm_cfg.get("scale"),
            flipud=llm_cfg.get("flipud"),
            fliplr=llm_cfg.get("fliplr"),
            hsv_h=llm_cfg.get("hsv_h"),
            hsv_s=llm_cfg.get("hsv_s"),
            hsv_v=llm_cfg.get("hsv_v"),
        )

        # Register in model registry if training succeeded
        if result.get("success") and result.get("model_path"):
            try:
                registry = ModelRegistry()
                metadata = collect_dataset_metadata()
                registry.register_version(
                    model_path=result["model_path"],
                    metrics=result.get("metrics"),
                    training_config=result.get("training_config"),
                    source="llm-advised-finetuning",
                    notes=rec.get("reason", ""),
                    classes=metadata.get("class_names", []),
                    dataset_stats={
                        "total_crops": metadata.get("total_crops", 0),
                        "num_classes": metadata.get("num_classes", 0),
                        "classes": metadata.get("classes", {}),
                        "upsampling": state.get("upsample_result", {"enabled": False}),
                    },
                )
            except Exception as reg_err:
                log.warning(f"Model registry update failed (non-fatal): {reg_err}")

        if result["success"]:
            if _metrics:
                _metrics.end_step("train_yolo", items_processed=1,
                                  **result.get("metrics", {}))
        else:
            if _metrics:
                _metrics.fail_step("train_yolo", result.get("error", "Unknown"))
        return {"training_result": result}
    except Exception as e:
        if _metrics:
            _metrics.fail_step("train_yolo", str(e))
        return {"errors": state.get("errors", []) + [str(e)], "training_result": {}}


def deploy_node(state: dict) -> dict:
    """Deploy model via MLflow."""
    if _metrics:
        _metrics.start_step("deploy_model")

    training = state.get("training_result", {})
    map50 = (training.get("metrics") or {}).get("map50", 0.0)
    if training.get("success", False) and map50 < cfg.YOLO_MIN_DEPLOY_MAP50:
        error = (
            f"Skipping deployment: mAP50 {map50:.3f} is below the deploy gate "
            f"({cfg.YOLO_MIN_DEPLOY_MAP50}). The active model is unchanged."
        )
        log.warning(error)
        if _metrics:
            _metrics.fail_step("deploy_model", error)
        return {"errors": state.get("errors", []) + [error], "deploy_result": {}}

    if not training.get("success", False):
        error = "Skipping deployment: training failed"
        if _metrics:
            _metrics.fail_step("deploy_model", error)
        return {"errors": state.get("errors", []) + [error], "deploy_result": {}}

    try:
        result = deploy_model(
            model_path=training.get("model_path"),
            metrics=training.get("metrics"),
        )

        # Update registry deployment status
        if result.get("success"):
            try:
                registry = ModelRegistry()
                versions = registry.list_versions()
                if versions:
                    latest = versions[0]  # newest first
                    registry.deploy_version(latest["version_id"], confirmed_by="auto-deploy")
            except Exception as reg_err:
                log.warning(f"Registry deploy status update failed: {reg_err}")

        if result["success"]:
            if _metrics:
                _metrics.end_step("deploy_model", items_processed=1)
        else:
            if _metrics:
                _metrics.fail_step("deploy_model", result.get("error", "Unknown"))
        return {"deploy_result": result}
    except Exception as e:
        if _metrics:
            _metrics.fail_step("deploy_model", str(e))
        return {"errors": state.get("errors", []) + [str(e)], "deploy_result": {}}


def _promote_named_crops_to_known() -> int:
    """
    Copy the crops of every trained class into data/known_defect_crops/<defect_name>/.

    Classes still waiting for more labels stay out: once in the known-defect
    index, new examples of them would be filtered out as "known" and the class
    could never grow.
    """
    import re
    import shutil
    from src.pipeline import label_store

    copied = 0
    waiting = label_store.waiting_classes()
    for label in label_store.load():
        if label["class_name"] in waiting:
            continue
        dst_dir = cfg.KNOWN_DEFECTS_DIR / re.sub(r'[\/:*?"<>|]', "_", label["class_name"].strip())
        dst_dir.mkdir(parents=True, exist_ok=True)
        crop, dst = label_store.crop_path(label), dst_dir / label["crop"]
        if crop.exists() and not dst.exists():
            shutil.copy2(str(crop), str(dst))
            copied += 1
    log.info(f"Promoted {copied} named crops into the known-defect store")
    return copied


def sync_registry_node(state: dict) -> dict:
    """
    Post-deploy: update the known-defects registry and rebuild FAISS.

    This node runs automatically after a model is deployed. It:
      1. Reads class names from the newly deployed YOLO model.
      2. Reads class names from the data.yaml used for training.
      3. Merges both into the known-defects registry.
      4. Rebuilds the FAISS index so the next discovery run
         correctly distinguishes known vs unknown.
    """
    if _metrics:
        _metrics.start_step("sync_registry")

    deploy = state.get("deploy_result", {})
    training = state.get("training_result", {})

    if not deploy.get("success"):
        # Only a model that actually went live may change what counts as "known"
        error = "Skipping registry sync: model was not deployed"
        if _metrics:
            _metrics.fail_step("sync_registry", error)
        return {"sync_result": {"skipped": True, "reason": error}}

    try:
        # ── 1. Register classes from the deployed YOLO model ─────────
        model_path = training.get("model_path") or str(cfg.YOLO_MODEL_PATH)
        model_added = register_from_yolo_model(model_path)

        # ── 2. Register classes from data.yaml ──────────────────────
        yaml_added = register_from_data_yaml()

        all_added = list(set(model_added + yaml_added))

        # ── 3. Promote newly named crops into the known-defect crop store ──
        # Without this the rebuilt FAISS index would not contain the new classes
        # and the next discovery run would keep calling them "novel".
        promoted = _promote_named_crops_to_known()

        # ── 4. Rebuild FAISS index ──────────────────────────────────
        faiss_count = 0
        try:
            manager = FAISSIndexManager()
            faiss_count = manager.setup()
            log.info(f"FAISS index rebuilt: {faiss_count} vectors")
        except Exception as fe:
            log.warning(f"FAISS rebuild skipped (non-fatal): {fe}")

        result = {
            "success": True,
            "new_classes_added": all_added,
            "crops_promoted_to_known": promoted,
            "faiss_vectors": faiss_count,
        }

        if _metrics:
            _metrics.end_step("sync_registry", items_processed=len(all_added))

        log.info(
            f"Registry sync complete: {len(all_added)} new classes, "
            f"{faiss_count} FAISS vectors"
        )
        return {"sync_result": result}

    except Exception as e:
        if _metrics:
            _metrics.fail_step("sync_registry", str(e))
        log.error(f"Registry sync failed: {e}")
        return {
            "errors": state.get("errors", []) + [f"sync_registry: {e}"],
            "sync_result": {"success": False, "error": str(e)},
        }


# ── Conditional Edges ────────────────────────────────────────

def should_continue_after_validation(state: dict) -> str:
    """Check if we should continue after validation."""
    validation = state.get("validation_result", {})
    if validation.get("valid", False):
        return "version_dataset"
    else:
        return END


def should_continue_after_training(state: dict) -> str:
    """Check if training succeeded before deployment."""
    training = state.get("training_result", {})
    if training.get("success", False):
        return "deploy_model"
    else:
        return END


# ── Graph Assembly ───────────────────────────────────────────

def build_retraining_graph():
    """Build the LangGraph retraining agent with LLM advisor."""
    graph = StateGraph(RetrainingState)

    graph.add_node("export_annotations", export_node)
    graph.add_node("validate_dataset", validate_node)
    graph.add_node("version_dataset", version_dataset_node)
    graph.add_node("llm_advisor", llm_advisor_node)
    graph.add_node("upsample_dataset", upsample_node)
    graph.add_node("train_yolo", train_node)
    graph.add_node("deploy_model", deploy_node)
    graph.add_node("sync_registry", sync_registry_node)

    # Linear chain with conditional gates
    graph.add_edge(START, "export_annotations")
    graph.add_edge("export_annotations", "validate_dataset")
    graph.add_conditional_edges(
        "validate_dataset",
        should_continue_after_validation,
        {"version_dataset": "version_dataset", END: END},
    )
    graph.add_edge("version_dataset", "llm_advisor")
    graph.add_edge("llm_advisor", "upsample_dataset")
    graph.add_edge("upsample_dataset", "train_yolo")
    graph.add_conditional_edges(
        "train_yolo",
        should_continue_after_training,
        {"deploy_model": "deploy_model", END: END},
    )
    graph.add_edge("deploy_model", "sync_registry")
    graph.add_edge("sync_registry", END)

    return graph.compile()


def run_retraining_pipeline(
    project_id: int | None = None,
    epochs: int | None = None,
    imgsz: int | None = None,
    batch_size: int | None = None,
    freeze: int | None = None,
    base_model_path: str | None = None,
    upsample: bool | None = None,
    upsample_target_ratio: float | None = None,
) -> dict:
    """Run the retraining pipeline; refuses to start if one is already running."""
    if not _run_lock.acquire(blocking=False):
        raise RuntimeError("A retraining run is already in progress.")
    try:
        return _run_retraining_pipeline(
            project_id, epochs, imgsz, batch_size, freeze, base_model_path, upsample, upsample_target_ratio
        )
    finally:
        _run_lock.release()


def _run_retraining_pipeline(
    project_id: int | None = None,
    epochs: int | None = None,
    imgsz: int | None = None,
    batch_size: int | None = None,
    freeze: int | None = None,
    base_model_path: str | None = None,
    upsample: bool | None = None,
    upsample_target_ratio: float | None = None,
) -> dict:
    """
    Run the complete retraining pipeline.

    Args:
        project_id:      (legacy, unused)
        epochs:          Training epochs override (None = let LLM decide)
        imgsz:           Training image size override
        batch_size:      Training batch size override
        freeze:          Backbone freeze depth override (None = let LLM decide)
        base_model_path: Weights to fine-tune from (None = currently active model)
        upsample:        Force upsampling on/off (None = use the Upsampling page settings)
        upsample_target_ratio: Fraction of the largest class to bring others up to

    Returns:
        Final state dict with all step results.
    """
    global _metrics

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    _metrics = MetricsTracker(run_id=f"retrain_{run_id}")

    initial_state: RetrainingState = {
        "run_id": run_id,
        "project_id": project_id or -1,
        "errors": [],
        "upsample": upsample,
    }
    # Only set when the caller explicitly overrode them — leaving them unset
    # lets train_node's "user params -> LLM config -> config defaults" merge
    # (see epochs/imgsz/batch resolution below) actually reach the LLM tier,
    # instead of always short-circuiting on a pre-filled config default.
    if epochs is not None:
        initial_state["epochs"] = epochs
    if imgsz is not None:
        initial_state["imgsz"] = imgsz
    if batch_size is not None:
        initial_state["batch_size"] = batch_size
    if freeze is not None:
        initial_state["freeze"] = freeze
    if base_model_path is not None:
        initial_state["base_model_path"] = base_model_path
    if upsample_target_ratio is not None:
        initial_state["upsample_target_ratio"] = upsample_target_ratio

    log.info(f"═══ Starting retraining pipeline: {run_id} ═══")

    graph = build_retraining_graph()
    final_state = graph.invoke(initial_state)

    log.info(f"═══ Retraining pipeline {run_id} complete ═══")
    final_state["_metrics"] = _metrics.snapshot()

    return final_state
