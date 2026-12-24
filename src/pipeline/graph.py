"""
LangGraph Discovery Pipeline — Main Graph Definition

Chains all 7 nodes of the unknown defect discovery pipeline:
  1. YOLO Inference → filter known/unknown
  2. VLM Annotation → bbox detection (one-by-one)
  3. Crop Extraction → cut defect regions
  4. Feature Extraction → DINOv2 embeddings
  5. FAISS Search → novelty detection
  6. HDBSCAN Clustering → group unknowns
  7. Manifest Save → persist cluster mapping
"""
from __future__ import annotations

import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path

from langgraph.graph import StateGraph, START, END

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import config as cfg
from src.pipeline.state import PipelineState
from src.utils import get_logger, LogStream, resolve_project_path
from src.utils.metrics import MetricsTracker
from src.features.known_defects_registry import get_known_defect_names

# Import all nodes
from src.pipeline.nodes.yolo_inference import yolo_inference_node
from src.pipeline.nodes.vlm_annotation import vlm_annotation_node
from src.pipeline.nodes.crop_extraction import crop_extraction_node
from src.pipeline.nodes.feature_extraction import feature_extraction_node
from src.pipeline.nodes.faiss_search import faiss_search_node
from src.pipeline.nodes.hdbscan_cluster import hdbscan_cluster_node
from src.pipeline.nodes.dataset_context import dataset_context_node
from src.pipeline.nodes.manifest_save import manifest_save_node

log = get_logger("pipeline.graph")


# ── Node display names ──────────────────────────────────────
NODE_LABELS = {
    "yolo_inference": "YOLO Inference",
    "vlm_annotation": "VLM Annotation",
    "crop_extraction": "Crop Extraction",
    "feature_extraction": "DINOv2 Features",
    "faiss_search": "FAISS Novelty Search",
    "hdbscan_cluster": "HDBSCAN Clustering",
    "dataset_context": "Dynamic VLM Prompt (Groq)",
    "manifest_save": "Manifest Save + ICC Metrics",
}


# ── Wrapped nodes with metrics + live log streaming ─────────

_metrics: MetricsTracker | None = None


def _wrap_node(name: str, fn):
    """Wrap a pipeline node function with metrics tracking and live log streaming."""
    def wrapper(state: dict) -> dict:
        global _metrics
        label = NODE_LABELS.get(name, name)
        source_name = name

        # Emit start event
        LogStream.emit(
            f"Starting {label}...",
            level="step",
            source=source_name,
        )
        if _metrics:
            _metrics.start_step(name)

        try:
            result = fn(state)
            items = 0
            # Heuristic: count items processed based on known output keys
            for key in ["unknown_image_paths", "vlm_annotations", "crop_paths",
                        "feature_crop_paths", "novel_indices", "cluster_folders",
                        "vlm_cluster_results"]:
                if key in result:
                    val = result[key]
                    if isinstance(val, (list, dict)):
                        items = len(val)
                        break

            if _metrics:
                _metrics.end_step(name, items_processed=items, cached=bool(result.get("_cached", False)))

            # Check if this was a cached skip
            cached = result.get("_cached", False)
            suffix = " (cached)" if cached else ""

            LogStream.emit(
                f"{label} complete{suffix} — {items} items processed",
                level="info",
                source=source_name,
                data={"items_processed": items, "cached": cached},
            )
            return result
        except Exception as e:
            if _metrics:
                _metrics.fail_step(name, str(e))
            LogStream.emit(
                f"{label} FAILED: {e}",
                level="error",
                source=name,
            )
            log.error(f"Node '{name}' failed: {e}")
            return {"errors": state.get("errors", []) + [f"{name}: {e}"]}
    return wrapper


def build_discovery_graph() -> StateGraph:
    """
    Build and compile the LangGraph discovery pipeline.

    Returns a compiled graph ready for invocation.
    """
    graph = StateGraph(PipelineState)

    # Add nodes (wrapped with metrics + log streaming)
    graph.add_node("yolo_inference",    _wrap_node("yolo_inference",    yolo_inference_node))
    graph.add_node("vlm_annotation",    _wrap_node("vlm_annotation",    vlm_annotation_node))
    graph.add_node("crop_extraction",   _wrap_node("crop_extraction",   crop_extraction_node))
    graph.add_node("feature_extraction",_wrap_node("feature_extraction",feature_extraction_node))
    graph.add_node("faiss_search",      _wrap_node("faiss_search",      faiss_search_node))
    graph.add_node("hdbscan_cluster",   _wrap_node("hdbscan_cluster",   hdbscan_cluster_node))
    graph.add_node("dataset_context",   _wrap_node("dataset_context",   dataset_context_node))
    graph.add_node("manifest_save",       _wrap_node("manifest_save",       manifest_save_node))

    # Correct pipeline DAG:
    #
    #   START
    #     → yolo_inference        (detect unknown images)
    #     → dataset_context       (build context, call Groq → dynamic VLM prompt)
    #     → vlm_annotation        (bbox detection using dynamic/static prompt)
    #     → crop_extraction       (extract defect patches from bbox coords)
    #     → feature_extraction    (DINOv2 384-d embeddings)
    #     → faiss_search          (novelty filter)
    #     → hdbscan_cluster       (group novel crops, fingerprint registry)
    #     → manifest_save        (manifest save + ICC annotation + metrics)
    #     → END
    #
    # Gated edges stop the run when a node errors or yields nothing.
    graph.add_edge(START,                "yolo_inference")
    graph.add_conditional_edges(
        "yolo_inference",
        _gate("dataset_context", "unknown_image_paths", "unknown images"),
        {"dataset_context": "dataset_context", END: END},
    )
    graph.add_edge("dataset_context",    "vlm_annotation")
    graph.add_conditional_edges(
        "vlm_annotation",
        _gate("crop_extraction", "vlm_annotations", "VLM annotations"),
        {"crop_extraction": "crop_extraction", END: END},
    )
    graph.add_conditional_edges(
        "crop_extraction",
        _gate("feature_extraction", "crop_paths", "crops"),
        {"feature_extraction": "feature_extraction", END: END},
    )
    graph.add_edge("feature_extraction", "faiss_search")
    graph.add_conditional_edges(
        "faiss_search",
        _gate("hdbscan_cluster", "novel_indices", "novel crops"),
        {"hdbscan_cluster": "hdbscan_cluster", END: END},
    )
    graph.add_edge("hdbscan_cluster",    "manifest_save")
    graph.add_edge("manifest_save",       END)

    return graph.compile()


def _remap_cache_paths(annotations: list[dict]) -> list[dict]:
    """
    Remap image paths in VLM cache from Docker paths (/app/...)
    to the actual PROJECT_ROOT. Ensures cross-environment compatibility.
    """
    remapped = []
    for ann in annotations:
        ann = dict(ann)  # shallow copy
        img_path = ann.get("image_path", "")
        # Paths cached on another machine (Windows checkout or /app in Docker)
        ann["image_path"] = resolve_project_path(img_path)
        remapped.append(ann)
    return remapped


def _clean_previous_run() -> None:
    """
    Delete old crops and cluster folders from previous pipeline runs.

    The cluster fingerprint registry and tuning cache live inside
    CLUSTERS_DIR but must survive across runs (that is their whole purpose),
    so everything else is removed item by item instead of rmtree-ing the dir.
    """
    if cfg.CROPS_DIR.exists():
        shutil.rmtree(cfg.CROPS_DIR)
        log.info(f"Cleaned previous run data: {cfg.CROPS_DIR}")
    cfg.CROPS_DIR.mkdir(parents=True, exist_ok=True)

    preserved = {cfg.CLUSTER_REGISTRY_PATH.name, cfg.CLUSTER_TUNING_CACHE_PATH.name}
    if cfg.CLUSTERS_DIR.exists():
        for item in cfg.CLUSTERS_DIR.iterdir():
            if item.name in preserved:
                continue
            if item.is_dir():
                shutil.rmtree(item, ignore_errors=True)
            else:
                item.unlink(missing_ok=True)
        log.info(f"Cleaned previous run data: {cfg.CLUSTERS_DIR} (kept {sorted(preserved)})")
    cfg.CLUSTERS_DIR.mkdir(parents=True, exist_ok=True)


# ── Failure gating ───────────────────────────────────────────

def _gate(next_node: str, required_key: str | None = None, what: str = "items"):
    """
    Build a conditional-edge router: stop the run early when the previous
    node reported errors or produced nothing, instead of letting later
    nodes run on empty state and report a misleading "successful" run.
    """
    def router(state: dict) -> str:
        errors = state.get("errors") or []
        if errors:
            log.error(f"Stopping pipeline before '{next_node}': {errors[-1]}")
            LogStream.emit(f"Pipeline stopped: {errors[-1]}", level="error", source="pipeline")
            return END
        if required_key is not None and not state.get(required_key):
            log.warning(f"Stopping pipeline before '{next_node}': no {what}.")
            LogStream.emit(f"Pipeline stopped early: no {what} to process.",
                           level="warning", source="pipeline")
            return END
        return next_node
    return router


# One discovery run at a time (dashboard, CLI and orchestrator share this process)
_run_lock = threading.Lock()


def run_discovery_pipeline(
    input_images_dir: str | None = None,
    yolo_model_path: str | None = None,
    use_cache: bool = False,
    pre_routed: bool = False,
) -> dict:
    """Execute the discovery pipeline; refuses to start if one is already running."""
    if not _run_lock.acquire(blocking=False):
        raise RuntimeError("A discovery pipeline run is already in progress.")
    try:
        return _run_discovery_pipeline(input_images_dir, yolo_model_path, use_cache, pre_routed)
    finally:
        _run_lock.release()


def _run_discovery_pipeline(
    input_images_dir: str | None = None,
    yolo_model_path: str | None = None,
    use_cache: bool = False,
    pre_routed: bool = False,
) -> dict:
    """
    Execute the full discovery pipeline.

    Args:
        input_images_dir: Path to input images (defaults to config).
        yolo_model_path: Optional custom YOLO model path.
        use_cache: If True, skip YOLO/VLM/Crop and reuse existing
                   crops + VLM annotations from disk (fast demo mode).
                   If False, delete old data and run the full pipeline.
        pre_routed: If True, treat every image in input_images_dir as unknown
                    and skip YOLO (used for stream batches, filtered on arrival).
    """
    global _metrics

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    _metrics = MetricsTracker(run_id=run_id)

    # Known defects auto-populated from registry
    known_names = get_known_defect_names()

    initial_state: PipelineState = {
        "run_id": run_id,
        "input_images_dir": input_images_dir or str(cfg.INPUT_IMAGES_DIR),
        "known_defect_names": known_names,
        "use_cache": use_cache,
        "pre_routed": pre_routed,
        "errors": [],
    }

    if yolo_model_path:
        initial_state["yolo_model_path"] = yolo_model_path

    # This run replaces the clusters: save their named labels first. An error
    # stops the run here, while the clusters are still intact.
    from src.pipeline.label_store import keep_labels
    kept = keep_labels()
    if kept["without_image"]:
        LogStream.emit(
            f"{kept['without_image']} named crops of the previous run can't be kept: their source images are gone",
            level="warning", source="pipeline",
        )

    # ── Cache vs. Fresh run ──────────────────────────────────
    if use_cache:
        log.info("Cache mode enabled — will reuse existing crops and VLM annotations.")
        cache_path = cfg.DATA_DIR / "vlm_cache.json"
        cache_valid = False
        if cache_path.exists():
            try:
                import json
                with open(cache_path, "r") as f:
                    cached_ann = json.load(f)
                cached_ann = _remap_cache_paths(cached_ann)
                # Validate cache: at least some annotations must have findings
                has_findings = any(
                    len(ann.get("findings", [])) > 0 for ann in cached_ann
                )
                if has_findings:
                    initial_state["vlm_annotations"] = cached_ann
                    log.info(f"Loaded {len(cached_ann)} cached VLM annotations (paths remapped).")
                    cache_valid = True
                else:
                    log.warning(
                        "VLM cache exists but has 0 findings across all annotations. "
                        "Cache is stale — falling back to fresh pipeline run."
                    )
                    LogStream.emit(
                        "VLM cache is stale (no findings). Switching to fresh run...",
                        level="warning", source="pipeline",
                    )
            except Exception as e:
                log.warning(f"Failed to load VLM cache: {e}.")

        if not cache_valid:
            log.info("Cache invalid or not found — running fresh pipeline.")
            use_cache = False
            initial_state["use_cache"] = False
            _clean_previous_run()
    else:
        log.info("Fresh run — cleaning previous crops and clusters.")
        _clean_previous_run()

    LogStream.emit(
        f"Discovery pipeline started (run: {run_id}, cache: {use_cache})",
        level="step",
        source="pipeline",
        data={
            "run_id": run_id,
            "images_dir": initial_state["input_images_dir"],
            "known_defects": initial_state["known_defect_names"],
            "use_cache": use_cache,
        },
    )

    log.info(f"=== Starting discovery pipeline run: {run_id} ===")

    graph = build_discovery_graph()
    final_state = graph.invoke(initial_state)

    LogStream.emit(
        f"Discovery pipeline complete (run: {run_id})",
        level="step",
        source="pipeline",
        data={
            "unknown_count": len(final_state.get("unknown_image_paths", [])),
            "crop_count": len(final_state.get("crop_paths", [])),
            "cluster_count": final_state.get("num_clusters", 0),
        },
    )

    log.info(f"=== Pipeline run {run_id} complete ===")

    # Attach metrics snapshot to final state
    final_state["_metrics"] = _metrics.snapshot()

    return final_state


# ── CLI entry point ──────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the discovery pipeline")
    parser.add_argument("--images-dir", default=None, help="Input images directory")
    parser.add_argument("--model", default=None, help="YOLO model path")
    parser.add_argument("--use-cache", action="store_true",
                        help="Skip YOLO/VLM and reuse cached crops (fast demo mode)")
    args = parser.parse_args()

    result = run_discovery_pipeline(
        input_images_dir=args.images_dir,
        yolo_model_path=args.model,
        use_cache=args.use_cache,
    )

    print(f"\nPipeline complete. Run ID: {result.get('run_id')}")
    print(f"  Known defects (from registry): {result.get('known_defect_names', [])}")
    print(f"  Unknown images: {len(result.get('unknown_image_paths', []))}")
    print(f"  Crops extracted: {len(result.get('crop_paths', []))}")
    print(f"  Clusters found: {result.get('num_clusters', 0)}")
    print(f"  Errors: {result.get('errors', [])}")
