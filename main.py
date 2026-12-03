"""
DYN-EYE — Entry Point

Quick-start commands:
    # Run discovery pipeline CLI
    python -m src.pipeline.graph --images-dir data/input_images

    # Run the API backend (pair with the Next.js UI in web/ — see README)
    python -m src.api.main

    # Setup FAISS index
    python main.py setup-faiss

    # Full pipeline
    python main.py discover

    # Fast demo pipeline (reuse cached crops)
    python main.py discover --use-cache
"""
import os
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def main():
    parser = argparse.ArgumentParser(
        description="DYN-EYE — Unknown Defect Discovery Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  api           Launch the FastAPI backend (port 8501) — pair with `npm run dev` in web/
  discover      Run the full discovery pipeline
  retrain       Run the retraining pipeline
  setup-faiss   Build FAISS index from known defect crops
        """,
    )
    parser.add_argument(
        "command",
        choices=["api", "discover", "retrain", "setup-faiss"],
        help="Command to run",
    )
    parser.add_argument("--images-dir", default=None, help="Input images directory")
    parser.add_argument("--model", default=None, help="YOLO model path")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--use-cache", action="store_true",
                        help="Skip YOLO/VLM and reuse cached crops (fast demo mode)")

    args = parser.parse_args()

    if args.command == "api":
        import uvicorn
        import config as cfg
        port = args.port or cfg.DASHBOARD_PORT
        print(f"[API] Starting DYN-EYE API on port {port}")
        uvicorn.run(
            "src.api.main:app",
            host=cfg.DASHBOARD_HOST,
            port=port,
            # Auto-reload is for local development; the Docker image sets API_RELOAD=0
            reload=os.environ.get("API_RELOAD", "1").strip().lower() in ("1", "true", "yes"),
            reload_dirs=["src"],
        )

    elif args.command == "discover":
        from src.pipeline.graph import run_discovery_pipeline
        from src.features.known_defects_registry import get_known_defect_names
        known = get_known_defect_names()
        print(f"[Registry] Known defect classes: {known or '(none yet — all treated as unknown)'}")
        if args.use_cache:
            print("[Cache] Using cached crops — skipping YOLO/VLM/Crop steps.")
        result = run_discovery_pipeline(
            input_images_dir=args.images_dir,
            yolo_model_path=args.model,
            use_cache=args.use_cache,
        )
        print(f"\n[OK] Pipeline complete. Run ID: {result.get('run_id')}")
        print(f"   Unknown images: {len(result.get('unknown_image_paths', []))}")
        print(f"   Crops: {len(result.get('crop_paths', []))}")
        print(f"   Clusters: {result.get('num_clusters', 0)}")

    elif args.command == "retrain":
        from src.retraining.agent import run_retraining_pipeline
        result = run_retraining_pipeline(
            epochs=args.epochs,
        )
        training = result.get("training_result", {})
        deploy = result.get("deploy_result", {})
        sync = result.get("sync_result", {})
        print(f"\n[OK] Retraining complete.")
        print(f"   Training: {'SUCCESS' if training.get('success') else 'FAILED'}")
        print(f"   Deployment: {'SUCCESS' if deploy.get('success') else 'FAILED'}")
        if sync.get("success"):
            print(f"   Registry: +{len(sync.get('new_classes_added', []))} classes, {sync.get('faiss_vectors', 0)} FAISS vectors")
        elif sync.get("skipped"):
            print(f"   Registry: SKIPPED ({sync.get('reason', '')})")
        else:
            print(f"   Registry: FAILED ({sync.get('error', 'unknown')})")

    elif args.command == "setup-faiss":
        from src.features.faiss_index import FAISSIndexManager
        from src.features.known_defects_registry import register_defects
        import config as cfg
        crops_dir = args.images_dir or str(cfg.KNOWN_DEFECTS_DIR)
        manager = FAISSIndexManager()
        count = manager.setup(known_crops_dir=crops_dir)
        # Auto-register class names from subdirectory names
        from pathlib import Path
        class_names = [
            d.name for d in sorted(Path(crops_dir).iterdir()) if d.is_dir()
        ]
        if class_names:
            added = register_defects(class_names, source="faiss_setup")
            print(f"[Registry] Registered {len(added)} new defect classes: {added}")
        print(f"[OK] FAISS index built with {count} vectors")


if __name__ == "__main__":
    main()
