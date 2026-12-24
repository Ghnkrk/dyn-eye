# Running DYN-EYE in Docker (GPU)

Two containers: **api** (FastAPI backend + discovery and retraining pipelines, on the GPU) and **web** (Next.js dashboard).

| | Address |
|---|---|
| Dashboard | http://localhost:3000 |
| API | http://localhost:8501 |

## Requirements

- Windows with Docker Desktop (WSL2 backend) and an NVIDIA driver that supports CUDA 13 (driver 580 or newer).
- Check that containers can see the GPU:

  ```bash
  docker run --rm --gpus all ubuntu:24.04 nvidia-smi
  ```

- A `.env` file in the project root with `GEMINI_API_KEY` (and `GROQ_API_KEY` if you have one).

## Start and stop

```bash
docker compose up --build -d
```

```bash
docker compose logs -f api
```

```bash
docker compose down
```

The first build downloads PyTorch with CUDA (a few GB). Later builds reuse the cached layers unless `pyproject.toml` or `uv.lock` change. The first discovery run also downloads the DINOv2 weights once; they are kept in the `model-cache` volume.

Stop the local (non-Docker) backend and `npm run dev` first: both use ports 8501 and 3000.

## Image stream

Start the stream on the Overview page, then copy images into `data/stream/inbox` on your computer: the container sees them there. To feed images one at a time like a camera, use the simulator:

```bash
docker compose exec api python scripts/feed_stream.py --interval 3
```

Without a folder it uses `data/demo/discovery_images`. Another folder has to be one the container can see, such as `data/gc10_raw`.

Discovery starts at 20 unknown images. For the 8 unknown demo images, add `STREAM_BATCH_SIZE=8` to `.env` and run `docker compose up -d` again.

## What is kept between runs

These project folders are mounted into the api container, so Docker and the local Windows setup share the same state:

| Folder | Holds |
|---|---|
| `data/` | input images, crops, clusters, kept labels, image stream, YOLO dataset, caches, SQLite DB, MLflow runs |
| `models/` | deployed model, registry, all versions |
| `logs/` | run metrics (pipeline graph, run history, reminders) |
| `runs/` | YOLO training outputs |

Two named volumes hold container-only state: `dvc-store` (DVC metadata and cache for dataset versions) and `model-cache` (DINOv2 and Ultralytics downloads).

Files such as `models/registry.json` store absolute paths. A path written on Windows (`C:\...\models\...`) or in the container (`/app/models/...`) is re-anchored on the current machine when it is read (`resolve_project_path` in `src/utils/io_helpers.py`), so you can switch between the two setups.

## Container settings

| Setting | Value in Docker | Why |
|---|---|---|
| `API_RELOAD` | `0` | no auto-reload, which could restart a running pipeline |
| `DVC_GIT_COMMIT` | `0` | the image has no git checkout; DVC runs with `--no-scm` |
| `MLFLOW_TRACKING_URI` | `file:///app/data/mlruns` | overrides any Windows path in `.env` |
| `gpus: all` | | training and DINOv2 run on the GPU |

## Check the GPU inside the api container

```bash
docker compose exec api python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
