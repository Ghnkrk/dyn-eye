# DYN-EYE — Autonomous Defect Discovery & Self-Learning Pipeline

> **An end-to-end MLOps system** for industrial visual inspection.  
> YOLO detects known defects; unknown/novel anomalies are extracted, clustered with HDBSCAN, annotated with Gemma VLM (using domain-aware dynamic prompting), and automatically fed back to fine-tune YOLO — closing the loop with interactive dashboard curation.

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Architecture](#architecture)
3. [Benchmark Results](#benchmark-results)
4. [Repository Structure](#repository-structure)
5. [Prerequisites](#prerequisites)
6. [Environment Setup](#environment-setup)
7. [Folder & File Placement Guide](#folder--file-placement-guide)
8. [Configuration Reference](#configuration-reference)
9. [Running the Project](#running-the-project)
10. [Dashboard Guide](#dashboard-guide)
11. [Pipeline Deep-Dive](#pipeline-deep-dive)
12. [Retraining & Model Versioning](#retraining--model-versioning)
13. [Troubleshooting](#troubleshooting)

---

## System Overview

```
Input Images ──► YOLO Inference ──► Known? ──► SKIP (already tracked)
                                 └─► Unknown crop ──► DINOv2 Feature Extraction
                                                    ──► FAISS Novelty Filter
                                                    ──► HDBSCAN Clustering
                                                    ──► Gemma VLM Annotation
                                                    ──► Statistical ICC Quality Score
                                                    ──► Dashboard Review & Labelling
                                                    ──► YOLO Dataset Generation
                                                    ──► Fine-tune YOLO (full/selective)
                                                    ──► Deploy & version new model
```

---

## Architecture

| Layer | Technology | Role |
|---|---|---|
| **Object Detection** | YOLOv8/v10/v11 (Ultralytics) | Detects known defects using the active model version |
| **Feature Extraction** | DINOv2 ViT-S/14 (384-dim) | Embeds candidate crops into a high-dimensional visual feature space |
| **Novelty Detection** | FAISS IndexFlatL2 | Filters known-looking crops based on registry embeddings |
| **Clustering** | HDBSCAN (auto-tuned) | Groups remaining novel anomaly crops into coherent clusters |
| **VLM Annotation** | Google Gemini (`gemma-4-31b-it`) | Detects and annotates visual anomaly traits within crops |
| **LLM Advisor** | Groq (`qwen/qwen3.8-27b`) | Advises on retraining readiness / hyperparameters and decides when to auto-retrain; optionally writes dynamic VLM prompts |
| **Cluster Quality Metric** | Statistical ICC (one-way ANOVA) | Measures cluster cohesion and separation using DINOv2 embeddings |
| **Pipeline Orchestration** | LangGraph (stateful DAG) | Coordinates discovery and retraining runs |
| **Experiment Tracking** | MLflow | Tracks model performance, cluster quality, and VLM run metrics |
| **API Backend** | FastAPI (routers + services) | REST under `/api/v2/*`, live updates over `/ws/stream` |
| **Read/Audit DB** | SQLite + SQLModel | Mirrors the pipeline's JSON files for queryable run history and cluster data |
| **Dashboard UI** | Next.js (TypeScript, App Router) | Cluster management, labeling, model deploy/rollback, and training monitoring |
| **Packaging** | `uv` (PEP 517, fast resolver) | Manages the Python environment and dependencies |

---

## Benchmark Results

Measured on a single representative run against a real industrial inspection dataset of **80 images** (30 known, 50 unknown), with 6 known defect classes registered in FAISS.

### Pipeline Run — `run_id: 20260626_061545`

| Stage | Result |
|---|---|
| Input images | 80 total (30 known, 50 unknown) |
| Crops extracted | 72 (from 50 unknown images) |
| Novel crops (post-FAISS filter) | 57 / 72 (79%) |
| HDBSCAN clusters formed | **7** |
| Crops per cluster | c_000: 15, c_001: 4, c_002: 8, c_003: 5, c_004: 15, c_005: 2, c_006: 8 |
| Noise / unassigned crops | 0 noise + 0 unassigned |
| Dimensionality reduction | PCA 384D → 5D (UMAP fallback) |

### Cluster Quality — Statistical ICC (DINOv2 Embedding Space)

> The Intraclass Correlation Coefficient is computed purely from DINOv2 feature embeddings — no VLM API calls required. Cohesion is calculated per cluster, and a global ICC score is computed across the run:

| Metric | Value | Interpretation |
|---|---|---|
| **Cluster 0 cohesion** | 0.7811 | High visual consistency |
| **Cluster 1 cohesion** | 0.8414 | Very tight feature grouping |
| **Cluster 2 cohesion** | 0.8936 | Tightest cluster — extremely uniform defects |
| **Cluster 3 cohesion** | 0.8638 | Strong similarity among crops |
| **Cluster 4 cohesion** | 0.7336 | Moderate visual consistency |
| **Cluster 5 cohesion** | 0.8900 | Very high consistency (2 crops) |
| **Cluster 6 cohesion** | 0.8077 | High visual consistency |
| **Mean per-cluster cohesion** | **0.8302** | All clusters are highly visual-consistent (>0.70 is good) |
| **Global ICC (one-way ANOVA)** | **0.3294** | Improved separation relative to within-cluster variance |

> **Cohesion** (per-cluster) = mean cosine similarity of each crop's embedding to its cluster centroid. Range [0, 1]. Above 0.70 indicates a visually consistent defect group.  
> **Global ICC** = standard one-way ANOVA decomposition across all clusters: `(MS_between − MS_within) / (MS_between + (k₀−1) × MS_within)`. Range [0, 1]. Higher values indicate cleaner cluster separation.

### Cache Mode vs Full Run

| Mode | VLM API calls | ICC computation | Runtime |
|---|---|---|---|
| Full run | ~50–80 calls (VLM annotation) | Instant (NumPy, embeddings) | ~3–5 min |
| `--use-cache` | 0 | Instant (NumPy, embeddings) | **< 30 seconds** |

---

## Repository Structure

```
dyn-eye/
├── config.py                   # Central config — paths, thresholds, DB URL, and VLM settings
├── main.py                     # CLI entry point (api / discover / retrain / setup-faiss)
├── pyproject.toml              # uv-managed dependencies
├── alembic.ini                 # Points at src/db/migrations
│
├── src/
│   ├── api/                    # FastAPI backend (API-only — UI is web/)
│   │   ├── main.py             # App factory, lifespan (DB init/sync, WS manager bind)
│   │   ├── routers/            # pipeline, clusters, models, faiss, system, vlm, images, inference, logs
│   │   └── services/           # pipeline_service, cluster_service, model_service, ws_manager
│   │
│   ├── db/                     # SQLite read/audit layer (mirrors the JSON files below)
│   │   ├── models.py           # SQLModel tables
│   │   ├── session.py          # Engine, init_db(), get_session()
│   │   ├── sync.py             # JSON → DB mirroring functions
│   │   └── migrations/         # Alembic migrations
│   │
│   ├── pipeline/
│   │   ├── graph.py            # LangGraph DAG definition
│   │   ├── orchestrator.py     # Autonomous background daemon (cluster watcher + auto-retrain)
│   │   ├── state.py            # Typed PipelineState dataclass
│   │   └── nodes/
│   │       ├── yolo_inference.py       # YOLO detection + known/unknown split
│   │       ├── dataset_context.py      # Dataset context builder + Groq dynamic prompt
│   │       ├── faiss_search.py         # Novelty filter vs. FAISS index
│   │       ├── feature_extraction.py   # DINOv2 embedding
│   │       ├── crop_extraction.py      # Bounding-box crop saver
│   │       ├── hdbscan_cluster.py      # HDBSCAN + DBCV grid search + registry
│   │       ├── vlm_annotation.py       # Gemma VLM annotation + retry logic
│   │       └── manifest_save.py        # Manifest save + statistical ICC + metrics
│   │
│   ├── retraining/
│   │   ├── agent.py            # LangGraph retraining agent
│   │   ├── llm_advisor.py      # Groq LLM advisor (when/how to retrain)
│   │   └── model_registry.py   # Model versioning, rollback, and FAISS sync
│   │
│   ├── features/
│   │   ├── known_defects_registry.py   # Hot-reload known class list
│   │   └── faiss_index.py              # FAISS index construction and query
│   │
│   └── utils/
│       ├── __init__.py         # Logger, LogStream, get_logger, save_json exports
│       ├── logger.py           # Structured log emitter
│       ├── log_stream.py       # In-memory log ring buffer + WebSocket subscriber hook
│       ├── metrics.py          # Per-run step metrics tracker
│       └── vlm_metrics.py      # ICC + cluster quality metrics logging
│
├── web/                         # Next.js dashboard UI (TypeScript, App Router)
│   ├── app/                     # Overview, clusters, models, inference, runs pages
│   ├── components/              # shadcn/ui-based layout + dashboard components
│   ├── lib/                     # Typed API client, shared QueryClient
│   ├── store/                   # Zustand store owning the /ws/stream WebSocket
│   └── Dockerfile               # Standalone production build
│
├── data/                       # Runtime data (git-ignored, auto-created)
│   ├── input_images/           # Drop inspection images here
│   ├── crops/                  # YOLO-detected bounding-box crops
│   ├── clusters/               # HDBSCAN cluster folders + cluster_manifest.json
│   ├── faiss_index/            # FAISS index + label JSON
│   ├── known_defect_crops/     # Per-class seed crops for FAISS bootstrapping
│   ├── yolo_dataset/           # Auto-generated YOLO fine-tuning dataset
│   ├── known_defects.json      # Active list of known defect class names
│   ├── vlm_cache.json          # VLM response cache (avoids duplicate API calls)
│   ├── vlm_metrics.json        # Historical ICC and quality metrics per run
│   └── dyneye.db               # SQLite read/audit DB (mirrors the JSON above — see src/db/)
│
├── models/
│   ├── best.pt                 # Active YOLO model (replaced on deploy)
│   ├── best_initial.pt         # Baseline model (never overwritten — used by Factory Reset)
│   ├── registry.json           # Model version registry
│   └── versions/               # Archived fine-tuned model checkpoints
│
├── logs/                       # Runtime logs (git-ignored)
└── runs/                       # YOLO training run artifacts (git-ignored)
```

---

## Prerequisites

| Requirement | Version | Notes |
|---|---|---|
| Python | 3.10 – 3.12 | 3.12 recommended |
| CUDA | 13.0 | For PyTorch GPU (`torch==2.11.0+cu130`) |
| `uv` | latest | `pip install uv` |
| Node.js | 20+ | For the Next.js dashboard in `web/` |
| Git | any | For version control |

> **CPU-only?** Replace the CUDA torch wheels in `pyproject.toml` with standard CPU wheels.

---

## Environment Setup

### 1. Clone and enter the repo

```bash
<<<<<<< HEAD
git clone https://github.com/Ghnkrk/dyn-eye.git
=======
git clone [<your-repo-url>](https://github.com/Ghnkrk/dyn-eye)
>>>>>>> 8131959fae1c5eaeac2a047c4d746d33d3dc573d
cd dyn-eye
```

### 2. Install dependencies

```bash
pip install uv
uv sync
```

### 3. Create your `.env` file

Copy `.env.example` to `.env` and fill in your keys (`.env` is git-ignored; keys are never read from source code):

```env
GEMINI_API_KEY=your_google_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```

**Keys needed:**
- **Gemini** → VLM anomaly annotation only (`gemma-4-31b-it`)
- **Groq** → every text-LLM call (`qwen/qwen3.8-27b`): training advisor, auto-retrain decision, optional dynamic prompt

All model IDs are defined in `config.py` (`VLM_MODEL_ID`, `LLM_MODEL_ID`) and can be overridden from `.env`.

### 4. Activate the environment

```powershell
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

---

## Folder & File Placement Guide

> All directories are **auto-created** by `config.py` on first import.

### Required: YOLO Model Weights

```
models/
├── best.pt           ← active model (used by pipeline)
└── best_initial.pt   ← backup baseline (used by Factory Reset)
```

### Optional: Seed images for FAISS index

```
data/known_defect_crops/
├── inclusion/
│   └── crop_001.jpg
└── <class_name>/
    └── ...
```

The folder name becomes the defect class label. The FAISS index is built automatically on first run or Factory Reset.

---

## Configuration Reference

| Variable | Default | Purpose |
|---|---|---|
| `YOLO_CONFIDENCE_THRESHOLD` | `0.30` | Min YOLO confidence to count a detection |
| `LLM_MODEL_ID` | `qwen/qwen3.8-27b` | Groq model for every text-LLM call (env-overridable) |
| `VLM_MODEL_ID` | `gemma-4-31b-it` | Google GenAI model for bbox annotation (env-overridable) |
| `VLM_IMAGE_CACHE` | `1` | Reuse VLM results per image (content + prompt + model); makes runs resumable and boxes stable |
| `USE_DYNAMIC_PROMPT` | `0` | Opt-in LLM-written VLM prompt (off for single-domain metallic runs) |
| `YOLO_MIN_DEPLOY_MAP50` | `0.0` | Trained models below this mAP50 are registered but **not** deployed |
| `REPLAY_MIN_CONF` / `REPLAY_MAX_IMAGES` | `0.5` / `150` | Known-class images replayed as pseudo-labels during fine-tuning, only for classes with fewer than `REPLAY_BELOW_BOXES` (10) human-labelled boxes |
| `FAISS_NOVELTY_THRESHOLD` | `0.35` | L2 distance above which a crop is flagged as novel |
| `HDBSCAN_MIN_CLUSTER_SIZE` | `4` | Min crops required to form a cluster |
| `HDBSCAN_MIN_SAMPLES` | `2` | HDBSCAN core-point density parameter |
| `STREAM_BATCH_SIZE` | `20` | Unknown images that start a discovery run from the stream (env-overridable) |
| `STREAM_MAX_WAIT_MINUTES` / `STREAM_MIN_BATCH` | `30` / `3` | A smaller batch starts after this wait, if at least this many images are queued (env-overridable) |
| `VLM_SLEEP_BETWEEN` | `4.5` | Minimum sleep (seconds) between Gemma VLM API calls |
| `VLM_MAX_RETRIES` | `5` | Max retry attempts per VLM call |
| `YOLO_TRAIN_EPOCHS` | `1` | Default training epochs (overridable via dashboard) |
| `FEATURE_DIM` | `384` | DINOv2 ViT-S/14 output feature dimension |

---

## Running the Project

The app is two services: the FastAPI backend (`src/api`) and the Next.js UI (`web/`). Run both for the full dashboard experience.

### 1. Start the API backend

```bash
uv run python main.py api
```

Serves on **http://localhost:8501** — REST under `/api/v2/*`, live updates over `/ws/stream`, interactive docs at `/docs`.

### 2. Start the Next.js dashboard

```bash
cd web
cp .env.local.example .env.local   # only needed if the API isn't on localhost:8501
npm install
npm run dev
```

Open → **http://localhost:3000**

### 3. Or run both with Docker Compose

```bash
docker compose up --build
```

Starts the API on `:8501` and the dashboard on `:3000`, wired together over the compose network.

### Run Pipeline Headlessly (full run)

```bash
uv run python main.py discover
```

### Image Stream (continuous intake)

Click **Start stream** on the Overview page, then copy images into `data/stream/inbox`, or feed them like a camera:

```bash
uv run python scripts/feed_stream.py path/to/images --interval 3
```

Each image is filtered by the deployed model as it arrives. Unknown ones queue up, and discovery starts by itself at `STREAM_BATCH_SIZE` images. The next batch waits until the new clusters have names. Named labels are kept permanently in `data/labels` and used by every fine-tune.

### Fast Demo / Cache Mode

```bash
uv run python main.py discover --use-cache
```

Reuses cached YOLO detections and VLM annotations from `data/vlm_cache.json`. The statistical ICC computation still runs in real-time (it uses embeddings already in memory — no API calls). Completes in **< 30 seconds**.

---

## Dashboard Guide

The dashboard (`web/`) is a Next.js app with five pages, all talking to the FastAPI backend over `/api/v2/*` and a shared `/ws/stream` WebSocket for live updates:

- **Overview** (`/`) — trigger discovery or LLM-advised retraining, watch the live pipeline log stream in, factory reset.
- **Clusters** (`/clusters`) — name clusters, merge them into each other, and move/drop individual crops (opens a per-cluster crop grid).
- **Models** (`/models`) — model version table with deploy/rollback actions, plus the full deployment history.
- **Inference** (`/inference`) — upload an image and compare the baseline vs. finetuned YOLO model side by side.
- **Runs** (`/runs`) — per-run, per-step latency and status, backed by the SQLite sync layer (`src/db/`) rather than re-parsing JSON on every request.

---

## Pipeline Deep-Dive

### 1. YOLO Inference (`yolo_inference.py`)
Runs `models/best.pt` on all input images. Detections matching known classes are skipped; the rest move forward as **unknown candidates**.

### 2. Crop Extraction (`crop_extraction.py`)
Saves candidate bounding boxes to `data/crops/` and records spatial metadata in `data/crop_to_source.json`.

### 3. Feature Extraction (`feature_extraction.py`)
Encodes each crop as a 384-dimensional L2-normalized vector using DINOv2 ViT-S/14.

### 4. FAISS Novelty Filter (`faiss_search.py`)
Compares embeddings against the indexed known-defect vectors. Crops closer than `FAISS_NOVELTY_THRESHOLD` are discarded as already-known, reducing unnecessary downstream processing.

### 5. HDBSCAN Clustering (`hdbscan_cluster.py`)
Groups the remaining novel crops using HDBSCAN, with an automated DBCV grid search to select the optimal `min_cluster_size` and `min_samples` per run. Produces named cluster folders and a fingerprint registry for run-to-run cluster identity tracking.

### 6. Dynamic VLM Prompting & Annotation (`dataset_context.py` + `vlm_annotation.py`)
- **Dynamic Prompting** (opt-in, `USE_DYNAMIC_PROMPT=1`; off by default for single-domain metallic runs): Groq (`qwen/qwen3.8-27b`) generates a domain-aware system prompt from the run context (novelty ratio, known classes, batch size). Falls back to a static default prompt if Groq is unavailable.
- **VLM Annotation**: Gemma (`gemma-4-31b-it`) receives individual crops and the system prompt, returning structured bounding box annotations and physical trait descriptions. The VLM performs **detection and annotation only** — it does not assign final defect names.
- **Rate-limit resilience**: 4.5 s sleep between calls; 503/overload errors trigger a linear-exponential backoff scaling up to 24 s across retries.

### 7. Statistical ICC Quality Scoring (`manifest_save.py`)
After clustering, the pipeline computes the Intraclass Correlation Coefficient (ICC) directly from the DINOv2 embeddings already in memory — **zero extra API calls**.

**Per-cluster cohesion** (mean cosine similarity of each crop to its cluster centroid):
```
cohesion_i = mean( embed_j · centroid_i )   for all crops j in cluster i
```

**Global one-way ANOVA ICC**:
```
ICC = (MS_between − MS_within) / (MS_between + (k₀ − 1) × MS_within)
```
where `k₀` is the unequal-group-size correction factor. This is the same ICC(1) formula from Shrout & Fleiss (1979), applied across the 384-dimensional embedding space.

Results and interpretation from the benchmark run:

| Metric | Value |
|---|---|
| Cluster 0 cohesion | 0.7811 |
| Cluster 1 cohesion | 0.8414 |
| Cluster 2 cohesion | 0.8936 |
| Cluster 3 cohesion | 0.8638 |
| Cluster 4 cohesion | 0.7336 |
| Cluster 5 cohesion | 0.8900 |
| Cluster 6 cohesion | 0.8077 |
| Mean cohesion | **0.8302** |
| Global ICC | **0.3294** |

All clusters show high cohesion (> 0.70), meaning the HDBSCAN groupings are visually consistent in DINOv2's feature space. The global ICC has increased to **0.3294**, representing clean cluster separation.

### 8. Dashboard Review & YOLO Dataset Generation
Users review clusters, name the defect classes, and optionally drop noisy crops. The system generates YOLO-format annotation files and queues retraining.

---

## Retraining & Model Versioning

1. **Fine-Tuning**: Trains YOLO on the expanded dataset including newly discovered defect classes.
2. **Registry Tracking**: Stores model versions in `models/registry.json` with metrics, class list, and timestamp.
3. **Deployment**: Promotes the new model to `models/best.pt` and rebuilds the FAISS index.
4. **Rollback**: Restores any previous checkpoint and realigns FAISS to that version's class set.

---

## Troubleshooting

### VLM Rate Limits (503 / High Demand)
The pipeline applies automatic backoff — up to 24 s for 503 errors. To bypass VLM entirely, run with `--use-cache`.

### FAISS Index Out of Sync
```bash
uv run python main.py setup-faiss
```
Or use **Factory Reset** in the dashboard.

### API Port In Use
```bash
netstat -ano | findstr :8501
uv run python main.py api
```

---
*DYN-EYE — Autonomous Anomaly Detection & Self-Learning Pipeline*


---

## Backend Behaviour Notes

- **Stable cluster identity.** Folder names (`cluster_000`) are renumbered every run. Each cluster instead gets a *fingerprint* (`data/clusters/cluster_registry.json`); naming a cluster in the dashboard stores the name on its fingerprint, so the same visual group is pre-labelled in later runs (one-to-one matching, cosine distance < `CLUSTER_MATCH_THRESHOLD`).
- **Fail-fast pipeline.** Discovery stops with a clear message when YOLO errors/finds no unknown images, the VLM mostly fails, or no crops/novel crops remain. Only one discovery run and one retraining run can execute at a time.
- **Safe retraining export.** Labels are rewritten (never appended) from de-duplicated boxes, a deterministic ~20% val split is created, and labelled images of the original classes (`data/external/original_classes`) go into every fine-tune so they are not forgotten. The model's own detections are replayed as pseudo-labels only for classes people have hardly labelled.
- **Deploy gate.** Training never overwrites the live `models/best.pt`; only the deploy step (after the `YOLO_MIN_DEPLOY_MAP50` check) does. The known-defect registry and FAISS index are updated only after a real deployment, and named crops are promoted into `data/known_defect_crops/` so the next run recognises them.
- **Autonomous loop state** lives in `data/orchestrator_state.json`; it only acts when named clusters or cluster sizes change.
- **Tests:** `uv run pytest` (pure-logic suite, no GPU or API keys needed).
