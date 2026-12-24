"""
Test fixtures: tests never read or write the real data/, models/, logs/ or runs/.

Two layers. On import, before any project module can copy a path, every path in
config is moved to a temporary folder. The `sandbox` fixture then gives each test
its own empty set of folders.
"""
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config as cfg  # noqa: E402

_session_dir = tempfile.TemporaryDirectory(prefix="dyneye_tests_", ignore_cleanup_errors=True)
SESSION = Path(_session_dir.name)


def project_paths() -> dict[str, Path]:
    """Every path setting that points into the project, by name."""
    return {name: value for name, value in vars(cfg).items()
            if isinstance(value, Path) and name != "PROJECT_ROOT" and value.is_relative_to(cfg.PROJECT_ROOT)}


# Where each setting lives in the project, e.g. MODELS_DIR -> models
RELATIVE = {name: path.relative_to(cfg.PROJECT_ROOT) for name, path in project_paths().items()}
for _name, _relative in RELATIVE.items():
    setattr(cfg, _name, SESSION / _relative)
    (SESSION / _relative if _name.endswith("_DIR") else (SESSION / _relative).parent).mkdir(parents=True, exist_ok=True)
cfg.DATABASE_URL = f"sqlite:///{cfg.DATABASE_PATH}"
cfg.MLFLOW_TRACKING_URI = (SESSION / "data" / "mlruns").as_uri()

from src.db import models  # noqa: E402, F401  (defines the tables)
from src.db.session import engine, init_db  # noqa: E402
from src.features import known_defects_registry  # noqa: E402

init_db()


def pytest_unconfigure(config):
    engine.dispose()  # Windows can't delete the folder while the database is open


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Redirect every path the backend reads/writes into tmp_path."""
    paths = {name: tmp_path.joinpath(*(rel.parts[1:] if rel.parts[0] == "data" else rel.parts))
             for name, rel in RELATIVE.items()}
    paths |= {
        "YOLO_DATASET_DIR": tmp_path / "yolo",
        "KNOWN_DEFECTS_DIR": tmp_path / "known_crops",
    }
    for name, p in paths.items():
        monkeypatch.setattr(cfg, name, p)
        if name.endswith("_DIR"):
            p.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(known_defects_registry, "REGISTRY_FILE", tmp_path / "known_defects.json")
    return cfg
