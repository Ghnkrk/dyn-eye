"""
Shared I/O helper utilities.
"""
import json
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_json(path: str | Path) -> dict | list:
    """Load and parse a JSON file."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(data: dict | list, path: str | Path) -> None:
    """Save data as pretty-printed JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def list_images(directory: str | Path) -> list[Path]:
    """List all image files in a directory (non-recursive)."""
    d = Path(directory)
    if not d.is_dir():
        return []
    return sorted(
        f for f in d.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )


# Top-level project folders a stored path can be re-anchored on.
_PATH_ANCHORS = ("data", "models", "logs", "runs", "Dataset")


def resolve_project_path(stored: str | Path | None) -> str:
    """
    Map a path saved by another machine or container onto this project.

    Registries, crop maps and caches store absolute paths, which differ between
    the Windows checkout (C:\...\dyn-eye\models\...) and the container
    (/app/models/...). A stored path that does not exist here is re-anchored at
    its last top-level project folder (data/, models/, logs/, runs/, Dataset/)
    under the current PROJECT_ROOT. Paths that already exist, or that contain
    no anchor, are returned unchanged.
    """
    if not stored:
        return "" if stored is None else str(stored)
    from pathlib import PurePosixPath, PureWindowsPath

    import config as cfg

    s = str(stored)
    if Path(s).exists():
        return s
    windows_style = "\\" in s or (len(s) > 1 and s[1] == ":")
    parts = (PureWindowsPath(s) if windows_style else PurePosixPath(s)).parts
    fallback = None
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] in _PATH_ANCHORS:
            candidate = Path(cfg.PROJECT_ROOT, *parts[i:])
            if candidate.exists():
                return str(candidate)
            fallback = fallback or str(candidate)
    return fallback or s
