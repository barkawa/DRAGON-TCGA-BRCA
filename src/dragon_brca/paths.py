"""Paths of all Python outputs, resolved from the repository root.

Everything the port writes goes under ``data/python/``, so the R outputs
elsewhere in ``data/`` are never touched:

    data/python/downloads/<dataset>/   temporary archives (a resume cache)
    data/python/parquet/<dataset>.parquet   one file per downloaded dataset
    data/python/interim/               notebook outputs (analysis dataset, ...)
    data/python/processed/             notebook outputs (DRAGON networks, ...)

The functions create the directory they return, so callers can write to it
right away.
"""

from pathlib import Path

# This file is src/dragon_brca/paths.py, so the repository root is two levels
# above its directory. uv installs the package in editable mode, so __file__
# points into the source tree, not into .venv.
REPO_ROOT = Path(__file__).resolve().parents[2]

# `data` is a local directory or a symlink (not versioned).
PYTHON_DATA_DIR = REPO_ROOT / "data" / "python"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def downloads_dir(dataset: str) -> Path:
    """Directory for the temporary downloads of one dataset."""
    return _ensure_dir(PYTHON_DATA_DIR / "downloads" / dataset)


def parquet_dir() -> Path:
    """Directory of the downloaded datasets, one parquet file each."""
    return _ensure_dir(PYTHON_DATA_DIR / "parquet")


def parquet_path(dataset: str) -> Path:
    """Path of the final parquet file of one dataset."""
    return parquet_dir() / f"{dataset}.parquet"


def interim_dir() -> Path:
    """Directory for intermediate notebook outputs."""
    return _ensure_dir(PYTHON_DATA_DIR / "interim")


def processed_dir() -> Path:
    """Directory for final notebook outputs (networks and their metadata)."""
    return _ensure_dir(PYTHON_DATA_DIR / "processed")
