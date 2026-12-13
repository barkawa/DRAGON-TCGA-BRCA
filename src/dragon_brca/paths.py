"""Paths for Python data artifacts, relative to the repository root.

Under ``data/python/``, ``downloads/<dataset>/`` caches downloads for resumed
runs and ``parquet/<dataset>.parquet`` holds the converted dataset.
``interim/`` holds the analysis dataset, and ``processed/`` holds the fitted
networks and their metadata.

Each accessor creates the directory or the parent of the file it returns.
"""

from pathlib import Path

# The editable install keeps __file__ in src/dragon_brca/, two directories
# below the repository root.
REPO_ROOT = Path(__file__).resolve().parents[2]

# The untracked data directory may be a symlink.
PYTHON_DATA_DIR = REPO_ROOT / "data" / "python"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def downloads_dir(dataset: str) -> Path:
    """Directory for the temporary downloads of one dataset."""
    return _ensure_dir(PYTHON_DATA_DIR / "downloads" / dataset)


def parquet_dir() -> Path:
    """Directory with one Parquet file per downloaded dataset."""
    return _ensure_dir(PYTHON_DATA_DIR / "parquet")


def parquet_path(dataset: str) -> Path:
    """Path to a dataset's Parquet file."""
    return parquet_dir() / f"{dataset}.parquet"


def interim_dir() -> Path:
    """Directory for intermediate notebook outputs."""
    return _ensure_dir(PYTHON_DATA_DIR / "interim")


def processed_dir() -> Path:
    """Directory for final notebook outputs (networks and their metadata)."""
    return _ensure_dir(PYTHON_DATA_DIR / "processed")


def assay_dataset(project: str, assay: str) -> str:
    """Keep the original BRCA filenames and qualify other TCGA assays by project."""
    if not project.startswith("TCGA-") or not project[5:].isalnum():
        raise ValueError(f"Expected a TCGA project ID, got {project!r}")
    if project == "TCGA-BRCA":
        return assay
    return f"{project}_{assay}"
