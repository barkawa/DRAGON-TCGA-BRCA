"""Command line: ``python -m dragon_brca.download <dataset> [--connections N] [--limit N]``.

Examples::

    uv run python -m dragon_brca.download all
    uv run python -m dragon_brca.download methylation --connections 16 --limit 8

Every dataset is skipped if its parquet file already exists. To download a
dataset again, delete ``data/python/parquet/<dataset>.parquet`` first.
An interrupted GDC download (Ctrl-C, network error) resumes when the same
command is run again.
"""

import argparse
import time

# The thread limits must be set before NumPy/PyArrow are loaded, and the
# dataset modules import PyArrow. So we set them here, before those imports.
from dragon_brca.resources import set_thread_limits

set_thread_limits()

from dragon_brca import gdc
from dragon_brca.download import (
    clinical,
    expression,
    methylation,
    probe_annotation,
    subtypes,
    tf_names,
)

# The GDC file datasets take --connections and --limit.
GDC_DATASETS = {
    "methylation": methylation.download,
    "expression": expression.download,
}

# The small datasets take no options. They come first in "all", because they
# take seconds, while the GDC datasets take minutes.
SMALL_DATASETS = {
    "clinical": clinical.download,
    "probe_annotation": probe_annotation.download,
    "tf_names": tf_names.download,
    "subtypes": subtypes.download,
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m dragon_brca.download",
        description="Download external datasets into data/python/parquet/<dataset>.parquet.",
    )
    parser.add_argument(
        "dataset",
        choices=["all", *SMALL_DATASETS, *GDC_DATASETS],
        help="dataset to download, or 'all'",
    )
    parser.add_argument(
        "--connections",
        type=int,
        default=gdc.DEFAULT_CONNECTIONS,
        help=f"parallel downloads for the GDC datasets (default {gdc.DEFAULT_CONNECTIONS})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="GDC datasets only: take just the first N files (by file_id), for testing",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if arguments.dataset == "all":
        names = [*SMALL_DATASETS, *GDC_DATASETS]
    else:
        names = [arguments.dataset]

    for name in names:
        print(f"== {name}")
        start = time.perf_counter()
        if name in GDC_DATASETS:
            GDC_DATASETS[name](connections=arguments.connections, limit=arguments.limit)
        else:
            SMALL_DATASETS[name]()
        print(f"== {name} done in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
