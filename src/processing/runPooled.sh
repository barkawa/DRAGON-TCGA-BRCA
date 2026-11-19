#!/bin/bash
set -euo pipefail

echo "[DRAGON] processing pooled data"
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
VECLIB_MAXIMUM_THREADS=2 NUMEXPR_NUM_THREADS=1 \
python src/processing/2.runDragon.py data/interim/gene_expression_processed.tsv data/interim/methylation_processed_npn.tsv Pooled5

