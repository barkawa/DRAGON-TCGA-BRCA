#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

# Sequential stages and a conservative per-process address-space limit.
# A limit failure stops the run; do not automatically retry with more memory.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
max_mb=${DRAGON_MAX_VMEM_MB:-2048}
[[ "$max_mb" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid DRAGON_MAX_VMEM_MB'; exit 1; }
available_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
if (( available_kb < (max_mb + 768) * 1024 )); then
  echo "Stopping: insufficient available memory for a ${max_mb} MiB process limit plus 768 MiB reserve."
  exit 1
fi
ulimit -v "$((max_mb * 1024))"

missing=0
Rscript --vanilla -e '
  p <- c("data.table", "dplyr", "stringr", "magrittr", "huge")
  absent <- p[!vapply(p, requireNamespace, logical(1), quietly=TRUE)]
  if (length(absent)) stop("Missing R packages: ", paste(absent, collapse=", "))
' || missing=1
python -c 'import netZooPy.dragon, pandas' || missing=1
if (( missing )); then
  echo 'Stopping before downloads: activate dragon_env and install the dependencies described in README.md.'
  exit 1
fi

mkdir -p data/interim data/processed reports/figures reports/tables
./runPreprocessing.sh
./runProcessing.sh
python src/reproduction/compare_network.py data/processed/Pooled5
