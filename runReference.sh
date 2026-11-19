#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

# Threads and memory limits are defined once in resources.sh.
source src/environments/resources.sh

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
