#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source src/environments/resources.sh

mkdir -p data/interim data/processed
python src/preprocessing/fetch_metadata.py
Rscript src/preprocessing/0.downloadMethylation.R
Rscript src/preprocessing/1.downloadGeneExpression.R
Rscript src/preprocessing/2.mapProbes.R
Rscript src/preprocessing/3.calculateMeanMethylation-script.R
Rscript src/preprocessing/4.calculateGeneExpression.R
Rscript src/preprocessing/6.getSubtypes.R
Rscript src/preprocessing/7.makeAnalysisDataset.R
