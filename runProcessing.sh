#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source src/environments/resources.sh

Rscript src/processing/0.cleanMethylation-script.R
Rscript src/processing/1.cleanExpression-script.R
./src/processing/runPooled.sh
