# DRAGON TCGA BRCA Application

This repository presents an illustrative application of the DRAGON algorithm (https://arxiv.org/abs/2104.01690) to promoter methylation and gene expression in breast cancer data from TCGA. All of the data are downloaded directly from TCGA; running these scripts will require that you have approximately 20G of storage available. 

## How to reproduce the analysis

Clone this repository. To set up the Python and R tools you will need, install and activate the conda environment in `dragon_env.yml` and install R packages using `installPackages.R`. 

From the base directory in the repository, run the three shell scripts sequentially:

```
./runPreprocessing.sh
./runProcessing.sh
./runPostprocessing.sh
```

Reference: [![DOI](https://zenodo.org/badge/513280418.svg)](https://zenodo.org/badge/latestdoi/513280418)

## Workflow
In src/preprocessing, you will find the scripts used to pull TCGA data, to map methylation probes to TF promoter regions, and to merge phenotypic, methylation, and gene expression data.

In src/processing, you will find the scripts used to clean the promoter-level methylation values and the gene expression data along with the scripts to run DRAGON.

In src/postprocessing, you will find the scripts used to analyze the DRAGON results and make the tables and figures for these sections of the paper.

## A note about operating systems

This analysis was run on Linux. On other OS, there is sometimes a difference in GenomicDataCommons functionality: the attribute `file_name` of the GDC manifest may be `filename` (no underscore) and you will need to change this in the scripts.

## Running with the existing local downloads

The local `data` directory is a symlink to `../data`, the single
Btrfs-compressed data directory of the surrounding workspace. Its `external/`
subdirectory holds the downloaded STAR expression and SeSAMe methylation files,
which are shared with the exploration repository; `interim/` and `processed/`
hold this pipeline's outputs. Preprocessing checks the raw assay files against
their manifests and stops if a required file is missing or invalid. Cohort
metadata and annotations can still be fetched. Saved R manifests are reused
across preprocessing steps.

With the reference environment activated, run `./runReference.sh`. It checks
the required R and Python packages, runs preprocessing and network inference
in sequence, and writes `data/processed/Pooled5/paper_comparison.json`. Full
figure/pathway postprocessing is a separate `./runPostprocessing.sh` step after
the network comparison.

Every run script sources `src/environments/resources.sh`, which defines the
resource limits in one place:

- one numerical thread (BLAS, OpenMP, numexpr, data.table) per physical core
  of the machine the run happens on, counted with `lscpu`;
- a start check that stops if less than 1024 MiB is available;
- a 2048 MiB virtual address-space limit per process (override with
  `DRAGON_MAX_VMEM_MB`). This limit may reject an allocation even when
  physical RAM remains; it is a safety cap, not a measured requirement.

The local Conda environment lives under `.conda/dragon_env`. It uses R 4.2.0,
Python 3.9.0, and netZooPy 0.8.1. The `.conda/python-compat` directory supplies
netZooPy 0.8.1 and a Pillow wheel compatible with this machine. Run it with:

```bash
PATH="$PWD/.conda/dragon_env/bin:$PATH" \
PYTHONPATH="$PWD/.conda/python-compat" \
MPLCONFIGDIR="$PWD/.conda/matplotlib" \
./runReference.sh
```

`src/preprocessing/fetch_metadata.py` uses the current GDC `sex_at_birth`
field and writes the cohort manifests and barcode mapping. The other reference
inputs are the HM450 probe annotation, the Lambert TF list, and the packaged
TCGAbiolinks PanCancerAtlas subtype table. Metadata and these annotations
require network access on the first run.

### Fitting from Parquet

The fit accepts the two cleaned Parquet files from the
[Polars pipeline](../exploration/README.md#dragon-preprocessing). From the
reference repository root, install the optional reader into the existing
Python 3.9 environment and pass the two files directly.

```bash
export PATH="$PWD/.conda/dragon_env/bin:$PATH"
export PYTHONPATH="$PWD/.conda/python-compat"
export MPLCONFIGDIR="$PWD/.conda/matplotlib"
python -m pip install --no-deps --only-binary=:all: pyarrow==21.0.0

polars_run=data/interim/polars/REPLACE_WITH_RUN_DIRECTORY
python src/processing/2.runDragon.py \
  "$polars_run/gene_expression_processed.parquet" \
  "$polars_run/methylation_processed_npn.parquet" \
  Pooled5-polars
```

The positional arguments are expression, methylation, and the name of the
output directory under `data/processed/`. Use a unique output name for each fit.
The standard `runReference.sh` route still reads the R-generated TSV inputs.

The local runner corrects the reversed layer dimensions in the original
p-value call: methylation comes first in the partial correlation matrix, so
`p1` must count methylation variables. To investigate the published script's
behavior, set `DRAGON_LEGACY_PVALUE_ORDER=1`; the choice is recorded in
`run_metadata.json`. Keep corrected and legacy outputs separately.

See [the execution status](reports/reproduction/status.md) for the current
environment, missing inputs, and paper comparison targets.




### Runtime scaling

`./runScalingBenchmark.sh` (same environment) times the DRAGON fit, meaning the
penalty estimation plus the partial correlation and without p-values, for 13
real and 11 synthetic variable counts, up to p = 11,472. The largest sizes need
about 5 GB of RAM, so run it on a machine with enough free memory and a raised
cap: `DRAGON_MAX_VMEM_MB=8192 ./runScalingBenchmark.sh`. It then fits a runtime
curve and writes
`reports/complexity/dragon_scaling.{png,pdf}`, the timings table, and the log.
[`dragon_scaling.txt`](reports/complexity/dragon_scaling.txt) describes the
chart and the result: O(p³) for a fixed number of samples.
