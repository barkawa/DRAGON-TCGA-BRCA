# Agent instructions: DRAGON TCGA-BRCA, Python port

## What this repository is

An application of DRAGON (Determining Regulatory Associations using Graphical
models on multi-Omic Networks) to TCGA-BRCA promoter methylation and gene
expression. DRAGON is a Gaussian graphical model that estimates partial
correlations within and between omics layers, with a separate shrinkage penalty
per layer. The original analysis is by the paper's authors
(`katehoffshutta/DRAGON-TCGA-BRCA`).

The original pipeline is a chain of R scripts (plus one Python script for the
DRAGON fit), run in this order:

- `src/preprocessing/`: download methylation, expression, clinical data and
  subtypes from the GDC; map probes to TF promoters; build the analysis dataset.
- `src/processing/`: clean both layers and fit DRAGON.
- `src/postprocessing/`: figures, tables, enrichment and community analyses.

## Goal of the `python-port` branch

Port the pipeline to Python step by step and make it faster.

- The R code is a reference for **intent, names and constants** only. The
  Python code is a simple reimplementation of the main steps, not a
  line-by-line port.
- The Python parts do not stay compatible with the R stages that remain, and
  they do not need to reproduce R outputs byte for byte.
- There are no per-step comparisons with R outputs. The only comparison is at
  the end: how our DRAGON network differs from the reference network in
  `data/processed/Pooled5/`. It reports the differences; it sets no tolerances.

## Roadmap

1. **A1, downloaders.** One downloader per external dataset (methylation,
   expression, clinical, probe annotation, TF names, subtypes). Each ends in
   one parquet file. GDC files are fetched as gzipped batch archives over many
   parallel connections; a completed batch is kept as a resume cache, then
   validated (size, MD5, complete member set), parsed, and deleted once the
   parquet is written.
2. **A2, preprocessing** and **B, processing**, in one notebook,
   `notebooks/pipeline.ipynb`: cohort selection, probe-to-promoter mapping,
   mean methylation and expression per TF, the analysis dataset, cleaning of
   both layers, the DRAGON fit, and the comparison with the reference network.
3. **C, analysis notebooks**: same-gene edges (TF expression vs. methylation of
   its own promoter) and networks per PAM50 subtype.
4. Later: the remaining R postprocessing.

## Layout and conventions

The intended layout (parts appear as the steps above are done):

```
pyproject.toml, uv.lock   uv project, Python 3.12
src/dragon_brca/          the package
  paths.py                data/python/... paths, resolved from the repo root
  resources.py            thread limits from the number of physical cores
  http.py, gdc.py         plain downloads; GDC API queries and batch archives
  model.py                clean_methylation, clean_expression, fit_dragon, p-values
  download/               one module per dataset, CLI in __main__.py
tests/                    small synthetic tests
notebooks/                Jupytext pairs: <name>.ipynb + <name>.py (percent format)
```

- **Environment.** A uv project at the repo root, separate from the Conda
  environment of the R pipeline. Python is pinned to 3.12 because netZooPy
  (used for the DRAGON fit; only the p-values are computed in `model.py`)
  requires `numpy<2`. PyTorch comes from the CPU-only index, and
  `setuptools<81` keeps `pkg_resources` available for netZooPy.
- **Data.** `data/` is a local directory or symlink and is not versioned. All
  Python output goes under `data/python/`: `downloads/` (temporary archives),
  `parquet/` (downloaded datasets), `interim/` and `processed/` (notebook
  outputs). R outputs elsewhere in `data/` are read-only for the port.
- **Formats.** Parquet with zstd compression, long (tidy) layout for the assay
  tables, float64 for measured values (beta, TPM, FPKM).
- **Threads.** Numerical libraries use one thread per physical core, counted
  with `lscpu --parse=Core,Socket`. `dragon_brca.resources` sets the limits;
  notebooks import it before NumPy and Polars.
- **Memory.** The memory cap in `src/environments/resources.sh` belongs to the
  R pipeline and does not apply to the port. Large tables are still scanned
  lazily and filtered early.
- **Notebooks.** Each step is a short markdown cell (what and why) followed by
  its code. Jupytext pairing is not automatic; sync explicitly after editing
  either file.
- **Style.** Readable over concise, simple over robust. The code should be easy
  to learn from.

## Commands

Run from the repository root.

```bash
uv sync                                                # create .venv
uv run pytest                                          # tests
uv run python -m dragon_brca.download all              # or one dataset:
uv run python -m dragon_brca.download methylation --connections 16 --limit 8
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/pipeline.ipynb
uv run jupytext --to py:percent notebooks/pipeline.ipynb            # .ipynb -> .py
uv run jupytext --update --to notebook notebooks/pipeline.py        # .py -> .ipynb
```

Run heavy jobs (full downloads, notebook runs) one at a time.
