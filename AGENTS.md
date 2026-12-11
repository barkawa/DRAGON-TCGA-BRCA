# DRAGON TCGA-BRCA Python port

Port the TCGA-BRCA promoter methylation and gene expression analysis to Python
and reduce runtime. Use the original R pipeline for intent, names, and
constants. Reimplement the main steps with Python interfaces and formats.

## Data and code conventions

- Keep R outputs under `data/` read-only. Use `dragon_brca.paths` for Python
  data artifacts under `data/python/`. Write analysis figures to
  `reports/figures/python/`.
- Write one zstd-compressed Parquet file per downloaded dataset. Keep assay
  tables in long format and store measured values as float64. Scan large
  tables lazily and filter early.
- Keep completed GDC batch archives for resuming downloads. Validate size,
  MD5, and the complete archive member set before parsing the data. Remove the
  archives once the Parquet file is written.
- Call `dragon_brca.resources.set_thread_limits()` before importing NumPy,
  SciPy, Polars, or PyArrow. It sets one thread per physical core.
- Use straightforward control flow and handle expected failures.

## Notebook edits

Introduce each step with a short Markdown cell explaining what it does and
why. Edit `notebooks/pipeline.py` as the source for `notebooks/pipeline.ipynb`.
You can run its `# %%` cells in the Zed REPL.

From the repository root, update the notebook and check that the diff between
the two representations is empty.

```bash
uv run jupytext --update --to notebook notebooks/pipeline.py
uv run jupytext --diff notebooks/pipeline.py notebooks/pipeline.ipynb
```

Include both files in the same change. For other notebook pairs, explicitly
synchronize from the file you edited and check the pair the same way. If the
Jupyter signature database is read-only, set `JUPYTER_DATA_DIR` to a writable
temporary directory for the update.

## Setup and verification

Run commands from the repository root. Set up the port's Python 3.12 environment
with `uv sync`. See [pyproject.toml](pyproject.toml) for dependency pins. The
original pipeline uses a separate Conda environment.

Run `uv run pytest` for changes to Python code behavior.

Use the commands below when a change needs end-to-end verification. Run full
downloads and notebook runs one at a time. The notebook command saves executed
outputs in place.

```bash
uv run python -m dragon_brca.download all
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/pipeline.ipynb
```

Compare with R output once, after fitting the pooled network. Use
`data/processed/Pooled5/` as the reference and report differences as descriptive
results.

Run a limited download smoke test only in a checkout with its own disposable
`data/` directory. The command writes the standard `methylation.parquet` under
`data/python/parquet/`. A full download in that checkout skips methylation
while that file exists.

```bash
uv run python -m dragon_brca.download methylation --connections 16 --limit 8
```

## Repository map

- `src/dragon_brca/` contains the Python downloaders, GDC client, and model.
- `notebooks/` contains the pooled pipeline, same-gene edge analysis, and
  PAM50 subtype networks as Jupytext pairs. `tests/` contains synthetic tests.
- `src/preprocessing/`, `src/processing/`, and `src/postprocessing/` contain
  the original pipeline. See [README.md](README.md) for its workflow.

The local `PLAN.md`, when available, records port milestones and detailed checks.
