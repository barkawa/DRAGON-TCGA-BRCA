# Plan: Python port, step 0 (AGENTS.md), A1 (downloaders → parquet),
# A2 (preprocessing notebook) and B (processing in the same notebook)

## Context

The reference pipeline in `DRAGON-TCGA-BRCA` is a chain of R scripts. They are slow
(serial `gdcdata()` downloads, row-by-row probe mapping) and hard to change. The
long-term goal is to move the whole pipeline to Python, one part at a time, and make
it faster. The R scripts serve only as a source of intent, names and constants. The
Python parts are **not** kept compatible with the R parts that are still left.

This plan covers:
1. a new branch off `upstream/master`, with an `AGENTS.md` that states this goal;
2. step **A1**: Python downloaders for every external dataset. Each one ends in **one
   compressed parquet per dataset**. The downloads run in parallel and resume after an
   interruption; afterwards the archives are validated and parsed into parquet;
3. step **A2**: one Jupyter notebook that reads those parquet files and reimplements
   the main preprocessing steps (probe mapping to the analysis dataset);
4. step **B**: the processing stage (cleaning both layers and the DRAGON fit) in the
   same notebook, with a final report of how our network differs from the reference;
5. step **C**: two analysis notebooks: same-gene edges and networks per subtype.

Decisions already made with the user:
- **Long (tidy) layout** for methylation and expression.
- **Delete** the GDC archives once a dataset's parquet is written. They are only a
  resume cache.
- All Python output goes under **`data/python/`**: `downloads/` for the temporary
  archives and files, `parquet/` for the results. Later stages will add
  `data/python/interim/` and other folders as needed. R outputs are left alone.
- **float64** for measured values (beta, TPM, FPKM), so no precision is lost.

## What I measured against the live GDC API (release 46.0)

- `GET /data/<id>` ignores `Accept-Encoding` and sends plain text. It supports
  `Range` (206 responses) and sends `Content-MD5`.
- `POST /data {"ids":[…]}` returns a streamed **tar.gz** made at maximum compression.
  The archive holds `<file_id>/<file_name>` for each file plus a `MANIFEST.txt`. It is
  chunked, so it has no length and cannot be resumed with `Range`. `?tarfile` returns
  an uncompressed tar.
- Wire size: methylation 39 MB raw → 15.5 MB gz (2.5×); expression 8.5 MB → 2.2 MB
  (3.9×).
- Each connection gets roughly 2.5–2.7 MB/s of raw data, gz or plain, so the limit
  seems to be per connection. 6 parallel plain downloads and 3 parallel gz batches
  took the same wall time (~10 s), but the gz batches moved 2.5× fewer bytes.
  (Measured on the laptop over Wi-Fi, where ~8 MB/s total was the link limit.)
- Re-measured on archpc (gigabit Ethernet): the per-connection limit is on GDC's side
  and also holds here (1.8–3.2 MB/s raw per connection, gz or plain). Total
  throughput grows almost linearly with connections: 8 → 17.7 MB/s, 32 → 56 MB/s,
  no errors. The link (~117 MB/s) is not the bottleneck here, so gz saves bytes but
  not time; the number of connections decides the wall time.
  → **Use gz batches over many parallel connections** (default 16, tested up to 32).
  Decided with the user: gz batches, so runs on the laptop stay fast too.
- `cases.demographic.gender` no longer exists (the R filter now matches 0 files). It
  was replaced by `cases.demographic.sex_at_birth`. Filtering only by 450K platform
  and SeSAMe gives 2685 files, so `data_type = "Methylation Beta Value"` is required.
  Expression: `analysis.workflow_type = "STAR - Counts"` gives 1231 files across all
  sexes and 1217 for female.

## Step 0: branch and AGENTS.md

- `git switch -c python-port upstream/master`. HEAD is already detached there.
- `.gitignore`: `.venv/`, `__pycache__/`, `data` (the symlink), `*.part`.
- `data -> ../data` symlink: upstream has none, master has one. Add it here as well,
  so paths stay `data/python/...`.
- **`AGENTS.md`** at the repo root. The repo is public, so it contains no personal or
  machine details:
  - what the repo is (the DRAGON application to TCGA-BRCA, upstream authors, the
    layout of the R stages `src/{pre,,post}processing`);
  - the goal: port the pipeline to Python step by step and make it faster. The R
    code is a reference for intent, names and constants only. No compatibility with
    the remaining R stages, and no need to reproduce R outputs byte for byte;
  - the roadmap: A1 downloaders → parquet; A2 preprocessing (probe mapping, mean
    methylation, expression, analysis dataset) and B processing (cleaning, DRAGON
    fit) in one notebook, `notebooks/pipeline.ipynb`; C analysis notebooks (same-gene
    edges, subtype networks); the remaining R postprocessing later;
  - layout and conventions: the uv project, the `src/dragon_brca/` package, everything
    under `data/python/`, long-format parquet (zstd, float64 for measured values), and thread limits set
    from the number of physical cores;
  - commands (`uv sync`, `uv run python -m dragon_brca.download …`, `uv run pytest`).

## Step A1: downloaders

### Environment
A uv project at the repo root, `pyproject.toml`, **Python 3.12** (`requires-python =
"==3.12.*"`; 3.12.14 is installed through uv). The version is set by netZooPy, which
B uses for the DRAGON fit: netZooPy 0.11.0 requires `numpy<2`, and NumPy 1.26 has
wheels only up to Python 3.12.
Dependencies: `httpx` (HTTP client shared across threads), `pyarrow` (CSV parsing and
the ParquetWriter), `rdata` (reads `.rda`), `tqdm`; for A2/B also `polars`, `numpy`,
`scipy`, `matplotlib` (charts in C), `jupyterlab`, `jupytext`, and `netzoopy` with two
additions:
- `torch` from the PyTorch CPU index (`[tool.uv.sources]` plus an explicit
  `[[tool.uv.index]]`). `import netZooPy` imports torch for another of its methods;
  the CPU wheel avoids several GB of CUDA libraries.
- `setuptools<81`, because netZooPy still imports `pkg_resources`.

Checked on archpc: with these pins, `uv sync` gives a 1.6 GB environment, and a small
DRAGON fit (`estimate_penalty_parameters_dragon`, `get_partial_correlation_dragon`,
`estimate_p_values_dragon`) runs. Dev dependency: `pytest`. Kept separate from
`.conda/dragon_env` and from `exploration/`.

### Package layout (`src/dragon_brca/`)
```
paths.py            data/python/{downloads,parquet}, resolved from the repo root
resources.py        physical cores via `lscpu --parse=Core,Socket`; sets pyarrow's CPU count
model.py            clean_methylation, clean_expression, fit_dragon (B and C2, see step C)
http.py             download_file(url, dest): .part file, atomic rename (no partial resume)
gdc.py              GDC API: query_files(), batched archive download, archive reading
download/
  __main__.py       CLI: python -m dragon_brca.download {all,methylation,expression,
                    clinical,probe_annotation,tf_names,subtypes} [--connections N] [--limit N]
  methylation.py    filters, parser, schema
  expression.py     filters, parser, schema
  clinical.py       /cases query → one row per case
  probe_annotation.py  HM450 hg38 GENCODE v36 manifest
  tf_names.py       Lambert 2018 TF list
  subtypes.py       PanCancerAtlas subtypes from TCGAbiolinks sysdata.rda
tests/              small synthetic tests (see Verification)
```

### GDC file datasets (methylation, expression): how the pipeline works

1. **Query** `POST /files` with JSON filters, paging through with `size`/`from`. The
   filters are project `TCGA-BRCA`, `access=open`, `state=released`, plus
   - methylation: `data_type="Methylation Beta Value"`,
     `platform="Illumina Human Methylation 450"`,
     `analysis.workflow_type="SeSAMe Methylation Beta Estimation"`;
   - expression: `data_type="Gene Expression Quantification"`,
     `analysis.workflow_type="STAR - Counts"`.

   No sex filter at download time. That costs about 1% more data, keeps the raw
   dataset complete, and `sex_at_birth` becomes a column for later steps. Requested
   fields: `file_id, file_name, file_size, md5sum, cases.case_id, cases.submitter_id,
   cases.demographic.sex_at_birth, cases.samples.submitter_id,
   cases.samples.sample_type, associated_entities.entity_submitter_id` (the aliquot).
   The result is a small per-file metadata table.
2. **Batch** the files, sorted by file_id, into groups of about 50 MB raw (around 4
   methylation or 12 expression files). The size is a constant and gets tuned once
   in a benchmark.
3. **Download** (phase 1): a `ThreadPoolExecutor` with N connections (default 16, set
   with `--connections`) sends `POST /data` for each batch. The archive is streamed to
   `downloads/<dataset>/batch-<k>.tar.gz.part` and renamed when complete. Batches whose
   `.tar.gz` already exists are skipped. That is the **resume** mechanism: after an
   interruption, at most one batch per connection is downloaded again. Partial
   files are never resumed: a leftover `.part` is deleted and its batch downloaded
   from the start.
4. **Parse and write** (phase 2, after all downloads): the archives are read one after
   another (`tarfile.open(mode="r|gz")`). For each member, size and **MD5** are checked
   against the metadata, and the set of members must be complete. The bytes are
   parsed with `pyarrow.csv.read_csv`, the per-file metadata columns are attached, and
   the table is appended to one `pyarrow.parquet.ParquetWriter` (zstd, pyarrow's
   default encodings) writing `parquet/<dataset>.parquet.part`. A bad archive is
   deleted and the run stops with an error; the next run downloads that batch again.
   At the end the file is renamed to `<dataset>.parquet` and the archives are
   deleted. A re-run with the parquet present does nothing.
5. Parquet key-value metadata records the GDC data release and the download date.

**Schemas** (long format; strings dictionary-encoded, so the repeated metadata costs
almost nothing):
- `methylation.parquet`: `file_id, case_id, case_submitter_id, sample_submitter_id,
  sample_type, aliquot_submitter_id, sex_at_birth, probe_id, beta: float64`.
  About 430M rows. float64 because the SeSAMe files give betas with 15 significant
  digits (float32 keeps about 7).
- `expression.parquet`: same metadata, plus `gene_id, gene_name, gene_type,
  unstranded, stranded_first, stranded_second: int32, tpm_unstranded,
  fpkm_unstranded, fpkm_uq_unstranded: float64`. The four `N_*` STAR counter rows are
  kept, with null gene name and type, because later steps can use them as QC.

### Small datasets
- **clinical.parquet**: `POST /cases`, filter project `TCGA-BRCA`,
  `expand=demographic`, paged. One row per case: `case_id`, `submitter_id` and the
  flat `demographic` fields (`sex_at_birth`, `race`, `ethnicity`, `vital_status`, …).
  A2/B do not need it (`sex_at_birth` is already in the assay tables); it is kept
  for postprocessing.
- **probe_annotation.parquet**: `download_file` fetches the gz
  from `zhouserver.research.chop.edu/InfiniumAnnotation/20210615/HM450/...gencode.v36.tsv.gz`
  (17.7 MB, checked as reachable). The GitHub `zhou-lab/InfiniumAnnotationV1` copy is
  the fallback. Parsed with pyarrow. The `;`-separated columns (`genesUniq,
  geneNames, transcriptTypes, transcriptIDs, distToTSS`) become list columns
  (`distToTSS` → `list<int32>`), ready for the nearest-TSS mapping in A2.
- **tf_names.parquet**: `humantfs.ccbr.utoronto.ca/download/v_1.01/TF_names_v_1.01.txt`
  (checked as reachable). You did not list it, but steps 3 and 4 need it and it is
  tiny.
- **subtypes.parquet**: TCGAbiolinks `R/sysdata.rda` at the commit `f43e902d…` that
  `exploration/tools/get_brca_subtypes.R` already pins. Read with `rdata`, object
  `pancan2018`, all columns, filtered to `cancer.type == "BRCA"`. Derived columns
  such as `shortID` are left for later steps.

## Steps A2 and B: one notebook, from parquet to the DRAGON network

A reimplementation of the main steps, not an exact port. The R scripts on `master`
(`git show master:src/...`) show which steps exist; the notebook does each one in the
simplest reasonable way. There are no per-step comparisons with the R outputs. The
only comparison is at the end: how our network differs from the reference network.

### Notebook
`notebooks/pipeline.ipynb`, paired with `notebooks/pipeline.py` (Jupytext percent
format, synced explicitly as in `exploration/`). Each step is a short markdown cell
(what and why) and its code. The notebook imports `dragon_brca.paths`,
`dragon_brca.resources` (thread limits before NumPy and Polars are imported) and,
for B, `dragon_brca.model` (see step C).
It reads `data/python/parquet/*.parquet` and writes to `data/python/interim/` and
`data/python/processed/`.

### Step A2: preprocessing
1. **Cohort.** Female (`sex_at_birth`) primary tumors (`sample_type == "Primary
   Tumor"`) that have both methylation and expression. Both filters use columns that
   are already in the assay tables. If a sample has several aliquots in one layer,
   keep one, chosen by a simple fixed rule (for example, the smallest `file_id`).
2. **Probe → promoter gene.** A probe belongs to a gene's promoter if it lies up to
   1,500 bp upstream of the gene's TSS (`-1500 < distToTSS < 0`). If several genes
   qualify, take the one with the closest TSS. Uses the list columns of
   `probe_annotation.parquet`.
3. **Mean methylation per TF.** TFs are the Lambert TF list. Per sample and TF, the
   mean beta over the TF's promoter probes. The 430M-row table is scanned lazily and
   filtered to TF probes and cohort files first.
4. **TF expression.** TPM per sample and TF gene. If a gene name has several
   Ensembl IDs, their TPMs are summed.
5. **Analysis dataset.** One wide table, one row per sample: the identifiers, the
   PAM50 subtype (left join, kept for postprocessing, not a filter), and the
   methylation and expression features. Written to
   `data/python/interim/analysis_dataset.parquet`.

### Step B: processing
1. **Clean methylation.** Drop TFs with more than 20% missing values, mean-impute,
   then apply the nonparanormal transform (normal scores of the ranks) and
   standardize.
2. **Clean expression.** Keep TFs with TPM > 1 in more than 20% of samples, take
   `log(x + 1)`, and standardize.
3. **DRAGON fit** with netZooPy, as in `2.runDragon.py`:
   `estimate_penalty_parameters_dragon(meth, expr)`, then
   `get_partial_correlation_dragon(meth, expr, lambdas)`, then
   `estimate_p_values_dragon(r, n, p1, p2, lambdas)`. Methylation is the first layer
   everywhere, so `p1` is the number of methylation features (the reference script
   had the two swapped in the p-value call; `master` fixed it). Each call is timed.
   Outputs: partial correlations, raw and adjusted p-values (parquet), plus
   `run_metadata.json` (n, p1, p2, λ, timings, netZooPy version).
   The reference ran netZooPy 0.8.1. I compared its `dragon.py` with 0.11.0's: the
   formulas are identical; 0.11.0 only adds input checks (zero variance, a singular
   covariance) and a Monte Carlo p-value variant that we don't use.
4. **Comparison with the reference.** Against `data/processed/Pooled5` (from
   `master`, netZooPy 0.8.1). The notebook reports the differences only; it sets no
   tolerances and does not try to make them small:
   - samples and features: shared, only ours, only reference;
   - λ for both layers;
   - partial correlations on the shared variables: correlation and the largest
     differences;
   - edges at FDR < 0.005 (all) and at FDR < 0.05 (cross-layer): shared, only ours,
     only reference.

### Running it
On archpc, after A1:
`uv run jupyter nbconvert --to notebook --execute --inplace notebooks/pipeline.ipynb`.
The last cell prints the time per step and the kernel's peak RSS.

## Step C: analysis notebooks

Two separate notebooks in `notebooks/`, each paired with a Jupytext `.py` file like
`pipeline`. They read only what A2/B wrote to `data/python/` and write their figures
to `reports/figures/python/`.

**Shared code.** C2 refits DRAGON, so cleaning and fitting must not live only inside
`pipeline.ipynb`. Three small functions move to `src/dragon_brca/model.py`:
`clean_methylation`, `clean_expression` and `fit_dragon`, which wraps the three
netZooPy calls and returns r, p, adjusted p and λ. `pipeline.ipynb` (B1–B3) calls
them too, so both notebooks use the same steps.

### C1: same-gene edges (`notebooks/same_gene_edges.ipynb`)
Question: is a TF's expression negatively partially correlated with the methylation of
its own promoter, as expected from biology (promoter methylation silences
transcription)?
- From the pooled network, take the cross-layer pairs `<GENE>_methylation` ↔
  `<GENE>_expr` for every gene in both layers (~1,280).
- **Chart:** a histogram of their partial correlations, with a vertical line at 0.
  Pairs significant at FDR < 0.05 are drawn in a separate colour, so the chart shows
  both all pairs and the edges.
- Next to it, the same histogram for all other cross-layer pairs (different genes),
  as the background to compare with.
- Printed below: the number of significant same-gene edges that are negative and
  positive, and the median r of both groups. For comparison, the paper reports
  307 negative and 26 positive.

### C2: networks per subtype (`notebooks/subtype_networks.ipynb`)
Question: how do the networks of the PAM50 subtypes differ?
- Split the analysis dataset by subtype. In the reference cohort the groups are LumA
  414, LumB 141, Basal 135, Her2 46 and Normal 34 samples.
- For each subtype: clean the data within the subtype, using the pooled feature set
  so the networks share their nodes. Drop features that are constant in that
  subtype. Then `fit_dragon` (about 100 s each). Store each network under
  `data/python/processed/subtypes/<subtype>/`.
- **Sample size matters.** The number of significant edges grows with n, so raw edge
  counts mostly measure group size. Two things keep the comparison fair:
  1. All subtypes are also fitted on random subsamples of the same size, the size of
     the smallest group that fits (e.g. 34, or 46 if Normal fails). This is
     repeated a few times with fixed seeds.
  2. The comparison focuses on partial correlations, which depend less on n than
     p-values do.
- netZooPy's κ estimate can fail for very small n (`Unable to optimize kappa`). If
  that happens for Normal or Her2, the notebook reports it and leaves that subtype
  out.
- **What is compared:**
  - λ per subtype;
  - number of edges at FDR < 0.005 (all n and equal n);
  - edge overlap between subtypes (Jaccard index, as a heat map);
  - correlation of the partial correlations between subtypes (heat map);
  - the strongest subtype-specific edges (strong in one subtype, near 0 in the
    others);
  - the C1 same-gene check per subtype.
- The notebook ends with a short markdown cell, **What we see**, written after the
  run.

### Running it
After `pipeline.ipynb`, on archpc, one notebook at a time with
`uv run jupyter nbconvert --to notebook --execute --inplace notebooks/<name>.ipynb`.
C2 is the long one: about 5 full fits plus the equal-n repeats.

## Critical files
- New: `AGENTS.md`, `pyproject.toml`, `uv.lock`, `.gitignore`, `data` symlink,
  `src/dragon_brca/**`, `tests/**`, `notebooks/{pipeline,same_gene_edges,
  subtype_networks}.{ipynb,py}`.
- Reference only, not modified: `src/preprocessing/0.downloadMethylation.R`,
  `1.downloadGeneExpression.R`, `2.mapProbes.R` (annotation URL),
  `3.calculateMeanMethylation-script.R` (TF list URL), `5.getClinicalData.R`,
  `6.getSubtypes.R`, and from exploration (ideas only, no shared code)
  `tools/generate_tcga_brca_manifests.R` (filters, aliquot field) and
  `tools/get_brca_subtypes.R` (pinned `sysdata.rda`).
- Reference for A2/B (which steps exist): `git show master:src/preprocessing/2–7`
  and `master:src/processing/0–2`.
- Compared with at the end, read-only: `data/processed/Pooled5/`.

## Verification
1. `uv run pytest`: builds a synthetic tar.gz in a temp dir. Checks the MD5 and
   member-set validation, both accept and reject (bad MD5, missing member, truncated
   gzip). Also parses tiny methylation and expression snippets into the expected
   schema.
2. Smoke run: `uv run python -m dragon_brca.download methylation --limit 8`, then
   expression the same way. Interrupt the methylation run with Ctrl-C partway, re-run
   it, and confirm that only the missing batches download, the parquet is complete
   (8 files, ~486k rows each) and the archives are gone.
3. Full run, one dataset at a time, on archpc: record the wall time of both phases,
   wire bytes, parquet size and peak RSS (`/usr/bin/time -v`).
4. A2/B: `notebooks/pipeline.ipynb` runs end to end in one `nbconvert --execute`
   run on archpc. It ends with the comparison with `Pooled5` and the time per step.
5. C: each analysis notebook runs end to end after `pipeline.ipynb` and writes its
   charts to `reports/figures/python/`.

## Afterwards (not done in this task)
- Commit only when you ask; no push. Optionally, the workspace-level `AGENTS.md`
  section on `DRAGON-TCGA-BRCA/` could mention the `python-port` branch. That file
  is outside the repo, so I would only change it if you ask.
