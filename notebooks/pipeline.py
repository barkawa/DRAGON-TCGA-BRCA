# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # DRAGON on TCGA-BRCA: from parquet to the network
#
# This notebook reimplements the reference pipeline in Python, one step per
# section. It reads the parquet files that `python -m dragon_brca.download`
# wrote to `data/python/parquet/` and writes its outputs to
# `data/python/interim/` and `data/python/processed/`.
#
# **A2, preprocessing** (first part):
#
# 1. Cohort: which tumor samples we use, and one file per sample and layer.
# 2. Probe → promoter gene: which 450K probes lie in a gene's promoter.
# 3. Mean promoter methylation per transcription factor (TF).
# 4. TF expression (TPM).
# 5. The analysis dataset: one row per sample, all features side by side.
#
# **B, processing** (second part):
#
# 1. Clean methylation: drop TFs with many missing values, impute, transform.
# 2. Clean expression: drop TFs that are hardly expressed, log-transform.
# 3. Fit DRAGON (mostly netZooPy) and write the network.
# 4. Compare our network with the reference network `Pooled5`.
#
# The R scripts on `master` (`src/preprocessing/2–7`, `src/processing/0–2`)
# only tell us which steps exist and which constants they use. Each step here
# is done in the simplest reasonable way, not copied line by line.

# %% [markdown]
# ## Setup
#
# The thread limits (one thread per physical core) must be set before NumPy or
# Polars is imported, because these libraries read them only once, when they
# load. A small timer records how long each step takes; the last cell prints
# the times.

# %%
from dragon_brca.resources import set_thread_limits

thread_count = set_thread_limits()

import time

import polars as pl

from dragon_brca import paths

print(f"Threads per numerical library: {thread_count}")
print(f"Polars {pl.__version__}")

# %%
# Wall-clock seconds per step, filled by `record_step` below.
step_seconds = {}


def record_step(name, start):
    """Store and print the time since `start` (from time.perf_counter())."""
    seconds = time.perf_counter() - start
    step_seconds[name] = seconds
    print(f"[{name}] {seconds:.1f} s")


# The input tables. `scan_parquet` only opens the files; nothing is read
# until a query is collected.
methylation_path = paths.parquet_path("methylation")
expression_path = paths.parquet_path("expression")

# %% [markdown]
# ## 1. Cohort
#
# We want **female primary tumors that have both methylation and expression**.
#
# - Normal tissue and the few metastases are left out: the network should
#   describe one kind of tissue. Male breast cancers (a handful) are left out
#   because they are biologically different and too few to model.
# - Both filters use columns that are already in the assay tables
#   (`sample_type`, `sex_at_birth`), so the clinical table is not needed.
# - Samples are matched across the two layers by the **sample barcode**
#   (`sample_submitter_id`, e.g. `TCGA-AR-A2LR-01A`). This is also the ID the
#   reference network uses, so the final comparison can match samples directly.
# - A sample can have several aliquots (several files) in one layer. We keep
#   one, by a fixed and simple rule: the **smallest `file_id`**. Any other fixed
#   rule would do as well; it only has to be deterministic.
#
# The assay tables are long (one row per file and probe or gene), so we first
# reduce each one to one row per file.

# %%
step_start = time.perf_counter()

file_columns = [
    "file_id",
    "case_id",
    "sample_submitter_id",
    "aliquot_submitter_id",
    "sample_type",
    "sex_at_birth",
]


def list_files(path):
    """One row per file of a long assay table, with its sample metadata.

    The metadata repeats on every row of a file, so `unique()` over these
    columns gives one row per file. The columns are categorical, so this scan
    is cheap even for the 435M-row methylation table.
    """
    files = (
        pl.scan_parquet(path)
        .select(file_columns)
        .unique()
        .collect(engine="streaming")
    )
    # Plain strings are easier to join and compare than categoricals.
    return files.with_columns(pl.col(file_columns).cast(pl.String))


def choose_one_file_per_sample(files):
    """Keep female primary tumors, then the smallest file_id per sample."""
    return (
        files.filter(
            (pl.col("sample_type") == "Primary Tumor")
            & (pl.col("sex_at_birth") == "female")
        )
        .sort("file_id")
        .group_by("sample_submitter_id", maintain_order=True)
        .first()
    )


methylation_files = list_files(methylation_path)
expression_files = list_files(expression_path)

print("Files per sample type and sex:")
for layer, files in [("methylation", methylation_files), ("expression", expression_files)]:
    counts = files.group_by("sample_type", "sex_at_birth").len().sort("len", descending=True)
    print(f"\n{layer}: {files.height} files")
    print(counts)

# %%
methylation_chosen = choose_one_file_per_sample(methylation_files)
expression_chosen = choose_one_file_per_sample(expression_files)

# The cohort: samples with a chosen file in both layers.
cohort = (
    methylation_chosen.select(
        "sample_submitter_id",
        "case_id",
        pl.col("file_id").alias("methylation_file_id"),
        pl.col("aliquot_submitter_id").alias("methylation_aliquot"),
    )
    .join(
        expression_chosen.select(
            "sample_submitter_id",
            pl.col("file_id").alias("expression_file_id"),
            pl.col("aliquot_submitter_id").alias("expression_aliquot"),
        ),
        on="sample_submitter_id",
        how="inner",
    )
    .sort("sample_submitter_id")
)

for layer, files, chosen in [
    ("methylation", methylation_files, methylation_chosen),
    ("expression", expression_files, expression_chosen),
]:
    candidates = files.filter(
        (pl.col("sample_type") == "Primary Tumor") & (pl.col("sex_at_birth") == "female")
    )
    print(
        f"{layer}: {candidates.height} female primary-tumor files "
        f"-> {chosen.height} samples (one file each)"
    )
print(f"Cohort (both layers): {cohort.height} samples from {cohort['case_id'].n_unique()} cases")

record_step("1 Cohort", step_start)

# %% [markdown]
# ## 2. Probe → promoter gene
#
# The probe annotation (Zhou lab, HM450, hg38, GENCODE v36) lists for every
# probe the transcripts nearby: gene name and the distance from the probe to
# the transcript's TSS (`distToTSS`). These are list columns, one entry per
# transcript.
#
# **Sign of `distToTSS`.** The distance is strand-aware: **negative means
# upstream** of the TSS (5′, on the side the promoter is), positive means inside
# or downstream of the transcript. The cell below checks this on two genes:
# for GAPDH (plus strand) the distance grows with the genomic position, for
# TP53 (minus strand) it shrinks. The R script `2.mapProbes.R` uses the same
# convention ("negative = upstream of TSS").
#
# **Rule** (constants from `2.mapProbes.R`): a probe belongs to a gene's
# promoter if it lies up to 1,500 bp upstream of one of the gene's TSSs,
# `-1500 < distToTSS < 0`. If transcripts of several genes qualify, the probe
# goes to the gene with the closest TSS (the distance nearest to 0). Each
# probe is mapped to at most one gene.

# %%
step_start = time.perf_counter()

probe_annotation = pl.read_parquet(
    paths.parquet_path("probe_annotation"),
    columns=["probeID", "CpG_beg", "geneNames", "transcriptIDs", "distToTSS"],
)

# One row per (probe, transcript): "explode" unnests the list columns side by side.
probe_transcripts = probe_annotation.explode(["geneNames", "transcriptIDs", "distToTSS"])

# Sign check: positions and distances of a few probes in the first transcript
# of a plus-strand gene (GAPDH) and a minus-strand gene (TP53).
for gene in ["GAPDH", "TP53"]:
    gene_rows = probe_transcripts.filter(pl.col("geneNames") == gene)
    first_transcript = gene_rows["transcriptIDs"][0]
    example = (
        gene_rows.filter(pl.col("transcriptIDs") == first_transcript)
        .sort("CpG_beg")
        .select("probeID", "CpG_beg", "distToTSS")
        .head(4)
    )
    print(f"{gene} ({first_transcript}), sorted by genomic position:")
    print(example)

# %%
promoter_hits = probe_transcripts.filter(
    (pl.col("distToTSS") > -1500) & (pl.col("distToTSS") < 0)
)

# Closest TSS per probe: the largest (least negative) distance. Ties between
# two genes at exactly the same distance are broken by gene name, so the
# result does not depend on row order.
probe_to_gene = (
    promoter_hits.sort(["probeID", "distToTSS", "geneNames"], descending=[False, True, False])
    .group_by("probeID", maintain_order=True)
    .first()
    .select(
        pl.col("probeID").alias("probe_id"),
        pl.col("geneNames").alias("gene"),
        "distToTSS",
    )
)

genes_per_probe = promoter_hits.group_by("probeID").agg(pl.col("geneNames").n_unique())
print(f"Probes in the annotation:          {probe_annotation.height:>7,}")
print(f"Probes in a promoter (any gene):   {probe_to_gene.height:>7,}")
print(f"  of these, with several genes:    {(genes_per_probe['geneNames'] > 1).sum():>7,}")
print(f"Genes with >= 1 promoter probe:    {probe_to_gene['gene'].n_unique():>7,}")

record_step("2 Probe -> promoter gene", step_start)

# %% [markdown]
# ## 3. Mean methylation per TF
#
# The TFs are the 1,639 human transcription factors of Lambert et al. (2018).
# For each sample and TF, the feature is the **mean beta value over the TF's
# promoter probes**. Missing betas (probes that failed in a sample) are skipped,
# so the mean uses the probes that are there; if all of a TF's probes are
# missing in a sample, the value is missing.
#
# The methylation table has 435M rows (895 files × ~486k probes), too many to
# load. Polars therefore builds a lazy query: keep only cohort files and TF
# promoter probes, attach the gene, and average per (file, gene). The
# streaming engine runs it in chunks, so only the small result is held in
# memory.

# %%
step_start = time.perf_counter()

tf_names = pl.read_parquet(paths.parquet_path("tf_names"))["tf_name"]
tf_probe_to_gene = probe_to_gene.filter(pl.col("gene").is_in(tf_names.implode()))

print(f"TFs in the Lambert list:              {tf_names.len():>6,}")
print(f"TFs with >= 1 promoter probe:         {tf_probe_to_gene['gene'].n_unique():>6,}")
print(f"Promoter probes of these TFs:         {tf_probe_to_gene.height:>6,}")

# %%
methylation_long = (
    pl.scan_parquet(methylation_path)
    .select("file_id", "probe_id", "beta")
    # Filter on the categorical columns first; this is where most rows go.
    .filter(
        pl.col("file_id").cast(pl.String).is_in(cohort["methylation_file_id"].implode())
        & pl.col("probe_id").cast(pl.String).is_in(tf_probe_to_gene["probe_id"].implode())
    )
    .with_columns(pl.col("file_id", "probe_id").cast(pl.String))
    .join(tf_probe_to_gene.lazy().select("probe_id", "gene"), on="probe_id")
    .collect(engine="streaming")
)

# SeSAMe marks failed probes as NA. Treat NaN the same way, in case any exist.
methylation_long = methylation_long.with_columns(pl.col("beta").fill_nan(None))
print(f"Rows after filtering: {methylation_long.height:,} "
      f"({methylation_long['file_id'].n_unique()} files x "
      f"{methylation_long['probe_id'].n_unique():,} probes)")
print(f"Missing betas: {methylation_long['beta'].null_count():,} "
      f"({methylation_long['beta'].null_count() / methylation_long.height:.2%})")

# %%
# Mean over the probes of each TF promoter, per file. `mean` skips nulls.
methylation_per_tf = methylation_long.group_by("file_id", "gene").agg(
    pl.col("beta").mean().alias("mean_beta"),
    pl.col("beta").count().alias("probes_used"),
)

# Wide table: one row per file, one column per TF.
methylation_wide = methylation_per_tf.pivot(
    on="gene", index="file_id", values="mean_beta"
).rename({"file_id": "methylation_file_id"})
methylation_tfs = sorted(c for c in methylation_wide.columns if c != "methylation_file_id")

print(f"Methylation features: {len(methylation_tfs):,} TFs for {methylation_wide.height} samples")
print("Probes per TF promoter (median, max):",
      tf_probe_to_gene.group_by("gene").len()["len"].median(),
      tf_probe_to_gene.group_by("gene").len()["len"].max())
del methylation_long

record_step("3 Mean methylation per TF", step_start)

# %% [markdown]
# ## 4. TF expression
#
# The expression feature is the **TPM** (transcripts per million) of each TF
# gene. TPM normalizes for sequencing depth and gene length, so values are
# comparable across samples; the log transform and filtering follow in step B.
#
# The STAR tables are indexed by Ensembl gene ID, the TF list by gene name.
# A few gene names belong to more than one Ensembl ID; for those, the TPMs of
# all IDs are **summed**, which gives the total expression of that gene name.
# The four `N_*` counter rows of each file have no gene name and drop out with
# the TF filter.

# %%
step_start = time.perf_counter()

expression_long = (
    pl.scan_parquet(expression_path)
    .select("file_id", "gene_id", "gene_name", "tpm_unstranded")
    .filter(
        pl.col("file_id").cast(pl.String).is_in(cohort["expression_file_id"].implode())
        & pl.col("gene_name").cast(pl.String).is_in(tf_names.implode())
    )
    .with_columns(pl.col("file_id", "gene_id", "gene_name").cast(pl.String))
    .collect(engine="streaming")
)

ids_per_name = expression_long.group_by("gene_name").agg(pl.col("gene_id").n_unique())
multi_id_names = ids_per_name.filter(pl.col("gene_id") > 1).sort("gene_name")
print(f"TF gene names found in the expression data: {ids_per_name.height:,} of {tf_names.len():,}")
print(f"Names with several Ensembl IDs (TPMs summed): {multi_id_names.height}")
print(multi_id_names)

# %%
expression_per_tf = expression_long.group_by("file_id", "gene_name").agg(
    pl.col("tpm_unstranded").sum().alias("tpm")
)
expression_wide = expression_per_tf.pivot(
    on="gene_name", index="file_id", values="tpm"
).rename({"file_id": "expression_file_id"})
expression_tfs = sorted(c for c in expression_wide.columns if c != "expression_file_id")

print(f"Expression features: {len(expression_tfs):,} TFs for {expression_wide.height} samples")
del expression_long

record_step("4 TF expression", step_start)

# %% [markdown]
# ## 5. Analysis dataset
#
# One wide table, one row per sample:
#
# - identifiers: `TCGA_barcode` (the sample barcode, as in the reference
#   network), case, and the file and aliquot chosen in each layer;
# - `Subtype_mRNA`, the PAM50 subtype from the PanCancerAtlas. It is a left
#   join: samples without a subtype stay in, with a missing value. The subtype
#   is kept for the analyses later, not used as a filter. The subtype table
#   uses aliquot barcodes; their first 16 characters are the sample barcode;
# - the features, named like the reference: `<TF>_methylation` and `<TF>_expr`.
#
# Missing values are left as they are; step B decides how to handle them.

# %%
step_start = time.perf_counter()

subtypes = (
    pl.read_parquet(paths.parquet_path("subtypes"), columns=["pan.samplesID", "Subtype_mRNA"])
    .with_columns(pl.col("pan.samplesID").str.slice(0, 16).alias("sample_submitter_id"))
    .select("sample_submitter_id", "Subtype_mRNA")
)
# One subtype per sample barcode is required for a clean left join.
assert subtypes["sample_submitter_id"].is_unique().all()

methylation_features = methylation_wide.select(
    "methylation_file_id",
    *[pl.col(tf).alias(f"{tf}_methylation") for tf in methylation_tfs],
)
expression_features = expression_wide.select(
    "expression_file_id",
    *[pl.col(tf).alias(f"{tf}_expr") for tf in expression_tfs],
)

analysis_dataset = (
    cohort.join(subtypes, on="sample_submitter_id", how="left")
    .join(methylation_features, on="methylation_file_id", how="left")
    .join(expression_features, on="expression_file_id", how="left")
    .rename({"sample_submitter_id": "TCGA_barcode"})
    .sort("TCGA_barcode")
)

analysis_path = paths.interim_dir() / "analysis_dataset.parquet"
analysis_dataset.write_parquet(analysis_path, compression="zstd")

methylation_columns = [c for c in analysis_dataset.columns if c.endswith("_methylation")]
expression_columns = [c for c in analysis_dataset.columns if c.endswith("_expr")]
print(f"Wrote {analysis_path}")
print(f"Shape: {analysis_dataset.height} samples x {analysis_dataset.width} columns")
print(f"  methylation features: {len(methylation_columns):,}")
print(f"  expression features:  {len(expression_columns):,}")
print(f"  TFs in both layers:   {len(set(methylation_tfs) & set(expression_tfs)):,}")

record_step("5 Analysis dataset", step_start)

# %% [markdown]
# ### A look at the analysis dataset
#
# Subtype counts, and how much is missing in each layer. Methylation values
# are missing where all of a TF's promoter probes failed in a sample.
# Expression has no missing values: every STAR file lists every gene.

# %%
print("PAM50 subtype (Subtype_mRNA):")
print(analysis_dataset["Subtype_mRNA"].value_counts().sort("count", descending=True))


def describe_missingness(columns, layer):
    """Print the share of missing values overall and per feature."""
    missing_share = analysis_dataset.select(
        pl.col(columns).null_count() / analysis_dataset.height
    ).row(0)
    missing_share = pl.Series(missing_share)
    print(f"\n{layer}: {len(columns):,} features")
    print(f"  missing values overall:        {missing_share.mean():.3%}")
    print(f"  features with any missing:     {(missing_share > 0).sum():,}")
    print(f"  features with > 20% missing:   {(missing_share > 0.2).sum():,}")


describe_missingness(methylation_columns, "Methylation")
describe_missingness(expression_columns, "Expression")

# %% [markdown]
# # B, processing
#
# The cleaning and fitting code lives in `src/dragon_brca/model.py`, not in
# this notebook, because the subtype notebook (C2) fits DRAGON again on
# subsets of the samples and must clean them in exactly the same way. The
# constants come from `src/processing/0–2` on `master`.
#
# If the analysis dataset is already on disk, part B can also be run on its
# own: the next cell reads it back from the parquet file, so B does not depend
# on variables of part A.

# %%
import numpy as np

from dragon_brca import model

analysis_dataset = pl.read_parquet(paths.interim_dir() / "analysis_dataset.parquet")
print(f"Analysis dataset: {analysis_dataset.height} samples x {analysis_dataset.width} columns")

# %% [markdown]
# ## B1. Clean methylation
#
# 1. **Drop TFs with more than 20% missing values.** For these, too much would
#    have to be invented by imputation.
# 2. **Drop constant TFs** (all values equal): they have variance 0, which
#    DRAGON cannot use. None are expected in the pooled data; the check
#    matters for small subsets (C2).
# 3. **Mean imputation**: a missing value becomes the mean of its TF. Simple,
#    and it only touches a small share of the values.
# 4. **Nonparanormal transform**: each TF's values are replaced by the normal
#    scores of their ranks, `Φ⁻¹(rank / (n + 1))`. Mean beta values are bounded
#    by 0 and 1 and often bimodal; DRAGON is a Gaussian model, so we make each
#    variable look normal while keeping the order of the samples.
# 5. **Standardize** each TF to mean 0 and standard deviation 1.

# %%
step_start = time.perf_counter()

all_methylation = model.columns_with_suffix(analysis_dataset, model.METHYLATION_SUFFIX)
methylation_selected = model.select_methylation_features(analysis_dataset)
methylation_clean = model.clean_methylation(analysis_dataset)
methylation_kept = methylation_clean.drop(model.SAMPLE_ID).columns

print(f"Methylation features in the analysis dataset: {len(all_methylation):>5,}")
print(f"  dropped, > 20% missing:                     "
      f"{len(all_methylation) - len(methylation_selected):>5,}")
print(f"  dropped, constant:                          "
      f"{len(methylation_selected) - len(methylation_kept):>5,}")
print(f"  kept:                                       {len(methylation_kept):>5,}")

values = methylation_clean.drop(model.SAMPLE_ID).to_numpy()
print(f"Check: missing values {np.isnan(values).sum()}, "
      f"largest |mean| {np.abs(values.mean(axis=0)).max():.1e}, "
      f"sd range {values.std(axis=0, ddof=1).min():.6f}–{values.std(axis=0, ddof=1).max():.6f}")

record_step("B1 Clean methylation", step_start)

# %% [markdown]
# ## B2. Clean expression
#
# 1. **Keep TFs with TPM > 1 in more than 20% of the samples.** A TF that is
#    (almost) never expressed carries no information about regulation, only
#    noise.
# 2. **Drop constant TFs**, as for methylation.
# 3. **`log(TPM + 1)`**: TPM values are heavily right-skewed; the log makes
#    them closer to normal. The `+ 1` keeps zeros at zero.
# 4. **Standardize.**
#
# Expression has no missing values (see A2), so nothing is imputed.

# %%
step_start = time.perf_counter()

all_expression = model.columns_with_suffix(analysis_dataset, model.EXPRESSION_SUFFIX)
expression_selected = model.select_expression_features(analysis_dataset)
expression_clean = model.clean_expression(analysis_dataset)
expression_kept = expression_clean.drop(model.SAMPLE_ID).columns

print(f"Expression features in the analysis dataset:  {len(all_expression):>5,}")
print(f"  dropped, TPM > 1 in <= 20% of samples:      "
      f"{len(all_expression) - len(expression_selected):>5,}")
print(f"  dropped, constant:                          "
      f"{len(expression_selected) - len(expression_kept):>5,}")
print(f"  kept:                                       {len(expression_kept):>5,}")

record_step("B2 Clean expression", step_start)

# %% [markdown]
# ## B3. DRAGON fit
#
# `model.fit_dragon` follows the three steps of `2.runDragon.py`, with
# methylation as the first layer in all of them:
#
# 1. `estimate_penalty_parameters_dragon` (netZooPy): one shrinkage penalty λ
#    per layer. The covariance matrix is shrunk towards its diagonal, by λ₁
#    within the methylation block, λ₂ within the expression block and
#    √((1−λ₁)(1−λ₂)) between them. The λs minimize an estimate of the risk
#    (expected squared error).
# 2. `get_partial_correlation_dragon` (netZooPy): invert the shrunken
#    covariance matrix and turn the precision matrix into partial
#    correlations.
# 3. `model.estimate_p_values`: p-values from the null distribution of the
#    shrunken partial correlations. Its degrees of freedom κ (one per block)
#    come from netZooPy's `estimate_kappa_dragon`, which fits DRAGON on
#    simulated data without associations. The adjusted p-values are
#    **Benjamini–Hochberg FDR** values, computed separately within each block
#    (methylation–methylation, expression–expression, methylation–expression).
#
# Step 3 is our own code, not netZooPy's `estimate_p_values_dragon`: it uses
# the same κ and the same null distribution, but evaluates the distribution
# with the regularized incomplete beta function. netZooPy uses a
# hypergeometric function there, and SciPy's version returns NaN once κ
# exceeds about 20,000. That does not happen for the pooled network, but it
# does for the smaller subtype networks (`subtype_networks.ipynb`). On the
# pooled network both ways give the same edges.
#
# The κ estimate (ten DRAGON fits on simulated data) is the slow part.
#
# **Outputs** in `data/python/processed/pooled/`:
#
# - `dragon_input.parquet`: the cleaned data DRAGON saw (samples × features);
# - `edges.parquet`: one row per feature pair (all pairs, not only the
#   significant ones), with `partial_correlation`, `p_value` and `p_adjusted`.
#   `layers` says which block the pair belongs to; in a cross pair,
#   `feature_1` is the methylation feature;
# - `run_metadata.json`: n, p1, p2, λ, κ, timings, netZooPy version, and how
#   the p-values were computed.

# %%
step_start = time.perf_counter()

fit = model.fit_dragon(methylation_clean, expression_clean)

print(f"λ methylation: {fit.lambdas[0]:.6f}")
print(f"λ expression:  {fit.lambdas[1]:.6f}")
print("κ (methylation, expression, cross): " + ", ".join(f"{k:,.0f}" for k in fit.kappa))
for call, seconds in fit.seconds.items():
    print(f"{call:<36} {seconds:7.1f} s")

# %%
from importlib.metadata import version
import json

pooled_dir = paths.processed_dir() / "pooled"
pooled_dir.mkdir(exist_ok=True)

dragon_input = methylation_clean.join(expression_clean, on=model.SAMPLE_ID, how="inner")
dragon_input.write_parquet(pooled_dir / "dragon_input.parquet", compression="zstd")
fit.edges().write_parquet(pooled_dir / "edges.parquet", compression="zstd")

run_metadata = {
    "samples": len(fit.samples),
    "methylation_variables": len(fit.methylation_features),
    "expression_variables": len(fit.expression_features),
    "lambdas": list(fit.lambdas),
    "kappa": list(fit.kappa),
    "seconds": fit.seconds,
    "netzoopy_version": version("netzoopy"),
    "features_before_cleaning": {
        "methylation": len(all_methylation),
        "expression": len(all_expression),
    },
    "p_value": "model.estimate_p_values: netZooPy's kappa estimate, null distribution "
    "evaluated with the regularized incomplete beta function",
    "p_adjusted": "Benjamini-Hochberg, separately per block",
}
(pooled_dir / "run_metadata.json").write_text(json.dumps(run_metadata, indent=2) + "\n")

print(f"Wrote to {pooled_dir}:")
for path in sorted(pooled_dir.iterdir()):
    print(f"  {path.name:<22} {path.stat().st_size / 1024**2:8.1f} MiB")

record_step("B3 DRAGON fit", step_start)

# %% [markdown]
# ## B4. Comparison with the reference network
#
# The reference is `data/processed/Pooled5`, the network of the R pipeline on
# `master` (netZooPy 0.8.1). Its files are TSV matrices with the feature
# names as row and column labels. We report how our network differs; there
# are no tolerances, and nothing here tries to make the differences small.
# Differences are expected: the cohort, the probe mapping and the aliquot
# choice are done differently, so the inputs already differ.
#
# One naming detail: the R pipeline passed the feature names through R's
# `make.names`, which replaces `-` by `.` (`NKX2-1_expr` became `NKX2.1_expr`).
# These names are translated back before matching, so that the same TF is
# not counted as two different features.
#
# What is compared:
#
# 1. samples and features: shared, only ours, only in the reference;
# 2. λ for both layers;
# 3. partial correlations on the shared features: how well they agree
#    (Pearson correlation) and the largest differences;
# 4. edges: pairs with adjusted p < 0.005 (all pairs, the paper's network) and
#    adjusted p < 0.05 (cross-layer pairs only, the paper's cross-layer
#    analysis): shared, only ours, only in the reference.

# %%
step_start = time.perf_counter()

reference_dir = paths.REPO_ROOT / "data" / "processed" / "Pooled5"


def read_reference_matrix(name):
    """A reference matrix as (feature names, NumPy array).

    pandas wrote the row labels as an unnamed first column.
    """
    table = pl.read_csv(reference_dir / name, separator="\t")
    names = table[:, 0].to_list()
    assert names == table.columns[1:], "row and column labels differ"
    return names, table.drop(table.columns[0]).to_numpy()


reference_samples = pl.read_csv(
    reference_dir / "dragon_input_mat.tsv", separator="\t", columns=[model.SAMPLE_ID]
)[model.SAMPLE_ID].to_list()
reference_features, reference_r = read_reference_matrix("dragon_mat.tsv")
reference_adjusted_names, reference_adjusted = read_reference_matrix("dragon_adj_p.tsv")
assert reference_adjusted_names == reference_features
reference_metadata = json.loads((reference_dir / "run_metadata.json").read_text())

# R's `make.names` replaced "-" in the reference's column names by ".", so
# NKX2-1 is called NKX2.1 there. Some real gene names contain a dot
# (AC023509.3), so not every dot is a former "-". A reference name is
# translated only if it is not one of our names and its "-" version is.
our_feature_set = set(fit.features)
renamed = {}
for name in reference_features:
    dashed = name.replace(".", "-")
    if name not in our_feature_set and dashed in our_feature_set:
        renamed[name] = dashed
reference_features = [renamed.get(name, name) for name in reference_features]
print(f"Reference names translated back from '.' to '-': {len(renamed)}, "
      f"e.g. {list(renamed.items())[:3]}\n")


def compare_sets(label, ours, reference, examples=8):
    """Print the sizes of the shared and one-sided parts of two sets."""
    ours, reference = set(ours), set(reference)
    only_ours = sorted(ours - reference)
    only_reference = sorted(reference - ours)
    print(f"{label}: ours {len(ours):,}, reference {len(reference):,} -> "
          f"shared {len(ours & reference):,}, only ours {len(only_ours):,}, "
          f"only reference {len(only_reference):,}")
    if only_ours:
        print(f"    only ours, e.g.:      {only_ours[:examples]}")
    if only_reference:
        print(f"    only reference, e.g.: {only_reference[:examples]}")


print(f"netZooPy: ours {version('netzoopy')}, reference {reference_metadata['netzoopy_version']}\n")
compare_sets("Samples", fit.samples, reference_samples)
compare_sets("Methylation features", fit.methylation_features,
             [f for f in reference_features if f.endswith(model.METHYLATION_SUFFIX)])
compare_sets("Expression features", fit.expression_features,
             [f for f in reference_features if f.endswith(model.EXPRESSION_SUFFIX)])

# %% [markdown]
# ### λ per layer

# %%
for layer, ours, reference in zip(
    ["methylation", "expression"], fit.lambdas, reference_metadata["lambdas"]
):
    print(f"λ {layer:<12} ours {ours:.6f}   reference {reference:.6f}   "
          f"difference {ours - reference:+.6f}")

# %% [markdown]
# ### Partial correlations on the shared features
#
# Both matrices are cut down to the features in both networks, in the same
# order, and the pairs of the upper triangle are compared. A partial
# correlation depends on all other variables in the model, so even with
# identical data for the shared features the values would differ somewhat,
# because the two models do not contain the same features.

# %%
shared_features = [f for f in fit.features if f in set(reference_features)]
our_index = {name: i for i, name in enumerate(fit.features)}
reference_index = {name: i for i, name in enumerate(reference_features)}
our_positions = [our_index[name] for name in shared_features]
reference_positions = [reference_index[name] for name in shared_features]

our_shared_r = fit.partial_correlation[np.ix_(our_positions, our_positions)]
reference_shared_r = reference_r[np.ix_(reference_positions, reference_positions)]

rows, columns = np.triu_indices(len(shared_features), k=1)
shared_pairs = pl.DataFrame(
    {
        "feature_1": np.array(shared_features)[rows],
        "feature_2": np.array(shared_features)[columns],
        "r_ours": our_shared_r[rows, columns],
        "r_reference": reference_shared_r[rows, columns],
    }
).with_columns(
    layers=pl.when(pl.col("feature_2").str.ends_with(model.METHYLATION_SUFFIX))
    .then(pl.lit("methylation"))
    .when(pl.col("feature_1").str.ends_with(model.EXPRESSION_SUFFIX))
    .then(pl.lit("expression"))
    .otherwise(pl.lit("cross")),
    difference=pl.col("r_ours") - pl.col("r_reference"),
)

print(f"Shared features: {len(shared_features):,}, pairs: {shared_pairs.height:,}\n")
print(
    shared_pairs.group_by("layers")
    .agg(
        pl.len().alias("pairs"),
        pl.corr("r_ours", "r_reference").alias("pearson_r"),
        pl.col("difference").abs().median().alias("median_abs_diff"),
        pl.col("difference").abs().max().alias("max_abs_diff"),
    )
    .sort("layers")
)
print(f"\nAll shared pairs: Pearson r = "
      f"{np.corrcoef(shared_pairs['r_ours'], shared_pairs['r_reference'])[0, 1]:.4f}")

print("\nLargest differences:")
with pl.Config(tbl_rows=15, fmt_str_lengths=30):
    print(shared_pairs.sort(pl.col("difference").abs(), descending=True).head(15))

# %% [markdown]
# ### Edges
#
# An edge is a pair with an adjusted p-value below the threshold. Pairs are
# compared by name. An edge "only ours" can have two causes: the reference
# has both features but not the edge, or one of its features is missing in
# the reference altogether. The second count is shown separately.


# %%
def edge_set(names, p_adjusted, threshold, cross_only):
    """The pairs (name_1, name_2), name_1 < name_2, with p_adjusted < threshold."""
    rows, columns = np.nonzero(np.triu(p_adjusted < threshold, k=1))
    edges = set()
    for i, j in zip(rows, columns):
        is_cross = names[i].endswith(model.METHYLATION_SUFFIX) != names[j].endswith(
            model.METHYLATION_SUFFIX
        )
        if cross_only and not is_cross:
            continue
        edges.add(tuple(sorted((names[i], names[j]))))
    return edges


def compare_edges(label, threshold, cross_only):
    ours = edge_set(fit.features, fit.p_adjusted, threshold, cross_only)
    reference = edge_set(reference_features, reference_adjusted, threshold, cross_only)
    only_ours = ours - reference
    only_reference = reference - ours

    def missing_on_other_side(edges, other_features):
        other_features = set(other_features)
        return sum(1 for a, b in edges if a not in other_features or b not in other_features)

    print(f"{label}: ours {len(ours):,}, reference {len(reference):,}")
    print(f"  shared:         {len(ours & reference):>6,}")
    print(f"  only ours:      {len(only_ours):>6,}  "
          f"(of these, with a feature not in the reference: "
          f"{missing_on_other_side(only_ours, reference_features):,})")
    print(f"  only reference: {len(only_reference):>6,}  "
          f"(of these, with a feature not in ours: "
          f"{missing_on_other_side(only_reference, fit.features):,})")


compare_edges("Edges at FDR < 0.005, all pairs", 0.005, cross_only=False)
print()
compare_edges("Edges at FDR < 0.05, cross-layer pairs", 0.05, cross_only=True)

record_step("B4 Comparison", step_start)

# %% [markdown]
# ## Time per step and peak memory
#
# `ru_maxrss` is the largest resident set size the kernel process has had so
# far, in KiB on Linux.

# %%
import resource

for name, seconds in step_seconds.items():
    print(f"{name:<30} {seconds:7.1f} s")
print(f"{'Total':<30} {sum(step_seconds.values()):7.1f} s")
peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
print(f"Peak RSS of the kernel: {peak_rss_gib:.2f} GiB")
