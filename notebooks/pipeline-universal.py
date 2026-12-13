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

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# # From paired tumor assays to a DRAGON network
#
# Suppose we are studying breast cancer in The Cancer Genome Atlas
# (TCGA-BRCA). Across breast tumors, do samples with more methylation
# near the start of **TP53** also express less of that gene?
# TP53 encodes a transcription factor (TF), a protein that regulates
# transcription. We can measure methylation in its **promoter**, the
# region near where transcription begins, and measure how much TP53 RNA
# the same sample contains.
#
# We can ask the same question in any one TCGA cohort with both assays.
# Each assay contributes a **layer** of measurements. Each column we derive
# from an assay is a **feature**. For example, `TP53_methylation` and
# `TP53_expr` are two features of the same gene.
#
# 1. **Build the sample table.** Match the assays and summarize each one
#    into a row of features per tumor sample.
# 2. **Fit a pooled network.** Use all eligible samples together, across
#    tumor subtypes. DRAGON estimates how each pair of features relates
#    after accounting for the others.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# ## Setup
#
# Run `uv sync` from the repository root. Download the two shared
# references once, then fetch the assays for the project you choose.
#
# ```bash
# uv run python -m dragon_brca.download probe_annotation
# uv run python -m dragon_brca.download tf_names
# uv run python -m dragon_brca.download assays --project TCGA-UVM
# ```
#
# To switch cohorts, change the ID in the download command and set
# `PROJECT` below to match. The six projects used here are TCGA-UVM,
# TCGA-ACC, TCGA-MESO, TCGA-PCPG, TCGA-PAAD and TCGA-ESCA.
#
# We pool primary tumors within one project at a time. For TCGA-BRCA
# we retain the original study's female cohort. For other projects we
# include all sexes. If your samples have a different GDC sample type,
# change `SAMPLE_TYPE` as well.
#
# Start with a fresh kernel. The numerical libraries read their thread
# settings when they load, so we set one thread per physical core first.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
PROJECT = "TCGA-UVM"
SAMPLE_TYPE = "Primary Tumor"
SEX_AT_BIRTH = "female" if PROJECT == "TCGA-BRCA" else None

from dragon_brca.resources import set_thread_limits

# This call must precede the Polars and NumPy imports.
thread_count = set_thread_limits()

import time

import polars as pl

from dragon_brca import paths

print(f"Threads per numerical library: {thread_count}")
print(f"Polars {pl.__version__}")

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# ### Locate the two assays and time each step
#
# We read only the columns needed at each step. Each project has its
# own output directory, including BRCA, so the original pooled network
# and its sample table remain available.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
def record_step(name, start):
    """Print elapsed time since the step started."""
    seconds = time.perf_counter() - start
    print(f"[{name}] {seconds:.1f} s")


methylation_path = paths.parquet_path(paths.assay_dataset(PROJECT, "methylation"))
expression_path = paths.parquet_path(paths.assay_dataset(PROJECT, "expression"))
analysis_path = paths.interim_dir() / PROJECT / "analysis_dataset.parquet"
pooled_dir = paths.processed_dir() / PROJECT / "pooled"

print(f"Project: {PROJECT}, sample type: {SAMPLE_TYPE}, sex: {SEX_AT_BIRTH or 'all'}")

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# ## A. Build the sample table
#
# ### A1. Which tumor samples have both measurements?
#
# A **case** identifies a patient. A patient can contribute several
# **samples**, and portions of a sample (**aliquots**) can give rise to
# several files. We want one row per sample with both assays.
#
# First count files by sample type and sex. In the downloaded tables, each
# measurement repeats its file's metadata. Counting those rows directly
# would count a file once for every probe or gene it contains.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
step_start = time.perf_counter()


def list_files(path):
    """Read the sample identifiers and cohort criteria once per assay file."""
    file_columns = [
        "file_id",
        "case_id",
        "sample_submitter_id",
        "aliquot_submitter_id",
        "sample_type",
        "sex_at_birth",
    ]

    # Polars can read just the metadata and discard duplicates as it scans.
    files = (
        pl.scan_parquet(path)
        .select(file_columns)
        .unique()
        .collect(engine="streaming")
    )

    # Use the same string representation for IDs from both assays.
    return files.with_columns(pl.col(file_columns).cast(pl.String))


methylation_files = list_files(methylation_path)
expression_files = list_files(expression_path)

print("Files per sample type and sex:")
for layer, files in [
    ("methylation", methylation_files),
    ("expression", expression_files),
]:
    counts = (
        files.group_by("sample_type", "sex_at_birth")
        .len()
        .sort("len", descending=True)
    )
    print(f"\n{layer}: {files.height} files")
    print(counts)


# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# #### Match files by sample barcode
#
# Apply the cohort settings above. When an assay has several
# files for the same sample, the lowest file ID gives us a reproducible
# choice. We then match on `sample_submitter_id`. Matching on case alone
# could pair measurements from different samples of the same patient.
#
# Follow the counts from files to distinct samples to samples with both
# assays. A patient can still appear in more than one row.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
def choose_one_file_per_sample(files, layer):
    """Choose one file for each eligible sample and report the counts."""
    candidates = files.filter(pl.col("sample_type") == SAMPLE_TYPE)
    if SEX_AT_BIRTH is not None:
        candidates = candidates.filter(pl.col("sex_at_birth") == SEX_AT_BIRTH)

    # Sorting before grouping makes the choice independent of input order.
    chosen = (
        candidates.sort("file_id")
        .group_by("sample_submitter_id", maintain_order=True)
        .first()
    )
    print(
        f"{layer}: {candidates.height} eligible files "
        f"-> {chosen.height} samples (one file each)"
    )
    return chosen


methylation_chosen = choose_one_file_per_sample(methylation_files, "methylation")
expression_chosen = choose_one_file_per_sample(expression_files, "expression")

# Retain both file IDs so we can retrieve each sample's measurements later.
methylation_samples = methylation_chosen.select(
    "sample_submitter_id",
    "case_id",
    pl.col("file_id").alias("methylation_file_id"),
    pl.col("aliquot_submitter_id").alias("methylation_aliquot"),
)
expression_samples = expression_chosen.select(
    "sample_submitter_id",
    pl.col("file_id").alias("expression_file_id"),
    pl.col("aliquot_submitter_id").alias("expression_aliquot"),
)

# An inner join includes only barcodes present on both sides.
cohort = (
    methylation_samples.join(expression_samples, on="sample_submitter_id", how="inner")
    .sort("sample_submitter_id")
)
if cohort.is_empty():
    raise ValueError(f"No paired samples for {PROJECT}. Check the file counts and cohort settings.")
case_count = cohort["case_id"].n_unique()
print(f"Cohort (both layers): {cohort.height} samples from {case_count} cases")

record_step("1 Cohort", step_start)

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# ### A2. Which probes measure a gene's promoter?
#
# Each HM450 array probe measures methylation at a DNA site called a CpG.
# To find promoter probes, we need the distance from that site to a
# **transcription start site** (TSS). A gene can have several transcripts
# with different start sites. The Zhou lab annotation (hg38, GENCODE v36)
# lists the nearby transcripts for each probe.
#
# Look at one transcript each for GAPDH and TP53. As the genomic coordinate
# `CpG_beg` increases, `distToTSS` rises for GAPDH and falls for TP53.
# The genes lie on opposite strands, and the annotation accounts for this
# when it assigns negative distances to upstream positions.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
step_start = time.perf_counter()

probe_annotation = pl.read_parquet(
    paths.parquet_path("probe_annotation"),
    columns=["probeID", "CpG_beg", "geneNames", "transcriptIDs", "distToTSS"],
)

# The nth gene, transcript and distance belong together. Expanding all three
# lists in one operation keeps those entries on the same row.
probe_transcripts = probe_annotation.explode(["geneNames", "transcriptIDs", "distToTSS"])

# Hold the transcript fixed so every distance refers to the same start site.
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

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# #### Assign each probe to at most one gene
#
# Following `2.mapProbes.R`, we define a promoter as the open interval
# `-1500 < distToTSS < 0` in base pairs. A probe exactly at either
# boundary falls outside the window. Among qualifying transcripts, choose
# the closest start site and break ties alphabetically by gene name.
#
# For example, the TP53 table above shows probe `cg02087342` downstream
# of one start site. The same probe lies 235 bases upstream of another
# TP53 start site, so it qualifies for the promoter mean.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
promoter_hits = probe_transcripts.filter(
    (pl.col("distToTSS") > -1500) & (pl.col("distToTSS") < 0)
)

# Among negative distances, the largest is nearest to zero.
probe_to_gene = (
    promoter_hits.sort(
        ["probeID", "distToTSS", "geneNames"],
        descending=[False, True, False],
    )
    .group_by("probeID", maintain_order=True)
    .first()
    .select(
        pl.col("probeID").alias("probe_id"),
        pl.col("geneNames").alias("gene"),
        "distToTSS",
    )
)

# Count distinct candidate genes before resolving competing assignments.
genes_per_probe = promoter_hits.group_by("probeID").agg(pl.col("geneNames").n_unique())
ambiguous_probes = (genes_per_probe["geneNames"] > 1).sum()

print(f"Probes in the annotation:          {probe_annotation.height:>7,}")
print(f"Probes in a promoter (any gene):   {probe_to_gene.height:>7,}")
print(f"  of these, with several genes:    {ambiguous_probes:>7,}")
print(f"Genes with >= 1 promoter probe:    {probe_to_gene['gene'].n_unique():>7,}")

record_step("2 Probe -> promoter gene", step_start)

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# ### A3. From individual probes to promoter methylation
#
# We study genes that encode transcription factors, using the TF list
# from Lambert et al. (2018). We assigned probes across all genes first.
# This order prevents a TF from inheriting a probe whose closest eligible
# start site belongs to a different gene outside the list.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
step_start = time.perf_counter()

tf_names = pl.read_parquet(paths.parquet_path("tf_names"))["tf_name"]

# Polars tests each gene against the entire list of TF names.
tf_probe_to_gene = probe_to_gene.filter(pl.col("gene").is_in(tf_names.implode()))

print(f"TFs in the Lambert list:              {tf_names.len():>6,}")
print(f"TFs with >= 1 promoter probe:         {tf_probe_to_gene['gene'].n_unique():>6,}")
print(f"Promoter probes of these TFs:         {tf_probe_to_gene.height:>6,}")

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# #### Retrieve the beta values
#
# A **beta value** measures methylation at one probe in one sample on a
# scale from 0 to 1. Higher values indicate more methylation. We need
# only the files from our cohort and the probes from the TF mapping.
# The result is a *long* table with one row per file and probe.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# Build the two membership filters before scanning the large assay table.
methylation_file_ids = cohort["methylation_file_id"].implode()
promoter_probes = tf_probe_to_gene["probe_id"].implode()

methylation_long = (
    pl.scan_parquet(methylation_path)
    .select("file_id", "probe_id", "beta")
    .filter(
        pl.col("file_id").cast(pl.String).is_in(methylation_file_ids)
        & pl.col("probe_id").cast(pl.String).is_in(promoter_probes)
    )
    # Attach the gene to each retained probe before collecting the rows.
    .with_columns(pl.col("file_id", "probe_id").cast(pl.String))
    .join(tf_probe_to_gene.lazy().select("probe_id", "gene"), on="probe_id")
    .collect(engine="streaming")
)

# Polars skips nulls in a mean, but a floating-point NaN would propagate.
methylation_long = methylation_long.with_columns(pl.col("beta").fill_nan(None))
missing_betas = methylation_long["beta"].null_count()

print(
    f"Rows after filtering: {methylation_long.height:,} "
    f"({methylation_long['file_id'].n_unique()} files x "
    f"{methylation_long['probe_id'].n_unique():,} probes)"
)
print(f"Missing betas: {missing_betas:,} ({missing_betas / methylation_long.height:.2%})")

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# #### Average within a sample, then pivot
#
# Suppose a promoter has beta values of 0.2, 0.6 and one missing value
# in a sample. Its mean is 0.4, based on two probes. If every probe is
# missing, the mean stays missing. This distinction explains why a high
# count of missing probe values can translate into few missing means.
#
# A **pivot** turns the gene names into columns. In this *wide* table,
# each file occupies one row and each TF contributes one promoter mean.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# We chose one file per sample, so each group describes a single promoter
# in a single sample. count() includes only the observed beta values.
methylation_per_tf = methylation_long.group_by("file_id", "gene").agg(
    pl.col("beta").mean().alias("mean_beta"),
    pl.col("beta").count().alias("probes_used"),
)

methylation_wide = methylation_per_tf.pivot(
    on="gene", index="file_id", values="mean_beta"
).rename({"file_id": "methylation_file_id"})
methylation_tfs = sorted(
    name for name in methylation_wide.columns if name != "methylation_file_id"
)

print(f"Methylation features: {len(methylation_tfs):,} TFs for {methylation_wide.height} samples")

# These counts describe the annotation. Actual coverage can vary by sample.
probes_per_tf = tf_probe_to_gene.group_by("gene").len()["len"]
print("Probes per TF promoter (median, max):", probes_per_tf.median(), probes_per_tf.max())

# Release the probe-level rows before reading the other assay.
del methylation_long

record_step("3 Mean methylation per TF", step_start)

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# ### A4. From RNA measurements to TF expression
#
# The STAR files report RNA abundance in **transcripts per million**
# (TPM). We use the unstranded TPM column. Each row identifies a gene by
# its Ensembl ID, while the TF list and the promoter mapping use gene
# names. We first check how often several IDs share a name.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
step_start = time.perf_counter()

# Select expression files from the same cohort. A TF can have expression
# measurements even if no probe mapped to its promoter.
expression_file_ids = cohort["expression_file_id"].implode()
expression_long = (
    pl.scan_parquet(expression_path)
    .select("file_id", "gene_id", "gene_name", "tpm_unstranded")
    .filter(
        pl.col("file_id").cast(pl.String).is_in(expression_file_ids)
        & pl.col("gene_name").cast(pl.String).is_in(tf_names.implode())
    )
    .with_columns(pl.col("file_id", "gene_id", "gene_name").cast(pl.String))
    .collect(engine="streaming")
)

# Count each ID once across all samples.
ids_per_name = expression_long.group_by("gene_name").agg(pl.col("gene_id").n_unique())
multi_id_names = ids_per_name.filter(pl.col("gene_id") > 1).sort("gene_name")
print(
    f"TF gene names found in the expression data: "
    f"{ids_per_name.height:,} of {tf_names.len():,}"
)
print(f"Names with several Ensembl IDs (TPMs summed): {multi_id_names.height}")
print(multi_id_names)

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# #### Sum TPMs within each gene name
#
# For a name such as SHOX, two Ensembl IDs contribute to the total RNA
# abundance in a sample. Sum their TPMs before pivoting. The resulting
# expression table has the same layout as the methylation table, though
# the two layers can cover different sets of genes.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# Group by file as well as gene name to keep samples separate.
expression_per_tf = expression_long.group_by("file_id", "gene_name").agg(
    pl.col("tpm_unstranded").sum().alias("tpm")
)

expression_wide = expression_per_tf.pivot(
    on="gene_name", index="file_id", values="tpm"
).rename({"file_id": "expression_file_id"})
expression_tfs = sorted(
    name for name in expression_wide.columns if name != "expression_file_id"
)

print(f"Expression features: {len(expression_tfs):,} TFs for {expression_wide.height} samples")
del expression_long

record_step("4 TF expression", step_start)

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# ### A5. Combine both layers
#
# The cohort table links each sample barcode to its two file IDs. We use
# those IDs to bring the measurements onto the same row. The suffixes in
# `TP53_methylation` and `TP53_expr` tell us which assay supplied each value.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
step_start = time.perf_counter()

# Add suffixes before the joins so a gene shared by both layers retains
# a distinct column for each measurement.
methylation_features = methylation_wide.select(
    "methylation_file_id",
    *[pl.col(tf).alias(f"{tf}_methylation") for tf in methylation_tfs],
)
expression_features = expression_wide.select(
    "expression_file_id",
    *[pl.col(tf).alias(f"{tf}_expr") for tf in expression_tfs],
)

# Keep one row per paired sample, even if a measurement is missing.
analysis_dataset = (
    cohort.join(methylation_features, on="methylation_file_id", how="left")
    .join(expression_features, on="expression_file_id", how="left")
    .rename({"sample_submitter_id": "TCGA_barcode"})
    .sort("TCGA_barcode")
)

analysis_path.parent.mkdir(parents=True, exist_ok=True)
analysis_dataset.write_parquet(analysis_path, compression="zstd")

methylation_columns = [c for c in analysis_dataset.columns if c.endswith("_methylation")]
expression_columns = [c for c in analysis_dataset.columns if c.endswith("_expr")]
shared_tfs = set(methylation_tfs) & set(expression_tfs)

print(f"Wrote {analysis_path}")
print(f"Shape: {analysis_dataset.height} samples x {analysis_dataset.width} columns")
print(f"  methylation features: {len(methylation_columns):,}")
print(f"  expression features:  {len(expression_columns):,}")
print(f"  TFs in both layers:   {len(shared_tfs):,}")

record_step("5 Analysis dataset", step_start)

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# #### How complete is the sample table?
#
# Measure missingness **per feature** across samples. The overall rate
# can hide a small number of promoters with many gaps. The 20% count
# anticipates the methylation filter in B1.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
def describe_missingness(columns, layer):
    """Report overall missingness and count features above each threshold."""
    # Each column contributes one fraction. Every column has the same
    # number of samples, so their mean is the overall missing fraction.
    missing_fractions = analysis_dataset.select(
        pl.col(columns).null_count() / analysis_dataset.height
    )
    missing_share = pl.Series(missing_fractions.row(0))

    print(f"\n{layer}: {len(columns):,} features")
    print(f"  missing values overall:        {missing_share.mean():.3%}")
    print(f"  features with any missing:     {(missing_share > 0).sum():,}")
    print(f"  features with > 20% missing:   {(missing_share > 0.2).sum():,}")


describe_missingness(methylation_columns, "Methylation")
describe_missingness(expression_columns, "Expression")

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# ## B. Fit the pooled network
#
# If you already built the sample table with these settings, run Setup
# and resume here. Both cleaning functions in
# `dragon_brca.model` preserve sample order. They select features
# independently, so a gene may contribute one or two nodes to the network.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
import numpy as np

from dragon_brca import model

# Reload the saved table so a resumed run uses the same inputs as a full run.
analysis_dataset = pl.read_parquet(analysis_path)
print(f"Analysis dataset: {analysis_dataset.height} samples x {analysis_dataset.width} columns")

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# ### B1. Clean promoter methylation
#
# 1. Drop features missing in more than 20% of samples. Drop constant
#    features because scaling would require division by zero.
# 2. Fill each remaining gap with that promoter's mean across samples.
#    In step A3 we averaged probes within a sample. Here we average
#    sample means down a single column.
# 3. Rank the values in each column, giving ties their average rank. For
#    `n` samples, map each rank to the standard normal quantile at
#    `rank / (n + 1)`. This preserves order and keeps both extremes
#    away from probabilities 0 and 1.
# 4. Standardize each transformed column. Check below for zero missing
#    values, means near zero and sample standard deviations of one.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
step_start = time.perf_counter()

# Count the features that pass the missingness rule. clean_methylation
# applies that rule internally and removes constants before transforming.
all_methylation = model.columns_with_suffix(analysis_dataset, model.METHYLATION_SUFFIX)
methylation_selected = model.select_methylation_features(analysis_dataset)
methylation_clean = model.clean_methylation(analysis_dataset)

# Exclude the barcode from both the feature count and the numerical checks.
methylation_values = methylation_clean.drop(model.SAMPLE_ID)
too_many_gaps = len(all_methylation) - len(methylation_selected)
constant_methylation = len(methylation_selected) - methylation_values.width

print(f"Methylation features in the analysis dataset: {len(all_methylation):>5,}")
print(f"  dropped, > 20% missing:                     {too_many_gaps:>5,}")
print(f"  dropped, constant:                          {constant_methylation:>5,}")
print(f"  kept:                                       {methylation_values.width:>5,}")

# axis=0 summarizes samples within each feature. ddof=1 matches R's sample SD.
values = methylation_values.to_numpy()
largest_abs_mean = np.abs(values.mean(axis=0)).max()
sample_sd = values.std(axis=0, ddof=1)
print(
    f"Check: missing values {np.isnan(values).sum()}, "
    f"largest |mean| {largest_abs_mean:.1e}, "
    f"sd range {sample_sd.min():.6f}–{sample_sd.max():.6f}"
)

record_step("B1 Clean methylation", step_start)

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# ### B2. Clean expression
#
# A gene with very little expression in most samples gives us little
# information about how expression varies across tumors. Keep a gene if
# its TPM exceeds 1 in **more than** 20% of samples. The cleaning function
# requires complete values for these genes and drops constant columns.
#
# The natural logarithm compresses large TPM values. Adding one before
# taking the logarithm maps zero TPM to zero. We then standardize each
# column as we did for methylation.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
step_start = time.perf_counter()

# Count losses to the abundance filter separately from losses to zero variance.
all_expression = model.columns_with_suffix(analysis_dataset, model.EXPRESSION_SUFFIX)
expression_selected = model.select_expression_features(analysis_dataset)
expression_clean = model.clean_expression(analysis_dataset)

expression_count = expression_clean.drop(model.SAMPLE_ID).width
low_expression = len(all_expression) - len(expression_selected)
constant_expression = len(expression_selected) - expression_count

print(f"Expression features in the analysis dataset:  {len(all_expression):>5,}")
print(f"  dropped, TPM > 1 in <= 20% of samples:      {low_expression:>5,}")
print(f"  dropped, constant:                          {constant_expression:>5,}")
print(f"  kept:                                       {expression_count:>5,}")

record_step("B2 Clean expression", step_start)

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# ### B3. What does an edge measure?
#
# Each retained feature becomes a node. DRAGON estimates a **partial
# correlation** for every pair of nodes. For our TP53 pair, a negative
# value would mean that higher promoter methylation tends to accompany
# lower expression after accounting for the other features in the fit.
# The association is undirected and cannot establish causation.
#
# We have more features than samples. To stabilize the covariance matrix
# before inversion, netZooPy estimates a **shrinkage penalty** (λ) for each
# layer. Larger penalties pull off-diagonal covariances closer to zero.
# DRAGON derives the partial correlations from the inverse of this
# regularized matrix.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# #### From partial correlations to adjusted p-values
#
# With `m` methylation features and `e` expression features, we can
# divide the tests into three **blocks**. Within a layer, we divide by
# two because reversing the endpoints gives the same pair.
#
# | Block | Endpoints | Number of tests |
# | --- | --- | --- |
# | Methylation | Two different promoters | `m × (m − 1) / 2` |
# | Expression | Two different expression features | `e × (e − 1) / 2` |
# | Cross-layer | One promoter and one expression feature | `m × e` |
#
# Under the null hypothesis of no association, how often would we see
# a partial correlation at least this large in magnitude? The two-sided
# p-value answers that question. Ten null simulations estimate the
# degrees of freedom (κ) of the null distribution for each block.
# With many features and few samples, the simulated correlations can
# cluster tightly around zero. A narrow distribution needs a large κ.
# We solve the same likelihood equation as netZooPy, doubling the upper
# limit when its initial range (up to 1,000 times the sample count)
# misses the solution.
#
# The **false discovery rate** (FDR) is the expected fraction of false
# positives among discoveries. To control it, the model ranks the raw
# p-values within each block and applies the Benjamini–Hochberg adjustment.
# A cross-layer pair therefore gets its adjusted p-value (`p_adjusted`)
# from the family of all cross-layer tests, including pairs of different genes.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
step_start = time.perf_counter()

# The fit checks that the barcodes match row for row. It places methylation
# first on both axes of the correlation and p-value matrices.
fit = model.fit_dragon(methylation_clean, expression_clean)

# Two penalties describe the layers. Three κ estimates describe the two
# within-layer blocks and the cross-layer block.
print(f"λ methylation: {fit.lambdas[0]:.6f}")
print(f"λ expression:  {fit.lambdas[1]:.6f}")
kappa_summary = ", ".join(f"{kappa:,.0f}" for kappa in fit.kappa)
print(f"κ (methylation, expression, cross): {kappa_summary}")

# For large κ, SciPy's hypergeometric function can return NaN. The timed
# p-value step uses the regularized incomplete beta function instead.
for call, seconds in fit.seconds.items():
    print(f"{call:<36} {seconds:7.1f} s")

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# #### Save the complete fit
#
# In `data/python/processed/<PROJECT>/pooled/`, `dragon_input.parquet`
# holds the cleaned sample table and `run_metadata.json` records the
# cohort settings, feature counts, model estimates and timings.
# Each row of `edges.parquet` represents one unordered pair of distinct
# features. We save **every tested pair** so later analyses can choose
# their own cutoffs.
#
# For example, the original Python BRCA fit retained 1,556 methylation
# and 1,313 expression features. Among its 4,114,146 pairs, the TP53
# promoter and expression nodes had a partial correlation near 0.009
# and an adjusted p-value near 1. The same TF list starts each fit,
# but a gene can pass the expression filter in one cohort and fail in
# another. The number of pairs therefore varies across projects.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
from importlib.metadata import version
import json

pooled_dir.mkdir(parents=True, exist_ok=True)

dragon_input = methylation_clean.join(expression_clean, on=model.SAMPLE_ID, how="inner")
dragon_input.write_parquet(pooled_dir / "dragon_input.parquet", compression="zstd")

# edges() reads the upper triangle once. For a cross-layer pair, feature_1
# is the methylation feature and feature_2 is the expression feature.
fit.edges().write_parquet(pooled_dir / "edges.parquet", compression="zstd")

# Save the feature counts before and after cleaning alongside the estimates.
run_metadata = {
    "project": PROJECT,
    "sample_type": SAMPLE_TYPE,
    "sex_at_birth": SEX_AT_BIRTH,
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
    "p_value": (
        "model.estimate_p_values: netZooPy kappa likelihood with adaptive upper bound, "
        "null distribution evaluated with the regularized incomplete beta function"
    ),
    "p_adjusted": "Benjamini-Hochberg, separately per block",
}
(pooled_dir / "run_metadata.json").write_text(json.dumps(run_metadata, indent=2) + "\n")

print(f"Wrote to {pooled_dir}:")
for path in sorted(pooled_dir.iterdir()):
    print(f"  {path.name:<22} {path.stat().st_size / 1024**2:8.1f} MiB")

record_step("B3 DRAGON fit", step_start)
