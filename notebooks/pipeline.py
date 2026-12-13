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
# # From breast tumor samples to a DRAGON network
#
# Across breast tumors, do samples with more methylation near the start of
# a gene also express less of that gene? Consider **TP53**, a gene that
# encodes a transcription factor (TF), a protein that regulates transcription.
# We can measure methylation in its **promoter**, the region near where
# transcription begins, and measure how much TP53 RNA the sample contains.
#
# We use the breast cancer cohort of The Cancer Genome Atlas (TCGA-BRCA).
# Each assay contributes a **layer** of measurements. Each column we derive
# from an assay is a **feature**. For example, `TP53_methylation` and
# `TP53_expr` are two features of the same gene.
#
# 1. **Build the sample table.** Match the assays and summarize each one
#    into a row of features per tumor sample.
# 2. **Fit a pooled network.** Use all eligible samples together, across
#    tumor subtypes. DRAGON estimates how each pair of features relates
#    after accounting for the others.
# 3. **Compare networks.** Check how the Python fit and the original
#    pipeline agree on association strengths and significant edges.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# ## Setup
#
# From the repository root, run `uv sync` and then
# `uv run python -m dragon_brca.download all` to prepare the Parquet files
# in `data/python/parquet/`. Only the final comparison needs the original
# results in `data/processed/Pooled5/`.
#
# Start with a fresh kernel. The numerical libraries read their thread
# settings when they load, so we set one thread per physical core first.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
from dragon_brca.resources import set_thread_limits

# This call must precede the Polars and NumPy imports.
thread_count = set_thread_limits()

import time

import polars as pl

from dragon_brca import paths

print(f"Threads per numerical library: {thread_count}")
print(f"Polars {pl.__version__}")

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# ### Locate the two assays and start a timing log
#
# The assay files are large. We keep their paths here and read only the
# columns needed at each step. The final cell summarizes the time spent
# in each step we run.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
step_seconds = {}


def record_step(name, start):
    """Record and print elapsed time since the step started."""
    seconds = time.perf_counter() - start
    step_seconds[name] = seconds
    print(f"[{name}] {seconds:.1f} s")


methylation_path = paths.parquet_path("methylation")
expression_path = paths.parquet_path("expression")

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
# Keep primary tumors from female patients. When an assay has several
# files for the same sample, the lowest file ID gives us a reproducible
# choice. We then match on `sample_submitter_id`. Matching on case alone
# could pair measurements from different samples of the same patient.
#
# Follow the counts from files to distinct samples to samples with both
# assays. A patient can still appear in more than one row.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
def choose_one_file_per_sample(files, layer):
    """Choose one file for each eligible sample and report the counts."""
    candidates = files.filter(
        (pl.col("sample_type") == "Primary Tumor")
        & (pl.col("sex_at_birth") == "female")
    )

    # Sorting before grouping makes the choice independent of input order.
    chosen = (
        candidates.sort("file_id")
        .group_by("sample_submitter_id", maintain_order=True)
        .first()
    )
    print(
        f"{layer}: {candidates.height} female primary-tumor files "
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
# ### A5. Combine both layers and annotate the samples
#
# The cohort table links each sample barcode to its two file IDs. We use
# those IDs to bring the measurements onto the same row. The suffixes in
# `TP53_methylation` and `TP53_expr` tell us which assay supplied each value.
#
# PAM50 assigns breast tumors to molecular subtypes based on expression.
# We keep the subtype label for later analyses. The pooled fit includes
# samples with missing labels and uses only the two assay layers as inputs.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
step_start = time.perf_counter()

# The first 16 characters of a PanCancerAtlas aliquot barcode identify
# the sample, matching the barcode we used to pair the assays.
subtypes = (
    pl.read_parquet(paths.parquet_path("subtypes"), columns=["pan.samplesID", "Subtype_mRNA"])
    .with_columns(pl.col("pan.samplesID").str.slice(0, 16).alias("sample_submitter_id"))
    .select("sample_submitter_id", "Subtype_mRNA")
)

# A repeated barcode would duplicate a sample in the join.
assert subtypes["sample_submitter_id"].is_unique().all()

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

# Left joins preserve every cohort row, even when a subtype is unknown.
analysis_dataset = (
    cohort.join(subtypes, on="sample_submitter_id", how="left")
    .join(methylation_features, on="methylation_file_id", how="left")
    .join(expression_features, on="expression_file_id", how="left")
    .rename({"sample_submitter_id": "TCGA_barcode"})
    .sort("TCGA_barcode")
)

# Save the untransformed values so later analyses can clean a subset of samples.
analysis_path = paths.interim_dir() / "analysis_dataset.parquet"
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
# The PAM50 counts describe the cohort composition. For the assays,
# measure missingness **per feature** across samples. The overall rate
# can hide a small number of promoters with many gaps. The 20% count
# anticipates the methylation filter in B1.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
print("PAM50 subtype (Subtype_mRNA):")
print(analysis_dataset["Subtype_mRNA"].value_counts().sort("count", descending=True))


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
# ## B. Fit and interpret the pooled network
#
# If `data/python/interim/analysis_dataset.parquet` already exists, you
# can run Setup and resume here. Both cleaning functions in
# `dragon_brca.model` preserve sample order. They select features
# independently, so a gene may contribute one or two nodes to the network.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
import numpy as np

from dragon_brca import model

# Reload the saved table so a resumed run uses the same inputs as a full run.
analysis_dataset = pl.read_parquet(paths.interim_dir() / "analysis_dataset.parquet")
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
# In `data/python/processed/pooled/`, `dragon_input.parquet` holds the
# cleaned sample table and `run_metadata.json` records the model settings
# and timings. Each row of `edges.parquet` represents one unordered pair
# of distinct features. The 1,556 methylation and 1,313 expression features
# in the saved run yield 4,114,146 pairs across the three blocks.
#
# We save **every tested pair** so that later analyses can choose their
# own cutoffs. For example, the pooled run gives the TP53 pair a partial
# correlation of about 0.009 and an adjusted p-value near 1. Its row
# remains available even though it passes neither filter below.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
from importlib.metadata import version
import json

pooled_dir = paths.processed_dir() / "pooled"
pooled_dir.mkdir(exist_ok=True)

dragon_input = methylation_clean.join(expression_clean, on=model.SAMPLE_ID, how="inner")
dragon_input.write_parquet(pooled_dir / "dragon_input.parquet", compression="zstd")

# edges() reads the upper triangle once. For a cross-layer pair, feature_1
# is the methylation feature and feature_2 is the expression feature.
fit.edges().write_parquet(pooled_dir / "edges.parquet", compression="zstd")

# Save the feature counts before and after cleaning alongside the estimates.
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
    "p_value": (
        "model.estimate_p_values: netZooPy's kappa estimate, null distribution "
        "evaluated with the regularized incomplete beta function"
    ),
    "p_adjusted": "Benjamini-Hochberg, separately per block",
}
(pooled_dir / "run_metadata.json").write_text(json.dumps(run_metadata, indent=2) + "\n")

print(f"Wrote to {pooled_dir}:")
for path in sorted(pooled_dir.iterdir()):
    print(f"  {path.name:<22} {path.stat().st_size / 1024**2:8.1f} MiB")

record_step("B3 DRAGON fit", step_start)

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# ### B4. How closely do the two networks agree?
#
# **Pooled5** is the pooled fit from the original R pipeline on `master`.
# In the output, *ours* means the Python fit and *reference* means Pooled5.
# We first compare the samples and features. Differences in these inputs
# can affect shrinkage, partial correlations and the set of significant
# edges, which we compare in turn.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
step_start = time.perf_counter()

reference_dir = paths.REPO_ROOT / "data" / "processed" / "Pooled5"


def read_reference_matrix(name):
    """Return the feature names and values from a reference TSV matrix."""
    table = pl.read_csv(reference_dir / name, separator="\t")
    names = table[:, 0].to_list()
    # Later we will use a single index to select both rows and columns.
    assert names == table.columns[1:], "row and column labels differ"
    return names, table.drop(table.columns[0]).to_numpy()


# Only the barcode column is needed to compare cohort membership.
reference_samples = pl.read_csv(
    reference_dir / "dragon_input_mat.tsv", separator="\t", columns=[model.SAMPLE_ID]
)[model.SAMPLE_ID].to_list()

# The two square matrices must describe the same features in the same order.
reference_features, reference_r = read_reference_matrix("dragon_mat.tsv")
reference_adjusted_names, reference_adjusted = read_reference_matrix("dragon_adj_p.tsv")
assert reference_adjusted_names == reference_features
reference_metadata = json.loads((reference_dir / "run_metadata.json").read_text())

# R's make.names changed NKX2-1 to NKX2.1. Prefer exact matches so genes
# such as AC023509.3 keep their dots.
our_feature_set = set(fit.features)
renamed = {}
for name in reference_features:
    if name in our_feature_set:
        continue

    dashed = name.replace(".", "-")
    if dashed in our_feature_set:
        renamed[name] = dashed
reference_features = [renamed.get(name, name) for name in reference_features]
print(
    f"Reference names translated back from '.' to '-': {len(renamed)}, "
    f"e.g. {list(renamed.items())[:3]}\n"
)


def compare_sets(label, ours, reference, examples=8):
    """Print the overlap and items unique to each set."""
    ours = set(ours)
    reference = set(reference)
    only_ours = sorted(ours - reference)
    only_reference = sorted(reference - ours)

    print(
        f"{label}: ours {len(ours):,}, reference {len(reference):,} -> "
        f"shared {len(ours & reference):,}, only ours {len(only_ours):,}, "
        f"only reference {len(only_reference):,}"
    )
    if only_ours:
        print(f"    only ours, e.g.:      {only_ours[:examples]}")
    if only_reference:
        print(f"    only reference, e.g.: {only_reference[:examples]}")


reference_version = reference_metadata["netzoopy_version"]
print(f"netZooPy: ours {version('netzoopy')}, reference {reference_version}\n")
compare_sets("Samples", fit.samples, reference_samples)
compare_sets(
    "Methylation features",
    fit.methylation_features,
    [name for name in reference_features if name.endswith(model.METHYLATION_SUFFIX)],
)
compare_sets(
    "Expression features",
    fit.expression_features,
    [name for name in reference_features if name.endswith(model.EXPRESSION_SUFFIX)],
)

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# #### Compare shrinkage by layer
#
# The signed difference is the Python penalty minus the reference penalty.
# A positive difference means that the Python fit applies stronger
# shrinkage in that layer.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# Both runs store their penalties in methylation, expression order.
for layer, ours, reference in zip(
    ["methylation", "expression"], fit.lambdas, reference_metadata["lambdas"]
):
    print(
        f"λ {layer:<12} ours {ours:.6f}   reference {reference:.6f}   "
        f"difference {ours - reference:+.6f}"
    )

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# #### Compare association strengths on shared features
#
# A matrix position can refer to different genes in the two runs. First
# align both matrices by feature name. We keep the original estimates, so
# each partial correlation still accounts for that fit's full feature set.
#
# Pearson's correlation across pairs measures how closely the two sets of
# estimates track each other. The median and maximum absolute differences
# show the size of typical and extreme discrepancies. The final table
# identifies the pairs with the largest differences.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
# Choose one common order, following the Python fit.
our_features = fit.features
reference_index = {name: i for i, name in enumerate(reference_features)}
shared_features = [name for name in our_features if name in reference_index]

# Look up the positions independently because the reference order can differ.
our_index = {name: i for i, name in enumerate(our_features)}
our_positions = [our_index[name] for name in shared_features]
reference_positions = [reference_index[name] for name in shared_features]

# np.ix_ selects the square submatrix of all combinations of these positions.
our_shared_r = fit.partial_correlation[np.ix_(our_positions, our_positions)]
reference_shared_r = reference_r[np.ix_(reference_positions, reference_positions)]

# The two triangles mirror each other. k=1 skips the diagonal of self-pairs.
rows, columns = np.triu_indices(len(shared_features), k=1)
shared_feature_names = np.array(shared_features)

# Methylation comes first. If the second feature is methylation, both are.
# If the first feature is expression, the second must be expression too.
pair_block = (
    pl.when(pl.col("feature_2").str.ends_with(model.METHYLATION_SUFFIX))
    .then(pl.lit("methylation"))
    .when(pl.col("feature_1").str.ends_with(model.EXPRESSION_SUFFIX))
    .then(pl.lit("expression"))
    .otherwise(pl.lit("cross"))
)

shared_pairs = pl.DataFrame(
    {
        "feature_1": shared_feature_names[rows],
        "feature_2": shared_feature_names[columns],
        "r_ours": our_shared_r[rows, columns],
        "r_reference": reference_shared_r[rows, columns],
    }
).with_columns(
    layers=pair_block,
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

correlations = np.corrcoef(shared_pairs["r_ours"], shared_pairs["r_reference"])
print(f"\nAll shared pairs: Pearson r = {correlations[0, 1]:.4f}")

print("\nLargest differences:")
with pl.Config(tbl_rows=15, fmt_str_lengths=30):
    print(shared_pairs.sort(pl.col("difference").abs(), descending=True).head(15))


# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# #### Which pairs count as significant edges?
#
# The paper uses two separate filters. Each starts from all tested pairs
# in a fit and uses the **adjusted** p-values from B3. The all-pairs
# comparison uses one cutoff across the three separately adjusted blocks.
# Neither filter imposes a sign or magnitude requirement on the correlation.
#
# | Comparison | Eligible pairs | Keep when |
# | --- | --- | --- |
# | All pairs | Within either layer or across layers | `p_adjusted < 0.005` |
# | Cross-layer only | One methylation and one expression feature | `p_adjusted < 0.05` |
#
# For example, the pooled CENPX promoter–expression pair has an adjusted
# p-value of about 0.017. It passes only the cross-layer filter. A
# cross-layer pair below 0.005 passes both. A value exactly at a cutoff
# fails that comparison. Cross-layer pairs can connect different genes.
#
# When an edge appears in only one network, check whether both endpoints
# exist in the other network. If either is absent, the other fit could
# never have tested that pair. Otherwise, the pair passed the cutoff
# in only one fit.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
def edge_set(names, p_adjusted, threshold, cross_only):
    """Select significant undirected edges from one fit's adjusted p-values."""
    # The diagonal contains zeros. Exclude it and take only one copy of
    # each pair from the symmetric matrix.
    passes_cutoff = p_adjusted < threshold
    rows, columns = np.nonzero(np.triu(passes_cutoff, k=1))

    edges = set()
    for row, column in zip(rows, columns):
        first = names[row]
        second = names[column]

        if cross_only:
            first_is_methylation = first.endswith(model.METHYLATION_SUFFIX)
            second_is_methylation = second.endswith(model.METHYLATION_SUFFIX)
            if first_is_methylation == second_is_methylation:
                continue

        # Sorting makes (A, B) and (B, A) equal even if matrix orders differ.
        edges.add(tuple(sorted((first, second))))

    return edges


def count_untested_edges(edges, other_features):
    """Count pairs with at least one endpoint absent from the other fit."""
    available = set(other_features)
    return sum(1 for first, second in edges if first not in available or second not in available)


def compare_edges(label, threshold, cross_only):
    """Report the overlap and explain how many unique edges lacked a test."""
    ours = edge_set(fit.features, fit.p_adjusted, threshold, cross_only)
    reference = edge_set(reference_features, reference_adjusted, threshold, cross_only)

    only_ours = ours - reference
    only_reference = reference - ours
    untested_in_reference = count_untested_edges(only_ours, reference_features)
    untested_in_ours = count_untested_edges(only_reference, fit.features)

    print(f"{label}: ours {len(ours):,}, reference {len(reference):,}")
    print(f"  shared:         {len(ours & reference):>6,}")
    print(
        f"  only ours:      {len(only_ours):>6,}  "
        f"(of these, with a feature not in the reference: {untested_in_reference:,})"
    )
    print(
        f"  only reference: {len(only_reference):>6,}  "
        f"(of these, with a feature not in ours: {untested_in_ours:,})"
    )


# Start from the complete matrices both times. The second comparison
# includes cross-layer edges that missed the stricter all-pairs cutoff.
compare_edges("Edges at FDR < 0.005, all pairs", 0.005, cross_only=False)
print()
compare_edges("Edges at FDR < 0.05, cross-layer pairs", 0.05, cross_only=True)

record_step("B4 Comparison", step_start)

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# ## Reading the results
#
# In the saved run, the two fits share 632 of the 679 cross-layer edges
# selected in Python. Of the 47 remaining edges, 11 involve a feature
# absent from Pooled5. That leaves 36 pairs tested in both fits that
# passed the 0.05 cutoff only in Python.
#
# To return to the opening question across all TFs, continue with
# [same-gene edges](same_gene_edges.ipynb). To examine how the pooled
# associations vary across PAM50 groups, see
# [subtype networks](subtype_networks.ipynb).

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% [markdown]
# ## Runtime and peak memory
#
# The total sums the timed steps run since Setup. The peak resident
# memory covers the kernel's entire lifetime, including any earlier
# work in the same session.

# %% | %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
import resource

for name, seconds in step_seconds.items():
    print(f"{name:<30} {seconds:7.1f} s")
print(f"{'Total':<30} {sum(step_seconds.values()):7.1f} s")

# Linux reports peak resident memory in KiB. Divide by 1024 twice for GiB.
peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
print(f"Peak RSS of the kernel: {peak_rss_gib:.2f} GiB")
