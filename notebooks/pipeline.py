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
# **A2, preprocessing** (this part):
#
# 1. Cohort: which tumor samples we use, and one file per sample and layer.
# 2. Probe → promoter gene: which 450K probes lie in a gene's promoter.
# 3. Mean promoter methylation per transcription factor (TF).
# 4. TF expression (TPM).
# 5. The analysis dataset: one row per sample, all features side by side.
#
# The R scripts on `master` (`src/preprocessing/2–7`) only tell us which steps
# exist and which constants they use. Each step here is done in the simplest
# reasonable way, not copied line by line.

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
