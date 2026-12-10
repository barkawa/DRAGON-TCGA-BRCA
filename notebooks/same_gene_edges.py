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
# # C1: same-gene edges
#
# **Question.** Is the expression of a transcription factor (TF) negatively
# partially correlated with the methylation of its own promoter?
#
# Biology expects this: methylation of a promoter tends to silence
# transcription, so samples with a more methylated promoter of gene X should
# express less X. DRAGON estimates *partial* correlations, i.e. correlations
# after accounting for all other features, so a same-gene edge is a direct
# association between the two layers of one gene.
#
# **Plan of this notebook:**
#
# 1. Load the cross-layer pairs (methylation ↔ expression) of the pooled network
#    that `pipeline.ipynb` wrote.
# 2. Pick the same-gene pairs `<GENE>_methylation` ↔ `<GENE>_expr`.
# 3. Plot their partial correlations next to those of all other cross-layer
#    pairs (different genes), which serve as the background.
# 4. Count the significant same-gene edges by sign and compare with the paper
#    (307 negative, 26 positive).

# %% [markdown]
# ## Setup
#
# As in `pipeline.ipynb`: the thread limits must be set before NumPy or Polars
# is imported. The figures go to `reports/figures/python/`.

# %%
from dragon_brca.resources import set_thread_limits

thread_count = set_thread_limits()

import json

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from dragon_brca import paths

print(f"Threads per numerical library: {thread_count}")

network_dir = paths.processed_dir() / "pooled"
figure_dir = paths.REPO_ROOT / "reports" / "figures" / "python"
figure_dir.mkdir(parents=True, exist_ok=True)

# An edge is a pair with a Benjamini-Hochberg adjusted p-value below this.
FDR_THRESHOLD = 0.05

# %% [markdown]
# ## 1. Load the cross-layer pairs
#
# `edges.parquet` holds every pair of features once (upper triangle), with a
# column `layers` that says which block the pair belongs to. We need only the
# `cross` block. In a cross pair, `feature_1` is always the methylation feature
# and `feature_2` the expression feature.
#
# Note on significance: `p_adjusted` was computed with Benjamini–Hochberg
# **within the cross block**, i.e. over all ~2 million cross pairs, not only
# over the same-gene pairs. A same-gene pair therefore has to pass the same bar
# as any other cross pair.

# %%
metadata = json.loads((network_dir / "run_metadata.json").read_text())
print(f"Network fitted on {metadata['samples']} samples, "
      f"{metadata['methylation_variables']} methylation and "
      f"{metadata['expression_variables']} expression features")

cross_pairs = (
    pl.scan_parquet(network_dir / "edges.parquet")
    .filter(pl.col("layers") == "cross")
    .select("feature_1", "feature_2", "partial_correlation", "p_adjusted")
    .collect()
)
print(f"Cross-layer pairs: {cross_pairs.height:,}")
cross_pairs.head()

# %% [markdown]
# ## 2. Same-gene pairs
#
# Stripping the suffixes `_methylation` and `_expr` gives the gene name of each
# side. A pair is a same-gene pair when both names agree. Every gene that is in
# both cleaned layers gives exactly one such pair.
#
# The feature columns are categorical, so they are cast to plain strings before
# the string operations.

# %%
cross_pairs = cross_pairs.with_columns(
    methylation_gene=pl.col("feature_1").cast(pl.String).str.strip_suffix("_methylation"),
    expression_gene=pl.col("feature_2").cast(pl.String).str.strip_suffix("_expr"),
    significant=pl.col("p_adjusted") < FDR_THRESHOLD,
)
cross_pairs = cross_pairs.with_columns(
    same_gene=pl.col("methylation_gene") == pl.col("expression_gene"),
)

same_gene = cross_pairs.filter(pl.col("same_gene"))
other_pairs = cross_pairs.filter(~pl.col("same_gene"))

genes_in_both_layers = set(cross_pairs["methylation_gene"].unique()) & set(
    cross_pairs["expression_gene"].unique()
)
print(f"Genes in both layers: {len(genes_in_both_layers):,}")
print(f"Same-gene pairs:      {same_gene.height:,}")
print(f"Other cross pairs:    {other_pairs.height:,}")

# %% [markdown]
# ## 3. Chart: partial correlations of same-gene vs. other cross pairs
#
# Two histograms side by side, with the same bins and the same x-axis:
#
# - **Left, same-gene pairs** (~1,300 pairs): number of pairs per bin on a
#   linear scale.
# - **Right, all other cross pairs** (~2 million pairs, the background): these
#   are about 1,600 times more pairs and nearly all of them lie very close to 0,
#   so a linear scale would show one spike. The y-axis is therefore
#   **logarithmic** (number of pairs per bin), which keeps the tails and the few
#   significant pairs visible.
#
# In both panels the significant pairs (FDR < 0.05) are drawn as a second
# histogram on top of all pairs. They are a subset, so in every bin the orange
# bar is the significant part and the blue rest is the non-significant part.
# The dashed line marks r = 0.

# %%
BIN_WIDTH = 0.01
# Bins cover the range of both groups, rounded outwards to whole bins.
lowest = cross_pairs["partial_correlation"].min()
highest = cross_pairs["partial_correlation"].max()
bins = np.arange(
    np.floor(lowest / BIN_WIDTH) * BIN_WIDTH,
    np.ceil(highest / BIN_WIDTH) * BIN_WIDTH + BIN_WIDTH / 2,
    BIN_WIDTH,
)

# Colours: the first two slots of a colour-blind-safe categorical palette.
COLOR_ALL = "#257de0"  # blue: all pairs (the visible part = not significant)
COLOR_SIGNIFICANT = "#f47230"  # orange: significant pairs
COLOR_TEXT = "#191919"
COLOR_MUTED = "#666666"


def plot_histogram(axis, pairs, title, log_scale):
    """Histogram of all pairs, with the significant ones drawn on top."""
    r_all = pairs["partial_correlation"].to_numpy()
    r_significant = pairs.filter(pl.col("significant"))["partial_correlation"].to_numpy()

    # A thin white edge separates neighbouring bars.
    bar_style = dict(bins=bins, edgecolor="white", linewidth=0.4, log=log_scale)
    axis.hist(r_all, color=COLOR_ALL, label=f"FDR ≥ {FDR_THRESHOLD}", **bar_style)
    axis.hist(r_significant, color=COLOR_SIGNIFICANT, label=f"FDR < {FDR_THRESHOLD}", **bar_style)

    axis.axvline(0, color=COLOR_TEXT, linestyle="--", linewidth=1)
    axis.set_title(
        f"{title}\n{len(r_all):,} pairs, {len(r_significant):,} with FDR < {FDR_THRESHOLD}",
        fontsize=10,
        color=COLOR_TEXT,
    )
    axis.set_xlabel("Partial correlation r", color=COLOR_TEXT)

    # Recessive axes: no top/right spines, light grid behind the bars.
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(COLOR_MUTED)
    axis.tick_params(colors=COLOR_MUTED)
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    axis.set_axisbelow(True)


figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True)

plot_histogram(left, same_gene, "Same gene (methylation ↔ expression of one TF)", log_scale=False)
left.set_ylabel("Number of pairs (linear)", color=COLOR_TEXT)

plot_histogram(right, other_pairs, "Other cross pairs (different genes)", log_scale=True)
right.set_ylabel("Number of pairs (log scale)", color=COLOR_TEXT)

left.legend(frameon=False, loc="upper left")
figure.suptitle(
    "Partial correlation between promoter methylation and expression, pooled network",
    fontsize=11,
    color=COLOR_TEXT,
)
figure.tight_layout()

figure.savefig(figure_dir / "same_gene_edges.png", dpi=150)
figure.savefig(figure_dir / "same_gene_edges.svg")
plt.show()

# %% [markdown]
# ## 4. Numbers
#
# Two groups are compared:
#
# - **same gene**: the methylation and expression of the same TF;
# - **other cross pairs**: methylation of one TF and expression of a different
#   TF.
#
# For each group: the number of pairs, the median r over all pairs, the number
# (and percentage) of significant edges (FDR < 0.05), split by sign, and the median r of the
# significant edges only. The median of all pairs says where the bulk of the
# distribution lies; the median of the significant edges says how strong a
# typical edge is.

# %%
summary = (
    cross_pairs.group_by("same_gene")
    .agg(
        pairs=pl.len(),
        median_r=pl.col("partial_correlation").median(),
        significant=pl.col("significant").sum(),
        significant_percent=100 * pl.col("significant").mean(),
        significant_negative=(pl.col("significant") & (pl.col("partial_correlation") < 0)).sum(),
        significant_positive=(pl.col("significant") & (pl.col("partial_correlation") > 0)).sum(),
        median_r_significant=pl.col("partial_correlation").filter(pl.col("significant")).median(),
    )
    .with_columns(
        group=pl.when(pl.col("same_gene")).then(pl.lit("same gene")).otherwise(pl.lit("other cross pairs"))
    )
    .sort("same_gene", descending=True)
    .drop("same_gene")
    .select("group", pl.exclude("group"))
)
with pl.Config(
    tbl_hide_dataframe_shape=True,
    tbl_hide_column_data_types=True,
    tbl_width_chars=200,
    float_precision=4,
):
    print(summary)

same_gene_row = summary.row(0, named=True)
print()
print("Significant same-gene edges (FDR < 0.05):")
print(f"  ours:  {same_gene_row['significant_negative']} negative, "
      f"{same_gene_row['significant_positive']} positive")
print("  paper: 307 negative, 26 positive")

# %% [markdown]
# ## What we see
#
# - **The expected sign dominates.** Of the 1,282 same-gene pairs, 326 (25 %)
#   are edges at FDR < 0.05, and 300 of them are negative, only 26 positive.
#   The paper reports 307 negative and 26 positive, so our pooled network
#   reproduces this result closely (the small difference fits the slightly
#   different cohort and cleaning of the port).
# - **The whole same-gene distribution is shifted to the left**, not only its
#   significant tail: the median r of all same-gene pairs is −0.019, while the
#   median of the other cross pairs is 0.000. Most same-gene partial
#   correlations are small, but many more of them are negative than positive.
# - **Same-gene edges are special.** Among the ~2 million pairs of different
#   genes, only 353 (0.02 %) are edges, and their signs are much more balanced
#   (209 negative, 144 positive). A same-gene pair is about 1,500 times more
#   likely to be an edge than a pair of different genes.
# - **Strength.** The significant same-gene edges are also stronger (median
#   r = −0.079, with a long tail down to about −0.47) than the significant
#   edges between different genes (median −0.049, none below −0.16). Partial
#   correlations are small overall because DRAGON conditions on all ~2,900 other
#   features and shrinks the estimates.
#
# Together this supports the biological expectation: promoter methylation of a
# TF goes with lower expression of that same TF, also after accounting for all
# other features.
