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
# # C1. Same-gene edges
#
# Is the expression of a transcription factor (TF) negatively
# partially correlated with the methylation of its own promoter?
#
# Promoter methylation tends to suppress transcription. In the pooled
# network from `pipeline.ipynb`, DRAGON's partial correlations measure
# associations between features after accounting for all other features.
#
# Use different-gene cross-layer pairs as a background for the same-gene
# partial correlations. Compare the significant same-gene edges by sign with
# the paper's counts (307 negative, 26 positive).

# %% [markdown]
# ## Setup
#
# Set thread limits before loading NumPy or Polars. Read the pooled fit
# and save figures under `reports/figures/python/`.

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
# Filter `edges.parquet` to the `cross` block to compare methylation with
# expression. The file stores each pair once. For cross-layer pairs,
# `feature_1` is methylation and `feature_2` is expression.
#
# Benjamini–Hochberg adjustment uses all ~2 million cross-layer pairs.
# Apply the same `p_adjusted` threshold to both gene groups.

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
# Cast the categorical feature columns to strings and strip `_methylation`
# and `_expr` to compare gene names. Each gene present in both cleaned
# layers contributes one same-gene pair.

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
# ## 3. Distribution of cross-layer partial correlations
#
# Both histograms use the same bins and x-axis. The same-gene panel shows
# counts for ~1,300 pairs on a linear scale. The different-gene panel has
# ~2 million pairs concentrated near zero, so it uses a logarithmic y-axis
# to keep the tails visible.
#
# Orange bars show significant pairs (FDR < 0.05) overlaid on the total
# counts. The visible blue portion shows the remaining pairs. The dashed
# line marks zero partial correlation.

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
COLOR_ALL = "#257de0"
COLOR_SIGNIFICANT = "#f47230"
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
# ## 4. Significant edges by sign and strength
#
# Count pairs and significant edges in each group, splitting significant edges
# by sign. The median r of all pairs locates the center of each distribution.
# The median among significant pairs describes a typical edge.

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
        group=pl.when(pl.col("same_gene"))
        .then(pl.lit("same gene"))
        .otherwise(pl.lit("other cross pairs"))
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
# ## Pooled-network results
#
# - Of 1,282 same-gene pairs, 326 (25%) pass FDR < 0.05, with 300 negative
#   and 26 positive edges. The counts are close to the paper's 307 negative
#   and 26 positive edges, given the port's differences in cohort and cleaning.
# - Across all same-gene pairs, the median r is −0.019, compared with 0.000
#   for different-gene pairs. The shift toward negative r extends across
#   the same-gene distribution.
# - Among ~2 million different-gene pairs, 353 (0.02%) pass FDR < 0.05,
#   with 209 negative and 144 positive edges. Same-gene pairs meet that
#   threshold about 1,500 times as often.
# - The median r of significant same-gene pairs is −0.079, with a tail down
#   to about −0.47. Significant different-gene pairs have a median of −0.049,
#   with none below −0.16. DRAGON conditions on about 2,900 other features
#   and shrinks the estimates, so most partial correlations are small.
