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
# # C2. PAM50 subtype networks
#
# How do the DRAGON networks differ across PAM50 subtypes? Fit each
# subtype on all its samples, then repeat the fits on equal-size subsamples
# to examine how sample size affects the comparisons.
#
# Use the pooled network from `pipeline.ipynb` (777 samples) as a reference
# for shrinkage, significant edges, and partial correlations.

# %% [markdown]
# ## Setup
#
# Set thread limits before loading NumPy or Polars. Locate the pooled fit
# and the directories for subtype fits and figures. The last cell reports
# elapsed time per step and peak memory.

# %%
from dragon_brca.resources import set_thread_limits

thread_count = set_thread_limits()

import json
import time
from importlib.metadata import version
from itertools import combinations, product

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from dragon_brca import model, paths

print(f"Threads per numerical library: {thread_count}")

pooled_dir = paths.processed_dir() / "pooled"
subtype_root = paths.processed_dir() / "subtypes"
figure_dir = paths.REPO_ROOT / "reports" / "figures" / "python"
figure_dir.mkdir(parents=True, exist_ok=True)

# Wall-clock seconds per step, filled by `record_step`.
step_seconds = {}


def record_step(name, start):
    """Record and print elapsed time since the step started."""
    seconds = time.perf_counter() - start
    step_seconds[name] = seconds
    print(f"[{name}] {seconds:.1f} s")


# %% [markdown]
# ## Figure setup
#
# Use the same blue and orange as C1 for total and significant pairs.
# The heat maps use a blue scale from 0 to 1 and label each cell.

# %%
from matplotlib.colors import LinearSegmentedColormap

COLOR_ALL = "#257de0"  # blue
COLOR_SIGNIFICANT = "#f47230"  # orange
COLOR_TEXT = "#191919"
COLOR_MUTED = "#666666"
COLOR_GRID = "#e5e5e5"
# A sequential blue ramp, from near-white to dark blue.
SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list(
    "sequential_blue", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)


def style_axis(axis):
    """Hide the top and right spines and mute the tick labels."""
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(COLOR_MUTED)
    axis.tick_params(colors=COLOR_MUTED)


def save_figure(figure, name):
    """Write the figure as PNG and SVG to reports/figures/python/."""
    figure.savefig(figure_dir / f"{name}.png", dpi=150)
    figure.savefig(figure_dir / f"{name}.svg")


def draw_heatmap(axis, matrix, names, title):
    """Square heat map with values 0..1 and the value printed in each cell."""
    image = axis.imshow(matrix, cmap=SEQUENTIAL_BLUE, vmin=0, vmax=1)
    axis.set_xticks(range(len(names)), names, rotation=45, ha="right")
    axis.set_yticks(range(len(names)), names)
    axis.tick_params(length=0, colors=COLOR_TEXT)
    for spine in axis.spines.values():
        spine.set_visible(False)
    for row in range(len(names)):
        for column in range(len(names)):
            value = matrix[row, column]
            is_missing = np.isnan(value)
            label = "–" if is_missing else f"{value:.2f}"
            # White text on dark cells, dark text on light cells.
            text_color = "white" if not is_missing and value > 0.55 else COLOR_TEXT
            axis.text(column, row, label, ha="center", va="center", fontsize=8.5, color=text_color)
    axis.set_title(title, fontsize=10, color=COLOR_TEXT)
    return image


# %% [markdown]
# ## 1. Split the data by subtype
#
# Group the analysis dataset by `Subtype_mRNA` (the PAM50 label).
# Seven samples lack a label.
#
# Read the feature names that survived pooled cleaning from
# `dragon_input.parquet`. Reusing those methylation and expression
# features lets us compare networks pair by pair. Each subtype fit drops
# features that become constant in its samples.

# %%
step_start = time.perf_counter()

analysis_dataset = pl.read_parquet(paths.interim_dir() / "analysis_dataset.parquet")
with_subtype = analysis_dataset.filter(pl.col("Subtype_mRNA").is_not_null())
print(f"Samples: {analysis_dataset.height}, with a subtype: {with_subtype.height}")

subtype_sizes = with_subtype.group_by("Subtype_mRNA").len().sort("len", descending=True)
# Largest group first: LumA, LumB, Basal, Her2, Normal.
SUBTYPES = subtype_sizes["Subtype_mRNA"].to_list()
group_size = dict(zip(subtype_sizes["Subtype_mRNA"], subtype_sizes["len"]))
print(subtype_sizes)

pooled_columns = pl.read_parquet_schema(pooled_dir / "dragon_input.parquet")
pooled_methylation = [name for name in pooled_columns if name.endswith(model.METHYLATION_SUFFIX)]
pooled_expression = [name for name in pooled_columns if name.endswith(model.EXPRESSION_SUFFIX)]
print(f"Pooled features: {len(pooled_methylation)} methylation, {len(pooled_expression)} expression")

record_step("1 Split", step_start)

# %% [markdown]
# ## 2. Fit DRAGON and cache network results
#
# **P-value calculation.** In an earlier run, netZooPy's
# `estimate_p_values_dragon` returned NaN for all three blocks in LumB
# and Basal and for the methylation block in LumA. Strongly shrunken fits
# can have large null degrees of freedom (κ). SciPy's hypergeometric
# calculation can return NaN at κ above about 20,000, and one NaN
# propagates through Benjamini–Hochberg to the whole block.
#
# `model.fit_dragon` estimates κ with netZooPy and evaluates the same null
# distribution with the regularized incomplete beta function, vectorized
# over all 4.1 million pairs. Both methods selected the same pooled edges
# at FDR < 0.005 and FDR < 0.05. `tests/test_model.py` compares the methods
# on a small dataset.
#
# **Cache.** A fit takes about a minute, mostly for the 10 simulations
# that estimate κ. Each fit writes `edges.parquet` (one row per feature
# pair) and `run_metadata.json` (sample IDs, feature counts, λ, κ, and
# timings). Reruns load the metadata and read the edges when needed.
# To force a refit, remove its directory under
# `data/python/processed/subtypes/` and rerun the notebook.
#
# For small groups, netZooPy's κ search is limited to 1000 n and can raise
# "Unable to optimize kappa". `fit_or_load` records a failed fit and its
# error in `run_metadata.json`. Comparisons use successful fits.

# %%
def fit_or_load(samples, output_dir, description):
    """Fit DRAGON on these samples or reuse the cached run.

    Return metadata with status "fitted" or "failed". Successful fits
    store their edges on disk for `load_edges` to read later.
    """
    metadata_path = output_dir / "run_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        print(f"{description}: loaded from cache ({metadata['status']})")
        return metadata

    output_dir.mkdir(parents=True, exist_ok=True)
    methylation = model.clean_methylation(samples, features=pooled_methylation)
    expression = model.clean_expression(samples, features=pooled_expression)

    metadata = {
        "samples": samples.height,
        "methylation_variables": methylation.width - 1,
        "expression_variables": expression.width - 1,
        "netzoopy_version": version("netzoopy"),
        "sample_ids": samples[model.SAMPLE_ID].to_list(),
    }
    start = time.perf_counter()
    try:
        fit = model.fit_dragon(methylation, expression)
    except Exception as error:
        metadata["status"] = "failed"
        metadata["error"] = str(error)
        print(f"{description}: FAILED after {time.perf_counter() - start:.0f} s: {error}")
    else:
        fit.edges().write_parquet(output_dir / "edges.parquet", compression="zstd")
        metadata["status"] = "fitted"
        metadata["lambdas"] = list(fit.lambdas)
        metadata["kappa"] = list(fit.kappa)
        metadata["seconds"] = fit.seconds
        metadata["p_adjusted"] = "Benjamini-Hochberg, separately per block"
        print(f"{description}: fitted in {time.perf_counter() - start:.0f} s, "
              f"λ = ({fit.lambdas[0]:.4f}, {fit.lambdas[1]:.4f})")

    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


# %% [markdown]
# ## 3. Fit each subtype on all its samples
#
# Clean each group using the pooled feature lists. Imputation, the
# nonparanormal transform, and standardization use the samples within
# that group. The cleaning functions report any constant features they
# drop before fitting.

# %%
step_start = time.perf_counter()

full_n = {}  # subtype -> run metadata
for subtype in SUBTYPES:
    samples = with_subtype.filter(pl.col("Subtype_mRNA") == subtype)
    full_n[subtype] = fit_or_load(samples, subtype_root / subtype, f"{subtype} (n={samples.height})")

fitted_subtypes = [subtype for subtype in SUBTYPES if full_n[subtype]["status"] == "fitted"]
failed_subtypes = [subtype for subtype in SUBTYPES if full_n[subtype]["status"] == "failed"]
print(f"\nFitted: {fitted_subtypes}")
print(f"Failed: {failed_subtypes}")

record_step("3 Full-n fits", step_start)

# %% [markdown]
# ## 4. Refit subtypes at the same sample size
#
# Sample size affects both the shrinkage penalty λ and the p-value for a
# given partial correlation. Fit each subtype on `EQUAL_N` samples, the
# size of the smallest subtype whose full fit succeeded.
#
# Draw five subsamples without replacement using seeds 0 through 4.
# The repeats show how much results depend on the sampled rows. The
# smallest subtype reuses its full fit for all five seeds because it
# already has `EQUAL_N` samples.

# %%
step_start = time.perf_counter()

EQUAL_N = min(group_size[subtype] for subtype in fitted_subtypes)
SEEDS = [0, 1, 2, 3, 4]
print(f"Equal n: {EQUAL_N} samples per subtype, seeds {SEEDS}\n")

equal_n_dirs = {}  # (subtype, seed) -> folder with the fit
equal_n = {}  # (subtype, seed) -> run metadata
for subtype in fitted_subtypes:
    group = with_subtype.filter(pl.col("Subtype_mRNA") == subtype)
    for seed in SEEDS:
        if group.height == EQUAL_N:
            equal_n_dirs[subtype, seed] = subtype_root / subtype
            equal_n[subtype, seed] = full_n[subtype]
            continue
        output_dir = subtype_root / "equal_n" / subtype / f"seed-{seed}"
        samples = group.sample(n=EQUAL_N, seed=seed)
        equal_n_dirs[subtype, seed] = output_dir
        equal_n[subtype, seed] = fit_or_load(samples, output_dir, f"{subtype}, seed {seed}")

failed_equal_n = [key for key, metadata in equal_n.items() if metadata["status"] == "failed"]
print(f"\nFailed equal-n fits: {failed_equal_n}")

record_step("4 Equal-n fits", step_start)

# %% [markdown]
# ## 5. Align feature pairs across networks
#
# Join each network to the pooled pairs on `(feature_1, feature_2)` so
# each row describes the same pair across all fits. A pair has a null in
# a subtype that dropped one of its features as constant.
#
# `full_r` and `full_p_adjusted` hold partial correlations and adjusted
# p-values for the full fits, with the pooled fit first. `equal_r` and
# `equal_p_adjusted` hold the same statistics for each equal-n fit, with
# columns named by subtype and seed (for example, `LumA/0`). At up to 20
# networks, two float64 statistics for 4.1 million pairs take about 1.3 GB.
#
# Use the paper's FDR < 0.005 threshold to mark edges in
# `full_significant` and `equal_significant`. Each adjusted p-value comes
# from Benjamini–Hochberg within its block. Missing pairs count as absent
# edges.

# %%
step_start = time.perf_counter()

EDGE_FDR = 0.005

pair_keys = (
    pl.read_parquet(pooled_dir / "edges.parquet", columns=["feature_1", "feature_2", "layers"])
    .with_columns(pl.col("feature_1", "feature_2", "layers").cast(pl.String))
)
print(f"Pairs in the pooled network: {pair_keys.height:,}")


def load_edges(directory):
    """Read partial correlations and adjusted p-values in `pair_keys` order."""
    edges = (
        pl.read_parquet(
            directory / "edges.parquet",
            columns=["feature_1", "feature_2", "partial_correlation", "p_adjusted"],
        )
        .with_columns(pl.col("feature_1", "feature_2").cast(pl.String))
    )
    aligned = pair_keys.join(edges, on=["feature_1", "feature_2"], how="left", maintain_order="left")
    return aligned["partial_correlation"], aligned["p_adjusted"]


# The columns are collected in dicts (name -> Series) and turned into tables
# at the end.
full_r_columns = {}
full_p_columns = {}
for name, directory in [("Pooled", pooled_dir)] + [(s, subtype_root / s) for s in fitted_subtypes]:
    full_r_columns[name], full_p_columns[name] = load_edges(directory)
full_r = pl.DataFrame(full_r_columns)
full_p_adjusted = pl.DataFrame(full_p_columns)

equal_r_columns = {}
equal_p_columns = {}
for (subtype, seed), metadata in equal_n.items():
    if metadata["status"] == "fitted":
        name = f"{subtype}/{seed}"
        equal_r_columns[name], equal_p_columns[name] = load_edges(equal_n_dirs[subtype, seed])
equal_r = pl.DataFrame(equal_r_columns)
equal_p_adjusted = pl.DataFrame(equal_p_columns)

full_significant = full_p_adjusted.select((pl.all() < EDGE_FDR).fill_null(False))
equal_significant = equal_p_adjusted.select((pl.all() < EDGE_FDR).fill_null(False))

NETWORKS = ["Pooled"] + fitted_subtypes
print(f"Full-n networks: {NETWORKS}")
print(f"Equal-n fits:    {equal_r.columns}")

record_step("5 Load networks", step_start)

# %% [markdown]
# ## 6. Shrinkage penalties by subtype
#
# Compare the fitted λ for each layer. Values range from 0 to 1 and
# measure how strongly DRAGON shrinks each covariance matrix toward a
# diagonal matrix. Smaller groups have noisier covariance estimates and
# can require larger penalties. The equal-n columns average over seeds.

# %%
pooled_metadata = json.loads((pooled_dir / "run_metadata.json").read_text())


def mean_equal_n_lambda(subtype, layer):
    """Mean λ of one layer (0 = methylation, 1 = expression) over the seeds."""
    values = [
        equal_n[subtype, seed]["lambdas"][layer]
        for seed in SEEDS
        if equal_n[subtype, seed]["status"] == "fitted"
    ]
    return float(np.mean(values)) if values else None


lambda_rows = [{
    "network": "Pooled",
    "n": pooled_metadata["samples"],
    "λ methylation": pooled_metadata["lambdas"][0],
    "λ expression": pooled_metadata["lambdas"][1],
    f"λ methylation, n={EQUAL_N}": None,
    f"λ expression, n={EQUAL_N}": None,
}]
for subtype in fitted_subtypes:
    lambda_rows.append({
        "network": subtype,
        "n": full_n[subtype]["samples"],
        "λ methylation": full_n[subtype]["lambdas"][0],
        "λ expression": full_n[subtype]["lambdas"][1],
        f"λ methylation, n={EQUAL_N}": mean_equal_n_lambda(subtype, 0),
        f"λ expression, n={EQUAL_N}": mean_equal_n_lambda(subtype, 1),
    })
lambdas = pl.DataFrame(lambda_rows)

TABLE_STYLE = dict(
    tbl_hide_dataframe_shape=True,
    tbl_hide_column_data_types=True,
    tbl_width_chars=200,
    float_precision=3,
)
with pl.Config(**TABLE_STYLE):
    print(lambdas)

# %% [markdown]
# ## 7. Count edges by network and block
#
# Count pairs with `p_adjusted < 0.005` overall and within the
# methylation, expression, and cross-layer blocks. The equal-n table
# reports the mean, minimum, and maximum across seeds.

# %%
step_start = time.perf_counter()

BLOCKS = ["methylation", "expression", "cross"]
block = pair_keys["layers"]


def count_edges(significant):
    """Count a network's edges overall and within each block."""
    counts = {"total": int(significant.sum())}
    for name in BLOCKS:
        counts[name] = int(significant.filter(block == name).sum())
    return counts


edge_rows = []
for network in NETWORKS:
    counts = count_edges(full_significant[network])
    n = pooled_metadata["samples"] if network == "Pooled" else full_n[network]["samples"]
    edge_rows.append({"network": network, "n": n, **counts})
edge_counts_full = pl.DataFrame(edge_rows)

equal_rows = []
for subtype in fitted_subtypes:
    per_seed = [
        count_edges(equal_significant[f"{subtype}/{seed}"])
        for seed in SEEDS
        if f"{subtype}/{seed}" in equal_significant.columns
    ]
    row = {"network": subtype, "n": EQUAL_N, "fits": len(per_seed)}
    for name in ["total"] + BLOCKS:
        values = [counts[name] for counts in per_seed]
        row[f"{name} mean"] = float(np.mean(values))
        row[f"{name} min"] = min(values)
        row[f"{name} max"] = max(values)
    equal_rows.append(row)
edge_counts_equal = pl.DataFrame(equal_rows)

with pl.Config(**TABLE_STYLE):
    print(f"Edges at FDR < {EDGE_FDR}, full n:")
    print(edge_counts_full)
    print(f"\nEdges at FDR < {EDGE_FDR}, n = {EQUAL_N} (over seeds {SEEDS}):")
    print(edge_counts_equal)

# %% [markdown]
# The left panel shows full-n edge counts. The right shows equal-n
# means as dots and ranges across seeds as lines. The panels use separate
# x-axes because the counts span different ranges.

# %%
figure, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)

labels = [f"{network} (n = {n})" for network, n in edge_counts_full.select("network", "n").iter_rows()]
y_full = np.arange(len(labels))
left.barh(y_full, edge_counts_full["total"], color=COLOR_ALL, height=0.6)
for y, count in zip(y_full, edge_counts_full["total"]):
    left.text(count, y, f" {count:,}", va="center", fontsize=8.5, color=COLOR_TEXT)
left.set_yticks(y_full, labels)
left.invert_yaxis()
left.set_xlabel("Edges (full n)", color=COLOR_TEXT)
left.set_title("All samples of each group", fontsize=10, color=COLOR_TEXT)

# The equal-n rows line up with the subtype rows of the left panel.
y_equal = np.array([labels.index(label) for label in labels if not label.startswith("Pooled")])
means = edge_counts_equal["total mean"].to_numpy()
right.hlines(y_equal, edge_counts_equal["total min"], edge_counts_equal["total max"],
             color=COLOR_ALL, linewidth=2)
right.plot(means, y_equal, "o", color=COLOR_ALL, markersize=7)
for y, mean in zip(y_equal, means):
    right.text(mean, y - 0.3, f"{mean:,.0f}", ha="center", fontsize=8.5, color=COLOR_TEXT)
right.set_xlabel(f"Edges (n = {EQUAL_N}, mean and range over {len(SEEDS)} seeds)", color=COLOR_TEXT)
right.set_title(f"Equal n = {EQUAL_N}", fontsize=10, color=COLOR_TEXT)

for axis in (left, right):
    style_axis(axis)
    axis.grid(axis="x", color=COLOR_GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.set_xlim(left=0)
figure.suptitle(f"Number of edges (FDR < {EDGE_FDR}) per network", fontsize=11, color=COLOR_TEXT)
figure.tight_layout()
save_figure(figure, "subtype_edge_counts")
plt.show()

record_step("7 Edge counts", step_start)

# %% [markdown]
# ## 8. Compare edge overlap with the Jaccard index
#
# For two networks, divide the number of shared edges by the number in
# either network. The index is 1 for identical edge sets, 0 for disjoint
# sets with a nonempty union, and undefined when both are empty (shown as
# "–").
#
# For full-n fits, compare each pair of networks, including the pooled
# fit. For equal-n fits, average over every combination of seeds between
# two subtypes. On the diagonal, average over pairs of distinct seeds
# from the same subtype to show how overlap depends on the draw. The
# smallest subtype has one distinct fit, so its diagonal is blank.
#
# The diagonal reflects overlap in the sampled rows as well. Two LumB
# draws of 135 from 141 share almost all their samples. Two LumA draws
# of 135 from 414 share about a third, giving a comparison with more
# distinct samples.

# %%
step_start = time.perf_counter()


def jaccard(a, b):
    """Return the Jaccard index, or NaN if both edge sets are empty."""
    union = (a | b).sum()
    return (a & b).sum() / union if union > 0 else np.nan


def pairwise_matrix(columns_of, names, measure):
    """Average a pairwise measure across each network group's fits.

    `columns_of[name]` contains one column per distinct fit. Between groups,
    compare every combination of fits. Within a group, compare pairs of
    distinct fits. Cells with no defined comparisons stay NaN.
    """
    size = len(names)
    matrix = np.full((size, size), np.nan)
    for row, row_name in enumerate(names):
        for column, column_name in enumerate(names):
            if row == column:
                fit_pairs = combinations(columns_of[row_name], 2)
            else:
                fit_pairs = product(columns_of[row_name], columns_of[column_name])

            values = [measure(first, second) for first, second in fit_pairs]
            values = [value for value in values if not np.isnan(value)]
            if values:
                matrix[row, column] = np.mean(values)
    return matrix


def equal_n_columns(table, subtype):
    """The columns of one subtype's distinct equal-n fits."""
    if group_size[subtype] == EQUAL_N:
        # All seeds reuse the full-n fit: one distinct network only.
        return [table[f"{subtype}/{SEEDS[0]}"]]
    return [table[f"{subtype}/{seed}"] for seed in SEEDS if f"{subtype}/{seed}" in table.columns]


full_significant_lists = {name: [full_significant[name]] for name in NETWORKS}
jaccard_full = pairwise_matrix(full_significant_lists, NETWORKS, jaccard)
# A network compared with itself has Jaccard index 1.
np.fill_diagonal(jaccard_full, 1.0)

equal_significant_lists = {subtype: equal_n_columns(equal_significant, subtype)
                           for subtype in fitted_subtypes}
jaccard_equal = pairwise_matrix(equal_significant_lists, fitted_subtypes, jaccard)

# %% [markdown]
# Read each cell as the overlap between the row and column networks.
# The left panel shows full-n fits. The right averages equal-n fits
# over seeds, with within-subtype comparisons on the diagonal.

# %%
figure, (left, right) = plt.subplots(
    1, 2, figsize=(10, 4.8), gridspec_kw=dict(width_ratios=[len(NETWORKS), len(fitted_subtypes)])
)
draw_heatmap(left, jaccard_full, NETWORKS, "Full n (all samples of each group)")
image = draw_heatmap(right, jaccard_equal, fitted_subtypes,
                     f"Equal n = {EQUAL_N}, mean over seeds\n(diagonal: seed vs. seed of one subtype)")
figure.colorbar(image, ax=[left, right], shrink=0.7, label="Jaccard index")
figure.suptitle(f"Edge overlap between networks (edges: FDR < {EDGE_FDR})",
                fontsize=11, color=COLOR_TEXT)
save_figure(figure, "subtype_jaccard")
plt.show()

record_step("8 Jaccard", step_start)

# %% [markdown]
# ## 9. Compare partial correlations across networks
#
# Compute Pearson correlation between the two vectors of r across all
# feature pairs present in both networks (about 4.1 million). This
# comparison avoids the edge threshold and allows networks to agree up
# to a positive scale factor. The scale can vary because a larger λ
# shrinks partial correlations toward zero.
#
# Use the same full-n comparisons and equal-n seed averages as for the
# Jaccard index.

# %%
step_start = time.perf_counter()


def correlation(first, second):
    """Pearson correlation of two r columns over the pairs present in both."""
    first_r = first.to_numpy()
    second_r = second.to_numpy()
    shared = ~np.isnan(first_r) & ~np.isnan(second_r)
    return np.corrcoef(first_r[shared], second_r[shared])[0, 1]


full_r_lists = {name: [full_r[name]] for name in NETWORKS}
correlation_full = pairwise_matrix(full_r_lists, NETWORKS, correlation)
np.fill_diagonal(correlation_full, 1.0)

equal_r_lists = {subtype: equal_n_columns(equal_r, subtype) for subtype in fitted_subtypes}
correlation_equal = pairwise_matrix(equal_r_lists, fitted_subtypes, correlation)

record_step("9 Correlations", step_start)

# %% [markdown]
# Use the same panels as for edge overlap to compare the agreement in
# partial correlations.

# %%
figure, (left, right) = plt.subplots(
    1, 2, figsize=(10, 4.8), gridspec_kw=dict(width_ratios=[len(NETWORKS), len(fitted_subtypes)])
)
draw_heatmap(left, correlation_full, NETWORKS, "Full n (all samples of each group)")
image = draw_heatmap(right, correlation_equal, fitted_subtypes,
                     f"Equal n = {EQUAL_N}, mean over seeds\n(diagonal: seed vs. seed of one subtype)")
figure.colorbar(image, ax=[left, right], shrink=0.7, label="Pearson correlation of r")
figure.suptitle("Agreement of the partial correlations between networks (all shared pairs)",
                fontsize=11, color=COLOR_TEXT)
save_figure(figure, "subtype_correlation")
plt.show()

# %% [markdown]
# ## 10. Find candidate subtype-specific edges
#
# Rank |r| within each full-n subtype network to account for different
# levels of shrinkage. A candidate is among the `TOP_PAIRS = 1,000`
# largest |r| values in its subtype (about 0.025% of 4.1 million pairs)
# and below the median |r| in every other fitted subtype.
#
# The table displays r in each network, including the pooled fit for
# reference, and flags edges at FDR < 0.005 in the candidate's subtype.
# The pooled fit includes the subtype's samples, so only the subtype
# ranks determine eligibility. A high rank can occur by chance,
# especially in smaller groups.

# %%
step_start = time.perf_counter()

TOP_PAIRS = 1_000
SHOWN_PER_SUBTYPE = 8

absolute_r = full_r.select(pl.col(fitted_subtypes).abs())
median_absolute_r = {subtype: absolute_r[subtype].median() for subtype in fitted_subtypes}
print("Median |r| per subtype:", {s: round(v, 4) for s, v in median_absolute_r.items()})

specific_tables = {}
for subtype in fitted_subtypes:
    others = [other for other in fitted_subtypes if other != subtype]
    # The |r| of the TOP_PAIRS-th strongest pair in this subtype.
    top_threshold = absolute_r[subtype].top_k(TOP_PAIRS).min()
    is_specific = (absolute_r[subtype] >= top_threshold).fill_null(False)
    for other in others:
        below_median = (absolute_r[other] < median_absolute_r[other]).fill_null(False)
        is_specific = is_specific & below_median

    table = (
        pl.concat([pair_keys, full_r], how="horizontal")
        .with_columns(edge_in_subtype=full_significant[subtype])
        .filter(is_specific)
        .sort(pl.col(subtype).abs(), descending=True)
        .select("feature_1", "feature_2", "layers", subtype, *others, "Pooled", "edge_in_subtype")
    )
    specific_tables[subtype] = table
    print(f"\n{subtype}: {table.height} specific pairs among its top {TOP_PAIRS} "
          f"(|r| ≥ {top_threshold:.4f}); the strongest {SHOWN_PER_SUBTYPE}:")
    with pl.Config(**(TABLE_STYLE | dict(fmt_str_lengths=40, float_precision=4))):
        print(table.head(SHOWN_PER_SUBTYPE))

record_step("10 Specific edges", step_start)

# %% [markdown]
# ## 11. Compare same-gene pairs by subtype
#
# C1 found that negative partial correlations dominate same-gene pairs
# in the pooled network. Check whether the sign pattern also holds
# within each subtype.
#
# Match `<GENE>_methylation` to `<GENE>_expr`. Count pairs significant at
# cross-block FDR < 0.05 by sign and report median r for all same-gene
# pairs and for significant pairs. The equal-n columns average the
# counts across seeds.

# %%
step_start = time.perf_counter()

SAME_GENE_FDR = 0.05

same_gene = (
    (pair_keys["layers"] == "cross")
    & (
        pair_keys["feature_1"].str.strip_suffix(model.METHYLATION_SUFFIX)
        == pair_keys["feature_2"].str.strip_suffix(model.EXPRESSION_SUFFIX)
    )
)
print(f"Same-gene pairs: {same_gene.sum():,}")


def same_gene_summary(r, p_adjusted):
    """Counts and medians of the same-gene pairs of one network."""
    pairs = pl.DataFrame({"r": r, "p_adjusted": p_adjusted}).filter(same_gene).drop_nulls()
    significant = pairs.filter(pl.col("p_adjusted") < SAME_GENE_FDR)
    return {
        "pairs": pairs.height,
        "negative": significant.filter(pl.col("r") < 0).height,
        "positive": significant.filter(pl.col("r") > 0).height,
        "median r": pairs["r"].median(),
        "median r significant": significant["r"].median(),
    }


same_gene_rows = []
for network in NETWORKS:
    row = {"network": network, **same_gene_summary(full_r[network], full_p_adjusted[network])}
    if network != "Pooled":
        per_seed = [same_gene_summary(equal_r[column], equal_p_adjusted[column])
                    for column in equal_r.columns if column.startswith(f"{network}/")]
        row[f"negative, n={EQUAL_N}"] = float(np.mean([summary["negative"] for summary in per_seed]))
        row[f"positive, n={EQUAL_N}"] = float(np.mean([summary["positive"] for summary in per_seed]))
    same_gene_rows.append(row)
same_gene_table = pl.DataFrame(same_gene_rows)

with pl.Config(**TABLE_STYLE):
    print(f"Same-gene pairs, significant at FDR < {SAME_GENE_FDR}:")
    print(same_gene_table)

# %% [markdown]
# Each full-n histogram overlays significant pairs in orange on the
# total in blue. Each panel uses 50 bins on a symmetric x-axis scaled
# to that network. Stronger shrinkage in subtype fits compresses their r
# values. Compare distribution shape and sign across panels, and read
# the magnitude from each panel's ticks.

# %%
from matplotlib.ticker import MaxNLocator

BIN_COUNT = 50

figure, axes = plt.subplots(1, len(NETWORKS), figsize=(3.2 * len(NETWORKS), 3.6))
for axis, network in zip(axes, NETWORKS):
    pairs = pl.DataFrame({"r": full_r[network], "p_adjusted": full_p_adjusted[network]})
    pairs = pairs.filter(same_gene).drop_nulls()
    significant = pairs.filter(pl.col("p_adjusted") < SAME_GENE_FDR)
    # Symmetric bins around 0 that cover this network's pairs.
    limit = pairs["r"].abs().max() * 1.02
    bins = np.linspace(-limit, limit, BIN_COUNT + 1)
    bar_style = dict(bins=bins, edgecolor="white", linewidth=0.3)
    axis.hist(pairs["r"], color=COLOR_ALL, label=f"FDR ≥ {SAME_GENE_FDR}", **bar_style)
    axis.hist(significant["r"], color=COLOR_SIGNIFICANT, label=f"FDR < {SAME_GENE_FDR}", **bar_style)
    axis.axvline(0, color=COLOR_TEXT, linestyle="--", linewidth=1)

    n = pooled_metadata["samples"] if network == "Pooled" else full_n[network]["samples"]
    negative = significant.filter(pl.col("r") < 0).height
    positive = significant.filter(pl.col("r") > 0).height
    axis.set_title(f"{network} (n = {n})\n{negative} negative, {positive} positive edges",
                   fontsize=10, color=COLOR_TEXT)
    style_axis(axis)
    axis.grid(axis="y", color=COLOR_GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.set_xlabel("Partial correlation r", color=COLOR_TEXT)
    # At most 5 ticks, symmetric around 0, so small values do not collide.
    axis.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
axes[0].set_ylabel("Number of pairs", color=COLOR_TEXT)
figure.text(0.5, 0.01, "Note: x-axes differ between panels (stronger shrinkage in smaller groups).",
            ha="center", fontsize=8.5, color=COLOR_MUTED)
axes[0].legend(frameon=False, loc="upper right", fontsize=8.5)
figure.suptitle("Same-gene pairs (promoter methylation ↔ expression of one TF), per network",
                fontsize=11, color=COLOR_TEXT)
figure.tight_layout(rect=(0, 0.04, 1, 1))
save_figure(figure, "subtype_same_gene")
plt.show()

record_step("11 Same-gene check", step_start)

# %% [markdown]
# ## 12. Check cross-layer p-value calibration after shuffling
#
# LumA has more edges than the larger pooled cohort, and subsampling
# LumA to 135 samples leaves its edge count roughly unchanged. Check
# how the cross-layer p-values behave under a null with the observed
# within-layer structure.
#
# Apply one random row permutation to the entire expression block and
# refit. This preserves relationships within each layer and breaks the
# alignment between methylation and expression. Under this null, about
# 1% of cross-layer raw p-values should fall below 0.01. Count shuffled
# cross edges at FDR < 0.005 and split those at FDR < 0.05 by sign to see
# whether false positives could favor one sign in the same-gene analysis.
#
# Run one shuffle for the pooled data (777 samples) and the seed-0
# equal-n draw (135 samples) of each fitted subtype. Cache the fits as
# above and compare with unshuffled fits on the same samples. Each
# count reflects a single shuffle.

# %%
step_start = time.perf_counter()


def shuffle_expression_rows(samples, seed):
    """Permute sample rows jointly across all expression features."""
    order = np.random.default_rng(seed).permutation(samples.height)
    expression_columns = [name for name in samples.columns if name.endswith(model.EXPRESSION_SUFFIX)]
    return samples.with_columns(samples.select(expression_columns)[order])


null_inputs = {"Pooled": analysis_dataset}
for subtype in fitted_subtypes:
    group = with_subtype.filter(pl.col("Subtype_mRNA") == subtype)
    null_inputs[subtype] = group if group.height == EQUAL_N else group.sample(n=EQUAL_N, seed=SEEDS[0])

calibration_rows = []
for name, samples in null_inputs.items():
    output_dir = subtype_root / "null" / name
    metadata = fit_or_load(shuffle_expression_rows(samples, seed=0), output_dir,
                           f"{name}, expression shuffled (n={samples.height})")
    if metadata["status"] != "fitted":
        continue
    cross = (
        pl.scan_parquet(output_dir / "edges.parquet")
        .filter(pl.col("layers") == "cross")
        .select(
            false_edges=(pl.col("p_adjusted") < EDGE_FDR).sum(),
            share_p_below_0_01=(pl.col("p_value") < 0.01).mean(),
            # Sign of the shuffled cross pairs at the looser FDR < 0.05.
            negative_0_05=((pl.col("p_adjusted") < 0.05) & (pl.col("partial_correlation") < 0)).sum(),
            positive_0_05=((pl.col("p_adjusted") < 0.05) & (pl.col("partial_correlation") > 0)).sum(),
        )
        .collect()
    )
    # Use the corresponding unshuffled fit for the comparison.
    if name == "Pooled":
        real_significant = full_significant["Pooled"]
    else:
        real_significant = equal_significant[f"{name}/{SEEDS[0]}"]

    calibration_rows.append({
        "network": name,
        "n": samples.height,
        "κ cross": metadata["kappa"][2],
        "real cross edges": int(real_significant.filter(block == "cross").sum()),
        "shuffled cross edges": cross["false_edges"][0],
        "shuffled: share p < 0.01": cross["share_p_below_0_01"][0],
        "shuffled FDR < 0.05: negative": cross["negative_0_05"][0],
        "positive": cross["positive_0_05"][0],
    })
calibration = pl.DataFrame(calibration_rows)

with pl.Config(**(TABLE_STYLE | dict(float_precision=4))):
    print(calibration)

record_step("12 Calibration check", step_start)

# %% [markdown]
# ## Subtype network results
#
# **Successful fits.** LumA (414 samples), LumB (141), and Basal (135)
# contribute to the comparisons at full n and at equal n = 135. The κ
# estimate failed for Her2 (46) and Normal-like (34) with "Unable to
# optimize kappa".
#
# **Shrinkage and sample size.** The methylation and expression penalties are
# 0.057 and 0.032 for the pooled network, 0.108 and 0.056 for LumA, 0.243 and
# 0.212 for LumB, and 0.285 and 0.148 for Basal. Subsampling LumA to 135
# raises its penalties to 0.290 and 0.156, close to Basal at the same n.
#
# **Edge counts.** At FDR < 0.005, the full networks have 3,082 edges
# (pooled), 6,941 (LumA), 1,635 (LumB), and 3,258 (Basal). The methylation
# block accounts for 5,770 of LumA's 6,941 edges. At n = 135, the mean counts
# are 6,622 for LumA, 1,550 for LumB, and 3,258 for Basal. LumA ranges from
# 4,383 to 10,239 edges across five seeds, showing substantial variation
# within one subtype.
#
# **Cross-layer calibration.** The expected share of raw p-values below 0.01
# after shuffling is about 1%.
#
# | Network | n | Unshuffled cross edges | Shuffled cross edges | Share of shuffled pairs with p < 0.01 |
# |---|---|---|---|---|
# | Pooled | 777 | 400 | 7 | 0.65% |
# | LumA | 135 | 536 | 150 | 1.27% |
# | LumB | 135 | 239 | 0 | 0.78% |
# | Basal | 135 | 249 | 23 | 0.96% |
#
# The 150 shuffled LumA edges exceed one quarter of the 536 unshuffled
# edges on the same samples. This variation in calibration limits
# comparisons based on edge counts and Jaccard indices. The check covers
# one shuffle per network and only the cross-layer block. The reason for
# the larger effect in LumA remains open.
#
# **Edge overlap.** Between subtypes, Jaccard indices range from 0.06 to
# 0.11 at full n and 0.05 to 0.11 at n = 135. Two equal-n LumA fits also
# have a mean Jaccard index of 0.09. The similarly low overlap within
# LumA makes it hard to distinguish subtype differences from instability
# across subsamples.
#
# **Partial correlations.** Across about 4.1 million shared pairs, the
# correlation between subtype r vectors ranges from 0.11 to 0.15 at full n
# and 0.12 to 0.17 at n = 135. The mean is 0.41 between two LumA draws.
# Those draws share about one third of their samples, which can increase
# agreement. The gap still suggests differences beyond resampling noise.
# Each subtype agrees most closely with the pooled fit (LumA 0.67, LumB
# 0.37, Basal 0.36). LumA supplies over half the pooled samples.
#
# **Subtype-specific candidates.** The within-subtype ranks identify 4
# pairs for LumA, 5 for LumB, and 21 for Basal. Basal examples include
# DLX6 methylation with DLX5 expression and the same-gene pair PLAGL1.
# Each candidate is an edge in its own subtype. A high rank can occur by
# chance at these sample sizes (135–414), so the candidates need
# confirmation in other data.
#
# **Same-gene pairs.** At FDR < 0.05, negative and positive edge counts
# are 229 and 23 in LumA, 181 and 12 in LumB, 148 and 9 in Basal, and 300
# and 26 in the pooled fit. At n = 135, the corresponding means are about
# 136 and 12, 172 and 12, and 148 and 9. Median r across all same-gene
# pairs is negative in every network. The shuffled cross edges have
# more balanced signs (395 negative and 405 positive in LumA, 71 and 68
# in Basal). The roughly tenfold excess of negative same-gene edges and
# the negative medians support an association between higher promoter
# methylation and lower expression of the same TF across subtypes. The
# calibration differences still qualify the individual edge counts.

# %% [markdown]
# ## Time per step and peak memory
#
# Read the elapsed time per step. Fit steps are faster when the cache is
# populated. On Linux, `ru_maxrss` is the kernel's peak resident memory
# in KiB.

# %%
import resource

for name, seconds in step_seconds.items():
    print(f"{name:<30} {seconds:7.1f} s")
print(f"{'Total':<30} {sum(step_seconds.values()):7.1f} s")
peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
print(f"Peak RSS of the kernel: {peak_rss_gib:.2f} GiB")
