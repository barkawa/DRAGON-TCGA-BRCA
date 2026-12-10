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
# # C2: networks per subtype
#
# **Question.** How do the DRAGON networks of the PAM50 subtypes (LumA, LumB,
# Basal, Her2, Normal-like) differ from each other?
#
# **Plan of this notebook:**
#
# 1. Split the analysis dataset by subtype.
# 2. Fit one DRAGON network per subtype on all of its samples ("full n").
# 3. Fit all subtypes again on random subsamples of the same size ("equal n"),
#    a few times with fixed seeds, because the number of edges depends strongly
#    on the number of samples.
# 4. Compare the networks: penalties λ, edge counts, edge overlap, agreement of
#    the partial correlations, subtype-specific edges, and the same-gene check
#    of C1.
#
# The pooled network from `pipeline.ipynb` (all 777 samples) serves as the
# reference wherever it helps.

# %% [markdown]
# ## Setup
#
# As in the other notebooks: the thread limits must be set before NumPy or
# Polars is imported. A small timer records how long each step takes; the last
# cell prints the times and the peak memory.

# %%
from dragon_brca.resources import set_thread_limits

thread_count = set_thread_limits()

import json
import time
from importlib.metadata import version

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
    """Store and print the time since `start` (from time.perf_counter())."""
    seconds = time.perf_counter() - start
    step_seconds[name] = seconds
    print(f"[{name}] {seconds:.1f} s")


# %% [markdown]
# **Chart style**, shared by all figures and consistent with C1: blue for
# "all pairs", orange for "significant", dark gray text, light axes. Heat maps
# use one hue (blue), light for 0 and dark for 1, and print the value in each
# cell, because there are only a few cells.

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
    """Recessive axes: no top/right spines, muted ticks."""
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
    for i in range(len(names)):
        for j in range(len(names)):
            value = matrix[i, j]
            label = "–" if np.isnan(value) else f"{value:.2f}"
            # White text on dark cells, dark text on light cells.
            text_color = "white" if (not np.isnan(value) and value > 0.55) else COLOR_TEXT
            axis.text(j, i, label, ha="center", va="center", fontsize=8.5, color=text_color)
    axis.set_title(title, fontsize=10, color=COLOR_TEXT)
    return image


# %% [markdown]
# ## 1. Split the data by subtype
#
# The analysis dataset has one row per sample and the column `Subtype_mRNA`
# (the PAM50 subtype). The 7 samples without a subtype are left out.
#
# **Feature set.** Every subtype network uses the *pooled* feature set, i.e.
# the features that survived cleaning in `pipeline.ipynb`. We read their
# names from the columns of the pooled `dragon_input.parquet`. With the same
# features, the networks share their nodes and can be compared pair by pair.
# The cleaning filters (missing values, expression level) are therefore not
# re-applied per subtype; only features that are constant within a subtype
# are dropped, because DRAGON cannot use a feature with variance 0.

# %%
step_start = time.perf_counter()

analysis_dataset = pl.read_parquet(paths.interim_dir() / "analysis_dataset.parquet")
with_subtype = analysis_dataset.filter(pl.col("Subtype_mRNA").is_not_null())
print(f"Samples: {analysis_dataset.height}, with a subtype: {with_subtype.height}")

subtype_sizes = (
    with_subtype.group_by("Subtype_mRNA").len().sort("len", descending=True)
)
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
# ## 2. Fitting with a cache
#
# **About the p-values.** A first run of this notebook used netZooPy's
# `estimate_p_values_dragon`, as `pipeline.ipynb` then also did. For the
# subtype networks it returned **NaN for every pair** of whole blocks (LumB and Basal:
# all three blocks; LumA: the methylation block). The cause is numerical: the
# null distribution of r has a degrees-of-freedom parameter κ, which is large
# when a network is strongly shrunken (large λ, i.e. small n), and SciPy's
# hypergeometric function, which netZooPy uses to evaluate the distribution,
# returns NaN once κ exceeds about 20,000. Benjamini–Hochberg then turns one
# NaN into NaN for the whole block.
#
# `model.fit_dragon` therefore now computes the p-values itself
# (`model.estimate_p_values`): the same κ estimate (netZooPy's
# `estimate_kappa_dragon`) and the same null distribution, but evaluated with
# the regularized incomplete beta function, which is stable for any κ. On the
# pooled network both give the same edges at FDR < 0.005 and < 0.05 (checked
# against the pooled network's earlier netZooPy p-values;
# `tests/test_model.py` compares both on small data). It is also much faster:
# no Python loop over 4.1M pairs.
#
# **Cache.** One fit still takes about a minute (mostly the κ estimate, which
# refits DRAGON on 10 simulated datasets), and this notebook needs a dozen.
# So every fit is written to disk, and **a fit whose output already exists is
# loaded instead of refitted**. Re-running the notebook (for example after
# editing a text cell) therefore takes only a few minutes.
#
# - Output per fit: a folder with `edges.parquet` (one row per feature pair,
#   as for the pooled network) and `run_metadata.json` (n, number of features,
#   λ, κ, timings, the samples used).
# - **To force a refit**, delete the fit's folder (or all of
#   `data/python/processed/subtypes/`) and run the notebook again.
#
# **Failures.** For small n, the κ estimate can fail with "Unable to
# optimize kappa": netZooPy searches κ only up to 1000 n. `fit_or_load`
# catches the error, prints it, and writes a `run_metadata.json` with
# `"status": "failed"` and the message, so the failure is cached too. A failed
# fit is left out of all comparisons.

# %%
def fit_or_load(samples, output_dir, description):
    """Fit DRAGON on `samples` (rows of the analysis dataset) or load the cached fit.

    Returns the run metadata (a dict). Its "status" is "fitted" or "failed".
    The edges stay on disk; `load_edges` reads them when they are needed.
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
# ## 3. Full-n fits: one network per subtype, all its samples
#
# Within each subtype the data is cleaned again (`clean_methylation`,
# `clean_expression` with the pooled feature lists): imputation, the
# nonparanormal transform and standardization now use only the samples of that
# subtype. The functions print any feature they drop as constant.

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
# ## 4. Equal-n fits: all subtypes subsampled to the same size
#
# The number of significant edges grows with n (more samples give smaller
# p-values for the same r), and the penalty λ shrinks with n. Raw comparisons
# between a network on 414 samples and one on 34 samples therefore mostly
# measure group size. To compare like with like, every subtype is also fitted
# on a **random subsample of `EQUAL_N` samples**, the size of the smallest
# subtype whose full fit worked.
#
# - The subsample is drawn without replacement with a fixed seed
#   (`DataFrame.sample(n, seed=...)`), so it is the same in every run.
# - **5 repeats** (seeds 0 to 4): enough to see how much the result depends
#   on which samples were drawn, at about a minute per fit. More repeats would
#   only tighten the ranges.
# - For the smallest subtype the "subsample" is the whole group, so its full-n
#   fit is reused for every seed (refitting the same samples would give the
#   same network).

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
# ## 5. Load the networks, aligned pair by pair
#
# Every network has one row per feature pair. To compare networks, we line
# their pairs up in one wide table: one row per pair of the **pooled**
# network, one column per network. The rows are matched by a join on
# `(feature_1, feature_2)`. A pair whose feature was dropped as constant in a
# subtype gets a missing value there.
#
# Four tables come out, all with the same rows (in the order of `pair_keys`):
#
# - `full_r`, `full_p_adjusted`: partial correlations and adjusted p-values of
#   the full-n networks, the pooled network as the first column;
# - `equal_r`, `equal_p_adjusted`: the same for the equal-n fits, one column
#   per subtype and seed, named e.g. `LumA/0`.
#
# That is about 4.1M pairs × 2 values × up to 20 networks of float64, ~1.3 GB.
#
# An **edge** is a pair with `p_adjusted < 0.005`, the threshold of the paper
# (Benjamini–Hochberg within each block). `full_significant` and
# `equal_significant` hold this as True/False; a missing pair counts as no
# edge.

# %%
step_start = time.perf_counter()

EDGE_FDR = 0.005

pair_keys = (
    pl.read_parquet(pooled_dir / "edges.parquet", columns=["feature_1", "feature_2", "layers"])
    .with_columns(pl.col("feature_1", "feature_2", "layers").cast(pl.String))
)
print(f"Pairs in the pooled network: {pair_keys.height:,}")


def load_edges(directory):
    """r and p_adjusted of one network, in the row order of `pair_keys`."""
    edges = (
        pl.read_parquet(directory / "edges.parquet",
                        columns=["feature_1", "feature_2", "partial_correlation", "p_adjusted"])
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
# ## 6. Penalties λ per subtype
#
# DRAGON shrinks the covariance matrix of each layer towards a diagonal
# matrix; λ (between 0 and 1) is the strength of that shrinkage, chosen from
# the data. Less data means a noisier covariance estimate, so we expect larger
# λ in smaller groups. The equal-n columns show the mean over the seeds.

# %%
pooled_metadata = json.loads((pooled_dir / "run_metadata.json").read_text())


def mean_equal_n_lambda(subtype, layer):
    """Mean λ of one layer (0 = methylation, 1 = expression) over the seeds."""
    values = [equal_n[subtype, seed]["lambdas"][layer] for seed in SEEDS
              if equal_n[subtype, seed]["status"] == "fitted"]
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
# ## 7. Number of edges
#
# An edge is a pair with `p_adjusted < 0.005`. We count edges per network in
# total and per block (methylation–methylation, expression–expression,
# cross). For the equal-n fits the table gives the mean over the seeds and
# the range (min–max).

# %%
step_start = time.perf_counter()

BLOCKS = ["methylation", "expression", "cross"]
block = pair_keys["layers"]


def count_edges(significant):
    """Number of edges of one network: total and per block."""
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
    per_seed = [count_edges(equal_significant[f"{subtype}/{seed}"])
                for seed in SEEDS if f"{subtype}/{seed}" in equal_significant.columns]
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
# **Chart.** Left: edges of the full-n networks (one bar per network, with
# its n). Right: edges of the equal-n fits; the dot is the mean over the
# seeds, the line spans min to max. The two panels have their own x-axes,
# because the counts differ by orders of magnitude.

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
# ## 8. Edge overlap between subtypes (Jaccard index)
#
# The Jaccard index of two edge sets A and B is |A ∩ B| / |A ∪ B|: 1 if the
# networks have exactly the same edges, 0 if they share none. It is undefined
# (shown as "–") when neither network has an edge.
#
# - **Full n**: one value per pair of networks, the pooled network included.
# - **Equal n**: for two different subtypes, the mean over all
#   combinations of their seeds. The **diagonal** compares the seeds of the
#   same subtype with each other (mean over all pairs of seeds): it shows how
#   much an equal-n network depends on which samples were drawn, i.e.
#   what overlap to expect between two networks of the *same* subtype. For
#   the smallest subtype every seed is the same fit, so its diagonal is left
#   empty. Read the diagonal with care: two subsamples share samples. Two
#   LumB subsamples of 135 out of 141 share almost all samples, so their
#   diagonal is close to 1 by construction; two LumA subsamples of 135 out of
#   414 share about a third of their samples, which comes closest to a fair
#   "same subtype, other samples" comparison.

# %%
step_start = time.perf_counter()


def jaccard(a, b):
    """Jaccard index of two boolean columns (edge sets); NaN if both are empty."""
    union = (a | b).sum()
    return (a & b).sum() / union if union > 0 else np.nan


def pairwise_matrix(columns_of, names, measure):
    """Matrix of `measure` between networks.

    `columns_of[name]` is a list of columns (one per seed, or a single one).
    Off the diagonal: the mean of `measure` over all combinations of the two
    lists. On the diagonal: the mean over pairs of *different* columns of the
    same list (NaN if there is only one).
    """
    size = len(names)
    matrix = np.full((size, size), np.nan)
    for i, name_i in enumerate(names):
        for j, name_j in enumerate(names):
            if i == j:
                columns = columns_of[name_i]
                values = [measure(columns[k], columns[l])
                          for k in range(len(columns)) for l in range(k + 1, len(columns))]
            else:
                values = [measure(a, b) for a in columns_of[name_i] for b in columns_of[name_j]]
            values = [value for value in values if not np.isnan(value)]
            if values:
                matrix[i, j] = np.mean(values)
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
# **Chart.** Left the full-n networks, right the equal-n fits. Each cell is
# the Jaccard index of the row's and the column's network.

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
# ## 9. Agreement of the partial correlations
#
# Edge sets depend on a threshold and, through the p-values, strongly on n.
# The partial correlations themselves are a gentler measure: we correlate the
# r values of two networks over **all feature pairs that both networks
# have** (about 4.1 million; a pair is missing only if one of its features was
# constant in a subtype). The Pearson correlation of the two r vectors is 1 if
# the networks agree up to a scale factor. A scale factor matters here: the
# subtypes have different λ, and a larger λ shrinks all r towards 0, so
# comparing r values directly would mix up shrinkage and biology.
#
# Full n (pooled included) and equal n (same averaging and diagonal as for
# the Jaccard index).

# %%
step_start = time.perf_counter()


def correlation(a, b):
    """Pearson correlation of two r columns over the pairs present in both."""
    a = a.to_numpy()
    b = b.to_numpy()
    both = ~np.isnan(a) & ~np.isnan(b)
    return np.corrcoef(a[both], b[both])[0, 1]


full_r_lists = {name: [full_r[name]] for name in NETWORKS}
correlation_full = pairwise_matrix(full_r_lists, NETWORKS, correlation)
np.fill_diagonal(correlation_full, 1.0)

equal_r_lists = {subtype: equal_n_columns(equal_r, subtype) for subtype in fitted_subtypes}
correlation_equal = pairwise_matrix(equal_r_lists, fitted_subtypes, correlation)

record_step("9 Correlations", step_start)

# %% [markdown]
# **Chart.** Same layout as the Jaccard chart.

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
# ## 10. Subtype-specific edges
#
# Which pairs are strongly associated in one subtype but not in the others?
# Comparing r values directly is unfair, because a larger λ (smaller n)
# shrinks all r of a network towards 0. We therefore use **ranks within each
# network** (full-n networks):
#
# - **strong in subtype s**: the pair is among the `TOP_PAIRS = 1,000` pairs
#   with the largest |r| in s (the top 0.025 % of 4.1M pairs);
# - **near zero in every other subtype**: in each other fitted subtype, |r| is
#   below that subtype's median |r| (i.e. the pair is in the weaker half of
#   all pairs there).
#
# The pooled network is not used for the definition (it contains the
# subtype's own samples), only shown for reference. The tables list the
# strongest such pairs per subtype, with r in every network and whether the
# pair is an edge (FDR < 0.005) in its own subtype. These are candidates, not
# proven differences: a pair can rank high in one subtype by chance, all the
# more so in the smaller groups.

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
        is_specific = is_specific & (absolute_r[other] < median_absolute_r[other]).fill_null(False)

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
# ## 11. The same-gene check of C1, per subtype
#
# C1 found that in the pooled network, the expression of a TF is mostly
# *negatively* partially correlated with the methylation of its own promoter.
# Does this hold within each subtype?
#
# As in C1: same-gene pairs are the cross pairs `<GENE>_methylation` ↔
# `<GENE>_expr`, and a same-gene pair counts as significant at **FDR < 0.05**
# (the adjusted p-value of the cross block). For each network we count the
# significant pairs by sign and give the median r of all same-gene pairs and of
# the significant ones. The equal-n columns are the mean over the seeds.

# %%
step_start = time.perf_counter()

SAME_GENE_FDR = 0.05

same_gene = (
    (pair_keys["layers"] == "cross")
    & (pair_keys["feature_1"].str.strip_suffix(model.METHYLATION_SUFFIX)
       == pair_keys["feature_2"].str.strip_suffix(model.EXPRESSION_SUFFIX))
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
# **Chart.** One histogram per full-n network (small multiples), drawn like
# C1: all same-gene pairs in blue, the significant ones in orange on top.
#
# **Each panel has its own x-axis**, symmetric around 0 and 50 bins wide.
# The subtype networks are shrunk much more strongly (larger λ), so their r
# values are several times smaller than in the pooled network; on a shared
# axis they would collapse into one spike. What can be compared across panels
# is the *shape*: how lopsided towards negative r the distribution is, and
# where the orange (significant) pairs lie.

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
# ## 12. Calibration check: how many cross edges without any association?
#
# The edge counts above raise a question: they do not grow with n as
# expected. LumA (n = 414) has more edges than the pooled network (n = 777),
# and LumA subsamples of 135 have about as many as the full LumA group. Are
# the p-values comparable between networks with different λ and κ?
#
# A simple check: **shuffle the rows of the whole expression block** (one
# random order, applied to all expression features at once) and fit again.
# In the table, "shuffled cross edges" are cross pairs with FDR < 0.005 after
# the shuffle; "shuffled: share p < 0.01" should be about 0.01. The last two
# columns split the shuffled cross pairs with FDR < 0.05 by sign, to see
# whether false positives prefer one sign (relevant for the same-gene check).
# Within each layer nothing changes, but every methylation–expression
# association is destroyed. The cross block then has no true edges, so every
# cross edge is a false positive, and about 1 % of the cross pairs should have
# a raw p-value below 0.01. The two within-layer blocks keep their real
# structure and are not part of this check.
#
# Done once per network: the pooled data (n = 777) and the seed-0 equal-n
# subsample of each subtype (n = 135), cached like the other fits. For
# comparison, the table also gives the number of cross edges of the same
# samples without shuffling. One shuffle per network is a single draw, so the
# counts are rough.

# %%
step_start = time.perf_counter()


def shuffle_expression_rows(samples, seed):
    """`samples` with the expression columns moved to a random row order."""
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
    # Cross edges of the same samples, not shuffled.
    real_significant = full_significant["Pooled"] if name == "Pooled" else equal_significant[f"{name}/{SEEDS[0]}"]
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
# ## What we see
#
# **Which subtypes could be fitted.** LumA (414), LumB (141) and Basal (135).
# For Her2 (46) and Normal-like (34), netZooPy's κ estimate failed ("Unable
# to optimize kappa"), so they are left out, and "equal n" means n = 135. All
# comparisons below are between three subtypes only.
#
# **λ mostly follows n.** The penalties grow as the groups get smaller:
# methylation/expression λ = 0.057/0.032 pooled, 0.108/0.056 for LumA,
# 0.243/0.212 for LumB and 0.285/0.148 for Basal. LumA subsampled to 135
# gets 0.290/0.156, close to Basal. So λ says more about sample size than
# about the subtype.
#
# **Edge counts are not a reliable comparison here.** At FDR < 0.005 the
# full-n networks have 3,082 (pooled), 6,941 (LumA), 1,635 (LumB) and 3,258
# (Basal) edges, and at n = 135 LumA has 6,622 on average (4,383 to 10,239
# over the five seeds), LumB 1,550 and Basal 3,258. The counts do not grow
# with n, as one would expect, and they vary a lot between subsamples of the
# same subtype. Most LumA edges are in the methylation block (5,770 of
# 6,941).
#
# **The calibration check explains part of this.** After shuffling the
# expression rows, the cross block has no real associations, so it should
# have (almost) no edges and about 1 % of pairs with p < 0.01:
#
# | network | n | real cross edges | cross edges after shuffle | share p < 0.01 after shuffle |
# |---|---|---|---|---|
# | Pooled | 777 | 400 | 7 | 0.65 % |
# | LumA | 135 | 536 | 150 | 1.27 % |
# | LumB | 135 | 239 | 0 | 0.78 % |
# | Basal | 135 | 249 | 23 | 0.96 % |
#
# For the pooled network, LumB and Basal, few or no cross edges appear
# without real associations. For the LumA subsample, 150 appear, more than a
# quarter of the 536 real cross edges of the same samples. So the p-values
# are not equally reliable in all networks, and edge counts (and the Jaccard
# indices built on them) should not be compared at face value. This check
# covers only the cross block and one shuffle per network; why the LumA
# subsample is affected more is not established here.
#
# **Edge overlap is low everywhere.** Jaccard indices between subtypes are
# 0.06–0.11 at full n and 0.05–0.11 at n = 135. But two LumA subsamples of
# 135 also share only 0.09 of their edges with each other. At this sample
# size the edge sets are not reproducible even within one subtype, so a low
# overlap between subtypes is no evidence that they differ.
#
# **The partial correlations agree little between subtypes.** Over all ~4.1M
# shared pairs, r correlates at 0.11–0.15 between the subtype networks (full
# n) and 0.12–0.17 at n = 135. Two LumA subsamples agree at 0.41 on average.
# That LumA comparison flatters reproducibility, because the two subsamples
# share about a third of their samples; still, the gap suggests that the
# subtype networks differ by more than resampling noise. Each subtype agrees
# best with the pooled network (LumA 0.67, LumB 0.37, Basal 0.36), and LumA
# most, since it makes up over half of the pooled samples.
#
# **Subtype-specific edges are only candidates.** With the rank-based
# definition (top 1,000 |r| in one subtype, below the median |r| in both
# others) there are 4 pairs for LumA, 5 for LumB and 21 for Basal, for
# example DLX6 methylation–DLX5 expression and the same-gene pair PLAGL1 in
# Basal. All are edges in their own subtype, but single pairs in groups of
# 135–414 samples can rank high by chance; they would need confirmation in
# other data.
#
# **The same-gene result of C1 holds in every subtype.** Significant
# same-gene pairs (FDR < 0.05) are mostly negative: 229 vs 23 in LumA, 181
# vs 12 in LumB, 148 vs 9 in Basal (300 vs 26 pooled), and at n = 135 still
# about 136 vs 12 (LumA), 172 vs 12 (LumB) and 148 vs 9 (Basal). The median r
# of all same-gene pairs is negative in each network. False positives like
# those in the calibration check show no preferred sign (after the shuffle,
# the cross pairs at FDR < 0.05 split 395 negative / 405 positive in LumA,
# 71 / 68 in Basal), so they cannot explain an excess of about 10 to 1.
# Promoter methylation going with lower expression of the same TF therefore
# looks like a robust pattern across subtypes, even though the individual
# counts carry the calibration caveat.

# %% [markdown]
# ## Time per step and peak memory
#
# The fit steps are fast when the fits come from the cache. `ru_maxrss` is the
# largest resident set size the kernel process has had so far, in KiB on
# Linux.

# %%
import resource

for name, seconds in step_seconds.items():
    print(f"{name:<30} {seconds:7.1f} s")
print(f"{'Total':<30} {sum(step_seconds.values()):7.1f} s")
peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
print(f"Peak RSS of the kernel: {peak_rss_gib:.2f} GiB")
