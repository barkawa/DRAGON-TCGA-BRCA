"""Cleaning of both omics layers and the DRAGON fit.

Used by ``notebooks/pipeline.ipynb`` (step B, the pooled network) and by the
subtype notebook (step C2), so both build their networks in the same way.

The input is the analysis dataset from step A2, or a subset of its rows: a
Polars DataFrame with a ``TCGA_barcode`` column, ``<TF>_methylation`` columns
(mean promoter beta values) and ``<TF>_expr`` columns (TPM).

Typical use::

    meth = clean_methylation(data)                 # select features, clean
    expr = clean_expression(data)
    fit = fit_dragon(meth, expr)
    edges = fit.edges()                            # one row per feature pair

To clean a subset of samples with a feature set chosen elsewhere (for example
the pooled one, so that subtype networks share their nodes)::

    meth = clean_methylation(subtype_data, features=pooled_meth_features)

The constants follow the reference scripts on ``master``
(``src/processing/0.cleanMethylation-script.R``, ``1.cleanExpression-script.R``,
``2.runDragon.py``).
"""

import time
from dataclasses import dataclass

import numpy as np
import polars as pl
from netZooPy.dragon import dragon
from scipy import special, stats

SAMPLE_ID = "TCGA_barcode"
METHYLATION_SUFFIX = "_methylation"
EXPRESSION_SUFFIX = "_expr"

# Methylation: drop a TF if more than this share of its values is missing.
MAX_MISSING_SHARE = 0.2
# Expression: keep a TF if its TPM is above MIN_TPM in more than
# MIN_EXPRESSED_SHARE of the samples.
MIN_TPM = 1.0
MIN_EXPRESSED_SHARE = 0.2


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def columns_with_suffix(data: pl.DataFrame, suffix: str) -> list[str]:
    """Names of the columns that end with `suffix`, in table order."""
    return [column for column in data.columns if column.endswith(suffix)]


def standardize(values: np.ndarray) -> np.ndarray:
    """Center each column to mean 0 and scale it to standard deviation 1.

    Uses the sample standard deviation (ddof=1), like R's `sd()`.
    """
    return (values - values.mean(axis=0)) / values.std(axis=0, ddof=1)


def nonparanormal(values: np.ndarray) -> np.ndarray:
    """Replace each column by the normal scores of its ranks.

    The ranks 1..n are mapped to the quantiles of a standard normal
    distribution, `Phi^-1(rank / (n + 1))`. Afterwards every column looks
    normally distributed, whatever its original shape (beta values are bounded
    by 0 and 1 and often bimodal). The order of the values, which is all a rank
    correlation sees, is kept. Ties get their average rank.
    """
    n = values.shape[0]
    ranks = stats.rankdata(values, axis=0)  # "average" ties
    return stats.norm.ppf(ranks / (n + 1))


def constant_columns(values: np.ndarray, names: list[str]) -> list[str]:
    """Names of the columns whose values are all equal (or all missing).

    DRAGON cannot use such a column: it has variance 0, and standardizing it
    divides by 0. In the pooled data this does not happen, but in a small
    subset of samples (one subtype) a feature can be constant.
    """
    spread = np.nanmax(values, axis=0) - np.nanmin(values, axis=0)
    # All-missing columns give NaN above; count them as constant too.
    is_constant = ~(spread > 0)
    return [name for name, constant in zip(names, is_constant) if constant]


def to_frame(sample_ids: pl.Series, values: np.ndarray, names: list[str]) -> pl.DataFrame:
    """Polars table: the sample ID column, then one float64 column per feature."""
    features = pl.DataFrame(values, schema=names, orient="row")
    return features.insert_column(0, sample_ids)


# --------------------------------------------------------------------------
# Feature selection (the filters of B1 and B2)
# --------------------------------------------------------------------------


def select_methylation_features(data: pl.DataFrame) -> list[str]:
    """Methylation features with at most MAX_MISSING_SHARE missing values.

    Missing means null or NaN (Polars keeps the two apart).
    """
    names = columns_with_suffix(data, METHYLATION_SUFFIX)
    missing_share = data.select(pl.col(names).fill_nan(None).null_count() / data.height).row(0)
    return [name for name, share in zip(names, missing_share) if share <= MAX_MISSING_SHARE]


def select_expression_features(data: pl.DataFrame) -> list[str]:
    """Expression features with TPM > MIN_TPM in more than MIN_EXPRESSED_SHARE of samples."""
    names = columns_with_suffix(data, EXPRESSION_SUFFIX)
    expressed_share = data.select((pl.col(names) > MIN_TPM).mean()).row(0)
    return [name for name, share in zip(names, expressed_share) if share > MIN_EXPRESSED_SHARE]


# --------------------------------------------------------------------------
# Cleaning (B1, B2)
# --------------------------------------------------------------------------


def clean_methylation(data: pl.DataFrame, features: list[str] | None = None) -> pl.DataFrame:
    """Clean the methylation layer: select, impute, nonparanormal, standardize.

    1. Feature selection: with `features=None`, keep the methylation features
       with at most 20% missing values (`select_methylation_features`).
       Otherwise use the given `features` as they are.
    2. Drop features that are constant (or all missing) in `data`.
    3. Mean imputation: a missing value becomes the mean of its feature.
    4. Nonparanormal transform (normal scores of the ranks), then standardize.

    Returns a table with `TCGA_barcode` and one float64 column per kept
    feature, in the order of `data`'s rows.
    """
    if features is None:
        features = select_methylation_features(data)

    values = data.select(features).to_numpy().astype(np.float64)
    dropped = constant_columns(values, features)
    if dropped:
        print(f"Methylation: dropping {len(dropped)} constant feature(s): {dropped}")
        features = [name for name in features if name not in dropped]
        values = data.select(features).to_numpy().astype(np.float64)

    column_means = np.nanmean(values, axis=0)
    missing_rows, missing_columns = np.nonzero(np.isnan(values))
    values[missing_rows, missing_columns] = column_means[missing_columns]

    values = standardize(nonparanormal(values))
    return to_frame(data[SAMPLE_ID], values, features)


def clean_expression(data: pl.DataFrame, features: list[str] | None = None) -> pl.DataFrame:
    """Clean the expression layer: select, log(x + 1), standardize.

    1. Feature selection: with `features=None`, keep the TFs with TPM > 1 in
       more than 20% of the samples (`select_expression_features`). Otherwise
       use the given `features` as they are.
    2. Drop features that are constant in `data`.
    3. `log(TPM + 1)` (natural log), then standardize.

    Returns a table with `TCGA_barcode` and one float64 column per kept
    feature, in the order of `data`'s rows.
    """
    if features is None:
        features = select_expression_features(data)

    values = data.select(features).to_numpy().astype(np.float64)
    # Every STAR file lists every gene, so expression has no missing values.
    assert not np.isnan(values).any(), "expression data has missing values"

    dropped = constant_columns(values, features)
    if dropped:
        print(f"Expression: dropping {len(dropped)} constant feature(s): {dropped}")
        features = [name for name in features if name not in dropped]
        values = data.select(features).to_numpy().astype(np.float64)

    values = standardize(np.log(values + 1))
    return to_frame(data[SAMPLE_ID], values, features)


# --------------------------------------------------------------------------
# p-values of the partial correlations
# --------------------------------------------------------------------------

# netZooPy averages its kappa estimate over simulations with these seeds.
KAPPA_SEEDS = range(10)


def estimate_kappa(n: int, p1: int, p2: int, lambdas: tuple[float, float]) -> tuple[float, float, float]:
    """Degrees of freedom kappa of the null distribution, one per block.

    Uses netZooPy's `estimate_kappa_dragon`, averaged over 10 simulation
    seeds exactly as `dragon.estimate_p_values_dragon` does: it simulates
    data without any true association, fits DRAGON with the given lambdas,
    and finds kappa by maximum likelihood. Returns (kappa11, kappa22,
    kappa12) for the methylation, expression and cross blocks. Raises
    netZooPy's "Unable to optimize kappa" error when the maximum lies outside
    netZooPy's search interval (1, 1000 n), which happens for small n.
    """
    estimates = [dragon.estimate_kappa_dragon(n, p1, p2, lambdas, seed) for seed in KAPPA_SEEDS]
    kappa = np.mean(estimates, axis=0)
    return float(kappa[0]), float(kappa[1]), float(kappa[2])


def null_p_values(r: np.ndarray, scale: float, kappa: float) -> np.ndarray:
    """Two-sided p-values of r under DRAGON's null distribution.

    Under the null hypothesis (no association), a shrunken partial
    correlation r lies in (-scale, scale) with density proportional to
    `(1 - (r / scale)^2)^((kappa - 3) / 2)`. Then `u = (r / scale)^2`
    follows a Beta(1/2, (kappa - 1) / 2) distribution, so

        p = P(|R| >= |r|) = P(U >= u) = I_{1 - u}((kappa - 1) / 2, 1/2),

    the regularized incomplete beta function (`scipy.special.betainc`).

    This is the same distribution that netZooPy uses, but netZooPy evaluates
    it with a hypergeometric function, `scipy.special.hyp2f1(1/2, (3 - kappa)
    / 2, 3/2, u)`, one pair at a time in a Python loop. SciPy's hyp2f1 returns
    NaN once kappa exceeds about 20,000, which happens for strongly shrunken
    (small-n) networks; netZooPy then reports NaN for every pair of the block.
    `betainc` is stable for any kappa and works on the whole array at once.

    With lambda = 1 the layer is shrunk completely, every r is 0 and scale is
    0; then all p-values are 1, as in netZooPy.
    """
    if scale == 0:
        return np.ones_like(r)
    u = np.clip((r / scale) ** 2, 0.0, 1.0)
    return special.betainc((kappa - 1) / 2, 0.5, 1.0 - u)


def estimate_p_values(
    r: np.ndarray, n: int, p1: int, p2: int, lambdas: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Raw and Benjamini-Hochberg adjusted p-values for a DRAGON fit.

    Follows `dragon.estimate_p_values_dragon`: kappa per block from
    `estimate_kappa`, the null distribution of each block with its own
    scale (1 - lambda1, 1 - lambda2, and sqrt((1 - lambda1)(1 - lambda2)) for
    cross pairs), and the BH adjustment separately within each block. Only
    the evaluation of the null distribution differs (see `null_p_values`).

    Returns (p_adjusted, p_value, kappa); the matrices are symmetric, with
    the methylation features first and 0 on the diagonal.
    """
    kappa = estimate_kappa(n, p1, p2, lambdas)
    scales = (
        1.0 - lambdas[0],
        1.0 - lambdas[1],
        np.sqrt((1.0 - lambdas[0]) * (1.0 - lambdas[1])),
    )

    p = p1 + p2
    is_methylation = np.arange(p) < p1
    rows, columns = np.triu_indices(p, k=1)
    # Block of each upper-triangle pair: 0 methylation, 1 expression, 2 cross.
    block = np.where(
        is_methylation[rows] & is_methylation[columns], 0,
        np.where(~is_methylation[rows] & ~is_methylation[columns], 1, 2),
    )

    p_value = np.zeros(len(rows))
    p_adjusted = np.zeros(len(rows))
    for b in range(3):
        in_block = block == b
        if not in_block.any():
            continue
        p_block = null_p_values(r[rows[in_block], columns[in_block]], scales[b], kappa[b])
        p_value[in_block] = p_block
        p_adjusted[in_block] = stats.false_discovery_control(p_block, method="bh")

    def to_matrix(values):
        matrix = np.zeros((p, p))
        matrix[rows, columns] = values
        return matrix + matrix.T

    return to_matrix(p_adjusted), to_matrix(p_value), kappa


# --------------------------------------------------------------------------
# DRAGON fit (B3)
# --------------------------------------------------------------------------


@dataclass
class DragonFit:
    """Result of `fit_dragon`.

    The matrices are (p1 + p2) x (p1 + p2), symmetric, with the methylation
    features first (rows and columns in the order of `features`). Their
    diagonal is 0.

    - `partial_correlation`: DRAGON's partial correlations r.
    - `p_value`: raw p-values of r != 0.
    - `p_adjusted`: Benjamini-Hochberg FDR-adjusted p-values. netZooPy adjusts
      the three blocks separately: methylation-methylation pairs,
      expression-expression pairs and methylation-expression pairs.
    - `lambdas`: the shrinkage penalties (methylation, expression).
    - `kappa`: degrees of freedom of the null distribution per block
      (methylation, expression, cross).
    - `seconds`: wall time of each step.
    """

    samples: list[str]
    methylation_features: list[str]
    expression_features: list[str]
    lambdas: tuple[float, float]
    kappa: tuple[float, float, float]
    partial_correlation: np.ndarray
    p_value: np.ndarray
    p_adjusted: np.ndarray
    seconds: dict[str, float]

    @property
    def features(self) -> list[str]:
        """All features, methylation first: the order of the matrix rows."""
        return self.methylation_features + self.expression_features

    def edges(self) -> pl.DataFrame:
        """One row per feature pair (upper triangle), all pairs, not only edges.

        Columns: `feature_1`, `feature_2`, `layers` ("methylation",
        "expression" or "cross": which block the pair belongs to),
        `partial_correlation`, `p_value`, `p_adjusted`. In a cross pair,
        `feature_1` is the methylation feature.
        """
        p1 = len(self.methylation_features)
        names = np.array(self.features)
        rows, columns = np.triu_indices(len(names), k=1)

        layers = np.where(
            columns < p1, "methylation", np.where(rows >= p1, "expression", "cross")
        )
        return pl.DataFrame(
            {
                "feature_1": names[rows],
                "feature_2": names[columns],
                "layers": layers,
                "partial_correlation": self.partial_correlation[rows, columns],
                "p_value": self.p_value[rows, columns],
                "p_adjusted": self.p_adjusted[rows, columns],
            }
        ).with_columns(pl.col("feature_1", "feature_2", "layers").cast(pl.Categorical))


def fit_dragon(methylation: pl.DataFrame, expression: pl.DataFrame) -> DragonFit:
    """Fit DRAGON: penalties and partial correlations (netZooPy), p-values.

    `methylation` and `expression` are the outputs of `clean_methylation` and
    `clean_expression` for the same samples in the same order. Methylation is
    the first layer in all three calls, so p1 is the number of methylation
    features.

    The p-values come from `estimate_p_values`: netZooPy's kappa estimate,
    but a numerically stable evaluation of the null distribution in place of
    `dragon.estimate_p_values_dragon` (whose hypergeometric function gives
    NaN for large kappa, i.e. for strongly shrunken networks).

    netZooPy's errors are not caught. The kappa estimate is a maximum
    likelihood fit on simulated data; with few samples and many features it
    can fail with "Unable to optimize kappa". The error then gets a note with
    n, p1 and p2.
    """
    if not methylation[SAMPLE_ID].equals(expression[SAMPLE_ID]):
        raise ValueError("methylation and expression must have the same samples in the same order")

    X1 = methylation.drop(SAMPLE_ID).to_numpy()
    X2 = expression.drop(SAMPLE_ID).to_numpy()
    n, p1 = X1.shape
    p2 = X2.shape[1]
    seconds = {}

    # 1. One shrinkage penalty per layer, chosen to minimize the estimated risk.
    start = time.perf_counter()
    lambdas, _risk_grid = dragon.estimate_penalty_parameters_dragon(X1, X2)
    seconds["estimate_penalty_parameters_dragon"] = time.perf_counter() - start
    lambdas = (float(lambdas[0]), float(lambdas[1]))

    # 2. Shrunken covariance -> precision matrix -> partial correlations.
    start = time.perf_counter()
    r = dragon.get_partial_correlation_dragon(X1, X2, lambdas)
    seconds["get_partial_correlation_dragon"] = time.perf_counter() - start

    # 3. p-values from the null distribution of r (kappa estimate included).
    start = time.perf_counter()
    try:
        p_adjusted, p_value, kappa = estimate_p_values(r, n, p1, p2, lambdas)
    except Exception as error:
        error.add_note(f"fit_dragon: p-value estimation failed for n={n}, p1={p1}, p2={p2}")
        raise
    seconds["estimate_p_values"] = time.perf_counter() - start

    return DragonFit(
        samples=methylation[SAMPLE_ID].to_list(),
        methylation_features=methylation.drop(SAMPLE_ID).columns,
        expression_features=expression.drop(SAMPLE_ID).columns,
        lambdas=lambdas,
        kappa=kappa,
        partial_correlation=r,
        p_value=p_value,
        p_adjusted=p_adjusted,
        seconds=seconds,
    )
