"""Clean both assay layers and fit pooled or subtype DRAGON networks.

Pass the analysis dataset or a subset of its rows to the cleaning functions.
The Polars DataFrame has a ``TCGA_barcode`` column, ``<TF>_methylation``
columns (mean promoter beta values), and ``<TF>_expr`` columns (TPM).

Typical use::

    meth = clean_methylation(data)
    expr = clean_expression(data)
    fit = fit_dragon(meth, expr)
    pairs = fit.edges()

Reuse the pooled feature set when cleaning subtype samples so the networks
can be compared on shared features::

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
from scipy import optimize, special, stats

SAMPLE_ID = "TCGA_barcode"
METHYLATION_SUFFIX = "_methylation"
EXPRESSION_SUFFIX = "_expr"

# Drop methylation features with a missing share above this threshold.
MAX_MISSING_SHARE = 0.2
# Keep expression features with TPM above MIN_TPM in more than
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

    Map the ranks 1 through n to standard normal quantiles with
    `Phi^-1(rank / (n + 1))`. The transform preserves the ordering of values,
    and ties receive their average rank.
    """
    n = values.shape[0]
    ranks = stats.rankdata(values, axis=0)  # "average" ties
    return stats.norm.ppf(ranks / (n + 1))


def constant_columns(values: np.ndarray, names: list[str]) -> list[str]:
    """Return column names with zero spread or all values missing.

    A feature may become constant in a subtype. Drop it before
    standardization, which requires a positive standard deviation.
    """
    spread = np.nanmax(values, axis=0) - np.nanmin(values, axis=0)
    # All-missing columns have NaN spread and count as constant.
    is_constant = ~(spread > 0)
    return [name for name, constant in zip(names, is_constant) if constant]


def to_frame(sample_ids: pl.Series, values: np.ndarray, names: list[str]) -> pl.DataFrame:
    """Build a Polars table with sample IDs followed by float64 features."""
    features = pl.DataFrame(values, schema=names, orient="row")
    return features.insert_column(0, sample_ids)


# --------------------------------------------------------------------------
# Feature selection (the filters of B1 and B2)
# --------------------------------------------------------------------------


def select_methylation_features(data: pl.DataFrame) -> list[str]:
    """Return methylation features with at most MAX_MISSING_SHARE missing values.

    Count both null and NaN values as missing.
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
    """Impute, rank-transform, and standardize methylation features.

    Use the supplied features or select those with at most 20% missing
    values. Drop features that are constant or all missing in `data`.
    Fill each gap with the feature mean, map ranks to normal scores, and
    standardize.

    Return `TCGA_barcode` and one float64 column per retained feature,
    keeping input row order.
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
    """Log-transform and standardize expression features.

    Use the supplied features or select those with TPM > 1 in more than
    20% of samples. Require complete expression data, drop constant features,
    and take the natural log of TPM + 1 before standardizing.

    Return `TCGA_barcode` and one float64 column per retained feature,
    keeping input row order.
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


def _block_kappa(r: np.ndarray, scale: float, n: int) -> float:
    """Solve netZooPy's likelihood equation for one simulated block."""
    if scale == 0 or r.size == 0:
        # No tests need a null distribution in this block.
        return np.nan

    # Divide the likelihood derivative by half the number of pairs.
    mean_log = np.log1p(-np.square(r / scale)).mean()
    if not np.isfinite(mean_log) or mean_log >= 0:
        raise ValueError("Cannot estimate kappa from degenerate null correlations")

    def score(kappa):
        return special.digamma(kappa / 2) - special.digamma((kappa - 1) / 2) + mean_log

    # With many more features than samples, the root can exceed netZooPy's
    # upper bound. The score decreases to mean_log, which is negative.
    upper = 1000 * n
    while score(upper) > 0:
        upper *= 2
    return optimize.bisect(score, 1.001, upper)


def estimate_kappa(n: int, p1: int, p2: int, lambdas: tuple[float, float]) -> tuple[float, float, float]:
    """Average ten null fits in methylation, expression, cross order."""
    scale1, scale2 = 1 - lambdas[0], 1 - lambdas[1]
    cross_scale = np.sqrt(scale1 * scale2)
    within1 = np.triu_indices(p1, 1)
    within2 = np.triu_indices(p2, 1)

    estimates = []
    for seed in KAPPA_SEEDS:
        # Match netZooPy's seeded draws for identity covariance without
        # decomposing two identity matrices or changing the global RNG.
        rng = np.random.RandomState(seed)
        x1 = rng.standard_normal((n, p1))
        x2 = rng.standard_normal((n, p2))
        r = dragon.get_partial_correlation_dragon(x1, x2, lambdas)

        kappa1 = _block_kappa(r[:p1, :p1][within1], scale1, n)
        kappa2 = _block_kappa(r[p1:, p1:][within2], scale2, n)
        cross = _block_kappa(r[:p1, p1:], cross_scale, n)
        estimates.append((kappa1, kappa2, cross))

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

    Evaluating `betainc` on the whole array avoids netZooPy's per-pair
    hypergeometric calculation, `scipy.special.hyp2f1(1/2, (3 - kappa) / 2,
    3/2, u)`. That calculation can yield NaNs once kappa exceeds about 20,000
    in strongly shrunken networks. A NaN then propagates to the entire block
    during adjustment.

    When the scale is zero, shrinkage sets every r in the block to zero.
    Return p = 1 for each pair, as in netZooPy.
    """
    if scale == 0:
        return np.ones_like(r)
    u = np.clip((r / scale) ** 2, 0.0, 1.0)
    return special.betainc((kappa - 1) / 2, 0.5, 1.0 - u)


def estimate_p_values(
    r: np.ndarray, n: int, p1: int, p2: int, lambdas: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Raw and Benjamini-Hochberg adjusted p-values for a DRAGON fit.

    Estimate kappa per block and use the scale from its shrinkage penalties.
    Use `null_p_values` for the two-sided probabilities, then adjust them
    separately within each block.

    Return (p_adjusted, p_value, kappa). Both matrices are symmetric, with
    methylation features first and zeros on the diagonal.
    """
    kappa = estimate_kappa(n, p1, p2, lambdas)
    scales = (
        1.0 - lambdas[0],
        1.0 - lambdas[1],
        np.sqrt((1.0 - lambdas[0]) * (1.0 - lambdas[1])),
    )

    p = p1 + p2
    rows, columns = np.triu_indices(p, k=1)

    # Rows precede columns in the upper triangle, and methylation comes first.
    # A methylation column or an expression row identifies a within-layer pair.
    block = np.where(columns < p1, 0, np.where(rows >= p1, 1, 2))

    p_value = np.zeros(len(rows))
    p_adjusted = np.zeros(len(rows))
    for block_index, scale in enumerate(scales):
        in_block = block == block_index
        if not in_block.any():
            continue

        block_r = r[rows[in_block], columns[in_block]]
        block_p_values = null_p_values(block_r, scale, kappa[block_index])
        p_value[in_block] = block_p_values
        p_adjusted[in_block] = stats.false_discovery_control(block_p_values, method="bh")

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
        """Feature names in matrix order, with methylation first."""
        return self.methylation_features + self.expression_features

    def edges(self) -> pl.DataFrame:
        """Return one row per feature pair in the upper triangle.

        Each row contains `feature_1`, `feature_2`, `layers`,
        `partial_correlation`, `p_value`, and `p_adjusted`. The layer label is
        "methylation", "expression", or "cross". For a cross-layer pair,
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
    """Fit DRAGON and return penalties, partial correlations, and p-values.

    Pass the outputs of `clean_methylation` and `clean_expression` for the
    same samples in the same order. Methylation is the first layer.
    netZooPy estimates the penalties and partial correlations.
    `estimate_p_values` uses the same likelihood for kappa with the incomplete beta
    function to evaluate the null distribution.

    Errors propagate to the caller. A p-value estimation error includes
    the sample count and both feature counts.
    """
    if not methylation[SAMPLE_ID].equals(expression[SAMPLE_ID]):
        raise ValueError("methylation and expression must have the same samples in the same order")

    methylation_values = methylation.drop(SAMPLE_ID).to_numpy()
    expression_values = expression.drop(SAMPLE_ID).to_numpy()
    n, p1 = methylation_values.shape
    p2 = expression_values.shape[1]
    seconds = {}

    # 1. One shrinkage penalty per layer, chosen to minimize the estimated risk.
    start = time.perf_counter()
    lambdas, _risk_grid = dragon.estimate_penalty_parameters_dragon(
        methylation_values, expression_values
    )
    seconds["estimate_penalty_parameters_dragon"] = time.perf_counter() - start
    lambdas = (float(lambdas[0]), float(lambdas[1]))

    # 2. Compute partial correlations from the shrunken covariance.
    start = time.perf_counter()
    r = dragon.get_partial_correlation_dragon(methylation_values, expression_values, lambdas)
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
