"""Tests of the cleaning functions and a tiny DRAGON fit, on synthetic data."""

import numpy as np
import polars as pl
import pytest

from netZooPy.dragon import dragon
from scipy import special

from dragon_brca import model


def make_dataset(n=50, seed=0):
    """A small analysis dataset: 3 methylation and 3 expression features.

    - A_methylation: complete; B_methylation: 10% missing (kept);
      C_methylation: 40% missing (dropped by the missingness filter).
    - A_expr: TPM well above 1 (kept); B_expr: almost always 0 (dropped);
      C_expr: TPM > 1 in exactly 20% of samples (dropped: needs *more* than 20%).
    """
    rng = np.random.default_rng(seed)
    meth_b = rng.uniform(0, 1, n)
    meth_b[: n // 10] = np.nan
    meth_c = rng.uniform(0, 1, n)
    meth_c[: int(n * 0.4)] = np.nan
    expr_b = np.zeros(n)
    expr_b[0] = 5.0
    expr_c = np.zeros(n)
    expr_c[: n // 5] = 10.0
    return pl.DataFrame(
        {
            "TCGA_barcode": [f"S{i:03d}" for i in range(n)],
            "A_methylation": rng.uniform(0, 1, n),
            "B_methylation": meth_b,
            "C_methylation": meth_c,
            "A_expr": rng.uniform(2, 100, n),
            "B_expr": expr_b,
            "C_expr": expr_c,
        }
    )


def test_clean_methylation_selects_imputes_and_standardizes():
    data = make_dataset()
    cleaned = model.clean_methylation(data)

    assert cleaned.columns == ["TCGA_barcode", "A_methylation", "B_methylation"]
    assert cleaned["TCGA_barcode"].equals(data["TCGA_barcode"])
    values = cleaned.drop("TCGA_barcode").to_numpy()
    assert not np.isnan(values).any()
    np.testing.assert_allclose(values.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(values.std(axis=0, ddof=1), 1)


def test_nonparanormal_keeps_order_and_gives_normal_scores():
    column = np.array([[0.9], [0.1], [0.5], [0.3]])
    scores = model.nonparanormal(column)
    # Same order as the input...
    np.testing.assert_array_equal(np.argsort(scores[:, 0]), np.argsort(column[:, 0]))
    # ...and the values are Phi^-1(rank / (n + 1)), symmetric around 0.
    np.testing.assert_allclose(np.sort(scores[:, 0]), -np.sort(scores[:, 0])[::-1])


def test_clean_expression_selects_and_log_transforms():
    data = make_dataset()
    cleaned = model.clean_expression(data)

    assert cleaned.columns == ["TCGA_barcode", "A_expr"]
    expected = np.log(data["A_expr"].to_numpy() + 1)
    expected = (expected - expected.mean()) / expected.std(ddof=1)
    np.testing.assert_allclose(cleaned["A_expr"].to_numpy(), expected)


def test_given_features_skip_the_filters_but_constant_ones_are_dropped():
    data = make_dataset()
    # C_methylation would fail the missingness filter, but a given feature set
    # is used as it is. B_expr is constant (0) once its single 5.0 is removed.
    subset = data.slice(1)
    meth = model.clean_methylation(subset, features=["A_methylation", "C_methylation"])
    expr = model.clean_expression(subset, features=["A_expr", "B_expr"])

    assert meth.columns == ["TCGA_barcode", "A_methylation", "C_methylation"]
    assert expr.columns == ["TCGA_barcode", "A_expr"]


def test_fit_dragon_small_smoke():
    rng = np.random.default_rng(1)
    n = 60
    data = pl.DataFrame(
        {"TCGA_barcode": [f"S{i:03d}" for i in range(n)]}
        | {f"G{j}_methylation": rng.uniform(0, 1, n) for j in range(4)}
        | {f"G{j}_expr": rng.uniform(2, 50, n) for j in range(3)}
    )
    fit = model.fit_dragon(model.clean_methylation(data), model.clean_expression(data))

    assert fit.features[:4] == [f"G{j}_methylation" for j in range(4)]
    assert fit.partial_correlation.shape == (7, 7)
    assert all(0 <= lam <= 1 for lam in fit.lambdas)
    assert set(fit.seconds) == {
        "estimate_penalty_parameters_dragon",
        "get_partial_correlation_dragon",
        "estimate_p_values",
    }
    assert len(fit.kappa) == 3

    edges = fit.edges()
    assert edges.height == 7 * 6 // 2
    pairs_per_block = dict(edges["layers"].cast(pl.String).value_counts().iter_rows())
    # 4 choose 2, 3 choose 2, 4 x 3
    assert pairs_per_block == {"methylation": 6, "expression": 3, "cross": 12}
    assert edges["p_adjusted"].is_between(0, 1).all()


def test_fit_dragon_rejects_mismatched_samples():
    data = make_dataset()
    meth = model.clean_methylation(data)
    expr = model.clean_expression(data.reverse())
    with pytest.raises(ValueError):
        model.fit_dragon(meth, expr)


def netzoopy_p_value(r, scale, kappa):
    """netZooPy's formula for one p-value (hypergeometric function)."""
    denominator = special.beta(1 / 2, (kappa - 1) / 2) * scale
    return 1 - 2 * abs(r) * special.hyp2f1(1 / 2, (3 - kappa) / 2, 3 / 2, (r / scale) ** 2) / denominator


def test_null_p_values_match_netzoopy_formula():
    r = np.array([-0.3, -0.05, 0.0, 0.01, 0.2])
    scale, kappa = 0.9, 40.0
    expected = [netzoopy_p_value(value, scale, kappa) for value in r]
    np.testing.assert_allclose(model.null_p_values(r, scale, kappa), expected, rtol=1e-9)


def test_null_p_values_stay_finite_for_large_kappa():
    # SciPy's hyp2f1 gives NaN here; the incomplete beta function does not.
    assert np.isnan(netzoopy_p_value(0.01, 0.9, 50_000))
    p = model.null_p_values(np.array([0.0, 0.001, 0.01, 0.03]), 0.9, 50_000)
    assert np.isfinite(p).all()
    assert p[0] == 1 and np.all(np.diff(p) < 0)


def test_estimate_p_values_matches_netzoopy():
    rng = np.random.default_rng(2)
    n, p1, p2 = 80, 5, 4
    X1 = rng.standard_normal((n, p1))
    X2 = rng.standard_normal((n, p2)) + 0.5 * X1[:, :p2]
    lambdas, _ = dragon.estimate_penalty_parameters_dragon(X1, X2)
    lambdas = (float(lambdas[0]), float(lambdas[1]))
    r = dragon.get_partial_correlation_dragon(X1, X2, lambdas)

    p_adjusted, p_value, _kappa = model.estimate_p_values(r, n, p1, p2, lambdas)
    expected_adjusted, expected_p = dragon.estimate_p_values_dragon(r, n, p1, p2, lambdas)
    np.testing.assert_allclose(p_value, expected_p, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(p_adjusted, expected_adjusted, rtol=1e-6, atol=1e-12)


def test_kappa_can_exceed_netzoopy_search_limit():
    n = 80
    # Choose a correlation with a known likelihood root beyond 1000 * n.
    target = 200_000
    log_term = special.digamma((target - 1) / 2) - special.digamma(target / 2)
    r = np.sqrt(-np.expm1(log_term))
    assert model._block_kappa(np.array([r]), 1.0, n) == pytest.approx(target)


def test_kappa_matches_netzoopy_for_both_layers_and_cross_pairs():
    parameters = (60, 8, 5, (0.25, 0.6))
    estimates = [dragon.estimate_kappa_dragon(*parameters, seed) for seed in range(10)]
    np.testing.assert_allclose(model.estimate_kappa(*parameters), np.mean(estimates, axis=0))
