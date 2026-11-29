"""Fit curves to the DRAGON scaling timings and draw the chart.

Two candidate curves for runtime t as a function of the variable count p
(the sample count n = 770 is fixed in the benchmark):

1. Power law, t = c * p^k.
   Taking logarithms gives a straight line, log t = log c + k * log p, so
   least squares on (log p, log t) estimates the exponent k as the slope.
   It fits well only if a single term dominates over the whole range.

2. Cost model from the code, t = a + b * p^2 + d * p^3.
   - a: fixed overhead (101 x 101 risk grid, L-BFGS, Python calls).
   - b * p^2: the n x p times p x n matrix products (three covariance
     matrices and VarS); each costs n * p^2 operations, and n is fixed.
   - d * p^3: the SVD inside `np.linalg.cond` and `np.linalg.inv` on the
     p x p shrunken covariance matrix.
   The coefficients are fitted by non-negative least squares on relative
   errors, so a 10 ms point counts as much as a 2 s point.

Big-O keeps the term that grows fastest, so the cost model gives O(p^3) for
fixed n, and O(n * p^2 + p^3) in general.

Usage (from the repository root, inside the reference environment):

    python src/benchmark/plot_dragon_scaling.py TIMINGS_TSV OUTPUT_PREFIX

Writes OUTPUT_PREFIX.png and OUTPUT_PREFIX.pdf and prints both fits.
"""

import sys

import matplotlib

matplotlib.use("Agg")  # draw to files only, no window
import matplotlib.pyplot as plt
import numpy
import pandas
from scipy.optimize import nnls

GRAY = "#888888"
DARK_GRAY = "#444444"


def fit_power_law(p, t):
    """Least-squares line through (log p, log t). Returns c and k."""
    k, log_c = numpy.polyfit(numpy.log(p), numpy.log(t), deg=1)
    return numpy.exp(log_c), k


def fit_cost_model(p, t):
    """Fit t = a + b p^2 + d p^3 with a, b, d >= 0 on relative errors.

    Dividing every row of the equation by the measured t turns
    "model / t should be 1" into an ordinary least-squares problem:
        (a * 1 + b * p^2 + d * p^3) / t  ~  1
    """
    p = p.astype(float)
    terms = numpy.column_stack([numpy.ones_like(p), p ** 2, p ** 3])
    coefficients, _ = nnls(terms / t[:, None], numpy.ones_like(t))
    return coefficients  # a, b, d


def cost_model(p, a, b, d):
    return a + b * p ** 2 + d * p ** 3


def scientific(value):
    """Format 5.23e-08 as 5.2·10⁻⁸ in matplotlib's math text."""
    exponent = int(numpy.floor(numpy.log10(value)))
    mantissa = value / 10 ** exponent
    return f"${mantissa:.1f}\\cdot10^{{{exponent}}}$"


def print_fit(name, p, t, predicted):
    errors = (t - predicted) / predicted
    print(f"\n{name}: largest relative error {numpy.abs(errors).max():.1%}, "
          f"root mean square {numpy.sqrt(numpy.mean(errors ** 2)):.1%}")
    for size, measured, model, error in zip(p, t, predicted, errors):
        print(f"  p = {size:5d}  measured {measured:8.4f} s  "
              f"fitted {model:8.4f} s  {error:+7.1%}")


def main():
    timings = pandas.read_table(sys.argv[1])
    output_prefix = sys.argv[2]

    # One point per data kind and size: the fastest of the repetitions.
    # Disturbances only ever add time: other programs, and at large p the
    # kernel freeing page cache and handing out fresh pages for GB-sized
    # arrays (the first repetition of a large size is always the slowest).
    # The minimum is therefore the best estimate of the algorithm's own cost.
    fastest = (timings.groupby(["data", "variables"])["total_seconds"]
               .min().reset_index().sort_values("variables"))
    p = fastest["variables"].to_numpy()
    t = fastest["total_seconds"].to_numpy()

    # Local exponent between neighbouring sizes: the slope on a log-log plot.
    # A single power law would keep it constant.
    real = fastest[fastest["data"] == "real"]
    synthetic = fastest[fastest["data"] == "synthetic"]
    print("Local exponent log(t2/t1) / log(p2/p1) between neighbouring sizes:")
    for kind in (real, synthetic):
        sizes = kind["variables"].to_numpy()
        seconds = kind["total_seconds"].to_numpy()
        slopes = numpy.diff(numpy.log(seconds)) / numpy.diff(numpy.log(sizes))
        print(f"  {kind['data'].iloc[0]:9s}", " ".join(f"{s:.2f}"
                                                         for s in slopes))

    c, k = fit_power_law(p, t)
    print_fit(f"Power law t = {c:.3g} * p^{k:.3f}", p, t, c * p ** k)

    a, b, d = fit_cost_model(p, t)
    print_fit(f"Cost model t = {a:.3g} + {b:.3g} * p^2 + {d:.3g} * p^3",
              p, t, cost_model(p, a, b, d))
    crossover = b / d  # where b p^2 = d p^3
    print(f"\nThe p^3 term exceeds the p^2 term from p = {crossover:.0f}.")

    draw_chart(real, synthetic, (a, b, d), timings, output_prefix)


def draw_chart(real, synthetic, coefficients, timings, output_prefix):
    """Log-log chart in a Tufte style: data first, no decoration."""
    a, b, d = coefficients
    samples = timings["samples"].iloc[0]
    threads = timings["blas_threads"].iloc[0]
    repetitions = timings["repetition"].max()

    plt.rcParams.update({
        "font.family": "serif",
        "mathtext.fontset": "dejavuserif",  # formulas in the same serif font
        "font.size": 9,
        "axes.edgecolor": GRAY,
        "xtick.color": DARK_GRAY,
        "ytick.color": DARK_GRAY,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    })
    figure, axes = plt.subplots(figsize=(6.4, 4.4))

    all_p = numpy.concatenate([real["variables"], synthetic["variables"]])
    all_t = numpy.concatenate([real["total_seconds"],
                               synthetic["total_seconds"]])
    p_min, p_max = all_p.min(), all_p.max()
    curve_p = numpy.geomspace(p_min, p_max, 300)

    # The two growing terms of the fitted model, faint and dotted. They show
    # why the curve bends: the p^2 term rules small p, the p^3 term large p.
    axes.plot(curve_p, b * curve_p ** 2, color=GRAY, linewidth=0.7,
              linestyle=(0, (1, 2)), zorder=1)
    axes.plot(curve_p, d * curve_p ** 3, color=GRAY, linewidth=0.7,
              linestyle=(0, (1, 2)), zorder=1)
    # The fitted model itself: a thin solid line behind the data.
    axes.plot(curve_p, cost_model(curve_p, a, b, d), color=DARK_GRAY,
              linewidth=1, zorder=2)
    # Measurements: real data as filled dots, synthetic data as open circles.
    axes.scatter(real["variables"], real["total_seconds"], s=16,
                 color="black", zorder=3)
    axes.scatter(synthetic["variables"], synthetic["total_seconds"], s=30,
                 facecolors="none", edgecolors="black", linewidths=0.8,
                 zorder=3)

    # Log-log axes: any power law is a straight line whose slope is its
    # exponent, so the bend of the data is visible at a glance.
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.minorticks_off()

    # Range frame: the axis lines span only the measured range, and the ticks
    # mark the end points and a few round values in between.
    x_ticks = [p_min] + [value for value in (1000, 2000, 5000)
                         if p_min * 1.3 < value < p_max / 1.3] + [p_max]
    axes.set_xticks(x_ticks)
    axes.set_xticklabels([f"{value:,}" for value in x_ticks])
    y_ticks = [all_t.min()] + [value for value in (0.1, 1, 10)
                               if all_t.min() * 2 < value < all_t.max() / 2]
    y_ticks += [all_t.max()]
    axes.set_yticks(y_ticks)
    axes.set_yticklabels([f"{value:.2g} s" for value in y_ticks])
    axes.spines["bottom"].set_bounds(p_min, p_max)
    axes.spines["left"].set_bounds(all_t.min(), all_t.max())
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    axes.set_xlim(p_min / 1.1, p_max * 1.1)
    axes.set_ylim(all_t.min() / 1.6, all_t.max() * 1.6)

    axes.set_xlabel(f"variables p (methylation + expression), "
                    f"n = {samples} samples")
    axes.set_ylabel("DRAGON fit runtime")

    # Direct labels instead of a legend, placed next to what they name.
    # The two terms are labelled at their right ends, where they have
    # separated; the data labels sit in the empty area above the curve.
    axes.annotate(f"p² term  {scientific(b)}·p²", xy=(p_max, b * p_max ** 2),
                  xytext=(6, 0), textcoords="offset points", va="center",
                  color=GRAY)
    axes.annotate(f"p³ term  {scientific(d)}·p³", xy=(p_max, d * p_max ** 3),
                  xytext=(6, 0), textcoords="offset points", va="center",
                  color=GRAY)
    axes.annotate(f"fit  {a:.4f} s + {scientific(b)}·p² + "
                  f"{scientific(d)}·p³",
                  xy=(p_max, cost_model(p_max, a, b, d)), xytext=(-12, 8),
                  textcoords="offset points", ha="right", color=DARK_GRAY)
    real_point = real.iloc[4]
    axes.annotate("real data", xy=(real_point["variables"],
                                   real_point["total_seconds"]),
                  xytext=(-10, 6), textcoords="offset points", ha="right")
    synthetic_point = synthetic.iloc[len(synthetic) // 2]
    axes.annotate("synthetic data, same shape",
                  xy=(synthetic_point["variables"],
                      synthetic_point["total_seconds"]),
                  xytext=(-10, 6), textcoords="offset points", ha="right")

    # The answer, large and in the upper left where the eye starts.
    axes.text(0.02, 0.97, "O(p³)", transform=axes.transAxes, fontsize=18,
              va="top")
    axes.text(0.02, 0.83, f"for fixed n; in general O(n·p² + p³)",
              transform=axes.transAxes, fontsize=8, va="top",
              color=DARK_GRAY)

    figure.text(0.99, 0.01, f"fastest of {repetitions} runs per point, "
                f"{threads} BLAS threads, Ryzen 5 3600", ha="right",
                fontsize=6.5, color=GRAY)

    figure.tight_layout()
    figure.savefig(f"{output_prefix}.png", dpi=200)
    figure.savefig(f"{output_prefix}.pdf")
    print(f"Wrote {output_prefix}.png and {output_prefix}.pdf")


if __name__ == "__main__":
    main()
