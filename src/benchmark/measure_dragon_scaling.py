"""Measure how the DRAGON fit's runtime grows with the number of variables.

The "fit" is the main DRAGON algorithm as used in `2.runDragon.py`:

1. `estimate_penalty_parameters_dragon`: choose one shrinkage value per layer.
2. `get_partial_correlation_dragon`: build the shrunken covariance matrix,
   check its condition number, invert it, and rescale it to partial
   correlations.

The p-value step is not timed. It is a separate significance test on top of
the fitted network.

The input size is varied by the number of variables p = p1 + p2. All 770
samples are kept, so n is fixed. The methylation/expression ratio stays the
same as in the full data.

Two kinds of input:

- real: a random subset of the real columns. At most 2868 variables exist.
- synthetic: independent standard-normal values with the same n. The fit only
  does matrix arithmetic whose cost depends on the matrix shapes, not on the
  values, so synthetic data can extend the size range beyond the real data.
  Measuring a few sizes with both kinds checks that assumption.

Usage (from the repository root, inside the reference environment):

    python src/benchmark/measure_dragon_scaling.py OUTPUT_TSV \
        --real 358 507 ... --synthetic 2028 2868 4056 ...

Without `--real`, seven real sizes are spaced evenly on a log scale between one
eighth of the full variable count and the full count.
"""

import argparse
import os
import socket
from time import perf_counter

import numpy
import pandas
from netZooPy.dragon import (
    estimate_penalty_parameters_dragon,
    get_partial_correlation_dragon,
)

EXPRESSION_FILE = "data/interim/gene_expression_processed.tsv"
METHYLATION_FILE = "data/interim/methylation_processed_npn.tsv"

REPETITIONS = 5  # timings per size; the plot uses the fastest
DEFAULT_SIZE_COUNT = 7
RANDOM_SEED = 1


def load_layers():
    """Return the methylation and expression layers for the shared samples."""
    expression = pandas.read_table(EXPRESSION_FILE, index_col=0)
    methylation = pandas.read_table(METHYLATION_FILE, index_col=0)

    # Same join as 2.runDragon.py: keep samples present in both layers.
    all_data = pandas.merge(expression, methylation, on="TCGA_barcode",
                            how="inner", validate="one_to_one")
    methylation_layer = all_data.filter(regex="methylation")
    expression_layer = all_data.filter(regex="expr")
    return methylation_layer, expression_layer


def default_sizes(total_variables):
    """Seven sizes from total/8 to total, evenly spaced on a log scale."""
    sizes = numpy.geomspace(total_variables / 8, total_variables,
                            DEFAULT_SIZE_COUNT)
    return [int(round(size)) for size in sizes]


def split_size(size, methylation_share):
    """Split `size` variables between the layers like the real data."""
    p1 = int(round(size * methylation_share))
    return p1, size - p1


def real_input(methylation, expression, size, random_state):
    """Pick `size` real columns in total, split between the two layers."""
    methylation_share = methylation.shape[1] / (methylation.shape[1] +
                                                expression.shape[1])
    p1, p2 = split_size(size, methylation_share)
    methylation_columns = random_state.choice(methylation.columns, p1,
                                              replace=False)
    expression_columns = random_state.choice(expression.columns, p2,
                                             replace=False)
    return methylation[methylation_columns], expression[expression_columns]


def synthetic_input(samples, size, methylation_share, random_state):
    """Standard-normal layers with the given shape."""
    p1, p2 = split_size(size, methylation_share)
    methylation = pandas.DataFrame(random_state.standard_normal((samples, p1)))
    expression = pandas.DataFrame(random_state.standard_normal((samples, p2)))
    return methylation, expression


def time_fit(methylation, expression):
    """Run the DRAGON fit once and return the seconds spent in each step."""
    started = perf_counter()
    lambdas, _ = estimate_penalty_parameters_dragon(methylation, expression)
    penalty_done = perf_counter()
    get_partial_correlation_dragon(methylation, expression, lambdas)
    finished = perf_counter()
    return penalty_done - started, finished - penalty_done


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output_file")
    parser.add_argument("--real", type=int, nargs="*", default=None,
                        help="sizes measured on subsets of the real data")
    parser.add_argument("--synthetic", type=int, nargs="*", default=[],
                        help="sizes measured on standard-normal data")
    arguments = parser.parse_args()

    methylation, expression = load_layers()
    total_variables = methylation.shape[1] + expression.shape[1]
    samples = methylation.shape[0]
    methylation_share = methylation.shape[1] / total_variables

    real_sizes = arguments.real
    if real_sizes is None:
        real_sizes = default_sizes(total_variables)
    if real_sizes and max(real_sizes) > total_variables:
        raise SystemExit(f"Real sizes must not exceed {total_variables}.")
    runs = ([("real", size) for size in real_sizes] +
            [("synthetic", size) for size in arguments.synthetic])

    print(f"{samples} samples, {total_variables} real variables available",
          flush=True)
    print(f"Runs: {runs}, {REPETITIONS} repetitions each", flush=True)

    # The first call pays one-time costs (lazy imports, BLAS thread start-up).
    # Run a small fit first so that these costs do not land in a measurement.
    time_fit(*real_input(methylation, expression, 200,
                         numpy.random.RandomState(0)))

    # The repetition loop is outside the size loop. If the machine gets slower
    # or faster during the run, every size is affected alike, instead of one
    # size collecting all slow measurements.
    random_state = numpy.random.RandomState(RANDOM_SEED)
    rows = []
    for repetition in range(1, REPETITIONS + 1):
        for data_kind, size in runs:
            if data_kind == "real":
                layers = real_input(methylation, expression, size,
                                    random_state)
            else:
                layers = synthetic_input(samples, size, methylation_share,
                                         random_state)
            penalty_seconds, correlation_seconds = time_fit(*layers)
            total_seconds = penalty_seconds + correlation_seconds
            print(f"repetition {repetition}, {data_kind:9s} p = {size:5d}: "
                  f"{total_seconds:8.3f} s", flush=True)
            rows.append({
                "data": data_kind,
                "variables": size,
                "methylation_variables": layers[0].shape[1],
                "expression_variables": layers[1].shape[1],
                "samples": samples,
                "repetition": repetition,
                "penalty_seconds": penalty_seconds,
                "partial_correlation_seconds": correlation_seconds,
                "total_seconds": total_seconds,
                "host": socket.gethostname(),
                "blas_threads": os.environ.get("OPENBLAS_NUM_THREADS", ""),
            })

    pandas.DataFrame(rows).to_csv(arguments.output_file, sep="\t",
                                  index=False)
    print(f"Wrote {len(rows)} timings to {arguments.output_file}", flush=True)


if __name__ == "__main__":
    main()
