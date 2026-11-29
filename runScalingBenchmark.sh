#!/bin/bash
# Measure DRAGON fit runtime for several input sizes (number of variables),
# then fit a curve and draw the chart.
#
# Sizes grow by a factor of 2^(1/4) ≈ 1.19 per step. Real data reach at most
# 2868 variables. Synthetic standard-normal data extend the range; 2028 to 2868
# are measured with both kinds as a cross-check.
#
# Memory: peak RSS grows like p² (measured 1.3 GB at p = 5736, about five
# p x p matrices at once). The default sizes reach p = 11472 (about 5.2 GB RSS),
# so they need a raised cap and a machine with enough free RAM, i.e. archpc:
#     DRAGON_MAX_VMEM_MB=8192 ./runScalingBenchmark.sh
# With the default 2048 MiB cap, p = 4056 is the largest size that fits.
# Pass "--real ... --synthetic ..." to override the sizes.
set -euo pipefail
cd "$(dirname "$0")"
source src/environments/resources.sh

output_dir=reports/complexity
mkdir -p "$output_dir"
if (( $# == 0 )); then
  set -- --real 358 426 507 603 717 853 1014 1206 1434 1706 2028 2412 2868 \
         --synthetic 2028 2412 2868 3411 4056 4823 5736 6821 8112 9647 11472
fi

echo "[DRAGON] scaling benchmark with $OPENBLAS_NUM_THREADS BLAS threads"
python src/benchmark/measure_dragon_scaling.py \
  "$output_dir/dragon_scaling_timings.tsv" "$@"
python src/benchmark/plot_dragon_scaling.py \
  "$output_dir/dragon_scaling_timings.tsv" "$output_dir/dragon_scaling"
