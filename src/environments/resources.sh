# Resource limits shared by every pipeline stage.
# Source this file from a run script; do not execute it directly.
#
# Memory limits target the smallest machine: 2 physical cores and 8 GB RAM.

# --- Threads -----------------------------------------------------------------
# Numerical libraries get one thread per physical core of the machine the run
# happens on (2 on the laptop, 6 on archpc). Hyperthreads share the same
# floating-point units, so extra BLAS threads beyond the core count add
# contention instead of speed and leave no headroom for the desktop.
#
# `lscpu --parse=Core,Socket` prints one line per hardware thread with its core
# and socket number. Two hyperthreads of one core print the same pair, so the
# number of unique pairs is the number of physical cores.
physical_cores=$(lscpu --parse=Core,Socket | grep --invert-match '^#' |
  sort --unique | wc --lines)

export OPENBLAS_NUM_THREADS=$physical_cores
export OMP_NUM_THREADS=$physical_cores
export MKL_NUM_THREADS=$physical_cores
export VECLIB_MAXIMUM_THREADS=$physical_cores
export NUMEXPR_NUM_THREADS=$physical_cores
export R_DATATABLE_NUM_THREADS=$physical_cores

# --- Memory ------------------------------------------------------------------
# Measured peaks (reports/reproduction/status.md): preprocessing 423 MiB RSS,
# DRAGON fit 729 MiB RSS.
#
# 1. Start check: stop early if the machine is already short on memory.
#    1024 MiB covers the largest measured peak plus a small margin.
# 2. Per-process cap: limit virtual address space so a runaway step fails
#    instead of pushing the whole machine into swap. Virtual size is larger
#    than RSS (thread stacks, allocator arenas, BLAS buffers), so the cap is
#    well above the measured peak. Override with DRAGON_MAX_VMEM_MB if a step
#    legitimately needs more. A limit failure stops the run; do not retry
#    automatically with a higher limit.
min_available_mb=1024
max_vmem_mb=${DRAGON_MAX_VMEM_MB:-2048}

if ! [[ "$max_vmem_mb" =~ ^[1-9][0-9]*$ ]]; then
  echo "Invalid DRAGON_MAX_VMEM_MB: $max_vmem_mb"
  exit 1
fi

available_kb=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
if (( available_kb < min_available_mb * 1024 )); then
  echo "Stopping: only $((available_kb / 1024)) MiB available, need ${min_available_mb} MiB."
  exit 1
fi

ulimit -v "$((max_vmem_mb * 1024))"
