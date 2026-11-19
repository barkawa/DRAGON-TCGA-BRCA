# Resource limits shared by every pipeline stage.
# Source this file from a run script; do not execute it directly.
#
# Target machine: 2 physical cores (4 hardware threads) and 8 GB RAM.

# --- Threads -----------------------------------------------------------------
# Numerical libraries get one thread per physical core. The two extra hardware
# threads share the same floating-point units, so a third or fourth BLAS thread
# adds contention instead of speed and leaves no headroom for the desktop.
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export VECLIB_MAXIMUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export R_DATATABLE_NUM_THREADS=2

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
