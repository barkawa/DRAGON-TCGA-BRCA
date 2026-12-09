"""Thread limits for numerical libraries, one thread per physical core.

Hyper-threads share a core's floating-point units, so BLAS-heavy code gains
little from them and can even slow down. We therefore count physical cores,
not logical CPUs.

The BLAS/OpenMP libraries read their thread counts from environment variables
once, when they are loaded. ``set_thread_limits()`` must therefore run before
NumPy, SciPy, Polars or PyArrow are imported anywhere in the process:

    from dragon_brca.resources import set_thread_limits
    set_thread_limits()
    import numpy as np   # now limited
"""

import os
import subprocess

# Environment variables read by the libraries we use.
THREAD_VARIABLES = [
    "OPENBLAS_NUM_THREADS",  # OpenBLAS (the BLAS behind NumPy/SciPy wheels)
    "OMP_NUM_THREADS",  # OpenMP, used by many libraries including torch
    "MKL_NUM_THREADS",  # Intel MKL, in case a library uses it
    "NUMEXPR_NUM_THREADS",  # numexpr
    "POLARS_MAX_THREADS",  # Polars' thread pool
]


def physical_core_count() -> int:
    """Number of physical cores, counted with ``lscpu --parse=Core,Socket``.

    lscpu prints one line per logical CPU with its core and socket number.
    Two hyper-threads of one core print the same pair, so the number of
    distinct (core, socket) pairs is the number of physical cores.
    Comment lines start with '#'.
    """
    output = subprocess.run(
        ["lscpu", "--parse=Core,Socket"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    pairs = {line for line in output.splitlines() if not line.startswith("#")}
    return len(pairs)


def set_thread_limits() -> int:
    """Limit all numerical libraries to one thread per physical core.

    Sets the environment variables in ``THREAD_VARIABLES`` and PyArrow's CPU
    thread pool. Returns the thread count.
    """
    threads = physical_core_count()
    for variable in THREAD_VARIABLES:
        os.environ[variable] = str(threads)

    # Imported only here: importing pyarrow also loads NumPy, and that must
    # happen after the environment variables above are set.
    import pyarrow

    pyarrow.set_cpu_count(threads)
    return threads
