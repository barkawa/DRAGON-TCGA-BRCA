"""Thread limits for numerical libraries, one thread per physical core.

Hyper-threads share a core's floating-point units. Running more than one
thread per core can slow down BLAS-heavy code.

Numerical libraries read their thread settings when they load. Call
``set_thread_limits()`` before importing NumPy, SciPy, Polars, or PyArrow
anywhere in the process::

    from dragon_brca.resources import set_thread_limits
    set_thread_limits()
    import numpy as np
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

    Each logical CPU has a line with its core and socket numbers.
    Hyper-threads on the same core share that pair. Lines beginning with
    ``#`` are comments.
    """
    output = subprocess.run(
        ["lscpu", "--parse=Core,Socket"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    core_socket_pairs = {line for line in output.splitlines() if not line.startswith("#")}
    return len(core_socket_pairs)


def set_thread_limits() -> int:
    """Limit all numerical libraries to one thread per physical core.

    Set the environment variables in ``THREAD_VARIABLES`` and size PyArrow's
    CPU thread pool. Return the thread count.
    """
    threads = physical_core_count()
    for variable in THREAD_VARIABLES:
        os.environ[variable] = str(threads)

    # PyArrow also loads NumPy, so import it after setting the environment.
    import pyarrow

    pyarrow.set_cpu_count(threads)
    return threads
