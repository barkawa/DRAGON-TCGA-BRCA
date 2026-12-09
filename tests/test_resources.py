"""Tests of the thread-limit helpers (they only read lscpu, no network)."""

import os

from dragon_brca import resources


def test_physical_core_count_is_plausible():
    cores = resources.physical_core_count()
    # Never more physical cores than logical CPUs.
    assert 1 <= cores <= os.cpu_count()


def test_set_thread_limits_sets_all_variables(monkeypatch):
    for variable in resources.THREAD_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    threads = resources.set_thread_limits()
    for variable in resources.THREAD_VARIABLES:
        assert os.environ[variable] == str(threads)

    import pyarrow

    assert pyarrow.cpu_count() == threads
