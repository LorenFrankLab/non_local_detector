"""Independent per-electrode host work on a thread pool."""

from __future__ import annotations

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import jax
from threadpoolctl import threadpool_limits


def _map_in_threads(
    function: Any, *iterables: Sequence[Any], max_workers: int | None = None
) -> list[Any]:
    """``list(map(function, *iterables))`` evaluated on a thread pool.

    For independent per-electrode NumPy work, which mostly runs outside the
    GIL, so the electrodes overlap. Results keep the input order. Each task
    runs under the caller's ``jax.default_device``, which is thread-local,
    so its JAX work goes where the caller's does.

    BLAS runs single-threaded meanwhile (restored afterwards), for two
    reasons. Concurrent calls share OpenBLAS's threads, and its float64
    results depend on how many threads a call gets, which would make the
    fit differ from run to run. And scikit-learn's k-means limits BLAS to one
    thread while it runs and then restores the limit it found, which
    concurrent fits would interleave, leaving the process limited.

    At most one thread per CPU the process may run on (and at most
    ``max_workers``): more only queue, and their working sets compete for
    the caches.

    scikit-learn's threadpoolctl controller, which it otherwise builds on
    first use (a thread's first k-means fit), is built before the threads
    start. On Linux, building it runs a Python callback while holding the
    dynamic loader's lock, which deadlocks with a thread that holds the GIL
    and waits for that lock (NumPy takes it to decide whether it may reuse a
    temporary array).
    """
    items = list(zip(*iterables, strict=True))
    n_cpus = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count() or 1
    )
    # Private, but scikit-learn has no public way to build the controller it
    # caches. Imported here so that its removal breaks only threaded fits,
    # not importing the package.
    from sklearn.utils.parallel import (  # type: ignore[import-untyped]
        _get_threadpool_controller,
    )

    _get_threadpool_controller()
    device = jax.config.jax_default_device  # type: ignore[attr-defined]  # config option registered dynamically by JAX

    def call(args: tuple[Any, ...]) -> Any:
        # None, JAX's default, leaves the device to the default backend.
        with jax.default_device(device):
            return function(*args)

    with (
        threadpool_limits(limits=1, user_api="blas"),
        ThreadPoolExecutor(
            max_workers=max(1, min(len(items), n_cpus, max_workers or n_cpus))
        ) as pool,
    ):
        return list(pool.map(call, items))
