"""Independent per-electrode host work on a thread pool."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import jax
from threadpoolctl import threadpool_limits


def _threadpool_controller() -> Any:
    """Return the threadpoolctl controller scikit-learn caches, built if needed.

    On a pool's threads, limit k-means's OpenMP threads through it:
    ``threadpool_limits`` would build a new controller, which can deadlock
    there (see ``_mapped_in_threads``).
    """
    # Private, but scikit-learn has no public way to reach it. Imported here so
    # that its removal breaks only the fits that use it, not importing the
    # package.
    from sklearn.utils.parallel import (  # type: ignore[import-untyped]
        _get_threadpool_controller,
    )

    return _get_threadpool_controller()


@contextmanager
def _mapped_in_threads(
    function: Any, *iterables: Sequence[Any], max_workers: int | None = None
) -> Iterator[Iterator[Any]]:
    """``map(function, *iterables)`` evaluated on a thread pool.

    Gives an iterator over the results, in the input order, each available as
    soon as its task ends, so the caller can use the first ones while the pool
    works on the others. Leaving the context, also by an exception, drops the
    tasks that have not started and waits for those that have: a running
    thread cannot be stopped, so an interrupted fit returns only when its
    running tasks end, or at a second interrupt.

    For independent per-electrode NumPy work, which mostly runs outside the
    GIL, so the electrodes overlap. Each task runs under the caller's
    ``jax.default_device``, which is thread-local, so its JAX work goes where
    the caller's does; a 64-bit mode set for the calling thread only does not
    reach it. If the caller uses an accelerator inside the context, the tasks
    must not: on a GPU, device work from two threads can fail (see
    ``_accelerator_turn`` in ``clusterless_mark_glm.py``).

    BLAS runs single-threaded inside the context, for the caller too, and is
    restored afterwards. There are two reasons. Concurrent calls share
    OpenBLAS's threads, and its float64 results depend on how many threads a
    call gets, which would make the fit differ from run to run. And
    scikit-learn's k-means limits BLAS to one thread while it runs and then
    restores the limit it found, which concurrent fits would interleave,
    leaving the process limited.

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
    _threadpool_controller()
    device = jax.config.jax_default_device  # type: ignore[attr-defined]  # config option registered dynamically by JAX

    def call(args: tuple[Any, ...]) -> Any:
        # None, JAX's default, leaves the device to the default backend.
        with jax.default_device(device):
            return function(*args)

    with threadpool_limits(limits=1, user_api="blas") as blas_limit:
        pool = ThreadPoolExecutor(
            max_workers=max(1, min(len(items), n_cpus, max_workers or n_cpus))
        )

        def restore_blas_after_running_tasks() -> None:
            pool.shutdown()
            blas_limit.restore_original_limits()

        try:
            yield pool.map(call, items)
        finally:
            try:
                pool.shutdown(cancel_futures=True)
            except BaseException:
                # Interrupted while waiting. A k-means still running will put
                # back the one-thread limit it found, after the caller's exit
                # from the limit, so restore BLAS once more when all have ended.
                threading.Thread(target=restore_blas_after_running_tasks).start()
                raise


def _map_in_threads(
    function: Any, *iterables: Sequence[Any], max_workers: int | None = None
) -> list[Any]:
    """``list(map(function, *iterables))`` evaluated by ``_mapped_in_threads``."""
    with _mapped_in_threads(function, *iterables, max_workers=max_workers) as results:
        return list(results)
