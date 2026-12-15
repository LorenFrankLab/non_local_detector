"""Time a detector's internal steps by wrapping them in place.

The step profiler shared by ``benchmarks/profile_em.py`` and the benchmark
record's case runner. ``instrumented`` patches the detector's methods and the
package's module functions that make up fitting, EM and decoding;
``StageProfiler`` times each call, nested as the calls run, synchronizing the
device at every step boundary, and attributes XLA compilations (read from
JAX's compile log, see ``attributing_compiles``) to the innermost step running
when they happen. Synchronizing at step boundaries removes asynchronous
overlap, so instrumented totals run slightly longer than uninstrumented ones.
"""

import logging
import re
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import wraps
from typing import Any

import psutil

COMPILE_MESSAGE = re.compile(r"Finished XLA compilation of (\S+) in ([0-9.e-]+) sec")
# The loggers JAX writes its compile messages to (``jax_log_compiles``).
COMPILE_LOGGERS = (
    "jax._src.dispatch",
    "jax._src.interpreters.pxla",
    "jax._src.compiler",
)


def sync(value: Any = None) -> None:
    """Wait for ``value``'s arrays, then for the device queue.

    Stage outputs can be NumPy, JAX arrays, or detector state updated in
    place, so a trivial computation queued after the stage also waits for work
    the stage dispatched but did not return.

    Parameters
    ----------
    value : Any, optional
        A pytree whose JAX arrays are waited for, by default None.
    """
    import jax
    import jax.numpy as jnp

    for leaf in jax.tree_util.tree_leaves(value):
        if isinstance(leaf, jax.Array):
            leaf.block_until_ready()
    (jnp.zeros(()) + 1).block_until_ready()


class DevicePeak:
    """Device ``bytes_in_use`` and ``peak_bytes_in_use`` (None on CPU)."""

    def __init__(self, jax: Any) -> None:
        self.device = jax.local_devices()[0]

    def stats(self) -> tuple[int | None, int | None]:
        """Return ``(bytes_in_use, peak_bytes_in_use)``; None where unreported."""
        stats = self.device.memory_stats() or {}
        return stats.get("bytes_in_use"), stats.get("peak_bytes_in_use")


class HostPeak:
    """Peak resident set size, sampled every 20 ms in a daemon thread."""

    def __init__(self) -> None:
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        while not self._stop.wait(0.02):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def reset(self) -> None:
        """Start a new peak from the current resident set size."""
        self.peak = self.process.memory_info().rss

    def stop(self) -> None:
        """Stop sampling."""
        self._stop.set()
        self._thread.join()


class StageProfiler(logging.Handler):
    """Times nested stages; also a log handler that attributes XLA compiles."""

    def __init__(self, jax: Any, synchronize: bool, host_peak: HostPeak | None) -> None:
        super().__init__(level=logging.DEBUG)
        self.jax = jax
        self.synchronize = synchronize
        self.host_peak = host_peak
        self.device = DevicePeak(jax)
        self.records: list[dict[str, Any]] = []
        self.missing_stages: list[str] = []
        self.stack: list[dict[str, Any]] = []
        self.e_steps = 0

    def emit(self, record: logging.LogRecord) -> None:
        """Add a logged XLA compilation to the innermost running stage."""
        match = COMPILE_MESSAGE.search(record.getMessage())
        if match and self.stack:
            frame = self.stack[-1]
            frame["compiles"] += 1
            frame["compile_seconds"] += float(match.group(2))
            frame["compiled"][match.group(1)] += 1

    def wrap(self, name: str, function: Callable[..., Any]) -> Callable[..., Any]:
        """Return ``function`` timed as the stage ``name``.

        Parameters
        ----------
        name : str
            Stage name; ``"e_step"`` calls are numbered ``e_step[k]``.
        function : callable
            The function or method to time.

        Returns
        -------
        timed : callable
            Calls ``function`` and records one stage record per call.
        """

        @wraps(function)
        def timed(*args: Any, **kwargs: Any) -> Any:
            label = name
            if name == "e_step":
                self.e_steps += 1
                label = f"e_step[{self.e_steps}]"
            if self.synchronize:
                sync()
            frame: dict[str, Any] = {
                "path": "/".join([f["label"] for f in self.stack] + [label]),
                "label": label,
                "children": 0.0,
                "compiles": 0,
                "compile_seconds": 0.0,
                "compiled": defaultdict(int),
                "device_peak_before": self.device.stats()[1],
                "host_peak_before": self.host_peak.peak if self.host_peak else None,
            }
            self.stack.append(frame)
            start = time.perf_counter()
            try:
                with self.jax.profiler.TraceAnnotation(label):
                    result = function(*args, **kwargs)
                    if self.synchronize:
                        sync(result)
            finally:
                seconds = time.perf_counter() - start
                self.stack.pop()
                if self.stack:
                    self.stack[-1]["children"] += seconds
                in_use, peak = self.device.stats()
                self.records.append(
                    {
                        "path": frame["path"],
                        "seconds": seconds,
                        "exclusive_seconds": seconds - frame["children"],
                        "compiles": frame["compiles"],
                        "compile_seconds": frame["compile_seconds"],
                        "compiled": dict(frame["compiled"]),
                        "device_bytes_in_use_after": in_use,
                        "device_peak_raised_bytes": (
                            None
                            if peak is None
                            else peak - (frame["device_peak_before"] or 0)
                        ),
                        "host_peak_raised_bytes": (
                            None
                            if self.host_peak is None
                            else self.host_peak.peak - frame["host_peak_before"]
                        ),
                    }
                )
            return result

        return timed

    def summary(self) -> dict[str, dict[str, Any]]:
        """Totals per stage path, with ``e_step[k]`` also pooled as ``e_step[*]``."""
        totals: dict[str, dict[str, Any]] = {}
        for record in self.records:
            for path in {record["path"], re.sub(r"\[\d+\]", "[*]", record["path"])}:
                entry = totals.setdefault(
                    path,
                    {
                        "calls": 0,
                        "seconds": 0.0,
                        "exclusive_seconds": 0.0,
                        "compiles": 0,
                        "compile_seconds": 0.0,
                    },
                )
                entry["calls"] += 1
                for key in ("seconds", "exclusive_seconds", "compile_seconds"):
                    entry[key] += record[key]
                entry["compiles"] += record["compiles"]
        return dict(sorted(totals.items()))


@contextmanager
def attributing_compiles(profiler: StageProfiler) -> Iterator[None]:
    """Send JAX's compile log to ``profiler`` instead of the root logger.

    JAX writes the messages only while ``jax_log_compiles`` is on; the caller
    turns it on.

    Parameters
    ----------
    profiler : StageProfiler
        Receives each compile message while the context is open.

    Yields
    ------
    None
    """
    with ExitStack() as stack:
        for logger in (logging.getLogger(name) for name in COMPILE_LOGGERS):
            logger.addHandler(profiler)
            stack.callback(setattr, logger, "propagate", logger.propagate)
            stack.callback(logger.setLevel, logger.level)
            logger.setLevel(logging.DEBUG)
            logger.propagate = False
            stack.callback(logger.removeHandler, profiler)
        yield


@contextmanager
def instrumented(profiler: StageProfiler, detector_class: type) -> Iterator[None]:
    """Patch the EM stages of ``detector_class`` and ``models.base`` in place.

    Parameters
    ----------
    profiler : StageProfiler
        Times every patched call.
    detector_class : type
        The detector class whose methods are patched (on the class that
        defines each one).

    Yields
    ------
    None
        The originals are restored on exit.
    """
    import non_local_detector.checkpointed_inference as checkpointed
    import non_local_detector.environment as environment_module
    import non_local_detector.models.base as base

    def defining_class(cls: type, attribute: str) -> type | None:
        return next(
            (owner for owner in cls.__mro__ if attribute in owner.__dict__), None
        )

    targets = [
        (detector_class, "estimate_parameters", "estimate_parameters"),
        (detector_class, "fit", "fit"),
        (detector_class, "_fit_environments", "environments"),
        (detector_class, "initialize_environments", "environments"),  # older checkouts
        (environment_module.Environment, "fit_place_grid", "fit_place_grid"),
        (base, "state_layout", "state_index"),
        (detector_class, "_initialize_state_index", "state_index"),  # older checkouts
        (
            detector_class,
            "_initialize_discrete_state_transition",
            "discrete_transition",
        ),
        (base, "continuous_state_transitions", "continuous_transition"),
        (  # older checkouts
            detector_class,
            "_initialize_continuous_state_transition",
            "continuous_transition",
        ),
        (detector_class, "fit_encoding_model", "encoding_fit"),
        (detector_class, "_predict", "e_step"),
        (detector_class, "_checkpointed_e_step", "e_step"),
        (detector_class, "compute_log_likelihood", "likelihood"),
        (base, "chunked_filter_smoother", "filter_smoother"),
        (base, "chunked_filter_smoother_covariate_dependent", "filter_smoother"),
        (base, "_estimate_discrete_transition", "discrete_m_step"),  # older checkouts
        (base, "_discrete_transition_statistics", "discrete_m_step"),
        (base, "_discrete_transition_from_statistics", "discrete_m_step"),
        (base, "_transition_log_prior", "transition_log_prior"),
        (checkpointed, "checkpointed_forward_backward", "filter_smoother"),
        (detector_class, "_convert_results_to_xarray", "results"),
        (detector_class, "_create_masked_posterior", "masked_posterior"),
    ]
    saved = []
    try:
        for source, attribute, name in targets:
            # Methods are patched on the class that defines them, which the
            # detector inherits from; module functions where EM looks them up.
            owner = (
                defining_class(source, attribute)
                if isinstance(source, type)
                else source
            )
            if owner is None or attribute not in owner.__dict__:
                profiler.missing_stages.append(attribute)  # older checkouts
                continue
            original = owner.__dict__[attribute]
            saved.append((owner, attribute, original))
            if isinstance(original, staticmethod):
                wrapped: Any = staticmethod(profiler.wrap(name, original.__func__))
            else:
                wrapped = profiler.wrap(name, original)
            setattr(owner, attribute, wrapped)
        yield
    finally:
        for owner, attribute, original in reversed(saved):
            setattr(owner, attribute, original)


def relabel_m_step_fits(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Name encoding fits by caller: the internal fit or EM's M-step.

    Parameters
    ----------
    records : list of dict
        ``StageProfiler.records``, relabeled in place.

    Returns
    -------
    records : list of dict
        The same list.
    """
    for record in records:
        parts = record["path"].split("/")
        if parts[-1] == "encoding_fit" and "fit" not in parts[:-1]:
            parts[-1] = "encoding_m_step"
            record["path"] = "/".join(parts)
    return records
