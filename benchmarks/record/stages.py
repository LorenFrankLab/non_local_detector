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

import importlib
import logging
import re
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from functools import wraps
from types import ModuleType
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
        # A sample running while ``reset`` is called would write the old peak back.
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        while not self._stop.wait(0.02):
            with self._lock:
                self.peak = max(self.peak, self.process.memory_info().rss)

    def reset(self) -> None:
        """Start a new peak from the current resident set size."""
        with self._lock:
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
        self.missing_steps: list[str] = []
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
            Stage name. ``"e_step"`` (the detector's decode) is numbered
            ``e_step[k]`` inside ``estimate_parameters`` and is ``decode``
            elsewhere.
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
                if any(f["label"] == "estimate_parameters" for f in self.stack):
                    self.e_steps += 1
                    label = f"e_step[{self.e_steps}]"
                else:
                    label = "decode"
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


def _module(name: str) -> ModuleType | None:
    """Import a package module, or None where a checkout lacks it."""
    try:
        return importlib.import_module(name)
    except ImportError:
        return None


@contextmanager
def instrumented(profiler: StageProfiler, detector_class: type) -> Iterator[None]:
    """Patch the steps of ``detector_class`` and the package in place.

    Each target is a method (patched on the class in the detector's MRO
    that defines it) or a module function (patched in the module that looks
    it up), named by its step. A target missing on the measured checkout is
    added to ``profiler.missing_stages``, and a step none of whose targets
    exist to ``profiler.missing_steps``; its time stays in the enclosing
    step. A target whose attribute is a tuple wraps the first that exists.

    Parameters
    ----------
    profiler : StageProfiler
        Times every patched call.
    detector_class : type
        The detector class whose methods are patched.

    Yields
    ------
    None
        The originals are restored on exit.
    """
    package = "non_local_detector"
    base = _module(f"{package}.models.base")
    core = _module(f"{package}.core")
    checkpointed = _module(f"{package}.checkpointed_inference")
    environment_module = _module(f"{package}.environment")
    em = _module(f"{package}.models._em")
    results = _module(f"{package}.models._results")

    def defining_class(cls: type, attribute: str) -> type | None:
        return next(
            (owner for owner in cls.__mro__ if attribute in owner.__dict__), None
        )

    def owner_of(source: Any, attribute: str) -> Any:
        if source is None:
            return None
        owner = (
            defining_class(source, attribute) if isinstance(source, type) else source
        )
        return owner if owner is not None and attribute in vars(owner) else None

    environment_class = getattr(environment_module, "Environment", None)
    targets: list[tuple[Any, str | tuple[str, ...], str]] = [
        (detector_class, "estimate_parameters", "estimate_parameters"),
        (detector_class, "fit", "fit"),
        (detector_class, "predict", "predict"),
        (detector_class, "_fit_environments", "environments"),
        (detector_class, "initialize_environments", "environments"),  # older checkouts
        (environment_class, "fit_place_grid", "fit_place_grid"),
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
        # The rows the package's decode evaluates. Wrapping the public
        # compute_log_likelihood instead makes decoding treat it as a user's
        # replacement and call it through another path; older checkouts
        # without the row method decode through compute_log_likelihood.
        (
            detector_class,
            ("_log_likelihood_rows", "compute_log_likelihood"),
            "likelihood",
        ),
        (base, "chunked_filter_smoother", "filter_smoother"),
        (base, "chunked_filter_smoother_covariate_dependent", "filter_smoother"),
        (checkpointed, "checkpointed_forward_backward", "filter_smoother"),
        # The compiled forward and backward passes the chunked drivers call
        # per chunk (the checkpointed backward pass also replays forward
        # chunks).
        (core, "_filter_jit", "filter"),
        (core, "_filter_covariate_dependent_jit", "filter"),
        (checkpointed, "_forward_chunk", "filter"),
        (core, "_smoother_jit", "smoother"),
        (core, "_smoother_covariate_dependent_jit", "smoother"),
        (checkpointed, "_backward_chunk", "smoother"),
        (detector_class, "_refit_encoding_model", "encoding_m_step"),
        (detector_class, "_em_update_discrete_transitions", "discrete_m_step"),
        (base, "_estimate_discrete_transition", "discrete_m_step"),  # older checkouts
        (base, "_discrete_transition_statistics", "discrete_m_step"),  # older
        (base, "_discrete_transition_from_statistics", "discrete_m_step"),  # older
        (detector_class, "_em_transition_log_prior", "transition_log_prior"),
        (base, "_transition_log_prior", "transition_log_prior"),  # older checkouts
        (base, "convert_results_to_xarray", "results"),
        (em, "convert_results_to_xarray", "results"),
        (results, "create_masked_posterior", "masked_posterior"),
        (detector_class, "_convert_results_to_xarray", "results"),  # older checkouts
        (detector_class, "_create_masked_posterior", "masked_posterior"),  # older
    ]
    found: set[str] = set()
    saved = []
    try:
        for source, attributes, name in targets:
            candidates = (attributes,) if isinstance(attributes, str) else attributes
            owner, attribute = next(
                (
                    (owner_of(source, candidate), candidate)
                    for candidate in candidates
                    if owner_of(source, candidate) is not None
                ),
                (None, candidates[0]),
            )
            if owner is None:
                profiler.missing_stages.extend(candidates)
                continue
            found.add(name)
            original = vars(owner)[attribute]
            saved.append((owner, attribute, original))
            if isinstance(original, staticmethod):
                wrapped: Any = staticmethod(profiler.wrap(name, original.__func__))
            else:
                wrapped = profiler.wrap(name, original)
            setattr(owner, attribute, wrapped)
        profiler.missing_steps.extend(sorted({name for _, _, name in targets} - found))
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


def step_totals(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Seconds and compilations per step, iterations pooled.

    Parameters
    ----------
    records : list of dict
        ``StageProfiler.records`` (after ``relabel_m_step_fits``).

    Returns
    -------
    steps : list of dict
        One ``{name, seconds, compile_seconds, compile_count}`` per step path,
        sorted by name, with ``e_step[k]`` pooled as ``e_step``. ``seconds``
        and the compile figures include the step's nested steps, so
        ``compile_seconds`` is the part of ``seconds`` spent in XLA
        compilation (tracing and lowering are not included).
    """
    pooled = [(re.sub(r"\[\d+\]", "", record["path"]), record) for record in records]
    totals: dict[str, dict[str, Any]] = {}
    for path, record in pooled:
        entry = totals.setdefault(
            path,
            {"name": path, "seconds": 0.0, "compile_seconds": 0.0, "compile_count": 0},
        )
        entry["seconds"] += record["seconds"]
    for path, entry in totals.items():
        for inner, record in pooled:
            if inner == path or inner.startswith(path + "/"):
                entry["compile_seconds"] += record["compile_seconds"]
                entry["compile_count"] += record["compiles"]
    return [totals[path] for path in sorted(totals)]
