import re
import threading
import warnings
from types import SimpleNamespace

import jax
import pytest
from record import recordings, stages

from non_local_detector import (
    Environment,
    NonLocalSortedSpikesDetector,
    checkpointed_inference,
    core,
)
from non_local_detector.exceptions import NumericalWarning
from non_local_detector.models import _em, _results, base

# Owners of the patched attributes: the detector's classes, the Environment
# and the modules whose functions the profiler wraps.
PATCHED_OWNERS = (
    *NonLocalSortedSpikesDetector.__mro__,
    Environment,
    base,
    core,
    checkpointed_inference,
    _em,
    _results,
)


@pytest.fixture(scope="module")
def session():
    recording = recordings.load("simulated_sorted", None)
    edges = recordings.time_edges(recording.position_time)
    heldout = recordings.heldout_rows(len(edges) - 1, 0)
    fit = recordings.fit_inputs(recording, edges, heldout)
    decode = recordings.decode_inputs(recording, edges, heldout)
    environment = recordings.environment_kwargs(recording, "track", None)
    return fit, decode, environment


@pytest.fixture(scope="module")
def profiled(session):
    """Fit, predict and one EM iteration, each under the profiler."""
    fit, decode, environment = session
    profiler = stages.StageProfiler(jax, True, None)
    detector_class = NonLocalSortedSpikesDetector
    originals = [dict(vars(owner)) for owner in PATCHED_OWNERS]
    with stages.instrumented(profiler, detector_class):
        n_patched = sum(
            vars(owner).get(name) is not value
            for owner, saved in zip(PATCHED_OWNERS, originals, strict=True)
            for name, value in saved.items()
        )
        model = detector_class(environments=Environment(**environment))
        model.fit(**fit)
        replaced_during_profiling = model._replaced_log_likelihood()
        model.predict(**decode)
        em_model = detector_class(environments=Environment(**environment))
        with warnings.catch_warnings():
            # One iteration cannot judge convergence, and says so.
            warnings.simplefilter("ignore", NumericalWarning)
            em_model.estimate_parameters(
                **fit,
                time_edges=recordings.time_edges(fit["position_time"]),
                max_iter=1,
                estimate_encoding_model=True,
            )
    unrestored = [
        f"{getattr(owner, '__name__', owner)}.{name}"
        for owner, saved in zip(PATCHED_OWNERS, originals, strict=True)
        for name, value in saved.items()
        if vars(owner).get(name) is not value
    ]
    paths = {re.sub(r"\[\d+\]", "", r["path"]) for r in profiler.records}
    return profiler, paths, replaced_during_profiling, (n_patched, unrestored)


def test_profiling_keeps_the_package_decode_path(profiled):
    # A wrapped compute_log_likelihood counts as a user's replacement, which
    # decoding calls through its public signature instead of the package's
    # prepared-context path, so the profiled run would measure other code.
    _, _, replaced, _ = profiled
    assert replaced is None


def test_profiling_restores_every_patched_attribute(profiled):
    _, _, _, (n_patched, unrestored) = profiled
    assert n_patched > 20  # the owners checked are the ones patched
    assert unrestored == []


def test_predict_steps_are_found(profiled):
    _, paths, _, _ = profiled
    assert {
        "fit/environments/fit_place_grid",
        "fit/encoding_fit",
        "predict/decode/filter_smoother/likelihood",
        "predict/decode/filter_smoother/filter",
        "predict/decode/filter_smoother/smoother",
    } <= paths
    assert any(p.startswith("predict/") and p.endswith("/results") for p in paths)


def test_em_steps_are_found(profiled):
    _, paths, _, _ = profiled
    assert {
        "estimate_parameters/fit/encoding_fit",
        "estimate_parameters/e_step/filter_smoother/likelihood",
        "estimate_parameters/e_step/filter_smoother/filter",
        "estimate_parameters/e_step/filter_smoother/smoother",
        "estimate_parameters/encoding_m_step",
        "estimate_parameters/discrete_m_step",
    } <= paths


def test_every_step_has_a_target_on_this_checkout(profiled):
    profiler, _, _, _ = profiled
    assert profiler.missing_steps == []


def test_step_totals_pool_iterations_and_include_children():
    records = [
        {"path": "fit", "seconds": 3.0, "compile_seconds": 0.5, "compiles": 1},
        {
            "path": "fit/encoding_fit",
            "seconds": 2.0,
            "compile_seconds": 1.0,
            "compiles": 2,
        },
        {
            "path": "estimate_parameters/e_step[1]",
            "seconds": 1.0,
            "compile_seconds": 0.25,
            "compiles": 1,
        },
        {
            "path": "estimate_parameters/e_step[2]",
            "seconds": 0.5,
            "compile_seconds": 0.0,
            "compiles": 0,
        },
        {
            "path": "estimate_parameters",
            "seconds": 2.0,
            "compile_seconds": 0.0,
            "compiles": 0,
        },
        {
            "path": "fit_place_grid",
            "seconds": 0.1,
            "compile_seconds": 0.0,
            "compiles": 0,
        },
    ]
    totals = {step["name"]: step for step in stages.step_totals(records)}
    assert totals["fit"] == {
        "name": "fit",
        "seconds": 3.0,
        "compile_seconds": 1.5,
        "compile_count": 3,
    }
    assert totals["estimate_parameters/e_step"]["seconds"] == 1.5
    assert totals["estimate_parameters"]["compile_seconds"] == 0.25
    assert totals["fit_place_grid"]["compile_count"] == 0
    assert list(totals) == sorted(totals)


def test_a_host_peak_reset_during_a_sample_is_not_undone(monkeypatch) -> None:
    """A phase's host peak must not inherit the previous phase's."""
    sampling, was_reset = threading.Event(), threading.Event()

    class Process:
        rss = 1000  # the previous phase

        def memory_info(self) -> SimpleNamespace:
            if threading.current_thread() is not threading.main_thread():
                sampling.set()
                was_reset.wait(0.2)
            return SimpleNamespace(rss=Process.rss)

    monkeypatch.setattr(stages.psutil, "Process", Process)
    host_peak = stages.HostPeak()
    assert sampling.wait(5)
    Process.rss = 10
    host_peak.reset()
    was_reset.set()
    host_peak.stop()
    assert host_peak.peak == 10
