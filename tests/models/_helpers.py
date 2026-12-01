"""Helpers shared by detector-level tests.

``_snapshot`` / ``_assert_unchanged`` check that a failed call leaves a fitted
detector and its environments untouched. ``_decoder`` builds a small one-state
decoder for any registered likelihood algorithm, listed in ``ALGORITHMS``.
``toy_recording`` and ``toy_sorted_decoder`` are a tiny sorted recording and
decoder for input-checking tests. ``make_two_arm_track`` builds a fitted
environment with two disconnected arms.
``type_violations`` checks an encoding model's values against its declared types.
``record_refit_weights`` records the weights of each EM encoding refit.
``call_entry_point`` decodes through each of the ``ENTRY_POINTS`` that check a
saved model; ``forbid_likelihood_and_hmm_work`` fails a test that reaches the
likelihood backend or the filter-smoother.
"""

import types
import typing
from dataclasses import replace

import networkx as nx
import numpy as np
import pytest

from non_local_detector import (
    ClusterlessDecoder,
    Environment,
    SortedSpikesDecoder,
    Uniform,
)
from non_local_detector.likelihoods import (
    _CLUSTERLESS_ALGORITHMS,
    _SORTED_SPIKES_ALGORITHMS,
)
from non_local_detector.models import base
from non_local_detector.simulate import clusterless_simulation, sorted_spikes_simulation

# Every registered likelihood algorithm, so a new backend is covered without
# editing this list.
ALGORITHMS = sorted(_SORTED_SPIKES_ALGORITHMS) + sorted(_CLUSTERLESS_ALGORITHMS)

# Sample rates of the simulated recordings in ``tests/models/conftest.py``
# (``sorted_sim`` and ``clusterless_sim``). A detector decoding one bin per
# sample (``time_edges_from_centers(time)``) is constructed at this rate.
SORTED_SIM_RATE = sorted_spikes_simulation.SAMPLING_FREQUENCY
CLUSTERLESS_SIM_RATE = clusterless_simulation.SAMPLING_FREQUENCY

# Samples in ``toy_recording``.
TOY_N_TIME = 100


def toy_recording():
    """One sorted unit, sampled every 2 ms while moving within (42, 58).

    Returns ``(time, position, spike_times)``, of shapes ``(TOY_N_TIME,)``,
    ``(TOY_N_TIME, 1)`` and a one-element list of spike times.
    """
    time = np.arange(TOY_N_TIME) * 0.002
    position = (50 + 8 * np.sin(time * 40))[:, None]
    spike_times = [np.array([0.021, 0.067, 0.121, 0.167])]
    return time, position, spike_times


def toy_sorted_decoder():
    """An unfitted sorted-spikes KDE decoder on 5-unit bins over (40, 60)."""
    return SortedSpikesDecoder(
        environments=Environment(place_bin_size=5, position_range=((40, 60),)),
        infer_track_interior=False,
        sorted_spikes_algorithm="sorted_spikes_kde",
        sorted_spikes_algorithm_params={"disable_progress_bar": True},
    )


def _snapshot(detector):
    """Attribute identities of the detector and of each of its environments."""
    return (
        dict(vars(detector)),
        [
            (env, dict(vars(env)))
            for env in (*detector.environments, *getattr(detector, "environments_", ()))
        ],
    )


def _assert_unchanged(detector, snapshot):
    """Assert every attribute is the same object as in ``snapshot``."""
    detector_state, environment_states = snapshot
    assert vars(detector).keys() == detector_state.keys()
    for name, value in detector_state.items():
        assert vars(detector)[name] is value, name
    for env, env_state in environment_states:
        assert vars(env).keys() == env_state.keys()
        for name, value in env_state.items():
            assert vars(env)[name] is value, (env.environment_name, name)


def _decoder(algorithm, *, calibration=False, sampling_frequency=500.0):
    """An unfitted one-state decoder with a Uniform transition.

    Parameters
    ----------
    algorithm : str
        A key of ``_SORTED_SPIKES_ALGORITHMS`` or ``_CLUSTERLESS_ALGORITHMS``.
    calibration : bool, optional
        If True, use 1-unit bins on ``(-1.5, 1.5)``; otherwise 5-unit bins on
        ``(40, 60)``.
    sampling_frequency : float, optional
        Decode bins per second, which the decode ``time_edges`` must match;
        by default 500 (2 ms bins).
    """
    environment = Environment(
        place_bin_size=1 if calibration else 5,
        position_range=((-1.5, 1.5),) if calibration else ((40, 60),),
    )
    options = {
        "environments": environment,
        "continuous_transition_types": [[Uniform()]],
        "infer_track_interior": False,
        "sampling_frequency": sampling_frequency,
    }
    params = {"disable_progress_bar": True}
    if algorithm == "sorted_spikes_glm" and calibration:
        # Natural cubic knots must fit this small spatial domain.
        params["emission_knot_spacing"] = 1.0
    if algorithm == "sorted_spikes_mrf":
        params["penalty"] = 1.0
    if algorithm == "clusterless_gmm":
        params.update(
            gmm_components_occupancy=1,
            gmm_components_joint=1,
        )
    if algorithm == "clusterless_probe_mixture":
        params.update(
            n_em_iterations=2,
            em_validation_blocks=0,
        )
    if algorithm == "clusterless_flow_mixture":
        params.update(
            n_flow_layers=2,
            n_em_iterations=2,
            flow_steps_per_em=5,
            em_validation_blocks=0,
        )
    if algorithm in _SORTED_SPIKES_ALGORITHMS:
        return SortedSpikesDecoder(
            sorted_spikes_algorithm=algorithm,
            sorted_spikes_algorithm_params=params,
            **options,
        )
    return ClusterlessDecoder(
        clusterless_algorithm=algorithm,
        clusterless_algorithm_params=params,
        **options,
    )


def record_refit_weights(monkeypatch, detector) -> list[np.ndarray]:
    """Record the position-sample weights of each EM encoding refit.

    The refit still runs; a copy of its weights is appended to the returned
    list on every call.
    """
    weights = []
    refit = detector._refit_encoding_model

    def record(local_weights, encoding_fit_arguments):
        weights.append(np.array(local_weights))
        return refit(local_weights, encoding_fit_arguments)

    monkeypatch.setattr(detector, "_refit_encoding_model", record)
    return weights


# Public decoding calls, and prediction from cached log likelihoods, each of
# which must check a saved model before decoding.
ENTRY_POINTS = ["predict", "viterbi", "likelihood", "cached"]


def call_entry_point(detector, entry_point, time, position, spike_args, time_edges):
    """Decode ``time_edges`` through one of ``ENTRY_POINTS``.

    ``"cached"`` predicts from all-zero log likelihoods, shape
    (n_bins, n_interior_state_bins), so no spike data are read.
    """
    if entry_point == "likelihood":
        return detector.compute_log_likelihood(
            time, position, *spike_args, time_edges=time_edges
        )
    if entry_point == "cached":
        n_bins = len(time_edges) - 1
        return detector._predict(
            time_edges,
            log_likelihoods=np.zeros(
                (n_bins, detector.is_track_interior_state_bins_.sum())
            ),
        )
    method = (
        detector.predict if entry_point == "predict" else detector.most_likely_sequence
    )
    return method(
        *spike_args, time_edges=time_edges, position_time=time, position=position
    )


def forbid_likelihood_and_hmm_work(monkeypatch, detector):
    """Fail the test if ``detector`` runs its likelihood backend or the HMM."""

    def unexpected_work(*args, **kwargs):
        pytest.fail("A saved model must be checked before likelihood or HMM work")

    if hasattr(detector, "clusterless_algorithm"):
        registry, algorithm = _CLUSTERLESS_ALGORITHMS, detector.clusterless_algorithm
    else:
        registry, algorithm = (
            _SORTED_SPIKES_ALGORITHMS,
            detector.sorted_spikes_algorithm,
        )
    monkeypatch.setitem(
        registry, algorithm, replace(registry[algorithm], predict=unexpected_work)
    )
    monkeypatch.setattr(base, "chunked_filter_smoother", unexpected_work)


def make_two_arm_track():
    """A fitted 1-D environment of two disconnected 50 cm arms.

    Arm 0 spans linear positions 0-50 and arm 1 spans 60-110, separated by a
    10 cm gap bin. With 5 cm bins the interior bin centers are 2.5, ..., 47.5
    on arm 0 and 62.5, ..., 107.5 on arm 1; no graph path joins the arms.

    Returns
    -------
    environment : Environment
    """
    graph = nx.Graph()
    graph.add_node(0, pos=(0.0, 0.0))
    graph.add_node(1, pos=(50.0, 0.0))
    graph.add_node(2, pos=(60.0, 0.0))
    graph.add_node(3, pos=(110.0, 0.0))
    graph.add_edge(0, 1, distance=50.0, edge_id=0)
    graph.add_edge(2, 3, distance=50.0, edge_id=1)

    environment = Environment(
        environment_name="",
        place_bin_size=5.0,
        track_graph=graph,
        edge_order=[(0, 1), (2, 3)],
        edge_spacing=10.0,
    )
    position_1d = np.concatenate(
        [np.linspace(0.0, 50.0, 25), np.linspace(60.0, 110.0, 25)]
    )
    return environment.fit_place_grid(position_1d, infer_track_interior=True)


def matches_annotation(value: object, annotation: object) -> bool:
    """Whether ``value`` has the type ``annotation``, as far as run time can tell.

    Unions, lists, tuples and dicts are checked element by element, literals
    by value and classes with ``isinstance``; an int is a float, as for mypy.
    """
    if annotation is typing.Any:
        return True
    if annotation is None or annotation is type(None):
        return value is None
    origin, args = typing.get_origin(annotation), typing.get_args(annotation)
    if origin is typing.Literal:
        return value in args
    if origin in (typing.Union, types.UnionType):
        return any(matches_annotation(value, arg) for arg in args)
    if origin is list:
        return isinstance(value, list) and all(
            matches_annotation(item, args[0]) for item in value
        )
    if origin is tuple:
        if not isinstance(value, tuple):
            return False
        if len(args) == 2 and args[1] is Ellipsis:
            return all(matches_annotation(item, args[0]) for item in value)
        return len(value) == len(args) and all(map(matches_annotation, value, args))
    if origin is dict:
        return isinstance(value, dict) and all(
            matches_annotation(k, args[0]) and matches_annotation(v, args[1])
            for k, v in value.items()
        )
    if origin is not None:  # a parametrized class, such as NDArray[np.float64]
        return isinstance(value, origin)
    if annotation is float:
        return isinstance(value, int | float)
    assert isinstance(annotation, type), annotation
    return isinstance(value, annotation)


def type_violations(encoding_model: dict, encoding_model_type: type) -> list[str]:
    """Each key whose value is not of the type ``encoding_model_type`` declares."""
    hints = typing.get_type_hints(encoding_model_type)
    return [
        f"{key}: declared {hints[key]}, got {type(value).__name__}"
        for key, value in encoding_model.items()
        if key in hints and not matches_annotation(value, hints[key])
    ]
