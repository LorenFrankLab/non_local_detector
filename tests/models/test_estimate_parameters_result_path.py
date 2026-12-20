"""``estimate_parameters(result_path=...)`` on every detector class.

Each class runs one EM iteration three ways on the 4 s recording of
``_detector_reference`` (200 bins of 20 ms, in checkpoint chunks of 64): held
in memory, and written to a result store with dense and with structured
transitions. The stored fits must return the store lazily and match the fit
held in memory: its transitions, its marginal log likelihoods and every
output of the final E-step.
"""

import tracemalloc

import numpy as np
import pytest

from non_local_detector import (
    ClusterlessDecoder,
    ContFragClusterlessClassifier,
    ContFragSortedSpikesClassifier,
    Environment,
    MultiEnvironmentClusterlessClassifier,
    MultiEnvironmentSortedSpikesClassifier,
    NonLocalClusterlessDetector,
    NonLocalSortedSpikesDetector,
    NoSpikeContFragClusterlessClassifier,
    NoSpikeContFragSortedSpikesClassifier,
    SortedSpikesDecoder,
    time_edges_from_centers,
)
from non_local_detector.discrete_state_transitions import DiscreteStationaryCustom
from tests.conftest import FLOAT32_ROUNDING, em_stops_at_max_iter
from tests.models._detector_reference import (
    CLUSTERLESS_ENCODING_MARKS,
    CLUSTERLESS_ENCODING_TIMES,
    NO_SPIKE_RATE,
    NON_LOCAL_INITIAL,
    NON_LOCAL_TRANSITIONS,
    POSITION,
    POSITION_TIME,
    SAMPLING_FREQUENCY,
    SORTED_ENCODING_SPIKES,
    environment,
)
from tests.models.test_detector_end_to_end_oracle import (
    IN_FIRST_ENVIRONMENT,
    _clusterless_kde,
    _cont_frag_kwargs,
    _decoder_kwargs,
    _multi_environment_kwargs,
    _no_spike_cont_frag_kwargs,
    _sorted_params,
)

pytestmark = em_stops_at_max_iter

# One decode bin per position sample, centred on it.
TIME_EDGES = time_edges_from_centers(POSITION_TIME)
N_TIME = POSITION_TIME.size
CHUNK_SIZE = 64
# Derived from the row count: each row's float32 increment to the marginal
# log likelihood is accurate to about 1e-7 of its size, so the evidence
# bound grows with the rows (as in test_checkpointed_em).
EVIDENCE_ATOL_PER_ROW = 1e-6
# Float32 posteriors from two computation paths: entries differ by up to ~2e-6
# relative (above FLOAT32_RELATIVE), and the median entry is near or below
# FLOAT32_ROUNDING's atol, so the original absolute bound is kept.
POSTERIOR_PATH_TOLERANCE = {"rtol": 1e-5, "atol": 1e-6}


def _non_local_kwargs() -> dict:
    return {
        "environments": environment(),
        "infer_track_interior": False,
        "sampling_frequency": SAMPLING_FREQUENCY,
        "discrete_transition_type": DiscreteStationaryCustom(
            values=NON_LOCAL_TRANSITIONS
        ),
        "discrete_initial_conditions": NON_LOCAL_INITIAL,
        "no_spike_rate": NO_SPIKE_RATE,
    }


_ENVIRONMENT_LABELS = {
    "environment_labels": np.where(IN_FIRST_ENVIRONMENT, "env1", "env2")
}

# name: (class, constructor keyword arguments, estimate_parameters keyword arguments)
DETECTORS = {
    "non_local_sorted": (NonLocalSortedSpikesDetector, _non_local_kwargs, {}),
    "non_local_clusterless": (NonLocalClusterlessDetector, _non_local_kwargs, {}),
    "cont_frag_sorted": (ContFragSortedSpikesClassifier, _cont_frag_kwargs, {}),
    "cont_frag_clusterless": (ContFragClusterlessClassifier, _cont_frag_kwargs, {}),
    "no_spike_cont_frag_sorted": (
        NoSpikeContFragSortedSpikesClassifier,
        _no_spike_cont_frag_kwargs,
        {},
    ),
    "no_spike_cont_frag_clusterless": (
        NoSpikeContFragClusterlessClassifier,
        _no_spike_cont_frag_kwargs,
        {},
    ),
    "multi_environment_sorted": (
        MultiEnvironmentSortedSpikesClassifier,
        _multi_environment_kwargs,
        _ENVIRONMENT_LABELS,
    ),
    "multi_environment_clusterless": (
        MultiEnvironmentClusterlessClassifier,
        _multi_environment_kwargs,
        _ENVIRONMENT_LABELS,
    ),
    "sorted_decoder": (SortedSpikesDecoder, _decoder_kwargs, {}),
    "clusterless_decoder": (ClusterlessDecoder, _decoder_kwargs, {}),
}


def _estimate(name: str, **kwargs):
    """One EM iteration of the named detector; returns it with its results."""
    detector_class, constructor_kwargs, estimate_kwargs = DETECTORS[name]
    if "sorted" in name:
        detector = detector_class(
            **constructor_kwargs(), sorted_spikes_algorithm_params=_sorted_params()
        )
        spikes = (SORTED_ENCODING_SPIKES,)
    else:
        detector = detector_class(**constructor_kwargs(), **_clusterless_kde())
        spikes = (CLUSTERLESS_ENCODING_TIMES, CLUSTERLESS_ENCODING_MARKS)
    results = detector.estimate_parameters(
        POSITION_TIME,
        POSITION,
        *spikes,
        time_edges=TIME_EDGES,
        max_iter=1,
        return_outputs="filter",
        **estimate_kwargs,
        **kwargs,
    )
    return detector, results


@pytest.fixture(scope="module")
def in_memory():
    """The named detector's fit held in memory, computed once per name.

    Callers must not mutate the returned detector or results.
    """
    cache = {}

    def get(name):
        if name not in cache:
            cache[name] = _estimate(name)
        return cache[name]

    return get


@pytest.mark.parametrize("representation", ["dense", "structured"])
@pytest.mark.parametrize("name", list(DETECTORS))
def test_every_detector_estimates_parameters_into_a_result_store(
    name, representation, in_memory, tmp_path
):
    reference_detector, reference = in_memory(name)
    detector, stored = _estimate(
        name,
        transition_representation=representation,
        result_path=tmp_path / "store",
        chunk_size=CHUNK_SIZE,
    )

    assert (detector.state_space_.transition_operator is not None) == (
        representation == "structured"
    )
    assert stored.attrs["em_transition_representation"] == representation
    assert stored.attrs["em_chunk_size"] == CHUNK_SIZE
    assert stored.acausal_posterior.variable._in_memory is False
    # float32 parity of two compiled programs, as test_checkpointed_em allows
    # between structured EM and dense EM held in memory.
    np.testing.assert_allclose(
        detector.discrete_state_transitions_,
        reference_detector.discrete_state_transitions_,
        **FLOAT32_ROUNDING,
    )
    np.testing.assert_allclose(
        stored.attrs["marginal_log_likelihoods"],
        reference.attrs["marginal_log_likelihoods"],
        rtol=0,
        atol=EVIDENCE_ATOL_PER_ROW * N_TIME,
    )
    assert set(stored.data_vars) == set(reference.data_vars)
    for variable in reference.data_vars:
        np.testing.assert_allclose(
            stored[variable].values,
            reference[variable].values,
            **POSTERIOR_PATH_TOLERANCE,
            err_msg=variable,
        )


# Local and No-Spike have one bin each; the two non-local states 100.
_LONG_TRACK_STATE_BINS = 202


def _long_track_recording(n_time: int):
    """Eight place cells on a 200 cm track, sampled and decoded in 2 ms bins,
    in ``_LONG_TRACK_STATE_BINS`` state bins.

    Returns ``(detector, estimate_parameters keyword arguments)``.
    """
    rng = np.random.default_rng(7)
    time = np.arange(n_time) / 500.0
    position = 100.0 + 95.0 * np.sin(2.0 * np.pi * time / 20.0)
    centers = np.linspace(10.0, 190.0, 8)
    rates = 30.0 * np.exp(-0.5 * ((position[:, None] - centers) / 10.0) ** 2)
    spike_times = [time[rng.poisson(rate / 500.0) > 0] for rate in rates.T]
    detector = NonLocalSortedSpikesDetector(
        environments=Environment(place_bin_size=2.0, position_range=((0.0, 200.0),)),
        infer_track_interior=False,
        sampling_frequency=500.0,
        sorted_spikes_algorithm_params={"disable_progress_bar": True},
    )
    data = {
        "position_time": time,
        "position": position,
        "spike_times": spike_times,
        "time_edges": time_edges_from_centers(time),
    }
    return detector, data


def _peak_host_bytes(n_time: int, **kwargs):
    """One EM iteration's results and the peak of its Python-level host
    allocations, which count NumPy's arrays but not JAX's."""
    detector, data = _long_track_recording(n_time)
    tracemalloc.start()
    try:
        results = detector.estimate_parameters(
            **data,
            max_iter=1,
            transition_representation="dense",
            **kwargs,
        )
        return results, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.slow
def test_host_memory_of_dense_em_with_a_result_path_follows_the_chunk(tmp_path):
    """Dense EM with a result_path holds chunks, not the recording.

    Two recordings of 25 and 100 chunks: with no rows kept for the replay,
    the host allocations of the longer one grow by far less than the
    posterior it writes, which dense EM in memory holds whole. The rows JAX
    holds are those the driver reports keeping: none.
    """
    chunk_size, short, long = 1_000, 25_000, 100_000
    posterior_bytes = 4 * _LONG_TRACK_STATE_BINS
    peaks = {}
    for n_time in (short, long):
        results, peaks[n_time] = _peak_host_bytes(
            n_time,
            result_path=tmp_path / f"store-{n_time}",
            chunk_size=chunk_size,
            replay_cache_bytes=0,
        )
        assert results.sizes["time"] == n_time
        assert results.attrs["max_chunk_rows"] == chunk_size
        assert results.attrs["replay_cache_bytes"] == 0
        assert results.attrs["replay_cache_device_bytes"] == 0
    _, held = _peak_host_bytes(long)

    added_posterior = (long - short) * posterior_bytes
    assert peaks[long] - peaks[short] < 0.25 * added_posterior
    assert peaks[long] < long * posterior_bytes < held
