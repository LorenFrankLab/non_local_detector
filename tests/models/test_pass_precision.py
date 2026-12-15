"""The filter and smoother keep the posterior's tails a later bin depends on.

With a random walk as the only movement, a bin far from the animal is reached
only through its neighbours, so its probability falls far below float32's
smallest number between visits. A replay that then favours that bin has to
find the probability still there.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector import (
    ContFragSortedSpikesClassifier,
    Environment,
    MultiEnvironmentSortedSpikesClassifier,
    NonLocalSortedSpikesDetector,
    NoSpikeContFragSortedSpikesClassifier,
    SortedSpikesDecoder,
    time_edges_from_centers,
)
from non_local_detector.checkpointed_inference import default_chunk_size
from non_local_detector.core import accepts_row_slice, row_slice_aware
from non_local_detector.discrete_state_transitions import (
    DiscreteNonStationaryDiagonal,
)
from non_local_detector.exceptions import NumericalWarning, ParameterWarning
from non_local_detector.models._pass_precision import pass_dtype, working_precision
from non_local_detector.simulate.sorted_spikes_simulation import make_simulated_data
from tests.models._detector_reference import forward_backward

SAMPLING_FREQUENCY = 500


@pytest.fixture(scope="module")
def replay_recording():
    """A simulated recording and 1.4 s of decode bins holding its first replay."""
    _, position, spike_times, time, event_times, _, is_event, _ = make_simulated_data(
        sampling_frequency=SAMPLING_FREQUENCY, n_neurons=100, seed=0
    )
    start = event_times[0, 0] - 0.7
    time_edges = start + np.arange(701) / SAMPLING_FREQUENCY
    assert time_edges[-1] > event_times[0, 1]
    return time, position, spike_times, ~is_event, time_edges


# How the passes are run: the fit's transition representation, predict's
# options, and whether the discrete transition is covariate-dependent. A
# checkpointed decode writes its posteriors to a result store.
_CHECKPOINTED = {"inference_mode": "checkpointed", "chunk_size": 256}
ROUTES = {
    "in memory": ("dense", {}, False),
    "in memory, likelihood by chunk": ("dense", {"n_chunks": 3}, False),
    "checkpointed": ("dense", _CHECKPOINTED, False),
    "checkpointed, structured transitions": ("structured", _CHECKPOINTED, False),
    "in memory, covariate transitions": ("dense", {}, True),
    "checkpointed, covariate transitions": ("dense", _CHECKPOINTED, True),
}


@pytest.fixture(scope="module", params=list(ROUTES))
def replay_decode(request, replay_recording, tmp_path_factory):
    """A random-walk decoder's posteriors through a simulated replay.

    Returns the results with the log-space float64 forward-backward of the
    same likelihood and transition, and the mask of computed state bins.
    """
    time, position, spike_times, is_training, time_edges = replay_recording
    representation, options, has_covariates = ROUTES[request.param]
    if "inference_mode" in options:
        options = {**options, "result_path": tmp_path_factory.mktemp("store") / "store"}
    model_options, fit_options = {}, {}
    if has_covariates:
        # One state's transition to itself is 1 at every speed, so the
        # reference below is the same; the passes take the per-bin route.
        model_options["discrete_transition_type"] = DiscreteNonStationaryDiagonal(
            np.ones(1), formula="1 + speed"
        )
        fit_options["discrete_transition_covariate_data"] = {
            "speed": np.zeros(len(time))
        }
        options = {
            **options,
            "discrete_transition_covariate_data": {
                "speed": np.zeros(len(time_edges) - 1)
            },
        }
    decoder = SortedSpikesDecoder(
        sampling_frequency=SAMPLING_FREQUENCY, **model_options
    )
    decoder.fit(
        time,
        position,
        spike_times,
        is_training=is_training,
        transition_representation=representation,
        **fit_options,
    )
    results = decoder.predict(
        spike_times, time_edges=time_edges, return_outputs="all", **options
    )
    state_space = decoder.state_space_
    interior = np.asarray(state_space.is_track_interior)
    transition = np.asarray(state_space.continuous_transitions)[
        np.ix_(interior, interior)
    ]
    log_likelihood = results.log_likelihood.values.astype(np.float64)
    if log_likelihood.shape[1] == interior.size:
        log_likelihood = log_likelihood[:, interior]
    reference = forward_backward(
        np.asarray(decoder.initial_conditions_)[interior], transition, log_likelihood
    )
    return results, reference, interior


@pytest.mark.parametrize(
    ("variable", "reference_name"),
    [("causal_posterior", "filtered"), ("acausal_posterior", "smoothed")],
)
def test_random_walk_decoder_follows_a_replay(replay_decode, variable, reference_name):
    """The posterior moves to a replayed position that float32 had lost."""
    results, reference, interior = replay_decode
    posterior = results[variable].values
    if posterior.shape[1] == interior.size:
        posterior = posterior[:, interior]
    expected = reference[reference_name]

    # The replay sends the most probable position across bins whose
    # probability had fallen below float32's range.
    assert expected.min() < float(np.finfo(np.float32).tiny) ** 2
    np.testing.assert_array_equal(posterior.argmax(axis=1), expected.argmax(axis=1))
    np.testing.assert_allclose(posterior, expected, rtol=0, atol=1e-5)


def test_random_walk_decoder_marginal_log_likelihood(replay_decode):
    """The marginal log likelihood counts the replay's bins."""
    results, reference, _ = replay_decode
    np.testing.assert_allclose(
        results.attrs["marginal_log_likelihoods"], reference["log_evidence"], rtol=1e-6
    )


def test_decoding_leaves_precision_mode_and_output_dtype(replay_decode):
    """Posteriors stay float32 and JAX's 64-bit mode is as it was."""
    results, _, _ = replay_decode
    assert not jax.config.x64_enabled
    for variable in ("causal_posterior", "acausal_posterior", "log_likelihood"):
        assert results[variable].dtype == np.float32


def _random_walk(n_bins, movement_std=1.0):
    """Row-normalized Gaussian steps on a line; far bins get exactly zero."""
    distance = np.subtract.outer(np.arange(n_bins), np.arange(n_bins))
    kernel = np.exp(-0.5 * (distance / movement_std) ** 2)
    return kernel / kernel.sum(axis=1, keepdims=True)


def _two_state_transitions(n_bins):
    """Continuous blocks of a random-walk state and a uniform state."""
    uniform = np.full((n_bins, n_bins), 1 / n_bins)
    return np.block([[_random_walk(n_bins), uniform], [uniform, uniform]])


N_BINS = 60
TWO_STATES = np.repeat([0, 1], N_BINS)


def test_random_walk_alone_needs_float64():
    """Bins a random walk cannot reach in two steps are not refilled."""
    transition = _random_walk(N_BINS)
    assert transition.min() == 0.0
    assert pass_dtype(transition, np.ones((1, 1)), np.zeros(N_BINS, int)) == np.float64


def test_uniform_state_keeps_float32():
    """Every bin is refilled through the uniform state within two steps."""
    discrete = np.array([[0.98, 0.02], [0.02, 0.98]])
    assert (
        pass_dtype(_two_state_transitions(N_BINS), discrete, TWO_STATES) == np.float32
    )


@pytest.mark.parametrize("entry", [(0, 1), (1, 0)])
def test_uniform_state_out_of_reach_needs_float64(entry):
    """A uniform state the walk cannot enter or leave refills nothing."""
    discrete = np.array([[0.98, 0.02], [0.02, 0.98]])
    discrete[entry] = 1e-30
    assert (
        pass_dtype(_two_state_transitions(N_BINS), discrete, TWO_STATES) == np.float64
    )


def test_covariate_transitions_count_their_smallest_time_bin():
    """One time bin that closes the uniform state is enough to need float64."""
    discrete = np.tile(np.array([[0.98, 0.02], [0.02, 0.98]]), (5, 1, 1))
    transitions = _two_state_transitions(N_BINS)
    assert pass_dtype(transitions, discrete, TWO_STATES) == np.float32
    discrete[3, 0, 1] = 0.0
    assert pass_dtype(transitions, discrete, TWO_STATES) == np.float64


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (SortedSpikesDecoder, np.float64),
        (ContFragSortedSpikesClassifier, np.float32),
        (NoSpikeContFragSortedSpikesClassifier, np.float32),
        (NonLocalSortedSpikesDetector, np.float32),
        (MultiEnvironmentSortedSpikesClassifier, np.float32),
    ],
)
def test_structured_transitions_choose_as_dense_ones_do(
    replay_recording, model, expected
):
    """The choice follows the model, not how its transitions are stored."""
    time, position, spike_times, is_training, _ = replay_recording
    fit_options = {}
    if model is MultiEnvironmentSortedSpikesClassifier:
        fit_options["environment_labels"] = np.where(
            time < np.median(time), "env1", "env2"
        )
    chosen = {}
    for representation in ("dense", "structured"):
        detector = model(sampling_frequency=SAMPLING_FREQUENCY).fit(
            time,
            position,
            spike_times,
            is_training=is_training,
            transition_representation=representation,
            **fit_options,
        )
        chosen[representation] = detector._checkpointed_transition_args(
            detector.discrete_state_transitions_, n_rows=1
        )["dtype"]
    assert chosen == {"dense": expected, "structured": expected}


def test_working_precision_is_scoped_to_the_passes():
    """Float64 inside the block, the caller's mode in a callback and after."""

    @row_slice_aware
    def callback(values):
        return jnp.asarray(values).dtype

    host = np.ones(3)
    with working_precision(np.dtype(np.float64)) as in_callers_mode:
        wrapped = in_callers_mode(callback)
        assert jnp.asarray(host).dtype == np.float64
        assert wrapped(host) == np.float32
        assert accepts_row_slice(wrapped)
        assert jnp.asarray(host).dtype == np.float64
    assert jnp.asarray(host).dtype == np.float32

    with working_precision(np.dtype(np.float32)) as in_callers_mode:
        assert in_callers_mode(callback) is callback
        assert jnp.asarray(host).dtype == np.float32


def test_dense_em_memory_line_counts_float64_passes(replay_recording, monkeypatch):
    """ "auto" keeps structured EM where float64 passes would not fit."""
    from non_local_detector.models import _em

    time, position, spike_times, is_training, time_edges = replay_recording
    n_time = len(time_edges) - 1

    def fitted():
        return SortedSpikesDecoder(sampling_frequency=SAMPLING_FREQUENCY).fit(
            time,
            position,
            spike_times,
            is_training=is_training,
            transition_representation="auto",
        )

    n_bins = int(fitted().state_space_.is_track_interior.sum())
    float32_arrays = _em._DENSE_EM_WORKING_ARRAYS * n_time * n_bins * 4
    # Float64 arrays are twice the size, and dense EM may take half the memory.
    for limit, dense in ((4 * float32_arrays, True), (4 * float32_arrays - 2, False)):
        decoder = fitted()
        monkeypatch.setattr(_em, "_device_memory_limit", lambda limit=limit: limit)
        if dense:
            decoder._choose_em_representation(n_time)
        else:
            with pytest.warns(ParameterWarning, match="structured EM"):
                decoder._choose_em_representation(n_time)
        assert (decoder.state_space_.transition_operator is None) is dense


@pytest.mark.filterwarnings("ignore:EM did not converge")
def test_structured_em_default_chunk_counts_float64_passes(replay_recording):
    """A default chunk of float64 rows takes the bytes a float32 one does."""
    time, position, spike_times, is_training, time_edges = replay_recording
    decoder = SortedSpikesDecoder(sampling_frequency=SAMPLING_FREQUENCY)
    results = decoder.estimate_parameters(
        time,
        position,
        spike_times,
        time_edges=time_edges,
        is_training=is_training,
        transition_representation="structured",
        max_iter=1,
    )
    n_bins = int(decoder.state_space_.is_track_interior.sum())
    assert results.attrs["em_chunk_size"] == default_chunk_size(n_bins, np.float64)
    assert results.attrs["em_chunk_size"] < default_chunk_size(n_bins, np.float32)


@pytest.mark.parametrize("representation", ["dense", "structured"])
def test_em_warns_when_its_transitions_switch_the_passes_to_float64(representation):
    """EM run far past the default tolerance on a recording without non-local
    events empties the transitions into the non-local states, and says so at
    the iteration whose passes are the last in float32.
    """
    _, position, spike_times, time, *_ = make_simulated_data(n_neurons=12, seed=0)
    time = np.asarray(time)[:4_500]
    detector = NonLocalSortedSpikesDetector(
        environments=Environment(place_bin_size=5.0, position_range=((0.0, 175.0),)),
        infer_track_interior=False,
        sampling_frequency=1 / np.diff(time[:2]).item(),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        detector.estimate_parameters(
            time,
            np.asarray(position)[:4_500],
            [spikes[spikes <= time[-1]] for spikes in spike_times],
            time_edges=time_edges_from_centers(time),
            transition_representation=representation,
            estimate_encoding_model=False,
            max_iter=20,
            tolerance=1e-12,
        )
    switches = [w for w in caught if "run in float64" in str(w.message)]
    assert len(switches) == 1
    assert issubclass(switches[0].category, NumericalWarning)
    assert detector._pass_dtype(detector.discrete_state_transitions_) == np.float64
    iteration = int(str(switches[0].message).split(":")[0].removeprefix("EM iteration"))
    assert 1 < iteration <= detector.n_iter_
