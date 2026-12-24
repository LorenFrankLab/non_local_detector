"""No-Spike scores waveform marks against a training-fitted reference density.

Active clusterless states score each spike with a marked intensity, a density
over waveform features. Without a mark density of its own, No-Spike's odds
against those states change with the waveform units.
"""

import pickle
import tracemalloc

import numpy as np
import pytest
from scipy.special import gammaln
from scipy.stats import t as student_t

from non_local_detector import (
    ClusterlessDecoder,
    Discrete,
    Environment,
    NonLocalClusterlessDetector,
)
from non_local_detector.exceptions import NotFittedError, ValidationError
from non_local_detector.likelihoods import (
    _CLUSTERLESS_ALGORITHMS,
)
from non_local_detector.likelihoods.common import RATE_EPS_HZ
from non_local_detector.likelihoods.mark_reference import (
    _BLOCK_VALUES,
    REFERENCE_DEGREES_OF_FREEDOM,
    MarkReference,
    fit_mark_reference,
    fit_mark_references,
)
from non_local_detector.observation_models import ObservationModel
from non_local_detector.simulate.clusterless_simulation import make_simulated_run_data
from non_local_detector.time_edges import time_edges_from_centers
from tests.conftest import (
    FLOAT32_RELATIVE,
    FLOAT64_RELATIVE,
    FLOAT64_ROUNDING,
    em_stops_at_max_iter,
)
from tests.models._helpers import CLUSTERLESS_SIM_RATE

N_TRAIN = 8_000
N_TEST = 400
# The weights and the masked environment must move the reference centre from
# the plain mean by more than this.
WEIGHTING_SHIFT_RTOL = 1e-3
# State odds are differences of float32 log-likelihoods computed from marks in
# different units: they cancel only to float32 rounding of the log-likelihoods
# (measured 1.1e-5 at odds near 0.09).
ODDS_CANCELLATION_TOLERANCE = {"rtol": 1e-5, "atol": 1e-3}
# The same for a double difference (with and without one spike); measured
# 4.2e-6 relative.
SPIKE_ODDS_CHANGE_RTOL = 1e-4

# The test window runs past the positions of the training window, whose
# data-derived grid does not reach them; these tests score marks, not where
# the animal is decoded.
pytestmark = pytest.mark.filterwarnings(
    "ignore:.*outside the fitted grid:non_local_detector.exceptions.DataQualityWarning"
)


@pytest.fixture(scope="module")
def run_data():
    sim = make_simulated_run_data(n_runs=1, seed=0)
    time, position = sim.position_time, sim.position
    cut, stop = time[N_TRAIN], time[N_TRAIN + N_TEST]
    train = [times < cut for times in sim.spike_times]
    test = [(times >= cut) & (times < stop) for times in sim.spike_times]
    return {
        "train_time": time[:N_TRAIN],
        "train_position": position[:N_TRAIN],
        "test_time": time[N_TRAIN : N_TRAIN + N_TEST],
        "test_position": position[N_TRAIN : N_TRAIN + N_TEST],
        "train_spikes": [t[m] for t, m in zip(sim.spike_times, train, strict=True)],
        "test_spikes": [t[m] for t, m in zip(sim.spike_times, test, strict=True)],
        "train_marks": [
            f[m] for f, m in zip(sim.spike_waveform_features, train, strict=True)
        ],
        "test_marks": [
            f[m] for f, m in zip(sim.spike_waveform_features, test, strict=True)
        ],
    }


@pytest.fixture(scope="module")
def fitted_detector(run_data):
    """A default NonLocalClusterlessDetector fit on the training split.

    Shared by tests that only read it or work on a pickled copy.
    """
    return NonLocalClusterlessDetector(
        sampling_frequency=CLUSTERLESS_SIM_RATE,
        clusterless_algorithm_params={"disable_progress_bar": True},
    ).fit(
        run_data["train_time"],
        run_data["train_position"],
        run_data["train_spikes"],
        run_data["train_marks"],
    )


def _state_columns(detector, name):
    """Interior likelihood columns belonging to the named state."""
    interior = detector.state_ind_[detector.is_track_interior_state_bins_]
    return np.flatnonzero(interior == detector.state_names.index(name))


def _log_likelihood(run_data, algorithm, scale, offset):
    """Fit and score with marks and mark bandwidths in transformed units."""
    scale = np.asarray(scale, dtype=float)
    transform = [m * scale + offset for m in run_data["train_marks"]]
    detector = NonLocalClusterlessDetector(
        sampling_frequency=CLUSTERLESS_SIM_RATE,
        clusterless_algorithm=algorithm,
        clusterless_algorithm_params={
            "position_std": 6.0,
            "waveform_std": 24.0 * scale,
            "disable_progress_bar": True,
        },
    ).fit(
        run_data["train_time"],
        run_data["train_position"],
        run_data["train_spikes"],
        transform,
    )
    log_likelihood = detector.compute_log_likelihood(
        run_data["test_time"],
        run_data["test_position"],
        run_data["test_spikes"],
        [m * scale + offset for m in run_data["test_marks"]],
        time_edges=time_edges_from_centers(run_data["test_time"]),
    )
    return detector, np.asarray(log_likelihood)


# The simulated run leaves one electrode without training spikes; backends fit
# it as zero-rate and say so, which these tests do not depend on.
@pytest.mark.filterwarnings(
    r"ignore:(Clusterless GMM.{2})?electrode \d+ (has zero total encoding weight|has no effective encoding spikes):UserWarning"
)
@pytest.mark.parametrize("algorithm", ["clusterless_kde", "clusterless_diffusion"])
def test_state_odds_do_not_depend_on_waveform_units(run_data, algorithm):
    """Every state and position shifts by the same Jacobian per spike."""
    detector, original = _log_likelihood(run_data, algorithm, 1.0, 0.0)
    _, rescaled = _log_likelihood(
        run_data, algorithm, [10.0, 0.5, 3.0, 1.0], [5.0, -2.0, 0.0, 100.0]
    )
    no_spike = _state_columns(detector, "No-Spike")
    assert no_spike.size == 1
    n_spikes = sum(len(t) for t in run_data["test_spikes"])
    assert n_spikes > 20  # the comparison must involve observed marks

    original_odds = original - original[:, no_spike]
    rescaled_odds = rescaled - rescaled[:, no_spike]
    np.testing.assert_allclose(
        rescaled_odds, original_odds, **ODDS_CANCELLATION_TOLERANCE
    )


# The simulated run leaves one electrode without training spikes; backends fit
# it as zero-rate and say so, which these tests do not depend on.
@pytest.mark.filterwarnings(
    r"ignore:(Clusterless GMM.{2})?electrode \d+ (has zero total encoding weight|has no effective encoding spikes):UserWarning"
)
@pytest.mark.parametrize(
    "algorithm", ["clusterless_kde", "clusterless_gmm", "clusterless_diffusion"]
)
def test_outlier_spike_favors_no_spike_by_rate_ratio(run_data, algorithm):
    """A spike far from every training mark is scored by the shared background,
    so it favors No-Spike over every active state by log(no_spike_rate /
    RATE_EPS_HZ) -- with the fitted reference, even when the mark kernels are
    wider than the training spread (their tails then exceed a Gaussian fitted
    to the marks alone)."""
    electrode = int(np.argmax([len(m) for m in run_data["train_marks"]]))
    spread = run_data["train_marks"][electrode].std(axis=0).min()
    params = (
        {"gmm_components_joint": 8, "gmm_components_occupancy": 4}
        if algorithm == "clusterless_gmm"
        else {"position_std": 6.0, "waveform_std": 4.0 * spread}
    )
    detector = NonLocalClusterlessDetector(
        sampling_frequency=CLUSTERLESS_SIM_RATE,
        clusterless_algorithm=algorithm,
        clusterless_algorithm_params={**params, "disable_progress_bar": True},
    ).fit(
        run_data["train_time"],
        run_data["train_position"],
        run_data["train_spikes"],
        run_data["train_marks"],
    )
    spike_time = run_data["test_time"][200]
    spikes = [np.array([])] * len(run_data["test_spikes"])
    marks = [np.zeros((0, 4))] * len(run_data["test_marks"])
    spikes[electrode] = np.array([spike_time])
    marks[electrode] = (run_data["train_marks"][electrode].mean(axis=0) + 1e3 * spread)[
        None
    ]
    edges = time_edges_from_centers(run_data["test_time"])
    with_spike = np.asarray(
        detector.compute_log_likelihood(
            run_data["test_time"],
            run_data["test_position"],
            spikes,
            marks,
            time_edges=edges,
        )
    )
    row = np.searchsorted(edges, spike_time, "right") - 1
    no_spike = _state_columns(detector, "No-Spike")[0]
    silent = np.asarray(
        detector.compute_log_likelihood(
            run_data["test_time"],
            run_data["test_position"],
            [np.array([])] * len(spikes),
            [np.zeros((0, 4))] * len(marks),
            time_edges=edges,
        )
    )
    odds_change = (with_spike[row] - silent[row]) - (
        with_spike[row, no_spike] - silent[row, no_spike]
    )
    active = np.delete(odds_change, no_spike)
    np.testing.assert_allclose(
        active,
        np.log(RATE_EPS_HZ / detector.no_spike_rate),
        rtol=SPIKE_ODDS_CHANGE_RTOL,
    )


def test_no_spike_adds_training_reference_log_density_per_spike():
    time = np.arange(100) * 0.002
    position = (5 + 4 * np.sin(time * 30))[:, None]
    train_times = [np.array([0.021, 0.067, 0.121, 0.167])]
    train_marks = [np.array([[0.0, 10.0], [2.0, 10.0], [4.0, 30.0], [600.0, 50.0]])]
    # The last training spike falls outside is_training and must not shape the
    # reference; decoding marks never do.
    is_training = time < 0.15
    detector = ClusterlessDecoder(
        environments=Environment(place_bin_size=2, position_range=((0, 10),)),
        observation_models=[ObservationModel(is_no_spike=True)],
        continuous_transition_types=[[Discrete()]],
        infer_track_interior=False,
        no_spike_rate=5.0,
        clusterless_algorithm_params={"disable_progress_bar": True},
    ).fit(time, position, train_times, train_marks, is_training=is_training)

    decode_times = [np.array([0.0031, 0.0032, 0.021])]
    decode_marks = [np.array([[1.0, 12.0], [-3.0, 40.0], [500.0, 0.0]])]
    edges = np.arange(21) * 0.002
    result = detector.predict(
        decode_times, decode_marks, time_edges=edges, return_outputs="log_likelihood"
    )

    location = np.array([2.0, 50.0 / 3.0])
    # Training spread plus the default mark bandwidth (24), in quadrature.
    scale = np.sqrt(np.array([8.0 / 3.0, 800.0 / 9.0]) + 24.0**2)
    widths = np.diff(edges)
    expected = -5.0 * widths
    for t, mark in zip(decode_times[0], decode_marks[0], strict=True):
        row = np.searchsorted(edges, t, side="right") - 1
        expected[row] += np.log(5.0 * widths[row])
        expected[row] += student_t.logpdf(
            mark, df=REFERENCE_DEGREES_OF_FREEDOM, loc=location, scale=scale
        ).sum()
    np.testing.assert_allclose(
        result.log_likelihood.to_numpy()[:, 0], expected, **FLOAT32_RELATIVE
    )


# Two training spikes cannot support the default joint mixture size, so the GMM
# backend reduces it and says so.
@pytest.mark.filterwarnings(
    r"ignore:Clusterless GMM.{2}electrode \d+ has \d+ effective encoding spikes; reduced joint components:UserWarning"
)
@pytest.mark.parametrize(
    ("algorithm", "bandwidth"),
    [
        ("clusterless_kde", {"waveform_std": 7.0}),
        ("clusterless_gmm", {"gmm_reg_covar": 49.0}),
    ],
)
def test_constant_training_coordinate_uses_mark_bandwidth_as_reference_scale(
    algorithm, bandwidth
):
    time = np.arange(100) * 0.002
    position = (5 + 4 * np.sin(time * 30))[:, None]
    detector = ClusterlessDecoder(
        environments=Environment(place_bin_size=2, position_range=((0, 10),)),
        observation_models=[ObservationModel(is_no_spike=True)],
        continuous_transition_types=[[Discrete()]],
        infer_track_interior=False,
        clusterless_algorithm=algorithm,
        clusterless_algorithm_params={**bandwidth, "disable_progress_bar": True},
    ).fit(time, position, [np.array([0.021, 0.067])], [np.array([[3.0], [3.0]])])
    (reference,) = detector.mark_reference_
    np.testing.assert_allclose(reference.location, [3.0], **FLOAT64_ROUNDING)
    np.testing.assert_allclose(reference.scale, [7.0], **FLOAT64_ROUNDING)


def test_electrode_without_training_marks_adds_no_reference_term():
    time = np.arange(100) * 0.002
    position = (5 + 4 * np.sin(time * 30))[:, None]
    detector = ClusterlessDecoder(
        environments=Environment(place_bin_size=2, position_range=((0, 10),)),
        observation_models=[ObservationModel(is_no_spike=True)],
        continuous_transition_types=[[Discrete()]],
        infer_track_interior=False,
        no_spike_rate=5.0,
        clusterless_algorithm_params={"disable_progress_bar": True},
    ).fit(
        time,
        position,
        [np.array([0.021, 0.067]), np.array([])],
        [np.array([[0.0], [2.0]]), np.zeros((0, 1))],
    )
    assert detector.mark_reference_[1] is None
    edges = np.arange(21) * 0.002
    result = detector.predict(
        [np.array([]), np.array([0.021])],
        [np.zeros((0, 1)), np.array([[1e6]])],
        time_edges=edges,
        return_outputs="log_likelihood",
    )
    # Each of the two electrodes fires at no_spike_rate.
    expected = -2 * 5.0 * np.diff(edges)
    expected[10] += np.log(5.0 * np.diff(edges)[10])
    np.testing.assert_allclose(
        result.log_likelihood.to_numpy()[:, 0], expected, **FLOAT32_RELATIVE
    )


# max_iter=2 is a speed cap, so EM stops before convergence.
@em_stops_at_max_iter
def test_encoding_refit_keeps_training_reference(run_data):
    detector = NonLocalClusterlessDetector(
        sampling_frequency=CLUSTERLESS_SIM_RATE,
        clusterless_algorithm_params={
            "position_std": 6.0,
            "waveform_std": 24.0,
            "disable_progress_bar": True,
        },
    )
    time = run_data["train_time"]
    detector.fit(
        time,
        run_data["train_position"],
        run_data["train_spikes"],
        run_data["train_marks"],
    )
    before = pickle.loads(pickle.dumps(detector.mark_reference_))
    fitted_rates = [
        np.asarray(model["mean_rates"]).copy()
        for model in detector.encoding_model_.values()
    ]
    detector.estimate_parameters(
        time,
        run_data["train_position"],
        run_data["train_spikes"],
        run_data["train_marks"],
        time_edges=time_edges_from_centers(time),
        estimate_encoding_model=True,
        max_iter=2,
    )
    after = detector.mark_reference_
    # The posterior-weighted M-step did refit the encoding models.
    assert any(
        not np.allclose(np.asarray(model["mean_rates"]), rates)
        for model, rates in zip(
            detector.encoding_model_.values(), fitted_rates, strict=True
        )
    )
    assert sum(reference is not None for reference in before) >= 3
    for old, new in zip(before, after, strict=True):
        if old is None:
            assert new is None
            continue
        np.testing.assert_array_equal(old.location, new.location)
        np.testing.assert_array_equal(old.scale, new.scale)


def test_saved_model_without_mark_reference_must_be_refit(run_data, fitted_detector):
    legacy = pickle.loads(pickle.dumps(fitted_detector))
    del legacy.mark_reference_
    with pytest.raises(NotFittedError, match="mark reference"):
        legacy.predict(
            run_data["test_spikes"],
            run_data["test_marks"],
            time_edges=time_edges_from_centers(run_data["test_time"]),
            position_time=run_data["test_time"],
            position=run_data["test_position"],
        )


@pytest.mark.parametrize(
    ("spike_times", "marks", "message"),
    [
        ([np.array([0.021])] * 2, [np.array([[0.1]])] * 2, "electrode"),
        ([np.array([0.021])], [np.array([[0.1, 0.2]])], "waveform features"),
    ],
)
def test_decode_marks_must_match_fitted_reference(spike_times, marks, message):
    time = np.arange(100) * 0.002
    detector = ClusterlessDecoder(
        environments=Environment(place_bin_size=2, position_range=((0, 10),)),
        observation_models=[ObservationModel(is_no_spike=True)],
        continuous_transition_types=[[Discrete()]],
        infer_track_interior=False,
        clusterless_algorithm_params={"disable_progress_bar": True},
    ).fit(
        time,
        (5 + 4 * np.sin(time * 30))[:, None],
        [np.array([0.021, 0.067])],
        [np.array([[0.0], [2.0]])],
    )
    with pytest.raises(ValidationError, match=message):
        detector.predict(
            spike_times,
            marks,
            time_edges=np.arange(21) * 0.002,
            return_outputs="log_likelihood",
        )


@pytest.mark.parametrize(("n_spikes", "value"), [(3, 3.1), (5, 0.1), (7, -87.3)])
def test_reference_scale_adds_kernel_scale_to_training_spread(n_spikes, value):
    # A constant feature (whose weighted mean may miss it by an ulp) takes the
    # kernel scale; a varying one adds its spread in quadrature.
    marks = np.column_stack(
        [np.full(n_spikes, value), np.arange(n_spikes, dtype=float)]
    )
    weights = np.linspace(1.0, 2.0, n_spikes)
    reference = fit_mark_reference(marks, weights, 24.0)
    np.testing.assert_allclose(reference.scale[0], 24.0, **FLOAT64_RELATIVE)
    p = weights / weights.sum()
    spread = p @ (marks[:, 1] - p @ marks[:, 1]) ** 2
    np.testing.assert_allclose(
        reference.scale[1], np.sqrt(spread + 24.0**2), **FLOAT64_ROUNDING
    )


def test_mark_term_is_identical_when_rows_are_requested_in_chunks(run_data):
    detector, full = _log_likelihood(run_data, "clusterless_kde", 1.0, 0.0)
    edges = time_edges_from_centers(run_data["test_time"])
    chunks = [
        np.asarray(
            detector.compute_log_likelihood(
                run_data["test_time"],
                run_data["test_position"],
                run_data["test_spikes"],
                run_data["test_marks"],
                time_edges=edges,
                row_slice=rows,
            )
        )
        for rows in (slice(0, 137), slice(137, 399), slice(399, 400))
    ]
    no_spike = _state_columns(detector, "No-Spike")[0]
    np.testing.assert_array_equal(
        np.concatenate(chunks)[:, no_spike], full[:, no_spike]
    )


def test_fit_mark_references_weighs_spikes_uniformly_by_default():
    rng = np.random.default_rng(5)
    marks = [rng.normal(size=(30, 2)), np.zeros((0, 2))]
    references = fit_mark_references(marks, 24.0)
    expected = fit_mark_reference(marks[0], np.ones(30), 24.0)
    np.testing.assert_array_equal(references[0].location, expected.location)
    np.testing.assert_array_equal(references[0].scale, expected.scale)
    assert references[1] is None

    weights = [np.r_[np.zeros(10), np.ones(20)], np.zeros(0)]
    weighted = fit_mark_references(marks, 24.0, weights)
    np.testing.assert_allclose(
        weighted[0].location, marks[0][10:].mean(axis=0), **FLOAT64_ROUNDING
    )


def test_every_clusterless_algorithm_has_a_mark_reference_scale():
    scales = {
        name: record.mark_reference_scale
        for name, record in _CLUSTERLESS_ALGORITHMS.items()
    }
    assert None not in scales.values()
    assert scales["clusterless_kde"](waveform_std=7.0, position_std=3.0) == 7.0
    assert scales["clusterless_diffusion"](waveform_std=7.0) == 7.0
    assert scales["clusterless_gmm"](gmm_reg_covar=4.0, waveform_std=7.0) == 2.0


def test_detector_alone_holds_the_mark_reference(run_data, fitted_detector):
    """Encoding models carry no reference; a saved detector keeps its own."""
    detector = fitted_detector
    assert all(
        "mark_reference" not in model for model in detector.encoding_model_.values()
    )
    restored = pickle.loads(pickle.dumps(detector))
    for original, copy in zip(
        detector.mark_reference_, restored.mark_reference_, strict=True
    ):
        assert (original is None) == (copy is None)
        if original is not None:
            np.testing.assert_array_equal(copy.location, original.location)
            np.testing.assert_array_equal(copy.scale, original.scale)
    edges = time_edges_from_centers(run_data["test_time"])
    np.testing.assert_array_equal(
        restored.compute_log_likelihood(
            run_data["test_time"],
            run_data["test_position"],
            run_data["test_spikes"],
            run_data["test_marks"],
            time_edges=edges,
        ),
        detector.compute_log_likelihood(
            run_data["test_time"],
            run_data["test_position"],
            run_data["test_spikes"],
            run_data["test_marks"],
            time_edges=edges,
        ),
    )


@pytest.mark.parametrize(
    ("location", "scale", "dof", "message"),
    [
        ([0.0, 1.0], [1.0], 3.0, "one scale per feature"),
        ([0.0, np.nan], [1.0, 1.0], 3.0, "finite"),
        ([0.0, 1.0], [1.0, 0.0], 3.0, "positive"),
        ([0.0, 1.0], [1.0, np.inf], 3.0, "positive"),
        ([0.0, 1.0], [1.0, 1.0], 0.0, "degrees of freedom"),
    ],
)
def test_mark_reference_rejects_invalid_parameters(location, scale, dof, message):
    with pytest.raises(ValidationError, match=message):
        MarkReference(np.asarray(location), np.asarray(scale), dof)


def test_mark_reference_parameters_are_read_only():
    reference = MarkReference(np.zeros(2), np.ones(2))
    with pytest.raises(ValueError, match="read-only"):
        reference.location[0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        reference.scale[0] = 2.0


def whole_array_log_density(reference, marks):
    """``MarkReference.log_density`` with every mark in one float64 expression."""
    nu = reference.degrees_of_freedom
    z = (np.asarray(marks, dtype=np.float64) - reference.location) / reference.scale
    log_normalizer = (
        gammaln(0.5 * (nu + 1.0)) - gammaln(0.5 * nu) - 0.5 * np.log(nu * np.pi)
    )
    return (
        z.shape[1] * log_normalizer
        - np.sum(np.log(reference.scale))
        - 0.5 * (nu + 1.0) * np.sum(np.log1p(z * z / nu), axis=1)
    )


def marks_and_reference(n_spikes, n_features):
    """Marks about 1000, and a reference whose features differ in scale."""
    rng = np.random.default_rng(3)
    marks = 1000.0 + 300.0 * rng.normal(size=(n_spikes, n_features))
    return marks, MarkReference(
        np.linspace(900.0, 1100.0, n_features), np.geomspace(1.0, 100.0, n_features)
    )


# Fewer spikes than a block, either side of one block, a lone spike after two
# blocks, and features so many that a block holds its least, two spikes.
@pytest.mark.parametrize(
    ("n_spikes", "n_features"),
    [
        *((n, 4) for n in (0, 1, 2, 300)),
        *((_BLOCK_VALUES + extra, 1) for extra in (-1, 0, 1)),
        *((_BLOCK_VALUES // 32 + extra, 32) for extra in (-1, 0, 1)),
        (2 * (_BLOCK_VALUES // 32) + 1, 32),
        *((n, _BLOCK_VALUES + 1) for n in (1, 2, 3)),
    ],
)
@pytest.mark.parametrize("dtype", ["f8", "f4", "i2", ">f8"])
@pytest.mark.parametrize("layout", ["C", "F", "strided"])
def test_log_density_in_blocks_equals_the_whole_array_formula(
    n_spikes, n_features, dtype, layout
):
    """Bit for bit, whatever the marks' dtype and memory layout.

    Every mark passes through the same float64 operations, and each spike's
    features are added in the same order.
    """
    marks, reference = marks_and_reference(n_spikes, n_features)
    marks = marks.astype(dtype)
    if layout == "strided":
        marks = marks.repeat(2, axis=0).repeat(2, axis=1)[::2, ::2]
    else:
        marks = np.array(marks, order=layout)
    before = marks.copy()
    actual = reference.log_density(marks)
    assert actual.dtype == np.float64
    np.testing.assert_array_equal(actual, whole_array_log_density(reference, marks))
    np.testing.assert_array_equal(marks, before)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_log_density_of_a_non_finite_mark_stays_in_its_spike(value):
    marks, reference = marks_and_reference(_BLOCK_VALUES // 4 + 10, 4)
    marks[_BLOCK_VALUES // 4, 1] = value
    actual = reference.log_density(marks)
    assert np.flatnonzero(~np.isfinite(actual)).tolist() == [_BLOCK_VALUES // 4]
    np.testing.assert_array_equal(actual, whole_array_log_density(reference, marks))


@pytest.mark.parametrize("shape", [(4,), (3, 5), (0, 5), (2, 4, 1)])
def test_log_density_rejects_marks_of_another_shape(shape):
    _, reference = marks_and_reference(1, 4)
    with pytest.raises(ValidationError, match="do not match a mark reference"):
        reference.log_density(np.zeros(shape))


def test_log_density_holds_a_block_of_marks_not_a_copy_of_them():
    """Its working memory stays below the marks' size, however many spikes."""
    marks, reference = marks_and_reference(32 * _BLOCK_VALUES // 4, 4)
    tracemalloc.start()
    try:
        reference.log_density(marks)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < marks.nbytes


@pytest.mark.parametrize("bad", [np.nan, -1.0, np.inf])
def test_fit_mark_reference_rejects_invalid_weights(bad):
    marks = np.arange(6.0).reshape(3, 2)
    with pytest.raises(ValidationError, match="weights"):
        fit_mark_reference(marks, np.array([bad, 1.0, 1.0]), 24.0)


@pytest.mark.parametrize(
    ("marks", "weights"),
    [
        (np.zeros((3, 2)), np.ones(2)),
        (np.zeros((3, 2)), np.ones(4)),
        (np.zeros((3, 2)), np.ones((3, 1))),
        (np.zeros(3), np.ones(3)),
    ],
    ids=["fewer-weights", "more-weights", "2-d-weights", "1-d-marks"],
)
def test_fit_mark_reference_rejects_unpaired_rows(marks, weights):
    """One weight per training spike, or the rows of the two do not pair."""
    with pytest.raises(ValidationError, match="electrode 4") as error:
        fit_mark_reference(marks, weights, 24.0, electrode=4)
    assert str(marks.shape) in str(error.value)


def test_fit_mark_reference_rejects_kernel_scale_per_other_features():
    marks = np.arange(6.0).reshape(3, 2)
    with pytest.raises(ValidationError, match="kernel_scale") as error:
        fit_mark_reference(marks, np.ones(3), np.array([24.0, 24.0, 24.0]), 1)
    assert "(3,)" in str(error.value)


def test_reference_uses_requested_environments_every_group_and_the_weights():
    """The reference spans every encoding group of the modelled environments,
    weighted by the fit's weights, and ignores environments no state models."""
    # Pins the cell layout this test was written against: the final assertion
    # needs the masked, weighted mean to differ from the plain mean by more
    # than rtol=1e-3, which the default on-track layout does not give at seed 3.
    sim = make_simulated_run_data(
        n_runs=1, seed=3, place_field_means=np.arange(0, 200, 10)
    )
    time, position = sim.position_time, sim.position
    detector = ClusterlessDecoder(
        clusterless_algorithm_params={"disable_progress_bar": True}
    ).fit(time, position, sim.spike_times, sim.spike_waveform_features)
    detector.observation_models = [
        ObservationModel(encoding_group=0),
        ObservationModel(encoding_group=1),
    ]
    n = time.shape[0]
    groups = np.where(np.arange(n) < n // 2, 0, 1)
    environments = np.where(np.arange(n) < n // 4, "unmodelled", "")
    weights = np.linspace(0.2, 1.0, n)
    detector.fit_encoding_model(
        time,
        position,
        sim.spike_times,
        sim.spike_waveform_features,
        encoding_group_labels=groups,
        environment_labels=environments,
        weights=weights,
    )
    sample_weights = weights * (environments == "")
    for times, marks, reference in zip(
        sim.spike_times,
        sim.spike_waveform_features,
        detector.mark_reference_,
        strict=True,
    ):
        # Every simulated spike falls on a position sample, so its weight is
        # that sample's, read directly rather than through the interpolation
        # the fit uses.
        sample = np.searchsorted(time, times)
        np.testing.assert_array_equal(time[sample], times)
        spike_weights = sample_weights[sample]
        expected = spike_weights @ marks / spike_weights.sum()
        np.testing.assert_allclose(reference.location, expected, **FLOAT64_ROUNDING)
        # The masked environment and the weights both move the centre.
        assert not np.allclose(
            reference.location, marks.mean(axis=0), rtol=WEIGHTING_SHIFT_RTOL
        )
