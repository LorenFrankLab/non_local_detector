import numpy as np
import pytest
from record import scores

from tests.conftest import (
    FLOAT32_RELATIVE,
    FLOAT64_ROUNDING,
    approx,
)

NAN = np.nan
# Local and No-Spike have one bin without a position; each non-local state has
# four bins at 0, 10, 20 and 30 cm, the last off the track (NaN posterior).
BIN_STATES = np.array(
    ["Local", "No-Spike"] + ["Non-Local Continuous"] * 4 + ["Non-Local Fragmented"] * 4
)
BIN_POSITIONS = np.array([NAN, NAN, 0, 10, 20, 30, 0, 10, 20, 30])[:, None]
STATE_NAMES = ["Local", "No-Spike", "Non-Local Continuous", "Non-Local Fragmented"]


def _row(local, no_spike, continuous, fragmented):
    return [local, no_spike, *continuous, NAN, *fragmented, NAN]


@pytest.fixture
def hand_built():
    posterior = np.array(
        [
            # Non-local mass 0.55, most at 10 cm.
            _row(0.4, 0.05, [0.0, 0.3, 0.0], [0.0, 0.0, 0.25]),
            # Mostly Local; the non-local remainder peaks at 20 cm.
            _row(0.9, 0.0, [0.0, 0.0, 0.06], [0.04, 0.0, 0.0]),
            # Almost no non-local probability, peaking at 0 cm.
            _row(1.0, 0.0, [1e-30, 0.0, 0.0], [0.0, 0.0, 5e-31]),
            # No non-local probability at all: excluded and counted.
            _row(1.0, 0.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            # Below the speed threshold: not scored.
            _row(0.0, 0.0, [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
            # Animal position unknown: not scored, and not an excluded bin.
            _row(0.0, 0.0, [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]),
        ],
        dtype=np.float32,
    )
    animal = np.array([12.0, 20.0, 4.0, 0.0, 0.0, NAN])[:, None]
    speed = np.array([10.0, 10.0, 10.0, 10.0, 2.0, 10.0])
    return posterior, animal, speed


def test_position_error_on_a_hand_built_posterior(hand_built):
    posterior, animal, speed = hand_built
    summed, positions = scores.position_posterior(
        posterior, BIN_STATES, BIN_POSITIONS, scores.NON_LOCAL_STATES
    )
    np.testing.assert_array_equal(positions[:, 0], [0, 10, 20, 30])
    assert summed.dtype == np.float64

    error = scores.position_error(summed, positions, animal, speed, 4.0)
    # Errors 2, 0 and 4 cm in the three scored bins.
    assert error.median_cm == approx(2.0, FLOAT64_ROUNDING)
    np.testing.assert_array_equal(error.scored, [True, True, True, False, False, False])
    # Only the running bin with no non-local probability.
    assert error.n_excluded == 1
    assert np.isfinite(error.median_cm)


def test_position_error_is_euclidean_in_two_dimensions():
    posterior = np.array([[0.0, 1.0]], dtype=np.float32)
    bin_states = np.array(["Continuous", "Continuous"])
    bin_positions = np.array([[0.0, 0.0], [3.0, 4.0]])
    summed, positions = scores.position_posterior(
        posterior, bin_states, bin_positions, ("Continuous",)
    )
    error = scores.position_error(summed, positions, np.zeros((1, 2)), [5.0], 4.0)
    assert error.median_cm == approx(5.0, FLOAT64_ROUNDING)


def test_position_error_is_nan_without_scored_bins(hand_built):
    # Computed but undefined: NaN, not None (None means no posterior at all).
    posterior, animal, _ = hand_built
    summed, positions = scores.position_posterior(
        posterior, BIN_STATES, BIN_POSITIONS, scores.NON_LOCAL_STATES
    )
    error = scores.position_error(summed, positions, animal, np.zeros(6), 4.0)
    assert isinstance(error.median_cm, float)
    assert np.isnan(error.median_cm)
    assert error.n_excluded == 0


def test_position_error_is_nan_when_every_running_bin_is_excluded():
    summed = np.zeros((3, 2))
    error = scores.position_error(
        summed, np.array([[0.0], [1.0]]), np.zeros((3, 1)), [5.0, 5.0, 0.0], 4.0
    )
    assert np.isnan(error.median_cm)
    assert error.n_excluded == 2


def test_summed_states_must_share_one_grid():
    bin_states = np.array(["A", "A", "B"])
    bin_positions = np.array([[0.0], [1.0], [0.0]])
    with pytest.raises(ValueError, match="grid"):
        scores.position_posterior(
            np.zeros((1, 3)), bin_states, bin_positions, ("A", "B")
        )


def test_probability_share_over_the_scored_bins():
    state_probabilities = np.array(
        [[0.5, 0.1, 0.3, 0.1], [0.9, 0.0, 0.05, 0.05], [0.0, 0.0, 1.0, 0.0]]
    )
    share = scores.probability_share(
        state_probabilities,
        STATE_NAMES,
        scores.NON_LOCAL_STATES,
        np.array([True, True, False]),
    )
    assert share == approx((0.4 + 0.1) / 2, FLOAT64_ROUNDING)


def test_probability_share_is_nan_without_scored_bins():
    share = scores.probability_share(
        np.full((2, 4), 0.25), STATE_NAMES, scores.NON_LOCAL_STATES, np.zeros(2, bool)
    )
    assert isinstance(share, float)
    assert np.isnan(share)


def test_log_likelihood_per_second():
    assert scores.log_likelihood_per_second(-500.0, 1000, 0.002) == approx(
        -250.0, FLOAT64_ROUNDING
    )


@pytest.fixture
def clean():
    state_probabilities = np.array([[0.5, 0.5], [0.25, 0.75]], dtype=np.float32)
    posterior = np.array([[0.5, 0.5, NAN], [0.25, 0.75, NAN]], dtype=np.float32)
    is_interior = np.array([True, True, False])
    return state_probabilities, posterior, is_interior


def test_invariants_pass_on_clean_outputs(clean):
    checks, ok = scores.invariants(*clean)
    assert ok
    assert checks == {
        "rows_sum_to_one_max_deviation": approx(0.0, FLOAT64_ROUNDING),
        "state_probabilities_in_range": True,
        "nan_outside_off_track": 0,
        "inf_count": 0,
    }


def test_invariants_without_a_posterior(clean):
    state_probabilities, _, _ = clean
    checks, ok = scores.invariants(state_probabilities, None, None)
    assert ok
    assert checks["nan_outside_off_track"] == 0


@pytest.mark.parametrize(
    ("plant", "check", "expected"),
    [
        (lambda s, p: p.__setitem__((0, 0), 0.6), "rows_sum_to_one_max_deviation", 0.1),
        (
            lambda s, p: s.__setitem__((1, 1), 1.5),
            "state_probabilities_in_range",
            False,
        ),
        (
            lambda s, p: s.__setitem__((1, 1), -0.5),
            "state_probabilities_in_range",
            False,
        ),
        (lambda s, p: p.__setitem__((1, 0), NAN), "nan_outside_off_track", 1),
        (lambda s, p: s.__setitem__((0, 0), NAN), "nan_outside_off_track", 1),
        (lambda s, p: p.__setitem__((0, 1), np.inf), "inf_count", 1),
        (lambda s, p: p.__setitem__((0, 2), -np.inf), "inf_count", 1),
    ],
    ids=[
        "row-sum",
        "above-one",
        "below-zero",
        "nan-posterior",
        "nan-state",
        "inf-posterior",
        "inf-off-track",
    ],
)
def test_each_invariant_catches_a_planted_violation(clean, plant, check, expected):
    state_probabilities, posterior, is_interior = clean
    plant(state_probabilities, posterior)
    checks, ok = scores.invariants(state_probabilities, posterior, is_interior)
    assert not ok
    # The planted values are float32, so the row-sum deviation carries float32
    # rounding (0.6 + 0.5 - 1 is 0.1 + 2.4e-8).
    assert checks[check] == approx(expected, FLOAT32_RELATIVE)


def test_sampled_rows_keep_every_row_of_a_small_posterior():
    np.testing.assert_array_equal(scores.sampled_rows(1000, 300), np.arange(1000))


def test_sampled_rows_of_a_large_posterior():
    n_rows, n_columns = 709_321, 800
    rows = scores.sampled_rows(n_rows, n_columns)
    step = int(np.ceil(n_rows * n_columns / 25_000_000))
    assert step == 23
    assert set(range(2048)) <= set(rows)
    assert set(range(n_rows - 2048, n_rows)) <= set(rows)
    assert set(range(0, n_rows, step)) <= set(rows)
    assert np.all(np.diff(rows) > 0)
    assert len(rows) == len(
        set(range(2048))
        | set(range(n_rows - 2048, n_rows))
        | set(range(0, n_rows, step))
    )


def _error_with(distances):
    distances = np.asarray(distances, dtype=float)
    summed = np.zeros((len(distances), len(distances)))
    summed[np.arange(len(distances)), np.arange(len(distances))] = 1.0
    positions = distances[:, None]  # bin i at the distance itself
    return scores.position_error(
        summed,
        positions,
        np.zeros((len(distances), 1)),
        np.full(len(distances), 5.0),
        4.0,
    )


def test_pooled_position_error_is_the_median_of_the_pooled_bins():
    first, second = _error_with([1.0, 2.0, 3.0]), _error_with([10.0])
    assert (first.median_cm, second.median_cm) == (2.0, 10.0)
    pooled = scores.pooled_position_error([first, second])
    # Pooled bins 1, 2, 3, 10: median 2.5; the mean of medians would be 6.
    assert pooled.median_cm == approx(2.5, FLOAT64_ROUNDING)
    assert pooled.n_excluded == first.n_excluded + second.n_excluded
    np.testing.assert_array_equal(pooled.distances, [1.0, 2.0, 3.0, 10.0])


def test_pooled_position_error_without_scored_bins_is_nan():
    empty = scores.position_error(
        np.zeros((2, 1)), np.zeros((1, 1)), np.zeros((2, 1)), [5.0, 5.0], 4.0
    )
    pooled = scores.pooled_position_error([empty, empty])
    assert np.isnan(pooled.median_cm)
    assert pooled.n_excluded == 4
