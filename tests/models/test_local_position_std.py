"""Tests for local_position_std parameter on detector classes.

Tests cover:
- Parameter acceptance (None default, positive values)
- Validation rejection (zero, negative values)
- Parameter storage on instance
- The default (None: a one-bin Local state)
- State index allocation (multi-bin vs single-bin local)
- Initial conditions (uniform over all bins for multi-bin local)
- Continuous transitions (auto-upgrade Discrete, n-bin to 1-bin)
"""

import numpy as np
import pytest

from non_local_detector import time_edges_from_centers
from non_local_detector._validation import PROBABILITY_SUM_TOLERANCE
from non_local_detector.continuous_state_transitions import (
    Identity,
    RandomWalk,
    TransitionContext,
    Uniform,
)
from non_local_detector.exceptions import ValidationError
from non_local_detector.models import (
    NonLocalClusterlessDetector,
    NonLocalSortedSpikesDetector,
)
from non_local_detector.models._state_space import (
    StateSpace,
    continuous_state_transitions,
    initial_conditions,
    recorded_layout_parameters,
    state_layout,
)
from non_local_detector.transition_operators import DEFAULT_MAX_DENSE_BYTES
from tests.conftest import (
    FLOAT32_RELATIVE,
    FLOAT32_ROUNDING,
    FLOAT64_RELATIVE,
    FLOAT64_ROUNDING,
    tolerance,
    uniform_density_scaling,
)
from tests.models._helpers import make_two_arm_track

# Float32 log kernels relative to their peak (down to -4.9): 2.4e-7 measured.
LOG_KERNEL_FLOAT32 = {"rtol": 0.0, "atol": 3e-6}

DETECTOR_CLASSES = [NonLocalSortedSpikesDetector, NonLocalClusterlessDetector]
DETECTOR_IDS = ["sorted", "clusterless"]

# Model-level tolerances (not rounding).
# The kernel's peak position is limited by the bin size and graph geometry.
PEAK_POSITION_TOLERANCE_CM = 10.0
# A kernel this close to constant would be flat, not Gaussian.
FLAT_KERNEL_ATOL = 1e-3


def _fit_state_space(detector, position, transition_representation="dense"):
    """Fit the environments, initial conditions and state space as ``fit`` does."""
    detector.initialize_environments(position)
    state_ind, bin_sizes, is_track_interior = state_layout(
        detector.observation_models, detector.environments_, detector.local_position_std
    )
    detector.continuous_initial_conditions_, detector.initial_conditions_ = (
        initial_conditions(
            observation_models=detector.observation_models,
            continuous_initial_conditions_types=detector.continuous_initial_conditions_types,
            environments=detector.environments_,
            local_position_std=detector.local_position_std,
            state_names=detector.state_names,
            discrete_initial_conditions=detector.discrete_initial_conditions,
            state_ind=state_ind,
            is_track_interior=is_track_interior,
        )
    )
    transitions, operator = continuous_state_transitions(
        detector.continuous_transition_types,
        detector.environments_,
        detector.observation_models,
        detector.local_position_std,
        state_ind,
        bin_sizes,
        context=TransitionContext(position),
        transition_representation=transition_representation,
    )
    detector.state_space_ = StateSpace(
        **recorded_layout_parameters(detector),
        state_ind=state_ind,
        bin_sizes=bin_sizes,
        is_track_interior=is_track_interior,
        continuous_transitions=transitions,
        transition_operator=operator,
        transition_representation=transition_representation,
        max_dense_transition_bytes=DEFAULT_MAX_DENSE_BYTES,
    )


class TestLocalPositionStdValidation:
    """Test local_position_std parameter validation."""

    @pytest.mark.parametrize("detector_cls", DETECTOR_CLASSES, ids=DETECTOR_IDS)
    def test_default_is_none(self, detector_cls):
        """Default local_position_std is None (a one-bin Local state)."""
        detector = detector_cls()
        assert detector.local_position_std is None

    # 0.0 is delta-kernel mode
    @pytest.mark.parametrize("value", [5.0, 0.0], ids=["positive", "zero"])
    @pytest.mark.parametrize("detector_cls", DETECTOR_CLASSES, ids=DETECTOR_IDS)
    def test_nonnegative_value_accepted(self, detector_cls, value):
        """Positive and zero local_position_std values are accepted."""
        detector = detector_cls(local_position_std=value)
        assert detector.local_position_std == value

    def test_small_positive_value_accepted(self):
        """Small positive local_position_std values are accepted."""
        detector = NonLocalSortedSpikesDetector(local_position_std=0.01)
        assert detector.local_position_std == 0.01

    @pytest.mark.parametrize("detector_cls", DETECTOR_CLASSES, ids=DETECTOR_IDS)
    def test_negative_rejected(self, detector_cls):
        """Negative local_position_std is rejected with ValidationError."""
        with pytest.raises(
            ValidationError, match="local_position_std must be non-negative"
        ):
            detector_cls(local_position_std=-1.0)

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_nonfinite_rejected(self, bad):
        """NaN/Inf local_position_std is rejected.

        A bare ``< 0`` check silently accepts these (``nan < 0`` and
        ``inf < 0`` are both ``False``); a non-finite width would then divide
        the kernel by ``nan``/``inf``.
        """
        with pytest.raises(ValidationError, match="must be finite"):
            NonLocalSortedSpikesDetector(local_position_std=bad)

    def test_float32_square_underflow_rejected(self):
        """A positive width whose float32 square underflows to 0 is rejected.

        The kernel evaluates ``-0.5 * d**2 / sigma**2`` in float32; below
        ``sqrt(float32 tiny)`` (~1.085e-19) ``sigma**2`` flushes to 0 under JAX
        FTZ, a silent divide-by-zero. Callers wanting a delta pass ``0.0``.
        """
        f32_min_sigma = float(np.sqrt(np.finfo(np.float32).tiny))
        with pytest.raises(ValidationError, match="underflow"):
            NonLocalSortedSpikesDetector(local_position_std=f32_min_sigma / 10)

    def test_smallest_representable_width_accepted(self):
        """A width at the float32-square threshold is accepted (boundary)."""
        f32_min_sigma = float(np.sqrt(np.finfo(np.float32).tiny))
        detector = NonLocalSortedSpikesDetector(local_position_std=f32_min_sigma)
        assert detector.local_position_std == f32_min_sigma


class TestMultiBinLocalStateIndex:
    """Test the fitted state bins with multi-bin local."""

    def test_default_local_gets_one_bin(self):
        """The default local_position_std=None gives the Local state 1 bin."""
        detector = NonLocalSortedSpikesDetector()
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        _fit_state_space(detector, position)

        # Default NonLocal model: state 0 = Local (1 bin),
        # state 1 = No-Spike (1 bin), states 2,3 = Non-Local (spatial bins)
        assert detector.bin_sizes_[0] == 1

    def test_multibin_local_gets_spatial_bins(self):
        """Multi-bin local (local_position_std set) gets same bins as non-local."""
        detector = NonLocalSortedSpikesDetector(local_position_std=5.0)
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        _fit_state_space(detector, position)

        # Local state should now have the same number of bins as the non-local
        # states (states 2 and 3)
        local_bins = detector.bin_sizes_[0]
        nonlocal_bins = detector.bin_sizes_[2]
        assert local_bins == nonlocal_bins
        assert local_bins > 1

    def test_multibin_local_state_ind_correct(self):
        """Multi-bin local state_ind_ maps all local bins to state 0."""
        detector = NonLocalSortedSpikesDetector(local_position_std=5.0)
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        _fit_state_space(detector, position)

        n_local_bins = detector.bin_sizes_[0]
        # First n_local_bins entries in state_ind_ should all be 0 (local state)
        assert np.all(detector.state_ind_[:n_local_bins] == 0)

    def test_multibin_local_has_interior_mask(self):
        """Multi-bin local state gets correct track interior mask."""
        detector = NonLocalSortedSpikesDetector(local_position_std=5.0)
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        _fit_state_space(detector, position)

        n_local_bins = detector.bin_sizes_[0]
        local_interior = detector.is_track_interior_state_bins_[:n_local_bins]
        # Should match the environment's track interior
        env = detector.environments_[0]
        expected_interior = env.is_track_interior_.ravel()
        np.testing.assert_array_equal(local_interior, expected_interior)


class TestMultiBinLocalInitialConditions:
    """Test the fitted initial conditions with multi-bin local."""

    def test_default_local_initial_condition_is_one(self):
        """The default local_position_std=None gives the Local state initial
        condition [1.0]."""
        detector = NonLocalSortedSpikesDetector()
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        _fit_state_space(detector, position)

        # The single Local bin carries all of the Local state's mass.
        np.testing.assert_array_equal(
            detector.continuous_initial_conditions_[detector.state_ind_ == 0], [1.0]
        )

    def test_multibin_local_gets_uniform_initial_conditions(self):
        """Multi-bin local gets uniform initial conditions over all bins."""
        detector = NonLocalSortedSpikesDetector(local_position_std=5.0)
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        _fit_state_space(detector, position)

        n_local_bins = detector.bin_sizes_[0]
        assert n_local_bins > 1

        # Extract the initial conditions for the local state bins
        local_ic = detector.continuous_initial_conditions_[:n_local_bins]
        # Should be uniform (all equal) and sum to 1
        bound = tolerance(local_ic.dtype == np.float64)
        assert np.allclose(local_ic, local_ic[0], **bound)
        assert np.isclose(local_ic.sum(), 1.0, **bound)


class TestMultiBinLocalContinuousTransitions:
    """Test continuous state transitions with multi-bin local."""

    def test_multibin_local_to_nospike_transition_shape(self):
        """Local (multi-bin) -> No-Spike (1-bin) transition has correct shape."""
        detector = NonLocalSortedSpikesDetector(local_position_std=5.0)
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        _fit_state_space(detector, position)

        # State 0 = Local (multi-bin), State 1 = No-Spike (1-bin)
        n_local_bins = detector.bin_sizes_[0]
        assert n_local_bins > 1

        # Extract the transition block from local -> no-spike
        local_mask = detector.state_ind_ == 0
        nospike_mask = detector.state_ind_ == 1
        block = detector.continuous_state_transitions_[np.ix_(local_mask, nospike_mask)]

        # Shape should be (n_local_bins, 1), all values 1.0
        assert block.shape == (n_local_bins, 1)
        np.testing.assert_allclose(block, 1.0, **FLOAT64_ROUNDING)

    def test_discrete_auto_upgraded_to_uniform_for_multibin_local(self):
        """Discrete() is auto-upgraded to Uniform() for multi-bin local transitions."""
        detector = NonLocalSortedSpikesDetector(local_position_std=5.0)
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        _fit_state_space(detector, position)

        # The Local->Local Discrete() becomes Uniform() over the Local bins
        # (all interior on this open-field grid).
        n_local_bins = detector.bin_sizes_[0]
        local_mask = detector.state_ind_ == 0
        block = detector.continuous_state_transitions_[np.ix_(local_mask, local_mask)]
        assert block.shape == (n_local_bins, n_local_bins)
        np.testing.assert_allclose(block, 1.0 / n_local_bins, **FLOAT64_RELATIVE)

    def test_nonlocal_discrete_transitions_unaffected(self):
        """Non-local Discrete() transitions are not affected by local_position_std."""
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        detector = NonLocalSortedSpikesDetector(local_position_std=5.0)
        _fit_state_space(detector, position)
        default = NonLocalSortedSpikesDetector()
        _fit_state_space(default, position)

        # States 1 (No-Spike), 2 and 3 (Non-Local) do not involve the Local
        # state, so every block among them matches the default detector.
        def block(model, from_state, to_state):
            return model.continuous_state_transitions_[
                np.ix_(model.state_ind_ == from_state, model.state_ind_ == to_state)
            ]

        np.testing.assert_array_equal(block(detector, 1, 1), [[1.0]])
        for from_state in (1, 2, 3):
            for to_state in (1, 2, 3):
                np.testing.assert_array_equal(
                    block(detector, from_state, to_state),
                    block(default, from_state, to_state),
                    err_msg=f"block ({from_state}, {to_state})",
                )

    def test_default_local_transition_is_one_by_one_identity(self):
        """The default local_position_std=None keeps Discrete() as 1x1 identity."""
        detector = NonLocalSortedSpikesDetector()
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        _fit_state_space(detector, position)

        # Local state should have 1 bin, transition is 1x1
        assert detector.bin_sizes_[0] == 1
        local_mask = detector.state_ind_ == 0
        block = detector.continuous_state_transitions_[np.ix_(local_mask, local_mask)]
        assert block.shape == (1, 1)
        assert block[0, 0] == 1.0

    def test_full_transition_matrix_stochastic(self):
        """Full continuous transition matrix is row-stochastic for multi-bin local."""
        detector = NonLocalSortedSpikesDetector(local_position_std=5.0)
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        _fit_state_space(detector, position)

        T = detector.continuous_state_transitions_
        # Each row should sum to number of discrete states that row can
        # transition to (but within each block, rows sum to 1)
        # Check individual blocks are stochastic
        for from_state in range(detector.n_discrete_states_):
            for to_state in range(detector.n_discrete_states_):
                from_mask = detector.state_ind_ == from_state
                to_mask = detector.state_ind_ == to_state
                block = T[np.ix_(from_mask, to_mask)]
                if block.sum() > 0:  # Only check non-zero blocks
                    row_sums = block.sum(axis=1)
                    np.testing.assert_allclose(
                        row_sums,
                        1.0,
                        err_msg=f"Block ({from_state},{to_state}) not stochastic",
                        **uniform_density_scaling(),
                    )


class _RampInitialConditions:
    """Initial conditions rising linearly across the interior bins."""

    def make_initial_conditions(self, observation_model, environments):
        interior = environments[0].is_track_interior_.ravel()
        ramp = np.where(interior, np.arange(interior.size) + 1.0, 0.0)
        return ramp / ramp.sum()


class _TiltedInitialConditions:
    """Uniform initial conditions with one interior bin raised and one lowered.

    The first interior bin is raised and the last lowered by ``departure``
    of the uniform value, so the values still sum to 1 and their largest
    relative departure from their mean is ``departure``.
    """

    def __init__(self, departure):
        self.departure = departure

    def make_initial_conditions(self, observation_model, environments):
        interior = environments[0].is_track_interior_.ravel()
        values = interior / interior.sum()
        first, last = np.flatnonzero(interior)[[0, -1]]
        values[first] *= 1 + self.departure
        values[last] *= 1 - self.departure
        return values


def _with_block_into(detector_cls, from_state, to_state, transition):
    """Default transition types of ``detector_cls`` with one block replaced."""
    types = [list(row) for row in detector_cls().continuous_transition_types]
    types[from_state][to_state] = transition
    return types


class TestMultiBinLocalRequiresUniformEntry:
    """The multi-bin Local likelihood adds ``log(n_interior_bins)`` to cancel a
    1/n chance of entering each Local bin. A block into Local that is not
    uniform does not cancel it: the Local evidence is then scaled by a factor
    between 0 and ``n_interior_bins`` per time step and the marginal
    likelihood is no longer a probability. So such blocks and initial
    conditions are refused."""

    @pytest.mark.parametrize("representation", ["dense", "structured"])
    @pytest.mark.parametrize("from_state", [0, 2], ids=["Local", "Non-Local"])
    @pytest.mark.parametrize(
        "transition", [RandomWalk(), Identity()], ids=["RandomWalk", "Identity"]
    )
    def test_non_uniform_block_into_multibin_local_raises(
        self, transition, from_state, representation
    ):
        detector = NonLocalSortedSpikesDetector(
            local_position_std=5.0,
            continuous_transition_types=_with_block_into(
                NonLocalSortedSpikesDetector, from_state, 0, transition
            ),
        )
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        with pytest.raises(ValidationError, match="into the multi-bin Local"):
            _fit_state_space(detector, position, representation)

    def test_error_names_the_refused_block(self):
        detector = NonLocalSortedSpikesDetector(
            local_position_std=5.0,
            continuous_transition_types=_with_block_into(
                NonLocalSortedSpikesDetector, 2, 0, RandomWalk()
            ),
        )
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        with pytest.raises(
            ValidationError, match=r"continuous_transition_types\[2\]\[0\]"
        ):
            _fit_state_space(detector, position)

    @pytest.mark.parametrize("representation", ["dense", "structured"])
    def test_any_block_from_no_spike_into_multibin_local_accepted(self, representation):
        """No-Spike has one bin, so its block into Local is uniform whatever
        its transition, and is not refused."""
        detector = NonLocalSortedSpikesDetector(
            local_position_std=5.0,
            continuous_transition_types=_with_block_into(
                NonLocalSortedSpikesDetector, 1, 0, RandomWalk()
            ),
        )
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        _fit_state_space(detector, position, representation)

        block = np.asarray(detector.continuous_state_transitions_)[
            np.ix_(detector.state_ind_ == 1, detector.state_ind_ == 0)
        ]
        np.testing.assert_allclose(
            block, 1.0 / detector.bin_sizes_[0], **FLOAT64_RELATIVE
        )

    def test_uniform_block_into_multibin_local_accepted(self):
        detector = NonLocalSortedSpikesDetector(
            local_position_std=5.0,
            continuous_transition_types=_with_block_into(
                NonLocalSortedSpikesDetector, 2, 0, Uniform()
            ),
        )
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        _fit_state_space(detector, position)

        block = detector.continuous_state_transitions_[
            np.ix_(detector.state_ind_ == 2, detector.state_ind_ == 0)
        ]
        np.testing.assert_allclose(
            block, 1.0 / detector.bin_sizes_[0], **FLOAT64_RELATIVE
        )

    def test_non_uniform_block_out_of_multibin_local_accepted(self):
        """Leaving Local does not touch the cancelled 1/n, so any block may."""
        detector = NonLocalSortedSpikesDetector(
            local_position_std=5.0,
            continuous_transition_types=_with_block_into(
                NonLocalSortedSpikesDetector, 0, 2, RandomWalk()
            ),
        )
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        _fit_state_space(detector, position)

        block = detector.continuous_state_transitions_[
            np.ix_(detector.state_ind_ == 0, detector.state_ind_ == 2)
        ]
        np.testing.assert_allclose(block.sum(axis=1), 1.0, **uniform_density_scaling())

    def test_non_uniform_initial_conditions_of_multibin_local_raise(self):
        initial_conditions_types = list(
            NonLocalSortedSpikesDetector().continuous_initial_conditions_types
        )
        initial_conditions_types[0] = _RampInitialConditions()
        detector = NonLocalSortedSpikesDetector(
            local_position_std=5.0,
            continuous_initial_conditions_types=initial_conditions_types,
        )
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        with pytest.raises(ValidationError, match="multi-bin Local"):
            _fit_state_space(detector, position)

    @pytest.mark.parametrize(
        ("fraction_of_tolerance", "refused"),
        [(0.99, False), (1.01, True)],
        ids=["just-inside", "just-outside"],
    )
    def test_initial_conditions_of_multibin_local_are_uniform_within_tolerance(
        self, fraction_of_tolerance, refused
    ):
        """An interior value may depart from the mean by up to
        ``PROBABILITY_SUM_TOLERANCE`` of it, relatively, and no further."""
        initial_conditions_types = list(
            NonLocalSortedSpikesDetector().continuous_initial_conditions_types
        )
        initial_conditions_types[0] = _TiltedInitialConditions(
            fraction_of_tolerance * PROBABILITY_SUM_TOLERANCE
        )
        detector = NonLocalSortedSpikesDetector(
            local_position_std=5.0,
            continuous_initial_conditions_types=initial_conditions_types,
        )
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        if refused:
            with pytest.raises(ValidationError, match="multi-bin Local"):
                _fit_state_space(detector, position)
        else:
            _fit_state_space(detector, position)

    def test_non_uniform_initial_conditions_of_multibin_local_of_zero_weight_accepted(
        self,
    ):
        """A Local state of discrete initial probability 0 adds nothing to the
        start, so its initial conditions are not checked for uniformity."""
        initial_conditions_types = list(
            NonLocalSortedSpikesDetector().continuous_initial_conditions_types
        )
        initial_conditions_types[0] = _RampInitialConditions()
        detector = NonLocalSortedSpikesDetector(
            local_position_std=5.0,
            continuous_initial_conditions_types=initial_conditions_types,
            discrete_initial_conditions=np.array([0.0, 1 / 3, 1 / 3, 1 / 3]),
        )
        position = np.linspace(0, 10, 11)[:, np.newaxis]
        _fit_state_space(detector, position)

        np.testing.assert_array_equal(
            detector.initial_conditions_[detector.state_ind_ == 0], 0.0
        )


class TestComputeLocalPositionKernel:
    """Test _compute_local_position_kernel method."""

    def _make_fitted_detector(self, local_position_std=5.0):
        """Create a detector with environments initialized for kernel testing."""
        detector = NonLocalSortedSpikesDetector(local_position_std=local_position_std)
        position = np.linspace(0, 100, 50)[:, np.newaxis]
        detector.initialize_environments(position)
        return detector, position

    def test_kernel_is_valid_log_probability(self):
        """Kernel exp sums to 1 per time step (valid log-probability)."""
        import jax.numpy as jnp

        detector, _position = self._make_fitted_detector(local_position_std=5.0)
        env = detector.environments_[0]

        n_time = 10
        time = np.linspace(0, 1, n_time)
        position_time = np.linspace(0, 1, 50)
        animal_position = np.linspace(10, 90, 50)[:, np.newaxis]

        log_kernel = detector._compute_local_position_kernel(
            jnp.array(time),
            jnp.array(position_time),
            jnp.array(animal_position),
            env,
            detector.local_position_std,
        )

        # exp(log_kernel) should sum to n_interior_bins per time step
        # (scaled to compensate for 1/n_bins uniform continuous IC).
        # JAX computes in float32, so use rtol=1e-5.
        probs = np.exp(np.asarray(log_kernel))
        row_sums = probs.sum(axis=1)
        n_interior = int(env.is_track_interior_.sum())
        np.testing.assert_allclose(row_sums, n_interior, **FLOAT32_ROUNDING)

    def test_kernel_peak_at_nearest_bin(self):
        """Kernel peak is at the bin nearest to animal position."""
        import jax.numpy as jnp

        detector, _position = self._make_fitted_detector(local_position_std=5.0)
        env = detector.environments_[0]

        # Animal at position 50
        time = np.array([0.5])
        position_time = np.array([0.0, 1.0])
        animal_position = np.array([[50.0], [50.0]])

        log_kernel = detector._compute_local_position_kernel(
            jnp.array(time),
            jnp.array(position_time),
            jnp.array(animal_position),
            env,
            detector.local_position_std,
        )

        # Find the bin center closest to 50
        is_interior = env.is_track_interior_.ravel()
        bin_centers = env.place_bin_centers_[is_interior].ravel()
        nearest_bin_idx = np.argmin(np.abs(bin_centers - 50.0))

        # The kernel peak should be at or near the nearest bin
        peak_idx = int(jnp.argmax(log_kernel[0]))
        assert abs(peak_idx - nearest_bin_idx) <= 1

    def test_kernel_narrows_with_smaller_std(self):
        """Kernel concentrates more with smaller local_position_std."""
        import jax.numpy as jnp

        time = np.array([0.5])
        position_time = np.array([0.0, 1.0])
        animal_position = np.array([[50.0], [50.0]])

        # Wide kernel
        det_wide, _ = self._make_fitted_detector(local_position_std=20.0)
        env = det_wide.environments_[0]
        log_kernel_wide = det_wide._compute_local_position_kernel(
            jnp.array(time),
            jnp.array(position_time),
            jnp.array(animal_position),
            env,
            det_wide.local_position_std,
        )

        # Narrow kernel
        det_narrow, _ = self._make_fitted_detector(local_position_std=2.0)
        env_n = det_narrow.environments_[0]
        log_kernel_narrow = det_narrow._compute_local_position_kernel(
            jnp.array(time),
            jnp.array(position_time),
            jnp.array(animal_position),
            env_n,
            det_narrow.local_position_std,
        )

        # Narrow kernel should have higher peak (more concentrated)
        assert float(jnp.max(log_kernel_narrow)) > float(jnp.max(log_kernel_wide))

    def test_kernel_output_shape(self):
        """Output shape is (n_time, n_interior_bins)."""
        import jax.numpy as jnp

        detector, _position = self._make_fitted_detector(local_position_std=5.0)
        env = detector.environments_[0]

        n_time = 7
        time = np.linspace(0, 1, n_time)
        position_time = np.linspace(0, 1, 50)
        animal_position = np.linspace(10, 90, 50)[:, np.newaxis]

        log_kernel = detector._compute_local_position_kernel(
            jnp.array(time),
            jnp.array(position_time),
            jnp.array(animal_position),
            env,
            detector.local_position_std,
        )

        n_interior = int(env.is_track_interior_.sum())
        assert log_kernel.shape == (n_time, n_interior)

    def test_kernel_with_track_graph(self):
        """Kernel uses track graph distances when track graph is available."""
        import jax.numpy as jnp
        import networkx as nx

        from non_local_detector.environment import Environment

        # Create a simple 1D linear track with track graph
        track_graph = nx.Graph()
        track_graph.add_node(0, pos=(0.0, 0.0))
        track_graph.add_node(1, pos=(100.0, 0.0))
        track_graph.add_edge(0, 1, distance=100.0, edge_id=0)

        env = Environment(
            environment_name="",
            place_bin_size=5.0,
            track_graph=track_graph,
            edge_order=[(0, 1)],
            edge_spacing=0.0,
        )
        position_1d = np.linspace(0, 100, 50)
        env = env.fit_place_grid(position_1d, infer_track_interior=True)

        detector = NonLocalSortedSpikesDetector(local_position_std=10.0)
        detector.environments_ = (env,)

        # Animal at position 50
        time = np.array([0.5])
        position_time = np.array([0.0, 1.0])
        animal_position = np.array([[50.0], [50.0]])

        log_kernel = detector._compute_local_position_kernel(
            jnp.array(time),
            jnp.array(position_time),
            jnp.array(animal_position),
            env,
            detector.local_position_std,
        )

        log_kernel_np = np.asarray(log_kernel)
        # Should be finite (no NaN from track graph path)
        assert np.all(np.isfinite(log_kernel_np))
        # Should sum to n_interior_bins in probability space
        is_interior = env.is_track_interior_.ravel()
        n_interior = int(is_interior.sum())
        np.testing.assert_allclose(
            np.exp(log_kernel_np[0]).sum(), n_interior, **FLOAT32_ROUNDING
        )
        # Peak should be near position 50
        bin_centers = env.place_bin_centers_[is_interior].ravel()
        peak_idx = int(np.argmax(log_kernel_np[0]))
        assert abs(bin_centers[peak_idx] - 50.0) < PEAK_POSITION_TOLERANCE_CM

    def test_gaussian_kernel_at_arm_junction_centers_on_nearest_interior(self):
        """Animal at an arm-end linear coord snaps, kernel centers on arm's last bin.

        get_linearized_position places an animal at an arm endpoint at the
        arm's linear length, which equals a gap-bin edge. get_bin_ind snaps
        it to the arm's last interior bin rather than the gap bin, so the
        Gaussian concentrates there instead of falling back to a flat row.
        """
        import jax.numpy as jnp

        env = make_two_arm_track()

        detector = NonLocalSortedSpikesDetector(local_position_std=10.0)
        detector.environments_ = (env,)

        # Position exactly on the arm-A-end edge.
        is_interior = env.is_track_interior_.ravel()
        first_gap = int(np.where(~is_interior)[0][0])
        arm_end = float(env.edges_[0][first_gap])

        time = np.array([0.5])
        position_time = np.array([0.0, 1.0])
        animal_position = np.array([[arm_end], [arm_end]])

        log_kernel = detector._compute_local_position_kernel(
            jnp.array(time),
            jnp.array(position_time),
            jnp.array(animal_position),
            env,
            detector.local_position_std,
        )
        lk = np.asarray(log_kernel)

        # Kernel must NOT be uniform — snap brings the Gaussian to arm A's
        # last interior bin, so adjacent-arm-A bins are weighted more than
        # far-arm-A bins, and unreachable arm-B bins get zero probability.
        assert not np.allclose(lk[0], lk[0, 0], atol=FLAT_KERNEL_ATOL), (
            "Kernel is uniform. Expected a Gaussian "
            f"centered on the snapped bin. Got: {lk[0]}"
        )
        # Peak should be at the arm-A side of the gap (the snapped bin).
        interior_bin_indices = np.where(is_interior)[0]
        arm_a_last_interior = int(
            interior_bin_indices[np.sum(interior_bin_indices < first_gap) - 1]
        )
        # Among interior-only indexing (kernel is shape (n_time, n_interior)):
        n_arm_a_interior = int(np.sum(interior_bin_indices < first_gap))
        expected_peak = n_arm_a_interior - 1
        peak = int(np.argmax(lk[0]))
        assert peak == expected_peak, (
            f"Expected peak at interior-index {expected_peak} (arm-A last bin "
            f"{arm_a_last_interior}), got peak at {peak}"
        )
        # Arm-B interior bins are unreachable from the snapped arm-A bin
        # (the two arms are a disconnected graph). They must get -inf
        # log-probability, so exp() = 0 — no Gaussian bleed across the gap.
        arm_b_log_kernel = lk[0, n_arm_a_interior:]
        assert np.all(np.isneginf(arm_b_log_kernel)), (
            "Arm-B bins should be unreachable from arm A; expected -inf "
            f"log-probability, got: {arm_b_log_kernel}"
        )

    def test_gaussian_kernel_falls_off_as_a_gaussian_of_graph_distance(self):
        """Relative to its peak the log kernel is ``-0.5 * d**2 / sigma**2``,
        with ``d`` the distance along the animal's arm."""
        import jax.numpy as jnp

        env = make_two_arm_track()
        sigma = 8.0
        detector = NonLocalSortedSpikesDetector(local_position_std=sigma)
        detector.environments_ = (env,)
        animal_bin_center = 27.5

        log_kernel = np.asarray(
            detector._compute_local_position_kernel(
                jnp.array([0.5]),
                jnp.array([0.0, 1.0]),
                jnp.full((2, 1), animal_bin_center),
                env,
                sigma,
            )
        )[0]

        centers = env.place_bin_centers_[env.is_track_interior_.ravel(), 0]
        on_arm = centers < 50.0
        peak = int(np.flatnonzero(centers == animal_bin_center)[0])
        expected = -0.5 * (centers[on_arm] - animal_bin_center) ** 2 / sigma**2
        np.testing.assert_allclose(
            log_kernel[on_arm] - log_kernel[peak], expected, **LOG_KERNEL_FLOAT32
        )
        assert np.all(np.isneginf(log_kernel[~on_arm]))


class TestDeltaKernel:
    """Delta kernel (local_position_std=0) tests.

    With σ=0 the Local state's kernel collapses to a one-hot at the
    animal's bin: log(n_bins) at that bin, -inf elsewhere. After the
    multi-bin state's 1/n_bins uniform continuous IC, the total Local
    mass equals ``p_local × P(spikes | animal_bin_center)``.
    """

    def _make_detector_and_env(self):
        detector = NonLocalSortedSpikesDetector(local_position_std=0.0)
        position = np.linspace(0, 100, 50)[:, np.newaxis]
        detector.initialize_environments(position)
        return detector, detector.environments_[0]

    def test_kernel_is_one_hot_at_animal_bin(self):
        """At σ=0 the kernel is log(n_bins) at the animal's bin and -inf
        elsewhere."""
        import jax.numpy as jnp

        detector, env = self._make_detector_and_env()

        time = np.array([0.5])
        position_time = np.array([0.0, 1.0])
        animal_position = np.array([[50.0], [50.0]])

        log_kernel = detector._compute_local_position_kernel(
            jnp.array(time),
            jnp.array(position_time),
            jnp.array(animal_position),
            env,
            detector.local_position_std,
        )
        log_kernel_np = np.asarray(log_kernel)

        # Interior-bin index (column of log_kernel) of the bin holding 50.
        interior_bin_indices = np.where(env.is_track_interior_.ravel())[0]
        expected_bin_ind = env.get_bin_ind(np.array([[50.0]]))[0]
        expected_col = int(np.where(interior_bin_indices == expected_bin_ind)[0][0])
        n_interior = int(env.is_track_interior_.sum())
        expected = np.full(n_interior, -np.inf)
        expected[expected_col] = np.log(n_interior)

        np.testing.assert_allclose(log_kernel_np[0], expected, **FLOAT32_RELATIVE)

    def test_kernel_sums_to_n_bins_in_prob_space(self):
        """exp(log_kernel) sums to n_bins per time step — same invariant as σ>0."""
        import jax.numpy as jnp

        detector, env = self._make_detector_and_env()
        time = np.linspace(0.0, 1.0, 5)
        position_time = np.linspace(0.0, 1.0, 10)
        animal_position = np.linspace(10, 90, 10)[:, np.newaxis]

        log_kernel = detector._compute_local_position_kernel(
            jnp.array(time),
            jnp.array(position_time),
            jnp.array(animal_position),
            env,
            detector.local_position_std,
        )
        log_kernel_np = np.asarray(log_kernel)

        n_interior = int(env.is_track_interior_.sum())
        # exp(log(n_bins)) + exp(-inf)*(n-1) = n_bins exactly
        np.testing.assert_allclose(
            np.exp(log_kernel_np).sum(axis=1), n_interior, **FLOAT32_RELATIVE
        )

    def test_delta_kernel_gap_position_snaps_to_nearest_interior(self):
        """Animal in a gap bin snaps to nearest interior bin via get_bin_ind.

        Positions landing in gap bins (e.g. exactly on an arm-boundary edge,
        or in the middle of a gap) snap to the nearest interior bin by
        position distance instead of falling back to a uniform kernel, so
        the delta fires at that snapped bin.
        """
        import jax.numpy as jnp

        env = make_two_arm_track()

        detector = NonLocalSortedSpikesDetector(local_position_std=0.0)
        detector.environments_ = (env,)

        is_interior = env.is_track_interior_.ravel()
        gap_bins = np.where(~is_interior)[0]
        gap_center = float(env.place_bin_centers_[gap_bins[0], 0])

        time = np.array([0.5])
        position_time = np.array([0.0, 1.0])
        animal_position = np.array([[gap_center], [gap_center]])

        log_kernel = detector._compute_local_position_kernel(
            jnp.array(time),
            jnp.array(position_time),
            jnp.array(animal_position),
            env,
            detector.local_position_std,
        )
        lk = np.asarray(log_kernel)

        # Delta kernel: exactly one finite entry (the snapped interior bin),
        # all others -inf. Not uniform.
        assert np.isfinite(lk[0]).sum() == 1, (
            f"Expected exactly one finite entry (delta), got "
            f"{int(np.isfinite(lk[0]).sum())}. Row: {lk[0]}"
        )
        # The snapped bin should be the arm-A last interior bin (closer
        # than arm-B first interior bin when the gap is wide and place_bin_size
        # is small — here arm-A-last and arm-B-first are equidistant from the
        # gap center, so we just assert the finite entry is one of them).
        finite_idx = int(np.where(np.isfinite(lk[0]))[0][0])
        interior_centers = env.place_bin_centers_[is_interior, 0]
        # Distance from gap center to the snapped bin must be <= distance to
        # any other interior bin.
        dist_to_snapped = abs(interior_centers[finite_idx] - gap_center)
        assert dist_to_snapped == np.min(np.abs(interior_centers - gap_center)), (
            f"Snap didn't pick the nearest interior bin. "
            f"Snapped: {interior_centers[finite_idx]}, gap center: {gap_center}"
        )

    def test_delta_kernel_at_arm_end_edge(self):
        """An animal exactly on the arm-A end edge (float equality) snaps to arm A."""
        import jax.numpy as jnp

        env = make_two_arm_track()

        detector = NonLocalSortedSpikesDetector(local_position_std=0.0)
        detector.environments_ = (env,)

        # Use the exact arm-A-end edge value, as real linearized data can.
        is_interior = env.is_track_interior_.ravel()
        first_gap = int(np.where(~is_interior)[0][0])
        arm_end = float(env.edges_[0][first_gap])

        time = np.array([0.5])
        position_time = np.array([0.0, 1.0])
        animal_position = np.array([[arm_end], [arm_end]])

        log_kernel = detector._compute_local_position_kernel(
            jnp.array(time),
            jnp.array(position_time),
            jnp.array(animal_position),
            env,
            detector.local_position_std,
        )
        lk = np.asarray(log_kernel)

        # Exactly one finite entry at the arm-A last interior bin.
        assert np.isfinite(lk[0]).sum() == 1
        interior_bin_indices = np.where(is_interior)[0]
        expected_interior_idx = int(np.sum(interior_bin_indices < first_gap) - 1)
        finite_idx = int(np.where(np.isfinite(lk[0]))[0][0])
        assert finite_idx == expected_interior_idx, (
            f"Expected snap to arm-A last interior bin (index "
            f"{expected_interior_idx}), got {finite_idx}"
        )

    def test_kernel_with_track_graph(self):
        """Delta kernel works on an Environment with a track_graph."""
        import jax.numpy as jnp
        import networkx as nx

        from non_local_detector.environment import Environment

        track_graph = nx.Graph()
        track_graph.add_node(0, pos=(0.0, 0.0))
        track_graph.add_node(1, pos=(100.0, 0.0))
        track_graph.add_edge(0, 1, distance=100.0, edge_id=0)

        env = Environment(
            environment_name="",
            place_bin_size=5.0,
            track_graph=track_graph,
            edge_order=[(0, 1)],
            edge_spacing=0.0,
        )
        env = env.fit_place_grid(np.linspace(0, 100, 50), infer_track_interior=True)

        detector = NonLocalSortedSpikesDetector(local_position_std=0.0)
        detector.environments_ = (env,)

        time = np.array([0.5])
        position_time = np.array([0.0, 1.0])
        animal_position = np.array([[50.0], [50.0]])

        log_kernel = detector._compute_local_position_kernel(
            jnp.array(time),
            jnp.array(position_time),
            jnp.array(animal_position),
            env,
            detector.local_position_std,
        )
        log_kernel_np = np.asarray(log_kernel)

        n_interior = int(env.is_track_interior_.sum())
        finite_mask = np.isfinite(log_kernel_np[0])
        assert finite_mask.sum() == 1
        np.testing.assert_allclose(
            log_kernel_np[0][finite_mask], np.log(n_interior), **FLOAT32_RELATIVE
        )


def test_uniform_blocks_and_initial_conditions_are_per_bin_on_unequal_track_bins():
    """The multi-bin Local state (``local_position_std``) spreads the Local
    state over the bins with 1/n initial conditions and a per-bin
    Local->Local ``Uniform`` block, and its likelihood adds
    ``log(n_interior_bins)`` to cancel them. So on a track whose bins differ
    in width both stay exactly 1/n per interior bin, dense and structured;
    weighting them by width moved the delta-kernel Local state up to 0.21
    off the one-bin Local state."""
    import networkx as nx

    from non_local_detector.continuous_state_transitions import Uniform
    from non_local_detector.environment import Environment
    from non_local_detector.initial_conditions import UniformInitialConditions
    from non_local_detector.observation_models import ObservationModel
    from non_local_detector.transition_operators import (
        LazyDenseTransition,
        build_transition_operator,
    )

    nodes = [0.0, 51.0, 110.3, 170.0]
    graph = nx.Graph()
    for node, x in enumerate(nodes):
        graph.add_node(node, pos=(x, 0.0))
    for edge in range(3):
        graph.add_edge(
            edge, edge + 1, distance=nodes[edge + 1] - nodes[edge], edge_id=edge
        )
    env = Environment(
        place_bin_size=2.0,
        track_graph=graph,
        edge_order=[(0, 1), (1, 2), (2, 3)],
        edge_spacing=0.0,
    ).fit_place_grid()
    interior = env.is_track_interior_flat_
    widths = np.diff(env.edges_[0])[interior]
    assert len(np.unique(np.round(widths, 3))) == 3
    n_bins, n_interior = len(interior), int(interior.sum())

    dense = Uniform().make_state_transition([env])
    structured = np.asarray(
        LazyDenseTransition(build_transition_operator([[Uniform()]], [env], (n_bins,)))
    )
    initial = UniformInitialConditions().make_initial_conditions(
        ObservationModel(), [env]
    )

    per_bin = np.where(interior[:, None] & interior[None, :], 1.0 / n_interior, 0.0)
    np.testing.assert_array_equal(dense, per_bin)
    np.testing.assert_array_equal(structured, per_bin)
    np.testing.assert_array_equal(
        initial, interior.astype(np.float32) / np.float32(n_interior)
    )


@pytest.mark.parametrize("local_position_std", [0.0, 5.0])
def test_decoding_through_a_tracking_gap_stays_finite(local_position_std):
    """A tracking gap never reaches the Local kernel or the Non-Local penalty.

    Decoding replaces untracked samples with a finite placeholder, so both
    methods see only finite positions, and decodes the bins that read the
    placeholder as missing, with log likelihood 0. Both hold here, with a
    multi-bin Local state and a Non-Local penalty, and the posterior is a
    distribution in every bin.
    """
    from non_local_detector.models.base import _LikelihoodPositionContext

    rng = np.random.default_rng(0)
    sampling_frequency = 500
    time = np.arange(0.0, 20.0, 1 / sampling_frequency)
    position = (50 + 45 * np.sin(time))[:, np.newaxis]
    spike_times = [np.sort(rng.uniform(0.0, 20.0, 300)) for _ in range(4)]
    detector = NonLocalSortedSpikesDetector(
        local_position_std=local_position_std,
        non_local_position_penalty=1.0,
        sampling_frequency=sampling_frequency,
    ).fit(time, position, spike_times)

    gappy = position.copy()
    gappy[1000:1100] = np.nan  # a 0.2 s dropout
    prepared = _LikelihoodPositionContext.prepare(gappy, reads_position=True)
    assert np.all(np.isfinite(prepared.position))

    edges = time_edges_from_centers(time[:2000])
    results = detector.predict(
        spike_times,
        time_edges=edges,
        position_time=time,
        position=gappy,
        return_outputs="all",
    )

    # Bins 999-1100 read a sample of the gap (each bin spans its neighbours).
    is_missing = np.asarray(results.is_missing)
    expected_missing = np.zeros(len(edges) - 1, dtype=bool)
    expected_missing[999:1101] = True
    np.testing.assert_array_equal(is_missing, expected_missing)
    log_likelihood = np.asarray(results.log_likelihood)
    np.testing.assert_array_equal(log_likelihood[is_missing], 0.0)
    # The delta kernel (sigma 0) is -inf off the animal's bin by design.
    assert not np.any(np.isnan(log_likelihood) | (log_likelihood == np.inf))
    posterior = results.acausal_posterior.to_numpy()
    assert np.all(np.isfinite(posterior))
    np.testing.assert_allclose(posterior.sum(axis=1), 1.0, **FLOAT32_ROUNDING)


def test_save_refuses_a_held_block_into_multibin_local_it_would_not_rebuild(tmp_path):
    """A load rebuilds a stored block as itself and would refuse one into a
    multi-bin Local state, so the save refuses it and writes nothing. A
    detector fitted by an earlier version can hold such a block; here the
    held Non-Local -> Local block is moved off the one this version builds."""
    import dataclasses

    rng = np.random.default_rng(0)
    time = np.arange(0.0, 10.0, 0.002)
    position = (50 + 45 * np.sin(time))[:, np.newaxis]
    spike_times = [np.sort(rng.uniform(0.0, 10.0, 100)) for _ in range(3)]
    detector = NonLocalSortedSpikesDetector(
        local_position_std=5.0, sampling_frequency=500
    ).fit(time, position, spike_times)
    state_ind = np.asarray(detector.state_space_.state_ind)
    transitions = np.array(detector.state_space_.continuous_transitions)
    transitions[np.ix_(state_ind == 2, state_ind == 0)] *= 1 - 1e-6
    detector.state_space_ = dataclasses.replace(
        detector.state_space_, continuous_transitions=transitions
    )

    path = tmp_path / "detector.nld"
    with pytest.raises(ValidationError, match="multi-bin Local"):
        detector.save_model(path)
    assert not path.exists()
