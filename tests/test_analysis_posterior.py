"""Tests for analysis/posterior.py — MAP estimate and posterior sampling."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import non_local_detector.analysis as analysis
from non_local_detector import Environment, NonLocalSortedSpikesDetector
from non_local_detector._position_dims import get_position_dim_names
from non_local_detector.analysis.posterior import (
    _state_probabilities,
    get_position_posterior,
    get_spatial_posterior,
    maximum_a_posteriori_estimate,
    sample_posterior,
)
from tests.conftest import (
    FLOAT32_ROUNDING,
    FLOAT64_RELATIVE,
    FLOAT64_ROUNDING,
    spread_over_sample_bins,
)

# Model-level tolerances (not rounding).
# Sampling: 0.05 is about 9 standard errors of a 10000-sample mean.
SAMPLE_MEAN_ATOL = 0.05
# Monte Carlo checks allow this many standard errors.
MONTE_CARLO_SIGMAS = 3
# The fixture is Local-dominated, and the patched posterior's MAP follows the
# animal: rarely on the last grid bin, with a small median error.
LOCAL_STATE_PROBABILITY_MIN = 0.5
FALSE_PEAK_FRACTION_MAX = 0.05
POSITION_ERROR_CM = 15.0

MIGRATION_PATCHES = Path(__file__).resolve().parents[1] / "docs" / "spyglass_migration"
# A line a patch adds that builds the posterior its distance code reads.
PATCH_POSTERIOR_LINE = re.compile(
    r"^\+\s+posterior = (?P<expression>.+)$", re.MULTILINE
)


class TestMaximumAPosterioriEstimate:
    """Test MAP estimate correctness."""

    def test_delta_function_1d(self):
        """MAP of a delta function should return the peak position."""
        positions = np.arange(0.0, 10.0, 1.0)
        peak_idx = 3
        probs = np.zeros((1, len(positions)))
        probs[0, peak_idx] = 1.0
        posterior = xr.DataArray(
            probs, dims=["time", "position"], coords={"position": positions}
        )

        result = maximum_a_posteriori_estimate(posterior)

        assert result.shape == (1, 1)
        assert result[0, 0] == positions[peak_idx]

    def test_bimodal_picks_taller_peak(self):
        """MAP should pick the taller peak, not the average."""
        positions = np.arange(0.0, 20.0, 1.0)
        probs = np.zeros((1, len(positions)))
        probs[0, 5] = 0.3  # shorter peak
        probs[0, 15] = 0.7  # taller peak
        posterior = xr.DataArray(
            probs, dims=["time", "position"], coords={"position": positions}
        )

        result = maximum_a_posteriori_estimate(posterior)

        assert result[0, 0] == positions[15]

    def test_close_values_selects_correct_bin(self):
        """With close probabilities, MAP should pick the slightly higher one.

        The implementation uses np.log(posterior).argmax, so this verifies
        the log transform doesn't corrupt the ordering of similar values.
        """
        positions = np.arange(0.0, 5.0, 1.0)
        probs = np.array([[0.10, 0.30, 0.31, 0.20, 0.09]])
        posterior = xr.DataArray(
            probs, dims=["time", "position"], coords={"position": positions}
        )

        result = maximum_a_posteriori_estimate(posterior)

        assert result[0, 0] == positions[2]  # bin with 0.31, not 0.30

    def test_multiple_timesteps(self):
        """Each timestep should get its own MAP estimate."""
        positions = np.arange(0.0, 5.0, 1.0)
        n_time = 5
        probs = np.zeros((n_time, len(positions)))
        for t in range(n_time):
            probs[t, t] = 1.0  # peak moves across bins
        posterior = xr.DataArray(
            probs, dims=["time", "position"], coords={"position": positions}
        )

        result = maximum_a_posteriori_estimate(posterior)

        assert result.shape == (n_time, 1)
        for t in range(n_time):
            assert result[t, 0] == positions[t]

    def test_output_shape_1d(self):
        """1D posterior should return (n_time, 1)."""
        rng = np.random.default_rng(42)
        positions = np.linspace(0, 10, 20)
        probs = rng.dirichlet(np.ones(20), size=3)
        posterior = xr.DataArray(
            probs, dims=["time", "position"], coords={"position": positions}
        )

        result = maximum_a_posteriori_estimate(posterior)

        assert result.shape == (3, 1)

    def test_output_shape_2d(self):
        """2D posterior should return (n_time, 2)."""
        x_pos = np.arange(0.0, 3.0)
        y_pos = np.arange(0.0, 4.0)
        probs = np.zeros((2, len(x_pos), len(y_pos)))
        probs[0, 1, 2] = 1.0
        probs[1, 0, 3] = 1.0
        posterior = xr.DataArray(
            probs,
            dims=["time", "x_position", "y_position"],
            coords={"x_position": x_pos, "y_position": y_pos},
        )

        result = maximum_a_posteriori_estimate(posterior)

        assert result.shape == (2, 2)
        np.testing.assert_array_equal(result[0], [1.0, 2.0])
        np.testing.assert_array_equal(result[1], [0.0, 3.0])


class TestSamplePosterior:
    """Test posterior sampling correctness."""

    def test_unequal_bin_widths_preserve_probability_mass(self, monkeypatch):
        """Bin width changes the within-bin density, not the bin's mass."""
        from scipy.stats import rv_histogram  # type: ignore[import-untyped]

        def draw_quantiles(distribution, size, random_state=None):
            return distribution.ppf((np.arange(size) + 0.5) / size)

        monkeypatch.setattr(rv_histogram, "rvs", draw_quantiles)
        posterior = xr.DataArray([[0.5, 0.5], [0.8, 0.2]], dims=["time", "position"])

        samples = sample_posterior(
            posterior, np.array([0.0, 1.0, 10.0]), n_samples=1000
        )

        np.testing.assert_allclose(
            (samples < 1.0).mean(axis=1), [0.5, 0.8], **FLOAT64_ROUNDING
        )
        np.testing.assert_allclose(samples.mean(axis=1), [3.0, 1.5], **FLOAT64_ROUNDING)

    def test_delta_function_samples_in_correct_bin(self):
        """All samples from a delta posterior should be in the peak bin."""
        bin_edges = np.arange(0.0, 6.0, 1.0)  # 5 bins: [0,1), [1,2), ..., [4,5)
        peak_idx = 2  # bin [2, 3)
        probs = np.zeros((1, 5))
        probs[0, peak_idx] = 1.0
        posterior = xr.DataArray(probs, dims=["time", "position"])

        samples = sample_posterior(posterior, bin_edges, n_samples=100, rng=0)

        assert samples.shape == (1, 100)
        assert np.all(samples >= bin_edges[peak_idx])
        assert np.all(samples <= bin_edges[peak_idx + 1])

    def test_samples_within_domain(self):
        """All samples should be within the bin edge range."""
        bin_edges = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
        probs = np.array([[0.2, 0.2, 0.2, 0.2, 0.2]])
        posterior = xr.DataArray(probs, dims=["time", "position"])

        samples = sample_posterior(posterior, bin_edges, n_samples=500, rng=0)

        assert np.all(samples >= bin_edges[0])
        assert np.all(samples <= bin_edges[-1])

    def test_output_shape(self):
        """Output should be (n_time, n_samples)."""
        bin_edges = np.arange(0.0, 4.0)
        probs = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])
        posterior = xr.DataArray(probs, dims=["time", "position"])

        samples = sample_posterior(posterior, bin_edges, n_samples=50, rng=0)

        assert samples.shape == (2, 50)

    def test_mean_converges_to_expected_value(self):
        """Sample mean should approximate the posterior mean for large n."""
        bin_edges = np.arange(0.0, 6.0, 1.0)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        probs = np.array([[0.0, 0.1, 0.8, 0.1, 0.0]])  # peaked at bin 2
        posterior = xr.DataArray(probs, dims=["time", "position"])
        expected_mean = np.sum(probs[0] * bin_centers)

        samples = sample_posterior(posterior, bin_edges, n_samples=10000, rng=0)
        sample_mean = np.mean(samples)

        # Variance = 0.2 (between bins) + 1/12 (uniform within a bin), so the
        # SEM for n=10000 is about 0.0053 and 0.05 is about 9 SEM.
        assert abs(sample_mean - expected_mean) < SAMPLE_MEAN_ATOL

    def test_rng_seed_reproduces_samples(self):
        """The same seed or an equally seeded Generator gives the same samples."""
        bin_edges = np.arange(0.0, 4.0)
        posterior = xr.DataArray(
            [[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]], dims=["time", "position"]
        )

        first = sample_posterior(posterior, bin_edges, n_samples=50, rng=3)

        np.testing.assert_array_equal(
            first, sample_posterior(posterior, bin_edges, n_samples=50, rng=3)
        )
        np.testing.assert_array_equal(
            first,
            sample_posterior(
                posterior, bin_edges, n_samples=50, rng=np.random.default_rng(3)
            ),
        )
        assert not np.array_equal(
            first, sample_posterior(posterior, bin_edges, n_samples=50, rng=4)
        )

    def test_nan_bins_hold_no_mass(self):
        """An off-track (NaN) bin is never sampled; the others keep their mass."""
        bin_edges = np.arange(0.0, 4.0)
        n_samples = 10_000

        samples = sample_posterior(
            np.array([[0.2, np.nan, 0.8]]), bin_edges, n_samples=n_samples, rng=0
        )

        assert np.all(np.isfinite(samples))
        assert not np.any((samples >= 1.0) & (samples < 2.0))
        standard_error = np.sqrt(0.2 * 0.8 / n_samples)
        assert abs(np.mean(samples < 1.0) - 0.2) < MONTE_CARLO_SIGMAS * standard_error
        assert abs(np.mean(samples >= 2.0) - 0.8) < MONTE_CARLO_SIGMAS * standard_error

    def test_row_without_mass_gives_nan_samples_for_that_row_only(self):
        bin_edges = np.arange(0.0, 4.0)
        posterior = np.array(
            [[np.nan, np.nan, np.nan], [0.0, 0.0, 0.0], [0.5, 0.5, 0.0]]
        )

        samples = sample_posterior(posterior, bin_edges, n_samples=20, rng=0)

        assert np.all(np.isnan(samples[:2]))
        assert np.all((samples[2] >= 0.0) & (samples[2] <= 2.0))

    def test_int_seed_draws_each_time_point_independently(self):
        """An int seed must not restart the stream at every time point."""
        bin_edges = np.arange(0.0, 4.0)
        posterior = xr.DataArray(np.full((2, 3), 1.0 / 3.0), dims=["time", "position"])

        samples = sample_posterior(posterior, bin_edges, n_samples=50, rng=0)

        assert not np.array_equal(samples[0], samples[1])


def _make_acausal_posterior(position_dims, n_time=3, seed=0):
    """Raw ``acausal_posterior`` layout: Local has NaN position, NL has a grid."""
    rng = np.random.default_rng(seed)
    grids = [np.arange(3.0), np.arange(2.0)][: len(position_dims)]
    grid = np.stack([g.ravel() for g in np.meshgrid(*grids, indexing="ij")], axis=1)
    n_grid = len(grid)
    tuples = [("Local", *([np.nan] * len(position_dims)))]
    tuples += [("NL", *row) for row in grid]
    index = pd.MultiIndex.from_tuples(tuples, names=["state", *position_dims])
    values = rng.random((n_time, n_grid + 1))
    values /= values.sum(axis=1, keepdims=True)
    return xr.DataArray(
        values,
        dims=["time", "state_bins"],
        coords={"time": np.arange(n_time) * 0.1, "state_bins": index},
    )


class TestGetSpatialPosterior:
    """Position-less (NaN position) states must not land on a position bin."""

    def test_1d_no_mass_on_last_bin_and_spatial_values_exact(self):
        posterior = _make_acausal_posterior(["position"])
        result = get_spatial_posterior(posterior)

        assert result.dims == ("time", "state", "position")
        assert list(result.state.values) == ["NL"]
        np.testing.assert_array_equal(
            result.sel(state="NL").values, posterior.values[:, 1:]
        )
        summed = result.sum("state")
        np.testing.assert_array_equal(summed.values, posterior.values[:, 1:])
        # Local's mass is excluded, so total < 1 per time bin
        assert np.all(summed.sum("position").values < 1.0)

    def test_2d_matches_spatial_values(self):
        posterior = _make_acausal_posterior(["x_position", "y_position"])
        result = get_spatial_posterior(posterior)

        assert result.dims == ("time", "state", "x_position", "y_position")
        np.testing.assert_array_equal(
            result.sel(state="NL").values.reshape(3, -1), posterior.values[:, 1:]
        )

    def test_states_argument_selects_states(self):
        posterior = _make_acausal_posterior(["position"])
        result = get_spatial_posterior(posterior, states=["NL"])
        assert list(result.state.values) == ["NL"]
        with pytest.raises(ValueError, match="No state bins"):
            get_spatial_posterior(posterior, states=["Local"])

    def test_requires_state_bins(self):
        with pytest.raises(ValueError, match="state_bins"):
            get_spatial_posterior(
                xr.DataArray(np.ones((2, 3)), dims=["time", "position"])
            )

    def test_requires_state_level_in_a_multiindex(self):
        index = pd.MultiIndex.from_tuples(
            [(0.0, 0.0), (1.0, 0.0)], names=["x_position", "y_position"]
        )
        posterior = xr.DataArray(
            np.ones((2, 2)), dims=["time", "state_bins"], coords={"state_bins": index}
        )
        with pytest.raises(ValueError, match="'state' level"):
            get_spatial_posterior(posterior)

    def test_unknown_states_are_named(self):
        posterior = _make_acausal_posterior(["position"])
        with pytest.raises(ValueError, match=r"Continuous.*Local.*NL"):
            get_spatial_posterior(posterior, states=["NL", "Continuous"])

    def test_requires_a_position_level(self):
        index = pd.MultiIndex.from_tuples(
            [("Local", 0), ("NL", 0), ("NL", 1)], names=["state", "bin"]
        )
        posterior = xr.DataArray(
            np.full((2, 3), 1 / 3),
            dims=["time", "state_bins"],
            coords={"state_bins": index},
        )
        with pytest.raises(ValueError, match="position level"):
            get_spatial_posterior(posterior)

    def test_without_position_less_states_equals_unstack(self):
        posterior = _make_acausal_posterior(["x_position", "y_position"])
        posterior = posterior.isel(state_bins=slice(1, None))

        xr.testing.assert_identical(
            get_spatial_posterior(posterior), posterior.unstack("state_bins")
        )

    def test_states_with_different_grids_are_nan_at_missing_bins(self):
        tuples = [("Local", np.nan)]
        tuples += [("Continuous", p) for p in (0.0, 1.0, 2.0)]
        tuples += [("Fragmented", p) for p in (1.0, 2.0, 3.0)]
        index = pd.MultiIndex.from_tuples(tuples, names=["state", "position"])
        values = np.arange(1.0, 8.0)[np.newaxis] / 28.0
        posterior = xr.DataArray(
            values, dims=["time", "state_bins"], coords={"state_bins": index}
        )

        result = get_spatial_posterior(posterior)

        np.testing.assert_array_equal(result.position, [0.0, 1.0, 2.0, 3.0])
        np.testing.assert_array_equal(
            result.sel(state="Continuous").values[0], [2 / 28, 3 / 28, 4 / 28, np.nan]
        )
        np.testing.assert_array_equal(
            result.sel(state="Fragmented").values[0], [np.nan, 5 / 28, 6 / 28, 7 / 28]
        )


class TestMapFromRawAcausalPosterior:
    """MAP works on the raw ``state_bins`` posterior and ignores position-less states."""

    @pytest.mark.parametrize(
        "position_dims", [["position"], ["x_position", "y_position"]]
    )
    def test_position_less_state_does_not_create_last_bin_map(self, position_dims):
        posterior = _make_acausal_posterior(position_dims, n_time=1)
        values = posterior.values.copy()
        values[0, 0] = 0.9  # large Local mass, no position
        values[0, 1:] = 0.1 / (values.shape[1] - 1)
        values[0, 2] = 0.05  # spatial peak at the second spatial bin
        posterior = posterior.copy(data=values)

        result = maximum_a_posteriori_estimate(posterior)

        grid = np.stack(
            [
                posterior.indexes["state_bins"].get_level_values(n)[1:]
                for n in position_dims
            ],
            axis=1,
        )
        np.testing.assert_array_equal(result[0], grid[1])

    @pytest.mark.parametrize(
        "position_dims", [["position"], ["x_position", "y_position"]]
    )
    def test_no_spatial_mass_gives_nan_position(self, position_dims):
        posterior = _make_acausal_posterior(position_dims, n_time=2)
        values = posterior.values.copy()
        values[1] = 0.0
        values[1, 0] = 1.0  # all mass in Local, none on a position
        posterior = posterior.copy(data=values)

        result = maximum_a_posteriori_estimate(posterior)

        assert result.shape == (2, len(position_dims))
        assert np.all(np.isfinite(result[0]))
        assert np.all(np.isnan(result[1]))


class TestGetPositionPosterior:
    """One path from any posterior layout to position alone."""

    @pytest.mark.parametrize(
        "position_dims",
        [["position"], ["x_position", "y_position"]],
        ids=["1-D", "2-D"],
    )
    def test_every_layout_gives_the_same_posterior(self, position_dims):
        raw = _make_acausal_posterior(position_dims)
        spatial = get_spatial_posterior(raw)
        summed = spatial.sum("state")

        for layout in (raw, spatial, summed):
            xr.testing.assert_identical(get_position_posterior(layout), summed)

    def test_position_less_states_are_left_out(self):
        raw = _make_acausal_posterior(["position"], n_time=1)
        local_mass = raw.values[0, 0]

        total = get_position_posterior(raw).sum("position").item()

        np.testing.assert_allclose(total, 1 - local_mass, **FLOAT64_ROUNDING)

    def test_results_saved_before_bins_named_their_environment_are_summed(self):
        raw = self._two_environments().drop_vars("environment")

        result = get_position_posterior(raw)

        np.testing.assert_allclose(result.values, [[0.3, 0.1, 0.5]], **FLOAT64_ROUNDING)

    def test_layout_without_position_is_refused(self):
        posterior = xr.DataArray(np.ones((2, 3)), dims=["time", "states"])
        with pytest.raises(ValueError, match="position"):
            get_position_posterior(posterior)

    @staticmethod
    def _two_environments():
        """Local without a position, then A and B on one grid, as ``predict`` labels."""
        grid = np.arange(3.0)
        states = ["Local", *["A"] * grid.size, *["B"] * grid.size]
        index = pd.MultiIndex.from_arrays(
            [states, [np.nan, *grid, *grid]], names=["state", "position"]
        )
        values = np.array([[0.1, 0.3, 0.1, 0.0, 0.0, 0.0, 0.5]])
        return xr.DataArray(
            values,
            dims=["time", "state_bins"],
            coords={
                "time": [0.0],
                "state_bins": index,
                "environment": ("state_bins", ["A", *["A"] * 3, *["B"] * 3]),
            },
        )

    def test_two_environments_are_refused(self):
        raw = self._two_environments()
        with pytest.raises(ValueError, match=r"environments \['A', 'B'\]"):
            get_position_posterior(raw)

    def test_a_state_grid_of_two_environments_is_refused(self):
        spatial = get_spatial_posterior(self._two_environments())
        with pytest.raises(ValueError, match="environments"):
            get_position_posterior(spatial)

    def test_selecting_one_environment_is_accepted(self):
        spatial = get_spatial_posterior(self._two_environments(), states=["A"])

        result = get_position_posterior(spatial)

        np.testing.assert_allclose(result.values, [[0.3, 0.1, 0.0]], **FLOAT64_RELATIVE)

    def test_a_position_less_state_does_not_count_as_an_environment(self):
        spatial = self._two_environments().isel(state_bins=[0, 1, 2, 3])
        raw = spatial.assign_coords(
            environment=("state_bins", ["other", "A", "A", "A"])
        )

        result = get_position_posterior(raw)

        np.testing.assert_allclose(result.values, [[0.3, 0.1, 0.0]], **FLOAT64_RELATIVE)

    def test_each_state_keeps_its_environment_on_the_grids(self):
        spatial = get_spatial_posterior(self._two_environments())

        assert spatial.coords["environment"].dims == ("state",)
        assert dict(
            zip(spatial["state"].values, spatial["environment"].values, strict=True)
        ) == {"A": "A", "B": "B"}

    def test_map_estimate_refuses_two_environments(self):
        with pytest.raises(ValueError, match="environments"):
            maximum_a_posteriori_estimate(self._two_environments())


def _one_hot_posterior(n_time, peak, grids, position_dims):
    """``(n_time, *grid)`` one-hot at the bin indices ``peak``."""
    values = np.zeros((n_time, *(len(grid) for grid in grids)))
    values[(slice(None), *peak)] = 1.0
    return xr.DataArray(
        values,
        dims=["time", *position_dims],
        coords=dict(zip(position_dims, grids, strict=True)),
    )


class TestMapInAnyNumberOfDimensions:
    @pytest.mark.parametrize(
        "n_position_dims", [2, 3, 7], ids=["2-D", "3-D", "numbered dims"]
    )
    def test_map_reads_each_coordinate(self, n_position_dims):
        position_dims = get_position_dim_names(n_position_dims)
        grids = [10.0 * (dim + 1) * np.arange(2.0) for dim in range(n_position_dims)]
        peak = (1, *([0] * (n_position_dims - 1)))
        posterior = _one_hot_posterior(2, peak, grids, position_dims)

        result = maximum_a_posteriori_estimate(posterior)

        expected = [
            grid[bin_index] for grid, bin_index in zip(grids, peak, strict=True)
        ]
        np.testing.assert_array_equal(result, np.tile(expected, (2, 1)))

    def test_raw_3d_posterior(self):
        position_dims = ["x_position", "y_position", "z_position"]
        grids = [np.arange(3.0), 10.0 * np.arange(2.0), 100.0 * np.arange(2.0)]
        grid = np.stack([g.ravel() for g in np.meshgrid(*grids, indexing="ij")], axis=1)
        index = pd.MultiIndex.from_tuples(
            [("Local", np.nan, np.nan, np.nan), *(("NL", *row) for row in grid)],
            names=["state", *position_dims],
        )
        values = np.full((1, len(grid) + 1), 0.01)
        values[0, 0] = 0.9
        values[0, 1 + 9] = 0.05
        posterior = xr.DataArray(
            values,
            dims=["time", "state_bins"],
            coords={"time": [0.0], "state_bins": index},
        )

        np.testing.assert_array_equal(
            maximum_a_posteriori_estimate(posterior), grid[[9]]
        )

    def test_columns_follow_the_position_names_not_the_array_order(self):
        """``(n_time, y, x)`` still reports x in the first column."""
        posterior = _one_hot_posterior(
            1,
            (1, 2),
            [np.arange(2.0), 10.0 * np.arange(3.0)],
            ["y_position", "x_position"],
        )

        np.testing.assert_array_equal(
            maximum_a_posteriori_estimate(posterior), [[20.0, 1.0]]
        )


class TestStateProbabilities:
    def test_detector_with_several_states(self):
        results = xr.Dataset(
            {
                "acausal_state_probabilities": (
                    ("time", "states"),
                    np.array([[0.25, 0.75], [0.5, 0.5]]),
                )
            },
            coords={"states": ["Local", "Non-Local"]},
        )

        probabilities = _state_probabilities(results)

        assert list(probabilities) == ["Local", "Non-Local"]
        np.testing.assert_array_equal(probabilities["Non-Local"], [0.75, 0.5])

    def test_decoder_has_one_state_and_no_states_dimension(self):
        """A one-state result holds ``states`` as a scalar, which neither
        iterating nor ``sel`` accepts."""
        results = xr.Dataset(
            {"acausal_state_probabilities": ("time", np.ones(3))},
            coords={"states": "Continuous"},
        )

        probabilities = _state_probabilities(results)

        assert list(probabilities) == ["Continuous"]
        np.testing.assert_array_equal(probabilities["Continuous"], np.ones(3))


class TestMapWithoutSpatialMass:
    """Rows with zero or non-finite spatial mass have no MAP position."""

    def test_zero_and_all_nan_rows_1d(self):
        positions = np.arange(4.0)
        probs = np.array(
            [
                [0.1, 0.2, 0.6, 0.1],
                [0.0, 0.0, 0.0, 0.0],
                [np.nan, np.nan, np.nan, np.nan],
                [np.nan, 0.3, np.nan, 0.1],
            ]
        )
        posterior = xr.DataArray(
            probs, dims=["time", "position"], coords={"position": positions}
        )

        result = maximum_a_posteriori_estimate(posterior)

        np.testing.assert_array_equal(result[:, 0], [2.0, np.nan, np.nan, 1.0])

    def test_zero_row_2d_with_off_track_nan(self):
        probs = np.zeros((2, 3, 2))
        probs[0, 2, 1] = 1.0
        probs[:, 0, 0] = np.nan  # off-track bin
        posterior = xr.DataArray(
            probs,
            dims=["time", "x_position", "y_position"],
            coords={"x_position": np.arange(3.0), "y_position": np.arange(2.0)},
        )

        result = maximum_a_posteriori_estimate(posterior)

        np.testing.assert_array_equal(result, [[2.0, 1.0], [np.nan, np.nan]])


@pytest.fixture(scope="module")
def local_dominated_2d_results():
    """A 2-D non-local result mostly in Local, and the animal's position.

    Returns
    -------
    results : xr.Dataset
        ``predict`` output of a ``NonLocalSortedSpikesDetector``.
    animal_position : np.ndarray, shape (n_time, 2)
        The animal's position at each decode bin's time.
    """
    rng = np.random.default_rng(0)
    sampling_frequency = 500.0
    time = np.arange(3_000) / sampling_frequency
    walk = np.cumsum(rng.normal(scale=0.6, size=(time.size, 2)), axis=0)
    position = 50 + 40 * np.tanh(walk / 60)  # stays inside about [10, 90] cm
    field_centers = rng.uniform(15, 85, size=(12, 2))
    distance_squared = ((position[:, None] - field_centers) ** 2).sum(axis=-1)
    rates = 20 * np.exp(-distance_squared / (2 * 10.0**2)) + 0.5  # Hz
    spike_times = [
        np.sort(
            spread_over_sample_bins(
                rng, time, rng.poisson(rate / sampling_frequency), sampling_frequency
            )
        )
        for rate in rates.T
    ]
    detector = NonLocalSortedSpikesDetector(
        environments=Environment(place_bin_size=5.0),
        sampling_frequency=sampling_frequency,
    ).fit(position_time=time, position=position, spike_times=spike_times)
    results = detector.predict(
        position_time=time,
        position=position,
        spike_times=spike_times,
        time_edges=detector.calculate_time_edges((time[0], time[-1])),
    )
    animal_position = np.column_stack(
        [np.interp(results.time, time, position[:, dim]) for dim in range(2)]
    )
    return results, animal_position


@pytest.mark.skipif(
    not MIGRATION_PATCHES.is_dir(), reason="docs/ is not part of this installation"
)
@pytest.mark.parametrize(
    "patch_name",
    ["spyglass-current-explicit-time-grid.patch", "spyglass-explicit-time-grid.patch"],
)
def test_spyglass_patch_posterior_map_follows_the_animal(
    patch_name, local_dominated_2d_results
):
    """The posterior the Spyglass migration patches build for their distance
    code has its MAP near the animal, not on the last grid bin, when Local
    dominates.

    Local and No-Spike have NaN positions in ``state_bins``. A plain
    ``unstack("state_bins").sum("state")`` adds their probability to the last
    x and last y bin, so that bin is the MAP whenever they hold most of it.
    Each line the patch adds is evaluated as Spyglass runs it.
    """
    results, animal_position = local_dominated_2d_results
    assert (
        results.acausal_state_probabilities.sel(states="Local").mean()
        > LOCAL_STATE_PROBABILITY_MIN
    )
    index = results.indexes["state_bins"]
    last_bin = [
        np.nanmax(index.get_level_values(name)) for name in ("x_position", "y_position")
    ]
    expressions = PATCH_POSTERIOR_LINE.findall(
        (MIGRATION_PATCHES / patch_name).read_text()
    )
    assert expressions, f"no added 'posterior = ...' line in {patch_name}"

    for expression in sorted(set(expressions)):
        posterior = eval(expression, {"analysis": analysis, "results": results})
        map_position = maximum_a_posteriori_estimate(posterior)

        on_last_bin = np.all(
            np.isclose(map_position, last_bin, **FLOAT32_ROUNDING), axis=1
        ).mean()
        error = np.linalg.norm(map_position - animal_position, axis=1)
        assert on_last_bin < FALSE_PEAK_FRACTION_MAX, (expression, on_last_bin)
        assert np.nanmedian(error) < POSITION_ERROR_CM, (
            expression,
            np.nanmedian(error),
        )
