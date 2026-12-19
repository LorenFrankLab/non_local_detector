"""Tests for model_checking/ — HPD, KL divergence, and overlap."""

import numpy as np
import pytest
import xarray as xr

from non_local_detector.model_checking.highest_posterior_density import (
    get_highest_posterior_threshold,
    get_HPD_spatial_coverage,
)
from non_local_detector.model_checking.posterior_consistency import (
    posterior_consistency_hpd_overlap,
    posterior_consistency_kl_divergence,
)
from tests.conftest import FLOAT64_ROUNDING, approx

# A percentage, above one, negative, zero and NaN.
OUT_OF_RANGE_COVERAGE = [95.0, 1.5, -0.1, 0.0, np.nan]
# Coverage with the true bin widths must differ from the uniform-width coverage
# by more than this (np.isclose's defaults): the widths have an effect.
BIN_WIDTH_EFFECT = {"rtol": 1e-5, "atol": 1e-8}

# ---------------------------------------------------------------------------
# HPD threshold tests
# ---------------------------------------------------------------------------


class TestGetHighestPosteriorThreshold:
    """Test HPD threshold computation."""

    def test_missing_rows_do_not_discard_other_rows(self):
        """Undefined frames preserve HPD thresholds in valid frames."""
        posterior = xr.DataArray(
            [[0.8, 0.2], [np.nan, np.nan], [0.2, 0.8]],
            dims=["time", "position"],
        )

        threshold = get_highest_posterior_threshold(posterior, coverage=0.75)

        np.testing.assert_allclose(
            threshold, [0.8, np.nan, 0.8], equal_nan=True, **FLOAT64_ROUNDING
        )

    def test_partial_missing_bins_are_handled_per_row(self):
        """A missing bin in one frame remains available in other frames."""
        posterior = xr.DataArray(
            [[0.8, np.nan, 0.2], [0.1, 0.8, 0.1]],
            dims=["time", "position"],
        )

        threshold = get_highest_posterior_threshold(posterior, coverage=0.75)

        np.testing.assert_allclose(threshold, [0.8, 0.8], **FLOAT64_ROUNDING)

    def test_rows_without_mass_have_undefined_threshold(self):
        """Zero-mass and entirely missing frames do not have an HPD region."""
        posterior = xr.DataArray(
            [[0.0, 0.0], [np.nan, np.nan]], dims=["time", "position"]
        )

        assert np.isnan(get_highest_posterior_threshold(posterior)).all()

    @pytest.mark.parametrize("last_bin", [np.nan, 0.0])
    def test_full_coverage_rounding_does_not_include_zero_mass(self, last_bin):
        """A rounded cumulative sum below one retains a positive cutoff."""
        probabilities = [
            0.3950738518826126,
            0.04824058611536486,
            0.3945679905098466,
            0.16211757149217604,
            last_bin,
        ]
        posterior = xr.DataArray([probabilities], dims=["time", "position"])

        threshold = get_highest_posterior_threshold(posterior, coverage=1.0)

        np.testing.assert_allclose(
            threshold, [min(probabilities[:-1])], **FLOAT64_ROUNDING
        )

    def test_delta_function_threshold(self):
        """Delta function: threshold should equal the peak value."""
        probs = np.zeros((1, 10))
        probs[0, 3] = 1.0
        posterior = xr.DataArray(probs, dims=["time", "position"])

        threshold = get_highest_posterior_threshold(posterior, coverage=0.95)

        assert threshold.shape == (1,)
        assert threshold[0] == approx(1.0, FLOAT64_ROUNDING)

    def test_uniform_posterior_low_threshold(self):
        """Uniform posterior: threshold should be ~1/n_bins (all bins needed)."""
        n_bins = 20
        probs = np.ones((1, n_bins)) / n_bins
        posterior = xr.DataArray(probs, dims=["time", "position"])

        threshold = get_highest_posterior_threshold(posterior, coverage=0.95)

        # All bins are equally likely, so threshold equals any bin value
        assert threshold[0] == approx(1.0 / n_bins, FLOAT64_ROUNDING)

    def test_coverage_monotonicity(self):
        """Lower coverage should yield higher or equal threshold."""
        rng = np.random.default_rng(7)
        probs = rng.dirichlet(np.ones(20), size=1)
        posterior = xr.DataArray(probs, dims=["time", "position"])

        thresh_50 = get_highest_posterior_threshold(posterior, coverage=0.50)
        thresh_95 = get_highest_posterior_threshold(posterior, coverage=0.95)

        assert thresh_50[0] >= thresh_95[0] - FLOAT64_ROUNDING["atol"]

    def test_output_shape(self):
        """Output should be (n_time,)."""
        rng = np.random.default_rng(0)
        probs = rng.dirichlet(np.ones(10), size=5)
        posterior = xr.DataArray(probs, dims=["time", "position"])

        threshold = get_highest_posterior_threshold(posterior, coverage=0.95)

        assert threshold.shape == (5,)

    @pytest.mark.parametrize("coverage", OUT_OF_RANGE_COVERAGE)
    def test_rejects_coverage_outside_unit_interval(self, coverage):
        """A percentage or NaN must raise, not return the whole support."""
        p = np.array([[0.5, 0.25, 0.125, 0.125]])
        with pytest.raises(ValueError, match="coverage"):
            get_highest_posterior_threshold(p, coverage=coverage)
        with pytest.raises(ValueError, match="coverage"):
            posterior_consistency_hpd_overlap(p, p[:, ::-1], coverage=coverage)


def _reference_region_fraction(row: np.ndarray, threshold: float) -> float:
    """Float64 fraction of a row's mass held by the bins at or above `threshold`."""
    row = np.asarray(row, dtype=np.float64)
    return float(row[row >= threshold].sum() / row.sum())


class TestHPDThresholdOnUnnormalisedRows:
    """Rows that do not sum to one, such as one state's slice of a posterior.

    The threshold must be the boundary bin's own value, so the comparison
    ``posterior >= threshold`` keeps that bin and the region holds at least
    `coverage` of the row's mass.
    """

    @pytest.mark.parametrize(
        ("row", "coverage", "expected"),
        [
            # 1.5234375 alone holds 87% of the row, so both bins are needed.
            ([1.5234375, 0.2265625], 0.95, 0.2265625),
            # The two tied bins enter together.
            ([0.25, 0.056640625, 0.056640625, 0.07421875], 0.8, 0.056640625),
            # A flat row (row sum about 0.30): every bin is tied.
            ([0.006074353054532741] * 50, 0.95, 0.006074353054532741),
        ],
    )
    def test_threshold_is_the_boundary_bin(self, row, coverage, expected):
        posterior = np.array([row])

        threshold = get_highest_posterior_threshold(posterior, coverage=coverage)

        assert threshold[0] == expected
        assert np.all(posterior >= threshold[:, None])

    def test_float32_region_keeps_the_boundary_bin(self):
        """Both 1 cm bins are needed for 95% of this float32 row."""
        posterior = xr.DataArray(
            np.array([[1.52734375, 0.22265625]], dtype=np.float32),
            dims=("time", "position"),
            coords={"position": [0.5, 1.5]},
        )

        threshold = get_highest_posterior_threshold(posterior, coverage=0.95)

        assert threshold[0] == np.float32(0.22265625)
        np.testing.assert_array_equal(
            get_HPD_spatial_coverage(posterior, threshold), [2.0]
        )

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    @pytest.mark.parametrize("rows", ["uniform", "state_slice"])
    def test_threshold_is_a_row_value_and_region_holds_coverage(self, dtype, rows):
        """Over random unnormalised rows, no region falls short of `coverage`.

        The cumulative sum is taken in the input dtype, so the region may
        fall short by its rounding, at most ``n_bins`` machine epsilons. A
        threshold just above the boundary bin drops that bin and left these
        rows holding as little as 94%.
        """
        n_time, n_bins, coverage = 2000, 50, 0.95
        rng = np.random.default_rng(0)
        if rows == "uniform":
            posterior = rng.random((n_time, n_bins)) * 0.3
        else:
            posterior = rng.dirichlet(np.ones(n_bins), n_time) * rng.uniform(
                0.1, 0.9, (n_time, 1)
            )
        posterior = posterior.astype(dtype)

        threshold = get_highest_posterior_threshold(posterior, coverage=coverage)

        assert np.all(np.any(posterior == threshold[:, None], axis=1))
        held = np.array(
            [
                _reference_region_fraction(row, row_threshold)
                for row, row_threshold in zip(posterior, threshold, strict=True)
            ]
        )
        assert held.min() >= coverage - n_bins * np.finfo(dtype).eps


def test_default_detector_conditional_nonlocal_posterior():
    """Every frame of the default detector's conditional non-local posterior
    has an HPD threshold, the first included: the default initial conditions
    give the non-local states positive probability."""
    from non_local_detector import Environment, NonLocalSortedSpikesDetector

    time = np.linspace(0.0, 1.0, 11)
    position = np.column_stack((10.0 * time, 5.0 * time))
    spikes = [np.array([0.1, 0.3, 0.6, 0.8])]
    detector = NonLocalSortedSpikesDetector(
        sampling_frequency=10.0,  # decode bins are 0.1 s wide
        environments=Environment(place_bin_size=2.0),
        infer_track_interior=False,
    ).fit(time, position, spikes)
    results = detector.predict(
        spikes, time_edges=time, position=position, position_time=time
    )

    posterior = detector.get_conditional_non_local_posterior(results)
    threshold = get_highest_posterior_threshold(posterior)

    assert np.isfinite(threshold).all()
    assert (threshold > 0.0).all()


# ---------------------------------------------------------------------------
# HPD spatial coverage tests
# ---------------------------------------------------------------------------


class TestGetHPDSpatialCoverage:
    """Test HPD spatial coverage computation."""

    @pytest.mark.parametrize("bin_width", [None, np.array([1.0, 2.0])])
    def test_missing_threshold_preserves_undefined_coverage(self, bin_width):
        """An undefined frame must not appear to have zero uncertainty."""
        posterior = xr.DataArray(
            [[0.8, 0.2], [np.nan, np.nan]],
            dims=["time", "position"],
            coords={"position": [0.0, 1.0]},
        )
        threshold = get_highest_posterior_threshold(posterior, coverage=0.75)

        coverage = get_HPD_spatial_coverage(posterior, threshold, bin_width)

        np.testing.assert_allclose(
            coverage, [1.0, np.nan], equal_nan=True, **FLOAT64_ROUNDING
        )

    def test_delta_function_one_bin(self):
        """Delta function: coverage should equal one bin width."""
        positions = np.arange(0.0, 11.0, 1.0)  # 11 positions, bin width = 1.0
        bin_width = np.diff(positions)[0]
        probs = np.zeros((1, len(positions)))
        probs[0, 5] = 1.0
        posterior = xr.DataArray(
            probs, dims=["time", "position"], coords={"position": positions}
        )
        threshold = get_highest_posterior_threshold(posterior, coverage=0.95)

        coverage = get_HPD_spatial_coverage(posterior, threshold)

        assert coverage.shape == (1,)
        assert coverage[0] == approx(bin_width, FLOAT64_ROUNDING)

    def test_delta_function_wider_bins(self):
        """Delta function with wider bins: coverage should scale with bin width."""
        positions = np.arange(0.0, 22.0, 2.0)  # bin width = 2.0
        bin_width = np.diff(positions)[0]
        probs = np.zeros((1, len(positions)))
        probs[0, 3] = 1.0
        posterior = xr.DataArray(
            probs, dims=["time", "position"], coords={"position": positions}
        )
        threshold = get_highest_posterior_threshold(posterior, coverage=0.95)

        coverage = get_HPD_spatial_coverage(posterior, threshold)

        assert coverage[0] == approx(bin_width, FLOAT64_ROUNDING)

    def test_non_negative(self):
        """Spatial coverage must always be non-negative."""
        rng = np.random.default_rng(42)
        probs = rng.dirichlet(np.ones(20), size=3)
        positions = np.linspace(0, 100, 20)
        posterior = xr.DataArray(
            probs, dims=["time", "position"], coords={"position": positions}
        )
        threshold = get_highest_posterior_threshold(posterior, coverage=0.95)

        coverage = get_HPD_spatial_coverage(posterior, threshold)

        assert np.all(coverage >= 0)

    def test_hpd_spatial_coverage_2d(self):
        """2D posterior coverage equals (bins-in-HPD) * x_width * y_width.

        Constructs a 5x5 grid with bin widths ``(0.1, 0.2)`` (bin area
        ``0.02``). Each frame has a single bin with all the mass, so the
        HPD region contains exactly one bin and the spatial coverage equals
        the bin area.
        """
        n_time = 3
        x_positions = np.arange(0.0, 0.5, 0.1)  # 5 bins, width 0.1
        y_positions = np.arange(0.0, 1.0, 0.2)  # 5 bins, width 0.2
        bin_area = 0.1 * 0.2

        probs = np.zeros((n_time, len(x_positions), len(y_positions)))
        # Deterministically pick a single peak bin per frame.
        peak_indices = [(0, 0), (2, 3), (4, 4)]
        for t, (ix, iy) in enumerate(peak_indices):
            probs[t, ix, iy] = 1.0

        posterior = xr.DataArray(
            probs,
            dims=["time", "x_position", "y_position"],
            coords={"x_position": x_positions, "y_position": y_positions},
        )
        threshold = get_highest_posterior_threshold(posterior, coverage=0.95)

        coverage = get_HPD_spatial_coverage(posterior, threshold)

        assert coverage.shape == (n_time,)
        np.testing.assert_allclose(coverage, bin_area, **FLOAT64_ROUNDING)

    def test_hpd_spatial_coverage_2d_multibin(self):
        """Coverage scales with the number of bins in the 2D HPD region.

        ``test_hpd_spatial_coverage_2d`` puts all mass on a single bin, so it
        cannot distinguish ``.sum(["x_position", "y_position"])`` from summing
        only one axis. Here each frame spreads its mass uniformly over a known
        number of distinct cells ``k``; with uniform mass the HPD region is all
        ``k`` cells, so coverage must equal ``k * bin_area``.
        """
        x_positions = np.arange(0.0, 0.5, 0.1)  # 5 bins, width 0.1
        y_positions = np.arange(0.0, 1.0, 0.2)  # 5 bins, width 0.2
        bin_area = 0.1 * 0.2

        # Per-frame number of equally-weighted cells and their (ix, iy) coords.
        frames = [
            [(0, 0), (4, 4)],  # k = 2
            [(0, 1), (2, 2), (4, 0)],  # k = 3
            [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)],  # k = 5
        ]
        n_time = len(frames)
        probs = np.zeros((n_time, len(x_positions), len(y_positions)))
        for t, cells in enumerate(frames):
            for ix, iy in cells:
                probs[t, ix, iy] = 1.0 / len(cells)

        posterior = xr.DataArray(
            probs,
            dims=["time", "x_position", "y_position"],
            coords={"x_position": x_positions, "y_position": y_positions},
        )
        threshold = get_highest_posterior_threshold(posterior, coverage=0.95)

        coverage = get_HPD_spatial_coverage(posterior, threshold)

        expected = np.array([len(cells) for cells in frames]) * bin_area
        assert coverage.shape == (n_time,)
        np.testing.assert_allclose(coverage, expected, **FLOAT64_ROUNDING)

    def test_hpd_spatial_coverage_3d(self):
        """3D coverage uses the bin *volume* dx*dy*dz over x/y/z_position dims.

        Exercises the N-D generalization: position dims are detected by name and
        the bin measure is the product of per-axis widths (a volume in 3D).
        """
        x_positions = np.arange(0.0, 0.3, 0.1)  # 3 bins, width 0.1
        y_positions = np.arange(0.0, 0.6, 0.2)  # 3 bins, width 0.2
        z_positions = np.arange(0.0, 0.9, 0.3)  # 3 bins, width 0.3
        bin_volume = 0.1 * 0.2 * 0.3

        n_time = 2
        probs = np.zeros((n_time, len(x_positions), len(y_positions), len(z_positions)))
        peak_indices = [(0, 0, 0), (2, 2, 2)]  # single bin per frame
        for t, (ix, iy, iz) in enumerate(peak_indices):
            probs[t, ix, iy, iz] = 1.0

        posterior = xr.DataArray(
            probs,
            dims=["time", "x_position", "y_position", "z_position"],
            coords={
                "x_position": x_positions,
                "y_position": y_positions,
                "z_position": z_positions,
            },
        )
        threshold = get_highest_posterior_threshold(posterior, coverage=0.95)

        coverage = get_HPD_spatial_coverage(posterior, threshold)

        assert coverage.shape == (n_time,)
        np.testing.assert_allclose(coverage, bin_volume, **FLOAT64_ROUNDING)

    def test_hpd_spatial_coverage_rejects_unknown_dims(self):
        """Posteriors lacking ``position`` or ``x_position``/``y_position`` dims raise."""
        probs = np.zeros((1, 4))
        probs[0, 1] = 1.0
        posterior = xr.DataArray(probs, dims=["time", "unsupported"])
        with pytest.raises(ValueError, match="_position"):
            get_HPD_spatial_coverage(posterior, np.array([0.5]))

    def test_hpd_spatial_coverage_nonuniform_bin_width(self):
        """``bin_width`` integrates exact per-bin widths on a non-uniform 1D grid.

        A linearized track-graph environment with unequal segments has on-track
        bins of two different widths. The uniform default uses the first bin
        width for all bins (biased when the HPD region spans bins of different
        widths); passing the true per-bin widths (``np.diff(edges)``) gives the
        exact sum of the in-HPD bin widths.
        """
        import networkx as nx

        from non_local_detector.environment import Environment

        track_graph = nx.Graph()
        track_graph.add_node(0, pos=(0.0, 0.0))
        track_graph.add_node(1, pos=(50.0, 0.0))
        track_graph.add_node(2, pos=(60.0, 0.0))
        track_graph.add_node(3, pos=(90.0, 0.0))
        track_graph.add_edge(0, 1, distance=50.0, edge_id=0)
        track_graph.add_edge(2, 3, distance=30.0, edge_id=1)
        env = Environment(
            place_bin_size=8.0,
            track_graph=track_graph,
            edge_order=[(0, 1), (2, 3)],
            edge_spacing=15.0,
        ).fit_place_grid()

        centers = np.asarray(env.place_bin_centers_).ravel()
        bin_width = np.diff(np.asarray(env.edges_[0]).ravel())
        is_interior = np.asarray(env.is_track_interior_).ravel()
        n_bins = centers.size
        # Sanity: the on-track bins are genuinely non-uniform (two arm widths).
        assert len(np.unique(np.round(bin_width[is_interior], 6))) > 1

        # HPD region = two on-track bins from each arm (different widths).
        hpd_bins = np.array([0, 1, n_bins - 2, n_bins - 1])
        assert is_interior[hpd_bins].all()
        probs = np.zeros((1, n_bins))
        probs[0, hpd_bins] = 1.0 / len(hpd_bins)
        posterior = xr.DataArray(
            probs, dims=["time", "position"], coords={"position": centers}
        )
        threshold = get_highest_posterior_threshold(posterior, coverage=0.95)

        exact = get_HPD_spatial_coverage(posterior, threshold, bin_width=bin_width)
        np.testing.assert_allclose(exact, bin_width[hpd_bins].sum(), **FLOAT64_ROUNDING)

        # The uniform default differs because the HPD spans two bin widths.
        uniform = get_HPD_spatial_coverage(posterior, threshold)
        assert not np.isclose(exact[0], uniform[0], **BIN_WIDTH_EFFECT)

    def test_hpd_spatial_coverage_bin_width_rejects_multidim(self):
        """``bin_width`` is only valid for a single position dim."""
        probs = np.zeros((1, 2, 2))
        probs[0, 0, 0] = 1.0
        posterior = xr.DataArray(
            probs,
            dims=["time", "x_position", "y_position"],
            coords={"x_position": [0.0, 1.0], "y_position": [0.0, 2.0]},
        )
        threshold = get_highest_posterior_threshold(posterior, coverage=0.95)
        with pytest.raises(ValueError, match="single"):
            get_HPD_spatial_coverage(
                posterior, threshold, bin_width=np.array([1.0, 1.0])
            )

    def test_hpd_spatial_coverage_rejects_length_one_dim(self):
        """A degenerate single-bin position axis raises a descriptive error.

        ``np.diff`` of a length-1 coordinate is empty, so inferring the bin
        width from coordinates is impossible; the function must raise a clear
        ``ValueError`` rather than a bare numpy ``IndexError``.
        """
        probs = np.ones((2, 1))
        posterior = xr.DataArray(
            probs, dims=["time", "position"], coords={"position": [0.0]}
        )
        threshold = get_highest_posterior_threshold(posterior, coverage=0.95)
        with pytest.raises(ValueError, match="at least 2"):
            get_HPD_spatial_coverage(posterior, threshold)

    def test_hpd_spatial_coverage_rejects_descending_coords(self):
        """Descending (or unsorted) position coordinates raise instead of
        silently returning a negative/wrong measure from ``np.diff(...)[0]``.
        """
        positions = np.array([4.0, 3.0, 2.0, 1.0, 0.0])  # descending
        probs = np.zeros((1, positions.size))
        probs[0, 2] = 1.0
        posterior = xr.DataArray(
            probs, dims=["time", "position"], coords={"position": positions}
        )
        threshold = get_highest_posterior_threshold(posterior, coverage=0.95)
        with pytest.raises(ValueError, match="strictly increasing"):
            get_HPD_spatial_coverage(posterior, threshold)

    def test_hpd_spatial_coverage_bin_width_shape_mismatch(self):
        """A ``bin_width`` whose length does not match the position dim raises."""
        positions = np.arange(0.0, 5.0, 1.0)  # 5 bins
        probs = np.zeros((1, positions.size))
        probs[0, 1] = 1.0
        posterior = xr.DataArray(
            probs, dims=["time", "position"], coords={"position": positions}
        )
        threshold = get_highest_posterior_threshold(posterior, coverage=0.95)
        with pytest.raises(ValueError, match="shape"):
            get_HPD_spatial_coverage(
                posterior, threshold, bin_width=np.array([1.0, 1.0, 1.0])
            )


def _two_arm_posterior(within_arm_slope):
    """50 bins of 2 cm at density d and 50 of 1 cm at density 1.5 d.

    ``within_arm_slope`` lowers each arm's density along the arm by that
    fraction per bin; zero leaves every bin of an arm tied.
    """
    widths = np.concatenate([np.full(50, 2.0), np.full(50, 1.0)])
    edges = np.concatenate([[0.0], np.cumsum(widths)])
    centers = 0.5 * (edges[:-1] + edges[1:])
    along_arm = 1 - within_arm_slope * np.tile(np.arange(50), 2)
    density = np.repeat([1.0, 1.5], 50) * along_arm
    mass = density * widths / np.sum(density * widths)
    posterior = xr.DataArray(
        mass[None], dims=("time", "position"), coords={"position": centers}
    )
    return posterior, widths


class TestHPDUnequalBinWidths:
    """``coverage`` with ``bin_width`` gives the highest-density region."""

    def test_region_holds_the_densest_bins(self):
        """Half the mass: all of the narrow, dense arm and 7 wide bins.

        The dense arm holds 75/175 of the mass in 50 cm; the 7 densest 2 cm
        bins take the region past half, 64 cm in all. A mass threshold takes
        the wide arm first: 88 cm, none of the dense arm.
        """
        posterior, widths = _two_arm_posterior(within_arm_slope=1e-4)
        by_density = get_HPD_spatial_coverage(posterior, bin_width=widths, coverage=0.5)
        by_mass = get_HPD_spatial_coverage(
            posterior,
            get_highest_posterior_threshold(posterior, coverage=0.5),
            bin_width=widths,
        )
        np.testing.assert_allclose(by_density, 64.0, **FLOAT64_ROUNDING)
        np.testing.assert_allclose(by_mass, 88.0, **FLOAT64_ROUNDING)

    def test_tied_low_density_arm_enters_whole(self):
        """Bins of equal density are all in or all out, as with equal widths.

        With every 2 cm bin at the same density, the dense arm alone (3/7 of
        the mass) falls short of half, so the region is the whole track.
        """
        posterior, widths = _two_arm_posterior(within_arm_slope=0.0)
        np.testing.assert_allclose(
            get_HPD_spatial_coverage(posterior, bin_width=widths, coverage=0.5),
            150.0,
            **FLOAT64_ROUNDING,
        )

    def test_equal_widths_give_the_mass_region(self):
        """With equal widths, density and mass rank the bins alike."""
        rng = np.random.default_rng(0)
        posterior = xr.DataArray(
            np.vstack([rng.dirichlet(np.ones(20), size=5), np.full(20, np.nan)]),
            dims=("time", "position"),
            coords={"position": np.arange(0.0, 160.0, 8.0)},
        )
        widths = np.full(20, 8.0)
        by_mass = get_HPD_spatial_coverage(
            posterior,
            get_highest_posterior_threshold(posterior, coverage=0.8),
            bin_width=widths,
        )
        np.testing.assert_allclose(
            get_HPD_spatial_coverage(posterior, bin_width=widths, coverage=0.8),
            by_mass,
            **FLOAT64_ROUNDING,
        )
        # The width-free default measures the same 8 cm bins.
        np.testing.assert_allclose(
            get_HPD_spatial_coverage(
                posterior, get_highest_posterior_threshold(posterior, coverage=0.8)
            ),
            by_mass,
            **FLOAT64_ROUNDING,
        )
        assert np.isnan(by_mass[-1])

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"hpd_threshold": np.array([0.01]), "coverage": 0.5}, "no hpd_threshold"),
            ({"coverage": 0.5, "bin_width": None}, "bin_width"),
            ({}, "hpd_threshold"),
        ],
    )
    def test_threshold_and_coverage_cannot_be_mixed(self, kwargs, message):
        """A density ranking is only computed and applied in one call."""
        posterior, widths = _two_arm_posterior(within_arm_slope=0.0)
        kwargs = {"bin_width": widths, **kwargs}
        with pytest.raises(ValueError, match=message):
            get_HPD_spatial_coverage(posterior, **kwargs)

    @pytest.mark.parametrize("coverage", OUT_OF_RANGE_COVERAGE)
    def test_rejects_coverage_outside_unit_interval(self, coverage):
        posterior, widths = _two_arm_posterior(within_arm_slope=0.0)
        with pytest.raises(ValueError, match="coverage"):
            get_HPD_spatial_coverage(posterior, bin_width=widths, coverage=coverage)
        with pytest.raises(ValueError, match="coverage"):
            posterior_consistency_hpd_overlap(
                posterior.values, posterior.values, coverage=coverage, bin_width=widths
            )

    def test_rejects_nonpositive_widths(self):
        posterior, widths = _two_arm_posterior(within_arm_slope=0.0)
        widths[3] = 0.0
        with pytest.raises(ValueError, match="positive"):
            get_HPD_spatial_coverage(posterior, bin_width=widths, coverage=0.5)


# ---------------------------------------------------------------------------
# KL divergence tests
# ---------------------------------------------------------------------------


class TestPosteriorConsistencyKLDivergence:
    """Test KL divergence computation."""

    def test_identical_distributions_zero(self):
        """KL(P || P) should be 0."""
        p = np.array([[0.3, 0.5, 0.2], [0.1, 0.8, 0.1]])

        kl = posterior_consistency_kl_divergence(p, p)

        np.testing.assert_allclose(kl, 0.0, **FLOAT64_ROUNDING)

    def test_non_negative(self):
        """KL divergence is always >= 0."""
        rng = np.random.default_rng(42)
        p = rng.dirichlet(np.ones(10), size=5)
        q = rng.dirichlet(np.ones(10), size=5)

        kl = posterior_consistency_kl_divergence(p, q)

        assert np.all(kl >= -1e-10)  # numerical tolerance

    def test_known_analytic_value(self):
        """Verify against hand-computed KL divergence."""
        # KL([0.9, 0.1] || [0.5, 0.5]) = 0.9*ln(0.9/0.5) + 0.1*ln(0.1/0.5)
        p = np.array([[0.9, 0.1]])
        q = np.array([[0.5, 0.5]])
        expected = 0.9 * np.log(0.9 / 0.5) + 0.1 * np.log(0.1 / 0.5)

        kl = posterior_consistency_kl_divergence(p, q)

        assert kl[0] == approx(expected, FLOAT64_ROUNDING)

    def test_output_shape(self):
        """Output should be (n_time,)."""
        rng = np.random.default_rng(7)
        p = rng.dirichlet(np.ones(10), size=3)
        q = rng.dirichlet(np.ones(10), size=3)

        kl = posterior_consistency_kl_divergence(p, q)

        assert kl.shape == (3,)

    def test_rejects_3d_input(self):
        """Un-flattened (n_time, n_x, n_y) input must raise, not silently reduce.

        ``entropy(..., axis=-1)`` would reduce only the last axis and return a
        wrong-shaped ``(n_time, n_x)`` array; the docstring promises a flattened
        ``(n_time, n_position_bins)`` contract, so 3-D input must raise.
        """
        p = np.ones((2, 3, 3)) / 9.0
        with pytest.raises(ValueError, match="2-D"):
            posterior_consistency_kl_divergence(p, p)

    def test_rejects_shape_mismatch(self):
        """posterior and likelihood must share a shape."""
        p = np.full((2, 3), 1.0 / 3.0)
        q = np.full((2, 4), 1.0 / 4.0)
        with pytest.raises(ValueError, match="same shape"):
            posterior_consistency_kl_divergence(p, q)


# ---------------------------------------------------------------------------
# HPD overlap tests
# ---------------------------------------------------------------------------


class TestPosteriorConsistencyHPDOverlap:
    """Test HPD overlap computation."""

    def test_identical_distributions_full_overlap(self):
        """Identical distributions should have overlap = 1.0."""
        rng = np.random.default_rng(42)
        p = rng.dirichlet(np.ones(20), size=3)

        overlap = posterior_consistency_hpd_overlap(p, p, coverage=0.95)

        np.testing.assert_allclose(overlap, 1.0, **FLOAT64_ROUNDING)

    def test_disjoint_distributions_zero_overlap(self):
        """Non-overlapping HPD regions should have overlap = 0.0."""
        # p peaked at left, q peaked at right
        p = np.zeros((1, 20))
        p[0, 0] = 1.0
        q = np.zeros((1, 20))
        q[0, 19] = 1.0

        overlap = posterior_consistency_hpd_overlap(p, q, coverage=0.5)

        assert overlap[0] == approx(0.0, FLOAT64_ROUNDING)

    def test_nested_regions_use_smaller_region_size(self):
        """A ⊂ B gives containment 1.0, unlike Jaccard (0.5) or Dice (2/3).

        At 90% coverage the HPD of ``p`` is bins {0, 1} (|A| = 2) and that of
        ``q`` is bins {0, 1, 2, 3} (|B| = 4).
        """
        p = np.zeros((1, 10))
        p[0, :2] = 0.5
        q = np.zeros((1, 10))
        q[0, :4] = 0.25

        overlap = posterior_consistency_hpd_overlap(p, q, coverage=0.9)

        np.testing.assert_allclose(overlap, [1.0], **FLOAT64_ROUNDING)

    def test_partial_overlap_matches_containment_coefficient(self):
        """|A∩B| / min(|A|, |B|) for A = {0, 1, 2}, B = {2, 3, 4, 5}.

        The intersection is {2}, so containment is 1/3 (Jaccard 1/6, Dice
        2/7). Swapping the arguments gives the same value.
        """
        p = np.zeros((1, 10))
        p[0, :3] = 1.0 / 3.0
        q = np.zeros((1, 10))
        q[0, 2:6] = 0.25

        overlap = posterior_consistency_hpd_overlap(p, q, coverage=0.9)
        swapped = posterior_consistency_hpd_overlap(q, p, coverage=0.9)

        np.testing.assert_allclose(overlap, [1.0 / 3.0], **FLOAT64_ROUNDING)
        np.testing.assert_allclose(swapped, [1.0 / 3.0], **FLOAT64_ROUNDING)

    def test_bin_width_measures_overlap_in_width(self):
        """With widths [1, 1, 4], A = {0, 2} and B = {1, 2} share 4 of 5 cm.

        Counting bins gives 1 of 2.
        """
        p = np.array([[0.3, 0.0, 0.7]])
        q = np.array([[0.0, 0.3, 0.7]])
        widths = np.array([1.0, 1.0, 4.0])

        np.testing.assert_allclose(
            posterior_consistency_hpd_overlap(p, q, coverage=0.95, bin_width=widths),
            [0.8],
            **FLOAT64_ROUNDING,
        )
        np.testing.assert_allclose(
            posterior_consistency_hpd_overlap(p, q, coverage=0.95),
            [0.5],
            **FLOAT64_ROUNDING,
        )

    def test_bin_width_takes_both_inputs_as_masses(self):
        """A likelihood at bin centres is multiplied by the widths first.

        Two arms: 50 bins of 2 cm and 50 of 1 cm. The likelihood is 1.2 on the
        wide arm and 1.0 on the narrow one, so the wide arm is its 50% region;
        the posterior sits on the narrow arm, so the regions do not overlap.
        Passing ``L / sum(L)`` instead would divide by the widths twice and
        make the likelihood's region the whole track.
        """
        widths = np.repeat([2.0, 1.0], 50)
        likelihood_at_centers = np.repeat([1.2, 1.0], 50)[None]
        likelihood = likelihood_at_centers * widths
        likelihood /= likelihood.sum(axis=1, keepdims=True)
        posterior = np.repeat([0.0, 1.0 / 50], 50)[None]

        np.testing.assert_array_equal(
            posterior_consistency_hpd_overlap(
                posterior, likelihood, coverage=0.5, bin_width=widths
            ),
            [0.0],
        )

    def test_overlap_in_unit_range(self):
        """Overlap should be in [0, 1]."""
        rng = np.random.default_rng(42)
        p = rng.dirichlet(np.ones(20), size=5)
        q = rng.dirichlet(np.ones(20), size=5)

        overlap = posterior_consistency_hpd_overlap(p, q, coverage=0.95)

        assert np.all(overlap >= 0.0)
        assert np.all(overlap <= 1.0)

    def test_output_shape(self):
        """Output should be (n_time,)."""
        rng = np.random.default_rng(0)
        p = rng.dirichlet(np.ones(10), size=4)
        q = rng.dirichlet(np.ones(10), size=4)

        overlap = posterior_consistency_hpd_overlap(p, q, coverage=0.95)

        assert overlap.shape == (4,)

    def test_rejects_3d_input(self):
        """Un-flattened (n_time, n_x, n_y) input must raise rather than run on
        ``axis=1`` and return a wrong-shaped result.

        Uses ``n_time == n_x`` (3, 3, 3): with this shape an unguarded
        ``posterior >= threshold[:, None]`` broadcast *succeeds* and the
        function silently returns a wrong-shaped ``(3, 3)`` array — the
        genuinely silent failure the guard prevents (a shape like (2, 3, 3)
        would only trip an incidental broadcast error, not the silent path).
        """
        p = np.ones((3, 3, 3)) / 9.0
        with pytest.raises(ValueError, match="2-D"):
            posterior_consistency_hpd_overlap(p, p, coverage=0.95)
