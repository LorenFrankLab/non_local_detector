"""Tests for simulator contract compliance.

These tests verify that simulator outputs conform to the ClusterlessSimOutput
contract defined in non_local_detector.simulate. They enforce shapes, units, and
invariants to catch regressions early.
"""

import numpy as np
import pytest

from non_local_detector.simulate._sim_contract import ClusterlessSimOutput
from non_local_detector.simulate.clusterless_simulation import make_simulated_run_data
from non_local_detector.simulate.mearec_placefield_simulation import (
    FeatureTransform,
    _strictly_increasing_times,
    apply_mark_transform,
    fit_mark_transform,
    load_npz_template_amplitudes,
    make_mearec_placefield_run_data,
    route_units_to_shanks_by_peak,
    split_template_amplitudes_by_shank,
)
from non_local_detector.simulate.probe_layouts import (
    ProbeContact,
    ProbeLayout,
    polymer_probe_layout,
    tetrode_probe_layout,
)


def _demo_template_amplitudes(layout, n_units_per_shank, *, seed=0):
    """Explicit unit×contact template amplitudes for exercising the simulator.

    The synthetic point-source amplitude model was removed, so the simulator
    requires a real template source; tests pass these arbitrary-but-structured
    amplitudes (each unit peaks on a contact of its assigned shank so peak
    routing is unambiguous and exactly ``n_units_per_shank`` units land on each
    shank). Shape: ``(n_units_per_shank * n_shanks, layout.n_contacts)``, matching
    the layout passed as ``probe_layout``.
    """
    rng = np.random.default_rng(seed)
    shank_ids = layout.shank_ids
    n_units = n_units_per_shank * len(shank_ids)
    column_shank = np.asarray([c.shank_id for c in layout.contacts])
    amps = rng.uniform(1.0, 5.0, size=(n_units, layout.n_contacts))
    for unit in range(n_units):
        target = shank_ids[unit // n_units_per_shank]
        cols = np.flatnonzero(column_shank == target)
        profile = rng.uniform(40.0, 120.0, size=cols.size)
        profile[rng.integers(cols.size)] += 150.0  # clear peak for routing
        amps[unit, cols] = profile
    return amps


def test_shapes_and_lengths_per_electrode() -> None:
    """Verify output shapes and per-electrode array lengths match."""
    n_tetrodes = 3
    place_field_means = np.arange(0, 120, 10)  # 12 neurons, divisible by 3
    sim = make_simulated_run_data(
        n_tetrodes=n_tetrodes,
        place_field_means=place_field_means,
        sampling_frequency=500,
        n_runs=1,
        seed=0,
    )

    # Basic shape checks
    assert sim.edges.ndim == 1, "Edges must be 1D"
    assert sim.edges.size >= 2, "Must have at least 2 bin edges"
    assert sim.position_time.ndim == 1, "Position time must be 1D"
    assert sim.position.ndim == 2, "Position must be 2D (n_time, n_pos_dims)"
    assert sim.position.shape[0] == sim.position_time.shape[0], (
        "Position and position_time must have same length"
    )

    # Per-electrode list lengths
    n_electrodes = len(sim.spike_times)
    assert len(sim.spike_waveform_features) == n_electrodes, (
        "spike_times and spike_waveform_features must have same length"
    )
    assert n_electrodes == 3, f"Expected 3 electrodes, got {n_electrodes}"

    # Per-electrode array shapes
    for i, (times, features) in enumerate(
        zip(sim.spike_times, sim.spike_waveform_features, strict=True)
    ):
        assert times.ndim == 1, f"Electrode {i}: spike times must be 1D"
        assert features.ndim == 2, f"Electrode {i}: features must be 2D"
        assert features.shape[0] == times.shape[0], (
            f"Electrode {i}: feature count must match spike count"
        )
        assert features.shape[1] == 4, f"Electrode {i}: expected 4 features per spike"

    # Dtypes
    assert np.issubdtype(sim.position_time.dtype, np.floating), (
        "position_time must be float"
    )
    assert np.issubdtype(sim.position.dtype, np.floating), "position must be float"
    assert np.issubdtype(sim.edges.dtype, np.floating), "edges must be float"
    for i, times in enumerate(sim.spike_times):
        assert np.issubdtype(times.dtype, np.floating), (
            f"Electrode {i}: spike times must be float"
        )
    for i, features in enumerate(sim.spike_waveform_features):
        assert np.issubdtype(features.dtype, np.floating), (
            f"Electrode {i}: features must be float"
        )


def test_times_sorted_and_in_bounds() -> None:
    """Verify times are sorted and within valid bounds."""
    sim = make_simulated_run_data(
        n_tetrodes=2, sampling_frequency=500, n_runs=1, seed=1
    )

    # Position time must be sorted
    assert np.all(np.diff(sim.position_time) > 0), (
        "position_time must be strictly increasing"
    )

    # Edges must be sorted
    assert np.all(np.diff(sim.edges) > 0), "edges must be strictly increasing"

    # Spike times bounds and sorting
    t_min, t_max = sim.edges[0], sim.edges[-1]
    for i, times in enumerate(sim.spike_times):
        if times.size == 0:
            continue  # Empty electrode is valid
        assert np.all(np.isfinite(times)), f"Electrode {i}: times must be finite"
        assert np.all((times >= t_min) & (times <= t_max)), (
            f"Electrode {i}: spike times must be within [t_min, t_max]"
        )
        if times.size > 1:
            assert np.all(np.diff(times) > 0), (
                f"Electrode {i}: spike times must be strictly increasing"
            )


def test_no_nans_finite_features() -> None:
    """Verify no NaN values in features and all values are finite."""
    sim = make_simulated_run_data(
        n_tetrodes=2, sampling_frequency=500, n_runs=1, seed=2
    )

    # Check spike waveform features for NaNs
    for i, features in enumerate(sim.spike_waveform_features):
        assert np.all(np.isfinite(features)), f"Electrode {i}: features must be finite"
        assert not np.any(np.isnan(features)), f"Electrode {i}: no NaN values allowed"

    # Check position for NaNs
    assert np.all(np.isfinite(sim.position)), "position must be finite"
    assert not np.any(np.isnan(sim.position)), "position must not contain NaN"

    # Check position_time for NaNs
    assert np.all(np.isfinite(sim.position_time)), "position_time must be finite"
    assert not np.any(np.isnan(sim.position_time)), "position_time must not contain NaN"


def test_optional_empty_electrode() -> None:
    """Verify that empty electrodes have correct shapes."""
    # Use very short duration to potentially get empty electrodes
    sim = make_simulated_run_data(
        n_tetrodes=4, sampling_frequency=1000, n_runs=1, seed=3
    )

    for i, (times, features) in enumerate(
        zip(sim.spike_times, sim.spike_waveform_features, strict=True)
    ):
        if times.size == 0:
            # Empty electrode
            assert times.shape == (0,), f"Electrode {i}: empty times must be shape (0,)"
            assert features.shape[0] == 0, (
                f"Electrode {i}: empty features must have 0 rows"
            )
            assert features.shape[1] == 4, (
                f"Electrode {i}: empty features must still have 4 columns"
            )
            assert features.shape == (
                0,
                4,
            ), f"Electrode {i}: empty features must be shape (0, 4)"


def test_bin_widths_consistency() -> None:
    """Verify bin_widths matches np.diff(edges)."""
    sim = make_simulated_run_data(
        n_tetrodes=2, sampling_frequency=500, n_runs=1, seed=4
    )

    if sim.bin_widths is not None:
        expected_bin_widths = np.diff(sim.edges)
        np.testing.assert_allclose(
            sim.bin_widths,
            expected_bin_widths,
            rtol=1e-10,
            err_msg="bin_widths must equal np.diff(edges)",
        )


def test_environment_fitted() -> None:
    """Verify that environment is fitted with position data."""
    sim = make_simulated_run_data(
        n_tetrodes=2, sampling_frequency=500, n_runs=1, seed=5
    )

    # Check that environment exists and has expected attributes after fitting
    assert sim.environment is not None, "environment must be provided"
    assert hasattr(sim.environment, "place_bin_centers_"), (
        "environment must be fitted (has place_bin_centers_)"
    )
    assert sim.environment.place_bin_centers_ is not None, (
        "place_bin_centers_ must be set after fitting"
    )


def test_deterministic_seeding() -> None:
    """Verify that same seed produces identical outputs."""
    seed = 42
    n_tetrodes = 3
    place_field_means = np.arange(0, 120, 10)  # 12 neurons, divisible by 3
    sim1 = make_simulated_run_data(
        n_tetrodes=n_tetrodes,
        place_field_means=place_field_means,
        sampling_frequency=500,
        n_runs=2,
        seed=seed,
    )
    sim2 = make_simulated_run_data(
        n_tetrodes=n_tetrodes,
        place_field_means=place_field_means,
        sampling_frequency=500,
        n_runs=2,
        seed=seed,
    )

    # Check spike counts are identical
    counts1 = [len(t) for t in sim1.spike_times]
    counts2 = [len(t) for t in sim2.spike_times]
    assert counts1 == counts2, "Same seed must produce identical spike counts"

    # Check spike times are identical
    for i, (t1, t2) in enumerate(zip(sim1.spike_times, sim2.spike_times, strict=True)):
        np.testing.assert_array_equal(
            t1,
            t2,
            err_msg=f"Electrode {i}: spike times must be identical with same seed",
        )

    # Check features are identical
    for i, (f1, f2) in enumerate(
        zip(sim1.spike_waveform_features, sim2.spike_waveform_features, strict=True)
    ):
        np.testing.assert_array_equal(
            f1, f2, err_msg=f"Electrode {i}: features must be identical with same seed"
        )


def test_different_seeds_produce_different_outputs() -> None:
    """Verify that different seeds produce different outputs."""
    n_tetrodes = 3
    place_field_means = np.arange(0, 120, 10)  # 12 neurons, divisible by 3
    sim1 = make_simulated_run_data(
        n_tetrodes=n_tetrodes,
        place_field_means=place_field_means,
        sampling_frequency=500,
        n_runs=2,
        seed=10,
    )
    sim2 = make_simulated_run_data(
        n_tetrodes=n_tetrodes,
        place_field_means=place_field_means,
        sampling_frequency=500,
        n_runs=2,
        seed=20,
    )

    # Check that at least one electrode has different spike counts or times
    counts1 = [len(t) for t in sim1.spike_times]
    counts2 = [len(t) for t in sim2.spike_times]

    # It's extremely unlikely (probability ~0) that different seeds produce
    # identical spike patterns
    assert counts1 != counts2 or not all(
        np.array_equal(t1, t2)
        for t1, t2 in zip(sim1.spike_times, sim2.spike_times, strict=True)
    ), "Different seeds should produce different outputs"


def test_spike_times_units_are_seconds() -> None:
    """Verify that spike times are in seconds (not samples)."""
    sampling_frequency = 500  # Hz
    duration_runs = 1
    track_height = 175
    running_speed = 15

    # Expected duration in seconds
    expected_duration = duration_runs * 2 * track_height / running_speed

    sim = make_simulated_run_data(
        n_tetrodes=2,
        sampling_frequency=sampling_frequency,
        n_runs=duration_runs,
        track_height=track_height,
        running_speed=running_speed,
        seed=6,
    )

    # Check position time is in reasonable range (seconds, not samples)
    assert sim.position_time[-1] < expected_duration * 2, (
        "position_time should be in seconds"
    )
    assert sim.position_time[-1] > expected_duration * 0.5, (
        "position_time seems too small"
    )

    # Check spike times are in same range as position time
    for i, times in enumerate(sim.spike_times):
        if times.size > 0:
            assert times[-1] <= sim.position_time[-1], (
                f"Electrode {i}: spike times must be within position time range"
            )
            # Spike times should be in seconds (< 100), not samples (> 1000)
            assert times[-1] < 1000, (
                f"Electrode {i}: spike times appear to be in samples, not seconds"
            )


@pytest.mark.parametrize("n_tetrodes", [1, 2, 4, 8])
def test_variable_electrode_counts(n_tetrodes: int) -> None:
    """Test that simulator works with different numbers of electrodes."""
    # Adjust place fields to be divisible by n_tetrodes
    n_neurons = n_tetrodes * 4  # 4 neurons per tetrode
    place_field_means = np.linspace(0, 200, n_neurons, endpoint=False)

    sim = make_simulated_run_data(
        n_tetrodes=n_tetrodes,
        place_field_means=place_field_means,
        sampling_frequency=500,
        n_runs=1,
        seed=7,
    )

    assert len(sim.spike_times) == n_tetrodes, (
        f"Expected {n_tetrodes} electrodes in spike_times"
    )
    assert len(sim.spike_waveform_features) == n_tetrodes, (
        f"Expected {n_tetrodes} electrodes in spike_waveform_features"
    )


def test_position_is_2d():
    """Verify position is always 2D even for 1D tracks."""
    sim = make_simulated_run_data(
        n_tetrodes=2, sampling_frequency=500, n_runs=1, seed=8
    )

    assert sim.position.ndim == 2, "position must be 2D"
    assert sim.position.shape[1] == 1, (
        "position must have 1 spatial dimension for 1D track"
    )


def test_mearec_placefield_shank_mark_contract() -> None:
    """Shank-mark simulator returns one decoder stream per shank."""
    layout = polymer_probe_layout().subsample_contacts_per_shank(8)
    sim = make_mearec_placefield_run_data(
        probe_layout=layout,
        n_units_per_shank=2,
        unit_contact_amplitudes=_demo_template_amplitudes(layout, 2),
        sampling_frequency=500,
        n_runs=1,
        max_rate=30.0,
        seed=0,
    )

    assert len(sim.spike_times) == 4
    assert len(sim.spike_waveform_features) == 4
    assert sim.probe_layout is not None
    assert sim.ground_truth is not None
    assert sim.probe_layout.n_shanks == 4
    assert sim.position.ndim == 2
    assert sim.position.shape[1] == 1
    assert np.all(np.diff(sim.position_time) > 0)
    assert np.all(np.diff(sim.edges) > 0)

    for shank_id, (times, features) in enumerate(
        zip(sim.spike_times, sim.spike_waveform_features, strict=True)
    ):
        assert times.ndim == 1
        assert features.ndim == 2
        assert features.shape[0] == times.shape[0]
        assert features.shape[1] == 8
        assert np.all(np.isfinite(times))
        assert np.all(np.isfinite(features))
        if times.size > 1:
            assert np.all(np.diff(times) > 0), (
                f"Shank {shank_id} times must be strictly increasing"
            )


def test_mearec_placefield_deterministic_seed() -> None:
    """Same seed produces identical shank-mark simulations."""
    layout = polymer_probe_layout().subsample_contacts_per_shank(4)
    kwargs = {
        "probe_layout": layout,
        "n_units_per_shank": 2,
        "unit_contact_amplitudes": _demo_template_amplitudes(layout, 2),
        "sampling_frequency": 500,
        "n_runs": 1,
        "max_rate": 25.0,
        "seed": 123,
    }
    sim1 = make_mearec_placefield_run_data(**kwargs)
    sim2 = make_mearec_placefield_run_data(**kwargs)

    np.testing.assert_array_equal(sim1.position_time, sim2.position_time)
    np.testing.assert_array_equal(sim1.position, sim2.position)
    for times1, times2 in zip(sim1.spike_times, sim2.spike_times, strict=True):
        np.testing.assert_array_equal(times1, times2)
    for features1, features2 in zip(
        sim1.spike_waveform_features,
        sim2.spike_waveform_features,
        strict=True,
    ):
        np.testing.assert_array_equal(features1, features2)


def test_mearec_placefield_variable_contacts_per_shank() -> None:
    """Feature dimensionality follows the selected contact count."""
    full = polymer_probe_layout()
    amps = _demo_template_amplitudes(full, 1)
    reference_times = None
    for n_contacts in (4, 8, 16):
        sim = make_mearec_placefield_run_data(
            probe_layout=full,
            contacts_per_shank=n_contacts,
            n_units_per_shank=1,
            unit_contact_amplitudes=amps,
            sampling_frequency=500,
            n_runs=1,
            max_rate=30.0,
            seed=10,
        )
        assert len(sim.spike_waveform_features) == 4
        if reference_times is None:
            reference_times = sim.spike_times
        else:
            for observed, expected in zip(
                sim.spike_times, reference_times, strict=True
            ):
                np.testing.assert_array_equal(observed, expected)
        for features in sim.spike_waveform_features:
            assert features.shape[1] == n_contacts
            assert np.all(np.isfinite(features))


def test_template_amplitudes_split_by_shank() -> None:
    """MEArec-style unit-contact amplitudes split into shank-local marks."""
    layout = polymer_probe_layout().subsample_contacts_per_shank(4)
    n_units_per_shank = 2
    n_units = layout.n_shanks * n_units_per_shank
    amplitudes = np.arange(n_units * layout.n_contacts, dtype=float).reshape(
        n_units, layout.n_contacts
    )

    shank_templates = split_template_amplitudes_by_shank(
        amplitudes,
        layout,
        n_units_per_shank=n_units_per_shank,
    )

    assert len(shank_templates) == layout.n_shanks
    for shank_ind, templates in enumerate(shank_templates):
        assert templates.shape == (n_units_per_shank, 4)
        expected_units = slice(
            shank_ind * n_units_per_shank, (shank_ind + 1) * n_units_per_shank
        )
        expected_contacts = slice(shank_ind * 4, (shank_ind + 1) * 4)
        np.testing.assert_array_equal(
            templates, amplitudes[expected_units, expected_contacts]
        )


def test_template_amplitudes_shape_validation() -> None:
    """Bad manually supplied templates fail before spike generation."""
    layout = polymer_probe_layout().subsample_contacts_per_shank(4)
    bad_templates = [np.zeros((2, 4), dtype=float) for _ in range(layout.n_shanks)]
    bad_templates[0] = np.zeros((2, 3), dtype=float)

    with pytest.raises(ValueError, match="expected \\(2, 4\\)"):
        make_mearec_placefield_run_data(
            probe_layout=layout,
            n_units_per_shank=2,
            template_amplitudes=bad_templates,
            sampling_frequency=500,
            n_runs=1,
        )


def test_mark_transforms_for_shank_features() -> None:
    """Basic feature transforms produce decoder-shaped shank lists."""
    layout = polymer_probe_layout().subsample_contacts_per_shank(8)
    sim = make_mearec_placefield_run_data(
        probe_layout=layout,
        n_units_per_shank=2,
        unit_contact_amplitudes=_demo_template_amplitudes(layout, 2),
        sampling_frequency=500,
        n_runs=1,
        max_rate=30.0,
        seed=9,
    )

    zscore = fit_mark_transform(sim.spike_waveform_features, method="zscore")
    z_features = apply_mark_transform(sim.spike_waveform_features, zscore)
    pca = fit_mark_transform(sim.spike_waveform_features, method="pca", n_components=2)
    pca_features = apply_mark_transform(sim.spike_waveform_features, pca)
    training_masks = [
        times < sim.position_time[int(0.6 * sim.position_time.size)]
        for times in sim.spike_times
    ]
    whiten = fit_mark_transform(
        sim.spike_waveform_features,
        method="whiten",
        is_training=training_masks,
    )
    whitened_features = apply_mark_transform(sim.spike_waveform_features, whiten)

    assert len(z_features) == len(sim.spike_waveform_features)
    assert len(pca_features) == len(sim.spike_waveform_features)
    assert len(whitened_features) == len(sim.spike_waveform_features)
    for original, zed, projected, whitened in zip(
        sim.spike_waveform_features,
        z_features,
        pca_features,
        whitened_features,
        strict=True,
    ):
        assert zed.shape == original.shape
        assert projected.shape == (original.shape[0], 2)
        assert whitened.shape == original.shape
        assert np.all(np.isfinite(zed))
        assert np.all(np.isfinite(projected))
        assert np.all(np.isfinite(whitened))

    assert sim.ground_truth is not None
    assert sim.probe_layout is not None
    physics = apply_mark_transform(
        sim.spike_waveform_features,
        FeatureTransform(method="physics"),
        contact_positions_by_shank_um=sim.ground_truth.contact_positions_by_shank_um,
        shank_ids=sim.probe_layout.shank_ids,
    )
    for features in physics:
        assert features.shape[1] == 4
        assert np.all(np.isfinite(features))


def test_mark_transform_training_mask_prevents_leakage() -> None:
    """Feature transforms can be fit on training spikes only."""
    features = [np.asarray([[0.0], [100.0]], dtype=float)]
    transform = fit_mark_transform(
        features,
        method="zscore",
        is_training=[np.asarray([True, False])],
    )
    transformed = apply_mark_transform(features, transform)

    np.testing.assert_array_equal(transformed[0], features[0])


def test_unit_contact_amplitudes_reused_across_contacts_sweep() -> None:
    """One full unit×contact matrix feeds any contacts-per-shank (column subsample)."""
    full = polymer_probe_layout()  # 4 shanks x 32 contacts
    rng = np.random.default_rng(0)
    amps = rng.uniform(50.0, 300.0, size=(40, full.n_contacts))
    for cps in (8, 16, 32):
        sim = make_mearec_placefield_run_data(
            probe_layout=full,
            unit_contact_amplitudes=amps,
            contacts_per_shank=cps,
            n_units_per_shank=4,
            n_runs=1,
            seed=1,
        )
        assert len(sim.spike_waveform_features) == full.n_shanks
        assert all(f.shape[1] == cps for f in sim.spike_waveform_features)


def test_subsample_column_indices_align_with_subsampled_layout() -> None:
    """Column indices are unique and count n_shanks * contacts_per_shank."""
    full = polymer_probe_layout()
    cols = full.subsample_column_indices(8)
    assert cols.size == full.n_shanks * 8
    assert np.unique(cols).size == cols.size
    assert cols.max() < full.n_contacts


def test_route_units_to_shanks_by_peak_assigns_by_peak() -> None:
    """Units route to the shank of their peak, regardless of row order."""
    layout = polymer_probe_layout()  # 4 shanks x 32 contacts
    column_shank = np.asarray([c.shank_id for c in layout.contacts])
    per_shank = layout.n_contacts // layout.n_shanks
    n_per = 2
    # One unambiguous unit per (shank, replicate), labeled by a marker amplitude
    # so we can check WHICH unit landed where; deliberately shuffled row order.
    amps, want_shank, marker = [], [], 1
    for shank_id in layout.shank_ids:
        peak_col = int(np.flatnonzero(column_shank == shank_id)[0])
        for _ in range(n_per):
            a = np.full(layout.n_contacts, 0.1)
            a[peak_col] = 100.0 + marker  # peak on this shank; unique marker
            amps.append(a)
            want_shank.append(shank_id)
            marker += 1
    amps = np.asarray(amps)
    order = np.array([5, 0, 7, 2, 4, 1, 6, 3])  # shuffled, not shank-grouped
    blocks = route_units_to_shanks_by_peak(amps[order], layout, n_units_per_shank=n_per)
    assert len(blocks) == layout.n_shanks
    for shank_id, block in zip(layout.shank_ids, blocks, strict=True):
        assert block.shape == (n_per, per_shank)
        # every routed unit's peak (its unique marker) must belong to this shank
        peak_markers = block.max(axis=1) - 100.0
        for m in peak_markers:
            assert want_shank[int(round(m)) - 1] == shank_id


def test_route_units_to_shanks_raises_on_shortage() -> None:
    """A shank with too few peaking units is an error, not a silent drop."""
    layout = polymer_probe_layout()
    column_shank = np.asarray([c.shank_id for c in layout.contacts])
    # All units peak on shank 0 -> shanks 1-3 have zero units.
    peak_col = int(np.flatnonzero(column_shank == layout.shank_ids[0])[0])
    amps = np.full((8, layout.n_contacts), 0.1)
    amps[:, peak_col] = 100.0
    with pytest.raises(ValueError, match="units peaking on it"):
        route_units_to_shanks_by_peak(amps, layout, n_units_per_shank=2)


def test_template_unit_population_frozen_across_contacts_sweep() -> None:
    """Routing on the FULL probe selects the SAME template rows as the
    contacts-per-shank changes (subsample-after-route control). Each source unit
    carries a unique marker amplitude on its shank's contacts, so we can verify
    the identical rows (not just the same shank counts) are chosen at every cps."""
    full = polymer_probe_layout()
    column_shank = np.asarray([c.shank_id for c in full.contacts])
    rng = np.random.default_rng(0)
    n_units, n_per = 40, 3
    amps = np.full((n_units, full.n_contacts), 0.1)
    shank_of_unit = rng.integers(full.n_shanks, size=n_units)
    for unit in range(n_units):
        on = column_shank == full.shank_ids[int(shank_of_unit[unit])]
        amps[unit, on] = 100.0 + unit  # unique marker, peak on the unit's shank

    def selected_markers(cps: int) -> list[list[int]]:
        sim = make_mearec_placefield_run_data(
            probe_layout=full,
            unit_contact_amplitudes=amps,
            contacts_per_shank=cps,
            n_units_per_shank=n_per,
            n_runs=1,
            seed=1,
        )
        # per shank: the sorted unique markers of the selected template rows
        return [
            sorted(int(round(float(block[r].max()))) for r in range(block.shape[0]))
            for block in sim.ground_truth.template_amplitudes
        ]

    assert selected_markers(8) == selected_markers(16) == selected_markers(32)


def test_load_npz_template_amplitudes_roundtrip(tmp_path) -> None:
    """The npz reader returns the stored unit×contact amplitude matrix."""
    amps = np.random.default_rng(0).uniform(0.0, 1.0, size=(5, 12))
    path = tmp_path / "amp.npz"
    np.savez(path, amplitude=amps)
    np.testing.assert_allclose(load_npz_template_amplitudes(path), amps)


def test_place_soma_coupling_shuffled_permutes_centers() -> None:
    """'shuffled' reorders place centers (same set) vs 'ordered'."""
    layout = polymer_probe_layout().subsample_contacts_per_shank(8)
    common = {
        "probe_layout": layout,
        "n_units_per_shank": 4,
        "unit_contact_amplitudes": _demo_template_amplitudes(layout, 4),
        "n_runs": 1,
        "seed": 2,
    }
    ordered = make_mearec_placefield_run_data(**common, place_soma_coupling="ordered")
    shuffled = make_mearec_placefield_run_data(**common, place_soma_coupling="shuffled")
    pc_o = ordered.ground_truth.unit_place_field_centers
    pc_s = shuffled.ground_truth.unit_place_field_centers
    assert not np.array_equal(pc_o, pc_s)
    np.testing.assert_array_equal(np.sort(pc_o), np.sort(pc_s))


def test_max_visible_contacts_sparsifies_clean_marks() -> None:
    """Each spike's clean mark is nonzero on at most N contacts."""
    layout = polymer_probe_layout().subsample_contacts_per_shank(16)
    sim = make_mearec_placefield_run_data(
        probe_layout=layout,
        n_units_per_shank=4,
        unit_contact_amplitudes=_demo_template_amplitudes(layout, 4),
        n_runs=1,
        seed=2,
        max_visible_contacts=3,
    )
    for clean in sim.ground_truth.clean_waveform_features:
        if clean.size:
            assert int((np.abs(clean) > 1e-9).sum(axis=1).max()) <= 3


def test_realistic_noise_knobs_validate_and_change_output() -> None:
    """Noise knobs reject negatives and change the simulated marks."""
    layout = polymer_probe_layout().subsample_contacts_per_shank(8)
    common = {
        "probe_layout": layout,
        "n_units_per_shank": 4,
        "unit_contact_amplitudes": _demo_template_amplitudes(layout, 4),
        "n_runs": 1,
        "seed": 2,
    }
    base = make_mearec_placefield_run_data(**common)
    noisy = make_mearec_placefield_run_data(
        **common, common_mode_noise_std=20.0, template_jitter_std=0.3
    )
    assert not np.array_equal(
        base.spike_waveform_features[0], noisy.spike_waveform_features[0]
    )
    with pytest.raises(ValueError):
        make_mearec_placefield_run_data(**common, template_jitter_std=-1.0)


def test_hash_population_adds_untuned_low_amplitude_spikes() -> None:
    """`hash_rate` injects a low-amplitude, position-untuned multiunit population.

    Real clusterless marks are dominated by a near-threshold "hash" blob that
    carries little position information. The hash spikes must (1) increase the
    spike count, (2) be labeled (unit id -1) in ground truth, (3) be lower
    amplitude than the isolated units, and (4) span the track (not place-tuned).
    """
    layout = polymer_probe_layout().subsample_contacts_per_shank(8)
    common = {
        "probe_layout": layout,
        "n_units_per_shank": 4,
        "unit_contact_amplitudes": _demo_template_amplitudes(layout, 4),
        "n_runs": 2,
        "seed": 3,
    }
    base = make_mearec_placefield_run_data(**common)
    hashed = make_mearec_placefield_run_data(
        **common, hash_rate=150.0, hash_amplitude=40.0
    )
    assert sum(t.size for t in hashed.spike_times) > sum(
        t.size for t in base.spike_times
    )

    gt = hashed.ground_truth
    assert gt is not None
    hash_peaks, unit_peaks, hash_positions = [], [], []
    for feats, uids, pos in zip(
        hashed.spike_waveform_features,
        gt.spike_unit_ids,
        gt.spike_true_position,
        strict=True,
    ):
        is_hash = uids == -1
        if is_hash.any():
            hash_peaks.append(feats[is_hash].max(axis=1))
            hash_positions.append(pos[is_hash])
        if (~is_hash).any():
            unit_peaks.append(feats[~is_hash].max(axis=1))
    hash_peaks = np.concatenate(hash_peaks)
    unit_peaks = np.concatenate(unit_peaks)
    hash_positions = np.concatenate(hash_positions)

    assert hash_peaks.size > 0
    # Hash spikes are lower amplitude than the isolated units.
    assert np.median(hash_peaks) < np.median(unit_peaks)
    # Hash is position-untuned: its spikes span a wide fraction of the track.
    track_span = hashed.position[:, 0].max() - hashed.position[:, 0].min()
    assert (hash_positions.max() - hash_positions.min()) > 0.7 * track_span
    # Negative rate is rejected.
    with pytest.raises(ValueError):
        make_mearec_placefield_run_data(**common, hash_rate=-1.0)


def test_unit_overlap_reduces_template_separation() -> None:
    """`unit_overlap` blends unit templates together so their marks overlap."""
    layout = polymer_probe_layout().subsample_contacts_per_shank(8)
    common = {
        "probe_layout": layout,
        "n_units_per_shank": 6,
        "unit_contact_amplitudes": _demo_template_amplitudes(layout, 6),
        "n_runs": 1,
        "seed": 4,
    }

    def mean_pairwise_template_distance(sim) -> float:
        dists = []
        assert sim.ground_truth is not None
        for templ in sim.ground_truth.template_amplitudes:
            n = templ.shape[0]
            for i in range(n):
                for j in range(i + 1, n):
                    dists.append(float(np.linalg.norm(templ[i] - templ[j])))
        return float(np.mean(dists))

    distinct = make_mearec_placefield_run_data(**common, unit_overlap=0.0)
    overlapping = make_mearec_placefield_run_data(**common, unit_overlap=0.8)
    assert mean_pairwise_template_distance(
        overlapping
    ) < mean_pairwise_template_distance(distinct)
    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError):
            make_mearec_placefield_run_data(**common, unit_overlap=bad)


def test_unit_overlap_respects_max_visible_contacts() -> None:
    """Overlap blending must not re-introduce contacts past the sparsity budget.

    Real spikes appear on only a few contacts (``max_visible_contacts``). Blending
    toward the shank mean for ``unit_overlap`` is applied BEFORE sparsification, so
    the final template still has at most ``max_visible_contacts`` nonzero contacts
    per unit even when units peak on disjoint contact neighborhoods.
    """
    layout = polymer_probe_layout().subsample_contacts_per_shank(8)
    sim = make_mearec_placefield_run_data(
        probe_layout=layout,
        n_units_per_shank=4,
        unit_contact_amplitudes=_demo_template_amplitudes(layout, 4, seed=1),
        n_runs=1,
        seed=3,
        max_visible_contacts=3,
        unit_overlap=0.5,
    )
    assert sim.ground_truth is not None
    for templ in sim.ground_truth.template_amplitudes:
        nonzero = (np.abs(templ) > 1e-9).sum(axis=1)
        assert int(nonzero.max()) <= 3, (
            f"a template row has {int(nonzero.max())} > 3 visible contacts"
        )


def test_amplitude_nuisance_creates_cross_contact_ridge() -> None:
    """Shared per-spike gain stretches marks along the diagonal (the real ridge).

    Characterizes the existing `amplitude_nuisance_log_std` knob on a dense
    single-unit tetrode (every contact sees every spike, so unit-identity does
    not confound). A shared multiplicative gain scales all contacts together,
    widening the spread of the per-spike amplitude vector's L2 norm — i.e. it
    pushes mass along the diagonal ridge rather than into a round blob.
    """
    tetrode = tetrode_probe_layout()
    common = {
        "probe_layout": tetrode,
        "n_units_per_shank": 1,
        "unit_contact_amplitudes": _demo_template_amplitudes(tetrode, 1),
        "n_runs": 3,
        "seed": 5,
    }

    def gain_spread(sim, shank: int = 0) -> float:
        feats = sim.spike_waveform_features[shank]
        norms = np.linalg.norm(feats, axis=1)
        return float(norms.std() / norms.mean())

    isotropic = make_mearec_placefield_run_data(
        **common, amplitude_nuisance_log_std=0.0
    )
    ridge = make_mearec_placefield_run_data(**common, amplitude_nuisance_log_std=0.6)
    assert gain_spread(ridge) > gain_spread(isotropic) + 0.1


def test_pca_whiten_training_mask_prevents_leakage() -> None:
    """PCA/whiten components are fit on training rows only.

    Fitting with an ``is_training`` mask must give the SAME parameters as fitting
    on the explicitly-sliced training rows with no mask. Otherwise held-out rows
    would leak into the learned subspace.
    """
    rng = np.random.default_rng(0)
    features = [rng.normal(size=(60, 4)), rng.normal(size=(40, 4))]
    masks = [np.arange(f.shape[0]) < (f.shape[0] // 2) for f in features]
    train_only = [f[m] for f, m in zip(features, masks, strict=True)]

    for method, kwargs in (("pca", {"n_components": 2}), ("whiten", {})):
        masked = fit_mark_transform(
            features, method=method, is_training=masks, **kwargs
        )
        sliced = fit_mark_transform(train_only, method=method, **kwargs)
        assert masked.components is not None and sliced.components is not None
        for shank in range(len(features)):
            np.testing.assert_allclose(masked.mean[shank], sliced.mean[shank])
            np.testing.assert_allclose(masked.scale[shank], sliced.scale[shank])
            np.testing.assert_allclose(
                masked.components[shank], sliced.components[shank]
            )


def test_apply_mark_transform_rejects_column_count_mismatch() -> None:
    """A transform fit on D-column marks cannot be applied to a different D."""
    fitted = fit_mark_transform([np.ones((10, 4))], method="zscore")
    with pytest.raises(ValueError):
        apply_mark_transform([np.ones((10, 3))], fitted)


def test_amplitude_nuisance_changes_output_and_rejects_negative() -> None:
    """Per-spike amplitude nuisance scales marks and must be non-negative."""
    layout = polymer_probe_layout().subsample_contacts_per_shank(8)
    common = {
        "probe_layout": layout,
        "n_units_per_shank": 4,
        "unit_contact_amplitudes": _demo_template_amplitudes(layout, 4),
        "n_runs": 1,
        "seed": 7,
    }
    base = make_mearec_placefield_run_data(**common)
    jittered = make_mearec_placefield_run_data(**common, amplitude_nuisance_log_std=0.5)
    assert not np.array_equal(
        base.spike_waveform_features[0], jittered.spike_waveform_features[0]
    )
    with pytest.raises(ValueError):
        make_mearec_placefield_run_data(**common, amplitude_nuisance_log_std=-0.1)


def test_route_by_peak_contact_false_uses_positional_assignment() -> None:
    """With ``route_by_peak_contact=False`` units keep their row-block shank.

    Build an amplitude matrix whose PEAK contradicts the positional block order,
    then confirm the two routing modes disagree (peak-routing follows the peak,
    positional routing follows the row block) — i.e. the flag actually switches
    behavior rather than being ignored.
    """
    full = polymer_probe_layout()
    column_shank = np.asarray([c.shank_id for c in full.contacts])
    n_per = 2
    n_units = full.n_shanks * n_per
    # Every unit peaks on shank 0, but row blocks span all shanks in order.
    peak_col = int(np.flatnonzero(column_shank == full.shank_ids[0])[0])
    amps = np.full((n_units, full.n_contacts), 0.1)
    amps[:, peak_col] = 200.0

    positional = make_mearec_placefield_run_data(
        probe_layout=full,
        unit_contact_amplitudes=amps,
        n_units_per_shank=n_per,
        n_runs=1,
        seed=1,
        route_by_peak_contact=False,
    )
    # Positional assignment must succeed and yield one stream per shank, even
    # though every unit's peak is on shank 0 (which would starve peak-routing).
    assert len(positional.spike_waveform_features) == full.n_shanks
    with pytest.raises(ValueError, match="units peaking on it"):
        make_mearec_placefield_run_data(
            probe_layout=full,
            unit_contact_amplitudes=amps,
            n_units_per_shank=n_per,
            n_runs=1,
            seed=1,
            route_by_peak_contact=True,
        )


def test_strictly_increasing_times_breaks_ties() -> None:
    """Tied/decreasing spike times are nudged to a strictly increasing stream."""
    # Called on an already-sorted stream (the simulator sorts first); ties within
    # a sample interval are the case it must break.
    times = np.asarray([0.0, 0.0, 0.0, 0.5, 0.5], dtype=float)
    out = _strictly_increasing_times(times, sampling_frequency=1000.0)
    assert np.all(np.diff(out) > 0)
    # Nudges are tiny (sub-sample), so values stay essentially unchanged.
    np.testing.assert_allclose(out, times, atol=1e-6)
    # Degenerate sizes pass through unchanged.
    np.testing.assert_array_equal(
        _strictly_increasing_times(np.asarray([3.0]), 1000.0), [3.0]
    )


def test_feature_transform_rejects_inconsistent_fields() -> None:
    """FeatureTransform forbids method/parameter combinations that disagree."""
    with pytest.raises(ValueError):
        FeatureTransform(method="pca", mean=[np.zeros(2)], scale=[np.ones(2)])
    with pytest.raises(ValueError):
        FeatureTransform(method="raw", mean=[np.zeros(2)])
    with pytest.raises(ValueError):
        FeatureTransform(method="zscore", mean=[np.zeros(2)])  # missing scale
    with pytest.raises(ValueError, match="Unknown feature transform"):
        FeatureTransform(method="bogus")  # type: ignore[arg-type]


def test_probe_layout_rejects_duplicate_electrode_ids() -> None:
    """Duplicate electrode ids would collapse amplitude columns -> rejected."""
    dup = (
        ProbeContact(electrode_id=0, shank_id=0, rel_x=0.0, rel_y=0.0),
        ProbeContact(electrode_id=0, shank_id=0, rel_x=0.0, rel_y=-20.0),
    )
    with pytest.raises(ValueError, match="unique electrode_id"):
        ProbeLayout(
            probe_type="dup",
            description="duplicate ids",
            contact_size_um=10.0,
            contact_side_numbering=True,
            contacts=dup,
        )


def test_clusterless_sim_output_validates_contract() -> None:
    """The contract dataclass rejects mismatched per-electrode lists."""
    sim = make_simulated_run_data(sampling_frequency=500, track_height=100.0)

    def rebuild(**overrides):
        fields = {
            "position_time": sim.position_time,
            "position": sim.position,
            "edges": sim.edges,
            "spike_times": sim.spike_times,
            "spike_waveform_features": sim.spike_waveform_features,
            "environment": sim.environment,
        }
        fields.update(overrides)
        return ClusterlessSimOutput(**fields)

    with pytest.raises(ValueError, match="one entry per electrode"):
        rebuild(spike_waveform_features=sim.spike_waveform_features[:-1])
    with pytest.raises(ValueError, match="position_time must be strictly increasing"):
        rebuild(position_time=sim.position_time[::-1])
    with pytest.raises(ValueError, match="position must be 2-D"):
        rebuild(position=sim.position[:, 0])
    with pytest.raises(ValueError, match="spike_times must be 1-D"):
        rebuild(
            spike_times=[t[:, None] for t in sim.spike_times],
        )
