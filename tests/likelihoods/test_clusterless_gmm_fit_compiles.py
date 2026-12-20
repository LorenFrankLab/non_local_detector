"""Clusterless GMM encoding fits share compiled EM kernels across electrodes."""

import jax
import numpy as np
import pytest

import non_local_detector.likelihoods.clusterless_gmm as clusterless_gmm_module
import non_local_detector.likelihoods.gmm as gmm_module
from non_local_detector.environment import Environment
from non_local_detector.likelihoods.clusterless_gmm import (
    fit_clusterless_gmm_encoding_model,
)
from non_local_detector.likelihoods.common import padded_sample_count
from tests.conftest import FLOAT64_ROUNDING
from tests.likelihoods.conftest import assert_same_gmm_fit, count_compilations

# Shared and per-electrode padding run the same EM in different program
# shapes: the parameters differ by up to 2.1e-10 on the A100 and 5.7e-11 on
# CPU (JAX 0.12.1), 8.2x and 2.3x n_iter * eps times the largest parameter.
# Main's bound.
SHARED_PADDING_FIT_TOLERANCE = {"rtol": 1e-10, "atol": 1e-10}

pytestmark = pytest.mark.filterwarnings("ignore:Clusterless GMM")

JOINT_COMPONENTS = 8
# Spikes per electrode. The first electrode has fewer than JOINT_COMPONENTS,
# the third has three waveform features instead of four, and the fourth has a
# dead (constant) feature.
SPIKE_COUNTS = (5, 40, 90, 170, 400, 800)


def recording(spike_counts=SPIKE_COUNTS):
    """A 2-D arena sweep, a weight mask and electrodes of spread spike counts.

    Returns the encoding fit's data, as keyword arguments.
    """
    rng = np.random.default_rng(3)
    time = np.arange(0.0, 60.0, 1 / 30)
    position = np.column_stack(
        (50 + 45 * np.sin(time / 3.1), 50 + 45 * np.cos(time / 4.7))
    )
    environment = Environment(
        place_bin_size=10.0, position_range=((0.0, 100.0), (0.0, 100.0))
    ).fit_place_grid(position, infer_track_interior=False)
    # Weighted fits, as a detector's: the first tenth of the session is out.
    weights = (time >= 6.0).astype(float)
    spike_times, marks = [], []
    for electrode, n_spikes in enumerate(spike_counts):
        n_features = 3 if electrode == 2 else 4
        spike_times.append(np.sort(rng.uniform(0.0, 60.0, n_spikes)))
        features = rng.normal(0.0, 30.0, (n_spikes, n_features))
        if electrode == 3:
            features[:, 1] = 0.0
        marks.append(features)
    return {
        "position_time": time,
        "position": position,
        "spike_times": spike_times,
        "spike_waveform_features": marks,
        "environment": environment,
        "weights": weights,
    }


def fit(**data):
    return fit_clusterless_gmm_encoding_model(
        **data,
        gmm_components_occupancy=4,
        gmm_components_joint=JOINT_COMPONENTS,
        disable_progress_bar=True,
    )


def test_accelerator_fits_compile_em_once_per_component_and_feature_count(
    accelerator_backend,
):
    data = recording()
    padded_sizes = {padded_sample_count(len(times)) for times in data["spike_times"]}
    assert len(padded_sizes) == len(SPIKE_COUNTS)
    jax.clear_caches()
    with count_compilations() as compiled:
        model = fit(**data)
    groups = {
        (joint.n_components, joint.means_.shape[1])
        for joint in model["joint_models"]
        if joint is not None
    }
    # Fewer spikes than components, three features, and the rest.
    assert len(groups) == 3
    # Each group's EM loop and initial estimate, and the occupancy fit's.
    em_compiles = [
        name
        for name in compiled
        if "_em_fit_checked" in name or "_estimate_gaussian_parameters" in name
    ]
    assert len(em_compiles) == 2 * (len(groups) + 1), compiled


def test_accelerator_refit_with_other_spike_counts_compiles_nothing(
    accelerator_backend,
):
    """A refit whose electrodes keep other spike counts (below the largest)
    reuses every compiled program, as refits during EM do."""
    fit(**recording())
    # Fewer spikes on the electrodes between the first (whose component
    # count would change) and the last (which sets the shared size).
    fewer = (
        SPIKE_COUNTS[0],
        *(n - n // 3 for n in SPIKE_COUNTS[1:-1]),
        SPIKE_COUNTS[-1],
    )
    data = recording(fewer)
    assert {padded_sample_count(len(times)) for times in data["spike_times"]} != {
        padded_sample_count(n) for n in SPIKE_COUNTS
    }
    with count_compilations() as compiled:
        fit(**data)
    assert compiled == []


def test_accelerator_shared_padding_matches_per_electrode_padding(x64, use_backend):
    """Padding every electrode to the shared size changes no fitted GMM, its
    iterations or convergence, beyond float64 rounding."""
    data = recording()
    # The CPU policy (each electrode its own size) on any backend, so the
    # reference is not itself padded to the shared size on a GPU.
    use_backend("cpu")
    own = fit(**data)
    use_backend("gpu")
    shared = fit(**data)
    pairs = list(zip(own["joint_models"], shared["joint_models"], strict=True))
    assert all(joint is not None for joint, _ in pairs)
    for own_joint, shared_joint in pairs:
        assert_same_gmm_fit(shared_joint, own_joint, **SHARED_PADDING_FIT_TOLERANCE)
    np.testing.assert_allclose(
        shared["summed_ground_process_intensity"],
        own["summed_ground_process_intensity"],
        **FLOAT64_ROUNDING,
    )


@pytest.fixture
def em_row_counts(monkeypatch):
    """(padded rows, kept rows) of every joint EM run, in fit order.

    Joint fits have the two position columns and at least three marks; the
    occupancy fit (position only) is left out. Kept rows are the rows with
    positive weight, the rest being zero-weight padding.
    """
    runs = []
    em_fit_checked = gmm_module._em_fit_checked

    def recording_em(X, *args):
        if X.shape[1] > 2:
            runs.append((X.shape[0], int(np.count_nonzero(np.asarray(args[-1])))))
        return em_fit_checked(X, *args)

    monkeypatch.setattr(gmm_module, "_em_fit_checked", recording_em)
    return runs


def test_accelerator_electrodes_above_the_cap_keep_their_own_size(
    accelerator_backend, monkeypatch, em_row_counts
):
    """An electrode with more rows than the cap neither sets the others'
    shared size nor is padded to it: the electrodes at or under the cap pad
    to the largest of their sizes, and those above keep their own."""
    cap = 300
    monkeypatch.setattr(clusterless_gmm_module, "_ACCELERATOR_SHARED_FIT_MAX_ROWS", cap)
    fit(**recording())
    kept = [n_kept for _, n_kept in em_row_counts]
    assert len(kept) == len(SPIKE_COUNTS)
    under_cap = [n for n in kept if n <= cap]
    assert 2 <= len(under_cap) < len(kept)
    shared_size = padded_sample_count(max(under_cap))
    assert shared_size <= padded_sample_count(cap)
    for n_padded, n_kept in em_row_counts:
        expected = shared_size if n_kept <= cap else padded_sample_count(n_kept)
        assert n_padded == expected, em_row_counts


def test_cpu_electrodes_keep_their_own_sizes(use_backend, em_row_counts):
    use_backend("cpu")
    fit(**recording())
    assert len(em_row_counts) == len(SPIKE_COUNTS)
    assert len({n_padded for n_padded, _ in em_row_counts}) == len(SPIKE_COUNTS)
    for n_padded, n_kept in em_row_counts:
        assert n_padded == padded_sample_count(n_kept)
