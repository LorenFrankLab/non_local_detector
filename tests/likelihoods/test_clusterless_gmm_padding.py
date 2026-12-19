"""Padded, compiled clusterless GMM kernels match the per-electrode formulation."""

import jax.numpy as jnp
import numpy as np
import pytest

from non_local_detector.environment import Environment
from non_local_detector.likelihoods import clusterless_gmm
from non_local_detector.likelihoods.clusterless_gmm import (
    _ground_process_intensity,
    fit_clusterless_gmm_encoding_model,
    mark_reference_scale,
    predict_clusterless_gmm_log_likelihood,
)
from non_local_detector.likelihoods.common import (
    LOG_RATE_EPS_HZ,
    RATE_EPS_HZ,
    get_position_at_time,
    select_spike_rows,
    select_spikes_in_rows,
    sum_spikes_into_rows,
)
from non_local_detector.likelihoods.mark_reference import (
    background_log_intensity,
)
from non_local_detector.time_edges import decode_bin_centers
from tests.conftest import precision_mode
from tests.likelihoods.conftest import (
    assert_passes_score_as_one,
    circling_run,
    large_int64_mark_recording,
    log_duration_per_spike,
    tolerance,
    training_mark_references,
)

# float32 bound for the padded kernels against the per-electrode formulation.
PER_ELECTRODE_FLOAT32 = {"rtol": 1e-5, "atol": 1e-4}

GMM_COMPONENTS = {
    "gmm_components_occupancy": 4,
    "gmm_components_joint": 8,
}


def fit_reference(position_time, times, marks):
    """Mark references from the training spikes, as a detector fits them."""
    return training_mark_references(position_time, times, marks, mark_reference_scale())


def make_recording(x64, dims=(2, 4, 4, 4)):
    """Electrodes with different spike rates and mark dimensions, one unfitted.

    The last electrode has no encoding spikes, so its joint model is ``None``.
    ``dims`` are the electrodes' feature counts.
    """
    rng = np.random.default_rng(21)
    env = Environment(place_bin_size=4.0, position_range=((0.0, 40.0), (0.0, 40.0)))
    position_time = np.arange(0, 60.0, 1 / 30)
    position = np.column_stack(
        (20 + 15 * np.sin(position_time / 3), 20 + 15 * np.cos(position_time / 5))
    )
    env = env.fit_place_grid(position, infer_track_interior=False)
    rates = (3.0, 12.0, 25.0, 0.0)
    encoding_times = [np.sort(rng.uniform(0, 60, int(60 * r))) for r in rates]
    encoding_marks = [
        rng.normal(0, 30, (len(t), d))
        for t, d in zip(encoding_times, dims, strict=True)
    ]
    decode_times = [np.sort(rng.uniform(0, 4, int(4 * max(r, 5.0)))) for r in rates]
    decode_marks = [
        rng.normal(0, 30, (len(t), d)) for t, d in zip(decode_times, dims, strict=True)
    ]
    edges = np.arange(0, 4.0 + 1e-9, 0.002)
    with precision_mode(x64):
        encoding = fit_clusterless_gmm_encoding_model(
            position_time=position_time,
            position=position,
            spike_times=encoding_times,
            spike_waveform_features=encoding_marks,
            environment=env,
            disable_progress_bar=True,
            **GMM_COMPONENTS,
        )
    mark_reference = fit_reference(position_time, encoding_times, encoding_marks)
    return (
        env,
        position_time,
        position,
        encoding,
        mark_reference,
        decode_times,
        decode_marks,
        edges,
    )


@pytest.fixture(scope="module", params=[False, True], ids=["float32", "float64"])
def recording(request):
    return request.param, make_recording(request.param)


def predict(recording, is_local, row_slice, **kwargs):
    _env, position_time, position, encoding, mark_reference, times, marks, edges = (
        recording
    )
    return predict_clusterless_gmm_log_likelihood(
        position_time,
        position,
        times,
        marks,
        time_edges=edges,
        **{**encoding, **kwargs},
        mark_reference=mark_reference,
        is_local=is_local,
        row_slice=row_slice,
    )


def reference(recording, is_local, row_slice):
    """Each spike scored eagerly with ``score_samples``, as the loop did before."""
    env, position_time, position, encoding, mark_reference, times, marks, edges = (
        recording
    )
    start, stop = row_slice.start, row_slice.stop
    durations = jnp.asarray(np.diff(edges)[start:stop])
    electrodes = zip(
        times,
        marks,
        encoding["joint_models"],
        encoding["gpi_models"],
        encoding["mean_rates"],
        mark_reference,
        strict=True,
    )

    def background(features, selection, reference):
        return jnp.asarray(
            background_log_intensity(
                reference,
                np.asarray(select_spike_rows(features, selection)),
                LOG_RATE_EPS_HZ,
            )
        )

    if not is_local:
        bins = jnp.asarray(encoding["interior_place_bin_centers"])
        total = -durations[:, None] * encoding["summed_ground_process_intensity"]
        for spike_times, features, joint, _, rate, reference in electrodes:
            selection = select_spikes_in_rows(
                spike_times, start, stop, time_edges=edges
            )
            n_spikes = selection.bin_ind.shape[0]
            if n_spikes == 0:
                continue
            log_background = background(features, selection, reference)
            if joint is None:
                total = total + sum_spikes_into_rows(log_background, selection)[:, None]
                continue
            log_density = jnp.stack(
                [
                    joint.score_samples(
                        jnp.concatenate(
                            [bins, jnp.repeat(feature[None], len(bins), axis=0)],
                            axis=1,
                        )
                    )
                    for feature in jnp.asarray(select_spike_rows(features, selection))
                ]
            )
            total = total + sum_spikes_into_rows(
                jnp.logaddexp(
                    jnp.log(jnp.maximum(rate, RATE_EPS_HZ))
                    + (log_density - encoding["log_occupancy"]),
                    log_background[:, None],
                ),
                selection,
            )
    else:
        occupancy_model = encoding["occupancy_model"]
        positions = get_position_at_time(
            position_time, position, decode_bin_centers(edges, start, stop), env
        )
        log_occupancy = occupancy_model.score_samples(positions)
        total, expected = jnp.zeros(stop - start), jnp.zeros(stop - start)
        for spike_times, features, joint, gpi, rate, reference in electrodes:
            selection = select_spikes_in_rows(
                spike_times, start, stop, time_edges=edges
            )
            n_spikes = selection.bin_ind.shape[0]
            if joint is None:
                if n_spikes:
                    total = total + sum_spikes_into_rows(
                        background(features, selection, reference), selection
                    )
                continue
            if n_spikes:
                spike_positions = get_position_at_time(
                    position_time,
                    position,
                    select_spike_rows(spike_times, selection),
                    env,
                )
                terms = jnp.logaddexp(
                    jnp.log(jnp.maximum(rate, RATE_EPS_HZ))
                    + (
                        joint.score_samples(
                            jnp.concatenate(
                                [
                                    spike_positions,
                                    jnp.asarray(select_spike_rows(features, selection)),
                                ],
                                axis=1,
                            )
                        )
                        - occupancy_model.score_samples(spike_positions)
                    ),
                    background(features, selection, reference),
                )
                total = total + sum_spikes_into_rows(terms, selection)
            expected = expected + _ground_process_intensity(
                rate, gpi.score_samples(positions), log_occupancy
            )
        n_electrodes = len(encoding["mean_rates"])
        total = (total - durations * (expected + n_electrodes * RATE_EPS_HZ))[:, None]
    return total + log_duration_per_spike(times, edges, row_slice)[:, None]


@pytest.fixture(scope="module")
def full_range_references(recording):
    """``reference`` over every decoding row, per path; read-only.

    The formulation scores each row on its own, so its rows ``start:stop``
    are what ``reference`` computes for that range (bitwise, on these
    recordings). Slicing one full-range result computes it once per precision
    and path instead of once per row range, and keeps the expected rows
    independent of the row-range selection that ``predict`` is tested on.
    """
    x64, recording = recording
    edges = recording[-1]
    with precision_mode(x64):
        return {
            is_local: reference(recording, is_local, slice(0, len(edges) - 1))
            for is_local in (False, True)
        }


# zero-rate electrode: observed spikes are scored by the background by design.
@pytest.mark.filterwarnings("ignore:Clusterless GMM:UserWarning")
@pytest.mark.parametrize("is_local", [False, True])
@pytest.mark.parametrize("rows", [(0, 2000), (300, 333), (5, 6)])
def test_padded_kernels_match_the_per_electrode_formulation(
    recording, full_range_references, is_local, rows
):
    x64, recording = recording
    with precision_mode(x64):
        row_slice = slice(*rows)
        actual = predict(recording, is_local, row_slice)
        expected = full_range_references[is_local][row_slice]
        assert actual.shape == expected.shape
        assert actual.dtype == (jnp.float64 if x64 else jnp.float32)
        assert np.all(np.isfinite(actual))
        np.testing.assert_allclose(
            actual, expected, **tolerance(x64, PER_ELECTRODE_FLOAT32)
        )


@pytest.fixture(scope="module", params=[1, 3], ids=["1 feature", "3 features"])
def wider_zero_rate_recording(request):
    """``make_recording`` in float32 with the fitted electrodes narrower than
    the zero-rate one (4 features), and ``reference`` over every row, per path."""
    recording = make_recording(False, dims=(*[request.param] * 3, 4))
    n_rows = len(recording[-1]) - 1
    return recording, {
        is_local: reference(recording, is_local, slice(0, n_rows))
        for is_local in (False, True)
    }


@pytest.mark.filterwarnings("ignore:Clusterless GMM:UserWarning")
@pytest.mark.parametrize(
    ("is_local", "bin_tile_size"),
    [(False, None), (False, 7), (True, None)],
    ids=["non-local", "non-local tiled", "local"],
)
def test_a_wider_zero_rate_electrode_leaves_the_fitted_terms(
    wider_zero_rate_recording, is_local, bin_tile_size
):
    """A zero-rate electrode with more features than every fitted electrode
    does not widen the fitted electrodes' marks past their parameters, which
    broadcast against them (1 feature) or failed to (3 features)."""
    recording, references = wider_zero_rate_recording
    actual = predict(recording, is_local, None, bin_tile_size=bin_tile_size)
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, references[is_local], **PER_ELECTRODE_FLOAT32)


@pytest.mark.filterwarnings("ignore:Clusterless GMM:UserWarning")
@pytest.mark.parametrize("is_local", [False, True])
def test_numpy_integer_spike_block_size_predicts_as_an_int(recording, is_local):
    """A NumPy integer ``spike_block_size``, which the fit's validation
    accepts, predicts as the same Python int."""
    x64, recording = recording
    with precision_mode(x64):
        np.testing.assert_array_equal(
            predict(recording, is_local, None, spike_block_size=np.int64(64)),
            predict(recording, is_local, None, spike_block_size=64),
        )


@pytest.mark.filterwarnings("ignore:Clusterless GMM:UserWarning")
@pytest.mark.parametrize("is_local", [False, True])
def test_passes_of_a_bounded_spike_count_score_as_one(recording, is_local, monkeypatch):
    """A call whose spikes exceed the pass size is scored in passes of one
    compiled shape, which add every spike as the one pass does."""
    x64, recording = recording
    kernel = (
        clusterless_gmm._add_gmm_spike_terms
        if is_local
        else clusterless_gmm._add_gmm_intensities
    )
    with precision_mode(x64):
        assert_passes_score_as_one(
            monkeypatch,
            kernel,
            lambda: predict(recording, is_local, None, spike_block_size=16),
        )


@pytest.mark.filterwarnings("ignore:Clusterless GMM:UserWarning")
def test_local_rows_do_not_depend_on_the_zero_rate_electrode_firing(recording):
    """Positions in a narrower dtype than the spike terms (float16 without
    x64, float32 with it): the rows before the zero-rate electrode's first
    spike score the same alone as in the whole prediction, where that spike
    is added before the fitted electrodes' spikes. The running sum's dtype
    is chosen before any electrode is added, not promoted by the first
    background-only spike."""
    x64, recording = recording
    position = recording[2].astype(np.float32 if x64 else np.float16)
    recording = (*recording[:2], position, *recording[3:])
    times, edges = recording[5], recording[7]
    first_zero_rate_row = int(np.searchsorted(edges, times[-1][0], side="right")) - 1
    fitted_rows = np.searchsorted(edges, np.concatenate(times[:-1]), side="right") - 1
    # The rows before it hold fitted electrodes' spikes.
    assert np.any(fitted_rows < first_zero_rate_row)
    with precision_mode(x64):
        whole = predict(recording, True, None)
        first = predict(recording, True, slice(0, first_zero_rate_row))
    np.testing.assert_allclose(first, whole[:first_zero_rate_row], **tolerance(x64))


def _direct_local(recording, **overrides):
    """``compute_local_log_likelihood`` called directly, as a caller may."""
    _env, position_time, position, encoding, mark_reference, times, marks, edges = (
        recording
    )
    arguments = {
        "time_edges": edges,
        "position_time": position_time,
        "position": position,
        "spike_times": times,
        "spike_waveform_features": marks,
        "mark_reference": mark_reference,
        "disable_progress_bar": True,
        **{
            key: encoding[key]
            for key in (
                "environment",
                "occupancy_model",
                "gpi_models",
                "joint_models",
                "mean_rates",
            )
        },
    }
    return clusterless_gmm.compute_local_log_likelihood(**{**arguments, **overrides})


@pytest.mark.filterwarnings("ignore:Clusterless GMM:UserWarning")
@pytest.mark.parametrize("reference", ["none", "fitted at the narrower width"], ids=str)
def test_direct_local_call_rejects_marks_narrower_than_the_fit(recording, reference):
    """A direct call whose decoding marks of a fitted electrode are narrower
    than its encoding marks raises, rather than scoring them padded with
    zero features, whether or not its mark reference could catch it."""
    x64, recording = recording
    marks = list(recording[6])
    marks[1] = marks[1][:, :2]
    mark_reference = list(recording[4])
    mark_reference[1] = (
        None
        if reference == "none"
        else fit_reference(recording[1], [recording[5][1]], [marks[1]])[0]
    )
    with precision_mode(x64), pytest.raises(ValueError, match="electrode 1"):
        _direct_local(
            recording, spike_waveform_features=marks, mark_reference=mark_reference
        )


@pytest.mark.filterwarnings("ignore:Clusterless GMM:UserWarning")
def test_direct_local_call_rejects_extra_joint_models(recording):
    """A ``joint_models`` list longer than the electrodes raises."""
    x64, recording = recording
    with precision_mode(x64), pytest.raises(ValueError, match="joint_models"):
        _direct_local(recording, joint_models=[*recording[3]["joint_models"], None])


def test_model_checking_local_terms_are_not_rounded_to_the_positions(recording):
    """Float16 spike positions give each spike's local term in the terms'
    dtype, as the same positions in float32 do, not rounded to float16."""
    x64, recording = recording
    _, position_time, position, encoding, _, times, marks, _ = recording
    positions = np.column_stack(
        [np.interp(times[1], position_time, column) for column in position.T]
    ).astype(np.float16)
    with precision_mode(x64):
        actual, expected = (
            clusterless_gmm.electrode_spike_log_intensities(
                encoding,
                1,
                marks[1],
                np.full(len(marks[1]), -np.inf),
                positions.astype(dtype),
            )
            for dtype in (np.float16, np.float32)
        )
    np.testing.assert_allclose(actual, expected, **tolerance(x64))


@pytest.mark.filterwarnings("ignore:Clusterless GMM:UserWarning")
@pytest.mark.parametrize("is_local", [False, True])
def test_mixed_mark_dtypes_score_in_passes_as_one(recording, is_local, monkeypatch):
    """Float32 marks on electrodes 0 and 1 and float64 marks on the others,
    cut into passes of which the first holds only the float32 electrodes,
    are held in one dtype in every pass: one compile, and every spike added
    as the one pass adds it."""
    x64, recording = recording
    marks = [
        m.astype(np.float32) if electrode < 2 else m
        for electrode, m in enumerate(recording[6])
    ]
    recording = (*recording[:6], marks, recording[7])
    kernel = (
        clusterless_gmm._add_gmm_spike_terms
        if is_local
        else clusterless_gmm._add_gmm_intensities
    )
    with precision_mode(x64):
        assert_passes_score_as_one(
            monkeypatch,
            kernel,
            lambda: predict(recording, is_local, None, spike_block_size=16),
        )


@pytest.mark.slow
def test_electrodes_share_one_compiled_pass():
    """Electrodes with different spike and feature counts share one compiled
    pass per path, where a kernel per electrode compiled once per padded
    spike count and feature count."""
    rng = np.random.default_rng(22)
    env, position_time, position = circling_run()
    dims = (4, 3, 4)
    encoding_times = [np.sort(rng.uniform(0, 30, n)) for n in (200, 210, 230)]
    encoding_marks = [
        rng.normal(0, 30, (len(t), d))
        for t, d in zip(encoding_times, dims, strict=True)
    ]
    encoding = fit_clusterless_gmm_encoding_model(
        position_time=position_time,
        position=position,
        spike_times=encoding_times,
        spike_waveform_features=encoding_marks,
        environment=env,
        disable_progress_bar=True,
        **GMM_COMPONENTS,
    )
    decode_times = [np.sort(rng.uniform(0, 2, n)) for n in (41, 300, 1500)]
    recording = (
        env,
        position_time,
        position,
        encoding,
        fit_reference(position_time, encoding_times, encoding_marks),
        decode_times,
        [
            rng.normal(0, 30, (len(t), d))
            for t, d in zip(decode_times, dims, strict=True)
        ],
        np.arange(0, 2.0 + 1e-9, 0.002),
    )
    kernels = (
        clusterless_gmm._add_gmm_intensities,
        clusterless_gmm._add_gmm_spike_terms,
        clusterless_gmm._add_gmm_expected_counts,
    )
    for kernel in kernels:
        kernel.clear_cache()
    for is_local in (False, True):
        predict(recording, is_local, None)
    assert [kernel._cache_size() for kernel in kernels] == [1, 1, 1]


@pytest.mark.parametrize(
    ("is_local", "bin_tile_size"),
    [(False, None), (False, 2), (True, None)],
    ids=["non-local", "non-local tiled", "local"],
)
def test_predict_converts_large_int64_marks_as_fit_does(is_local, bin_tile_size):
    """With 64-bit mode off, predict gives int64 marks beyond int32 the float
    values the fit converted them to, instead of wrapping them to int32 on
    upload (2**33 would become 0): predicting with the int64 marks equals
    predicting with the same values as floats."""
    (
        env,
        position_time,
        position,
        encoding_times,
        encoding_marks,
        decode_times,
        decode_marks,
    ) = large_int64_mark_recording(23)
    with precision_mode(False):
        encoding = fit_clusterless_gmm_encoding_model(
            position_time=position_time,
            position=position,
            spike_times=encoding_times,
            spike_waveform_features=encoding_marks,
            environment=env,
            gmm_covariance_type_joint="diag",
            disable_progress_bar=True,
            **GMM_COMPONENTS,
        )
        log_likelihoods = [
            predict_clusterless_gmm_log_likelihood(
                position_time,
                position,
                decode_times,
                marks,
                time_edges=np.arange(0, 2.0 + 1e-9, 0.01),
                **{**encoding, "bin_tile_size": bin_tile_size},
                mark_reference=[None, None],
                is_local=is_local,
            )
            for marks in (decode_marks, [m.astype(np.float64) for m in decode_marks])
        ]
        positions = None if not is_local else position[: len(decode_marks[0])]
        intensities = [
            clusterless_gmm.electrode_spike_log_intensities(
                encoding, 0, marks, np.full(len(marks), -np.inf), positions
            )
            for marks in (decode_marks[0], decode_marks[0].astype(np.float64))
        ]
    assert np.all(np.isfinite(log_likelihoods[0]))
    np.testing.assert_array_equal(*log_likelihoods)
    np.testing.assert_array_equal(*intensities)
