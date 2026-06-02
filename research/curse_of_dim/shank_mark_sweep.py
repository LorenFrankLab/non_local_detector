"""Shank-mark dimensionality sweep using the package simulator.

This is the first experiment harness after graduating the simulator scaffolding
from `research/curse_of_dim` into `src/non_local_detector/simulate`.  It keeps
the older pooled-contact physics sweep as a useful adversarial control, but
uses the production shank-mark simulator here:

- polymer: 4 independent shanks, contacts-per-shank sweep
- Neuropixels-style: 1 shank, contacts sweep
- tetrode: 1 shank x 4 contacts baseline

The harness fits transforms on encoding spikes only, decodes held-out time bins,
and writes JSON records with decode accuracy, posterior calibration summaries,
mark-space nearest-neighbor distances, and effective KDE sample size.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time as _time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import numpy as np
from phase0_harness import true_position_log_density

from non_local_detector.models.decoder import ClusterlessDecoder
from non_local_detector.simulate import ClusterlessSimOutput
from non_local_detector.simulate.mearec_placefield_simulation import (
    FeatureTransform,
    MearecPlacefieldSimOutput,
    apply_mark_transform,
    fit_mark_transform,
    load_npz_template_amplitudes,
    make_mearec_placefield_run_data,
)
from non_local_detector.simulate.probe_layouts import (
    ProbeLayout,
    neuropixels_probe_layout,
    polymer_probe_layout,
    tetrode_probe_layout,
)

OUT = Path(__file__).parent / "_results_shank_mark_sweep.json"

TransformMethod = Literal["raw", "zscore", "pca", "whiten", "physics"]


@dataclass(frozen=True)
class TransformSpec:
    """One mark feature treatment to evaluate."""

    name: str
    method: TransformMethod
    waveform_std: float
    n_components: int | None = None


@dataclass(frozen=True)
class SweepCondition:
    """One simulated probe/contact condition."""

    name: str
    layout_name: str
    contacts_per_shank: int
    n_shanks: int
    total_contacts: int
    simulator: str


@dataclass
class SweepResult:
    """JSON-serializable decode and mark-space metrics."""

    condition: str
    layout: str
    simulator: str
    transform: str
    transform_method: str
    n_components: int | None
    waveform_std: float
    status: str
    seed: int | None
    contacts_per_shank: int
    n_shanks: int
    total_contacts: int
    feature_dims: list[int]
    n_spikes: int
    n_train_spikes: int
    fit_seconds: float | None = None
    predict_seconds: float | None = None
    rmse_mean: float | None = None
    rmse_map: float | None = None
    median_abs_err_mean: float | None = None
    median_abs_err_map: float | None = None
    p90_abs_err_map: float | None = None
    posterior_entropy_mean: float | None = None
    hpd95_coverage: float | None = None
    hpd_mass_at_true_median: float | None = None
    true_position_log_posterior_mean: float | None = None
    # Bin-width-invariant proper score (mass/width, interpolated) — the Phase-0
    # leading indicator; comparable across bin widths/estimators unlike the
    # nearest-bin mass `true_position_log_posterior_mean` above.
    true_position_log_density_mean: float | None = None
    mark_nn_median: float | None = None
    mark_nn_p90: float | None = None
    mark_kde_ess_median: float | None = None
    error: str | None = None
    # Run configuration (recorded so result JSON is self-describing / auditable).
    place_soma_coupling: str = "ordered"
    max_visible_contacts: int | None = None
    common_mode_noise_std: float = 0.0
    amplitude_nuisance_log_std: float = 0.0
    template_jitter_std: float = 0.0
    unit_overlap: float = 0.0
    hash_rate: float = 0.0
    hash_amplitude: float = 40.0
    template_source: str = "npz"
    degenerate_bin_frac: float | None = None
    error_type: str | None = None


def _logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    max_x = np.max(x, axis=axis, keepdims=True)
    finite_max = np.where(np.isfinite(max_x), max_x, 0.0)
    out = np.log(np.sum(np.exp(x - finite_max), axis=axis)) + finite_max.squeeze(axis)
    return np.where(np.isfinite(max_x.squeeze(axis)), out, -np.inf)


def _posterior_to_position_posterior(
    result,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # `acausal_posterior` is over `state_bins`; the aligned `position` coord gives
    # each bin's track location. `ClusterlessDecoder` is single-state, so there is
    # no `state` dimension to marginalize.
    posterior = result["acausal_posterior"]
    bins = np.asarray(result["position"].values, dtype=float)
    probabilities = np.asarray(posterior.values, dtype=float)
    probabilities = np.where(np.isfinite(probabilities), probabilities, 0.0)
    row_sums = probabilities.sum(axis=1, keepdims=True)
    # Time bins whose posterior was entirely non-finite / zero renormalize to an
    # all-zero row; their MAP/mean position is undefined (argmax would collapse to
    # bins[0]). Return the per-bin degenerate mask so the caller EXCLUDES these
    # bins from error metrics rather than scoring an arbitrary bins[0] decode.
    degenerate = (row_sums[:, 0] <= 0.0) if row_sums.size else np.zeros(0, dtype=bool)
    probabilities = probabilities / np.where(row_sums > 0.0, row_sums, 1.0)
    return bins, probabilities, degenerate


def _posterior_metrics(
    bins: np.ndarray,
    probabilities: np.ndarray,
    true_position: np.ndarray,
) -> dict[str, float]:
    true_bin_ind = np.abs(bins[None, :] - true_position[:, None]).argmin(axis=1)
    true_probability = probabilities[np.arange(probabilities.shape[0]), true_bin_ind]
    positive_probabilities = np.clip(probabilities, 1e-300, None)
    entropy = -np.sum(
        np.where(
            probabilities > 0.0, probabilities * np.log(positive_probabilities), 0.0
        ),
        axis=1,
    )

    hpd_mass_at_true = np.zeros(probabilities.shape[0], dtype=float)
    for i, true_ind in enumerate(true_bin_ind):
        threshold = probabilities[i, true_ind]
        hpd_mass_at_true[i] = probabilities[i, probabilities[i] >= threshold].sum()

    return {
        "posterior_entropy_mean": float(np.mean(entropy)),
        "hpd95_coverage": float(np.mean(hpd_mass_at_true <= 0.95)),
        "hpd_mass_at_true_median": float(np.median(hpd_mass_at_true)),
        "true_position_log_posterior_mean": float(
            np.mean(np.log(np.clip(true_probability, 1e-300, None)))
        ),
    }


def _fit_apply_transform(
    sim: ClusterlessSimOutput,
    spec: TransformSpec,
    *,
    training_masks: list[np.ndarray],
) -> list[np.ndarray]:
    if spec.method == "physics":
        # Duck-typed: any sim exposing ground-truth contact positions + a probe
        # layout works (the template MearecPlacefieldSimOutput and the recording-marks
        # adapter both do), so physics runs on recording-derived (simulated) marks too.
        ground_truth = getattr(sim, "ground_truth", None)
        probe_layout = getattr(sim, "probe_layout", None)
        if ground_truth is None:
            raise ValueError(
                "physics transform requires ground-truth contact positions"
            )
        if probe_layout is None:
            raise ValueError("physics transform requires probe_layout")
        physics_features = apply_mark_transform(
            sim.spike_waveform_features,
            FeatureTransform(method="physics"),
            contact_positions_by_shank_um=ground_truth.contact_positions_by_shank_um,
            shank_ids=probe_layout.shank_ids,
        )
        zscore = fit_mark_transform(
            physics_features,
            method="zscore",
            is_training=training_masks,
        )
        return apply_mark_transform(physics_features, zscore)

    transform = fit_mark_transform(
        sim.spike_waveform_features,
        method=spec.method,
        n_components=spec.n_components,
        is_training=training_masks,
    )
    return apply_mark_transform(sim.spike_waveform_features, transform)


def _mark_space_diagnostics(
    features: list[np.ndarray],
    training_masks: list[np.ndarray],
    *,
    waveform_std: float,
    max_eval_spikes: int = 512,
    seed: int = 0,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    nearest_neighbors: list[np.ndarray] = []
    effective_sample_sizes: list[np.ndarray] = []

    for electrode_features, train_mask in zip(features, training_masks, strict=True):
        train_features = electrode_features[train_mask]
        decode_features = electrode_features[~train_mask]
        if train_features.size == 0 or decode_features.size == 0:
            continue
        if decode_features.shape[0] > max_eval_spikes:
            eval_ind = rng.choice(
                decode_features.shape[0], size=max_eval_spikes, replace=False
            )
            decode_features = decode_features[np.sort(eval_ind)]

        scaled_diff = (
            decode_features[:, None, :] - train_features[None, :, :]
        ) / waveform_std
        squared_distance = np.sum(scaled_diff**2, axis=2)
        nearest_neighbors.append(np.sqrt(np.min(squared_distance, axis=1)))

        log_weights = -0.5 * squared_distance
        log_sum_weights = _logsumexp(log_weights, axis=1)
        log_sum_weights_squared = _logsumexp(2.0 * log_weights, axis=1)
        effective_sample_sizes.append(
            np.exp(2.0 * log_sum_weights - log_sum_weights_squared)
        )

    if not nearest_neighbors:
        return {
            "mark_nn_median": math.nan,
            "mark_nn_p90": math.nan,
            "mark_kde_ess_median": math.nan,
        }

    nn = np.concatenate(nearest_neighbors)
    ess = np.concatenate(effective_sample_sizes)
    return {
        "mark_nn_median": float(np.median(nn)),
        "mark_nn_p90": float(np.percentile(nn, 90)),
        "mark_kde_ess_median": float(np.median(ess)),
    }


def decode_and_score_shank_marks(
    sim: ClusterlessSimOutput,
    condition: SweepCondition,
    spec: TransformSpec,
    *,
    algorithm: str,
    train_frac: float,
    decode_stride: int,
    position_std: float,
    block_size: int,
    sampling_frequency: float,
    diagnostic_seed: int,
    seed: int | None,
    decode_time: np.ndarray | None = None,
) -> SweepResult:
    """Fit, decode, and score one simulator/transform pair.

    The encoder is always fit on the first ``train_frac`` of the session. By
    default the decode/scoring window is the rest of the session; pass an explicit
    ``decode_time`` (e.g. a validation or test sub-window) to score only that
    window while still training on the same first ``train_frac`` — this is how the
    Phase-0 harness does chronological train/validation/test selection.
    """
    position_time = sim.position_time
    split_time = position_time[int(train_frac * position_time.size)]
    is_training_position = position_time < split_time
    training_masks = [times < split_time for times in sim.spike_times]

    features = _fit_apply_transform(sim, spec, training_masks=training_masks)
    feature_dims = [int(feat.shape[1]) for feat in features]
    n_spikes = int(sum(times.size for times in sim.spike_times))
    n_train_spikes = int(sum(mask.sum() for mask in training_masks))

    diagnostics = _mark_space_diagnostics(
        features,
        training_masks,
        waveform_std=spec.waveform_std,
        seed=diagnostic_seed,
    )

    decoder = ClusterlessDecoder(
        clusterless_algorithm=algorithm,
        clusterless_algorithm_params={
            "waveform_std": spec.waveform_std,
            "position_std": position_std,
            "block_size": block_size,
            "disable_progress_bar": True,
        },
        sampling_frequency=sampling_frequency,
    )
    fit_start = _time.perf_counter()
    decoder.fit(
        position_time,
        sim.position,
        sim.spike_times,
        features,
        is_training=is_training_position,
    )
    fit_seconds = _time.perf_counter() - fit_start

    # Default decode window = the whole held-out region; an explicit decode_time
    # (e.g. a validation or test sub-window) overrides it while keeping the same
    # train-only encoder fit above.
    if decode_time is None:
        decode_time = position_time[~is_training_position][::decode_stride]
    predict_start = _time.perf_counter()
    decode_result = decoder.predict(sim.spike_times, features, time=decode_time)
    predict_seconds = _time.perf_counter() - predict_start

    bins, probabilities, degenerate = _posterior_to_position_posterior(decode_result)
    degenerate_bin_frac = float(np.mean(degenerate)) if degenerate.size else 0.0
    decoded_mean = probabilities @ bins
    decoded_map = bins[np.argmax(probabilities, axis=1)]
    true_position = np.interp(decode_time, position_time, sim.position[:, 0])
    # Exclude degenerate (all-zero posterior) bins: their decoded position is
    # undefined and would otherwise score an arbitrary bins[0] decode into RMSE.
    valid = ~degenerate
    if valid.any():
        mean_error = (decoded_mean - true_position)[valid]
        map_error = (decoded_map - true_position)[valid]
        posterior = _posterior_metrics(bins, probabilities[valid], true_position[valid])
        log_density = true_position_log_density(
            bins, probabilities[valid], true_position[valid]
        )
    else:
        # Whole decode degenerated -> NaN metrics (summarizer flags DEGENERATE).
        nan_array = np.array([np.nan])
        mean_error = nan_array
        map_error = nan_array
        posterior = {
            "posterior_entropy_mean": float("nan"),
            "hpd95_coverage": float("nan"),
            "hpd_mass_at_true_median": float("nan"),
            "true_position_log_posterior_mean": float("nan"),
        }
        log_density = float("nan")

    return SweepResult(
        condition=condition.name,
        layout=condition.layout_name,
        simulator=condition.simulator,
        transform=spec.name,
        transform_method=spec.method,
        n_components=spec.n_components,
        waveform_std=spec.waveform_std,
        status="OK",
        seed=seed,
        contacts_per_shank=condition.contacts_per_shank,
        n_shanks=condition.n_shanks,
        total_contacts=condition.total_contacts,
        feature_dims=feature_dims,
        n_spikes=n_spikes,
        n_train_spikes=n_train_spikes,
        fit_seconds=float(fit_seconds),
        predict_seconds=float(predict_seconds),
        rmse_mean=float(np.sqrt(np.mean(mean_error**2))),
        rmse_map=float(np.sqrt(np.mean(map_error**2))),
        median_abs_err_mean=float(np.median(np.abs(mean_error))),
        median_abs_err_map=float(np.median(np.abs(map_error))),
        p90_abs_err_map=float(np.percentile(np.abs(map_error), 90)),
        posterior_entropy_mean=posterior["posterior_entropy_mean"],
        hpd95_coverage=posterior["hpd95_coverage"],
        hpd_mass_at_true_median=posterior["hpd_mass_at_true_median"],
        true_position_log_posterior_mean=posterior["true_position_log_posterior_mean"],
        true_position_log_density_mean=float(log_density),
        mark_nn_median=diagnostics["mark_nn_median"],
        mark_nn_p90=diagnostics["mark_nn_p90"],
        mark_kde_ess_median=diagnostics["mark_kde_ess_median"],
        degenerate_bin_frac=float(degenerate_bin_frac),
    )


def _make_shank_mark_sim(
    layout: ProbeLayout,
    *,
    contacts_per_shank: int | None,
    n_units_per_shank: int,
    sampling_frequency: int,
    n_runs: int,
    seed: int,
    place_soma_coupling: str = "ordered",
    max_visible_contacts: int | None = None,
    common_mode_noise_std: float = 0.0,
    amplitude_nuisance_log_std: float = 0.0,
    template_jitter_std: float = 0.0,
    unit_overlap: float = 0.0,
    hash_rate: float = 0.0,
    hash_amplitude: float = 40.0,
    unit_contact_amplitudes: np.ndarray | None = None,
) -> MearecPlacefieldSimOutput:
    return make_mearec_placefield_run_data(
        probe_layout=layout,
        contacts_per_shank=contacts_per_shank,
        n_units_per_shank=n_units_per_shank,
        sampling_frequency=sampling_frequency,
        n_runs=n_runs,
        max_rate=25.0,
        place_soma_coupling=place_soma_coupling,  # type: ignore[arg-type]
        max_visible_contacts=max_visible_contacts,
        common_mode_noise_std=common_mode_noise_std,
        amplitude_nuisance_log_std=amplitude_nuisance_log_std,
        template_jitter_std=template_jitter_std,
        unit_overlap=unit_overlap,
        hash_rate=hash_rate,
        hash_amplitude=hash_amplitude,
        unit_contact_amplitudes=unit_contact_amplitudes,
        # Real templates carry no shank label -> assign units by peak contact.
        route_by_peak_contact=unit_contact_amplitudes is not None,
        seed=seed,
    )


def _transform_specs(
    max_feature_dim: int,
    *,
    include_physics: bool,
    bandwidth_sweep: bool,
    raw_waveform_stds: tuple[float, ...],
    scaled_waveform_stds: tuple[float, ...],
    pca_components: tuple[int, ...] = (2, 4, 8),
) -> list[TransformSpec]:
    raw_stds = raw_waveform_stds if bandwidth_sweep else (24.0,)
    scaled_stds = scaled_waveform_stds if bandwidth_sweep else (1.0,)

    specs: list[TransformSpec] = []
    for waveform_std in raw_stds:
        specs.append(
            TransformSpec(
                _transform_name("raw", waveform_std, bandwidth_sweep),
                "raw",
                waveform_std=waveform_std,
            )
        )
    for method in ("zscore", "whiten"):
        for waveform_std in scaled_stds:
            specs.append(
                TransformSpec(
                    _transform_name(method, waveform_std, bandwidth_sweep),
                    method,
                    waveform_std=waveform_std,
                )
            )
    for n_components in pca_components:
        if n_components > max_feature_dim:
            continue
        for waveform_std in scaled_stds:
            specs.append(
                TransformSpec(
                    _transform_name(
                        f"pca{n_components}", waveform_std, bandwidth_sweep
                    ),
                    "pca",
                    waveform_std=waveform_std,
                    n_components=n_components,
                )
            )
    if include_physics:
        for waveform_std in scaled_stds:
            specs.append(
                TransformSpec(
                    _transform_name("physics", waveform_std, bandwidth_sweep),
                    "physics",
                    waveform_std=waveform_std,
                )
            )
    return specs


def _transform_name(
    base_name: str, waveform_std: float, include_bandwidth: bool
) -> str:
    if not include_bandwidth:
        return base_name
    return f"{base_name}_bw{waveform_std:g}"


def _planned_conditions(quick: bool) -> list[tuple[SweepCondition, ProbeLayout | None]]:
    if quick:
        polymer_contacts = [4, 8]
        neuropixels_contacts = [8, 16]
    else:
        polymer_contacts = [4, 8, 16, 32]
        neuropixels_contacts = [8, 16, 32, 64, 128]

    conditions: list[tuple[SweepCondition, ProbeLayout | None]] = []
    tetrode = tetrode_probe_layout()
    conditions.append(
        (
            SweepCondition(
                name="mearec_tetrode_1x4",
                layout_name=tetrode.probe_type,
                contacts_per_shank=4,
                n_shanks=1,
                total_contacts=4,
                simulator="shank_mark",
            ),
            tetrode,
        )
    )

    polymer = polymer_probe_layout()
    for contacts_per_shank in polymer_contacts:
        conditions.append(
            (
                SweepCondition(
                    name=f"polymer_4x{contacts_per_shank}",
                    layout_name=polymer.probe_type,
                    contacts_per_shank=contacts_per_shank,
                    n_shanks=4,
                    total_contacts=4 * contacts_per_shank,
                    simulator="shank_mark",
                ),
                polymer,
            )
        )

    neuropixels = neuropixels_probe_layout()
    for contacts_per_shank in neuropixels_contacts:
        conditions.append(
            (
                SweepCondition(
                    name=f"neuropixels_1x{contacts_per_shank}",
                    layout_name=neuropixels.probe_type,
                    contacts_per_shank=contacts_per_shank,
                    n_shanks=1,
                    total_contacts=contacts_per_shank,
                    simulator="shank_mark",
                ),
                neuropixels,
            )
        )
    return conditions


def _contiguous_k(
    marks: np.ndarray, positions: np.ndarray, k: int, train_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """A contiguous block of k contacts (the most-energy window along the shank);
    returns the subsampled (marks, positions) so physics positions stay aligned.

    The window is chosen from TRAINING spikes only (no held-out leakage): the
    contact selection is part of the encoding model, fit on encoding spikes."""
    if k >= marks.shape[1]:
        return marks, positions
    order = np.argsort(positions[:, 1])  # contacts ordered along the shank
    fit_marks = marks[train_mask] if train_mask.any() else marks
    energy = fit_marks.sum(axis=0)[order]
    window = np.array([energy[i : i + k].sum() for i in range(len(order) - k + 1)])
    cols = order[int(window.argmax()) : int(window.argmax()) + k]
    return marks[:, cols], positions[cols]


def _real_marks_run(path: str) -> int:
    match = re.search(r"_r(\d+)\.npz$", str(path))
    return int(match.group(1)) if match else 0


def _real_marks_probes(
    npz_paths: list[str],
) -> list[tuple[str, int, np.ndarray, np.ndarray, list]]:
    """Group recording npz into replicate probes by geometry. polymer-shank:
    consecutive groups of 4 runs = one probe's conditionally-independent shanks;
    tetrode/neuropixels: each run = a single-shank replicate probe. Each probe
    carries its OWN trajectory (session length can differ between probes, e.g.
    900 s polymer/tetrode vs 120 s Neuropixels). Returns a list of (probe_name,
    replicate_index, position_time, position, [per-shank (times, marks, positions)])."""
    # probe -> list of (times, marks, positions, position_time, position) per run.
    by_probe: dict[str, list[tuple]] = {}
    for path in sorted(npz_paths, key=_real_marks_run):
        with np.load(path, allow_pickle=True) as data:
            probe = str(json.loads(str(data["meta"])).get("probe", "unknown"))
            by_probe.setdefault(probe, []).append(
                (
                    np.asarray(data["spike_times"], dtype=float),
                    np.asarray(data["marks"], dtype=float),
                    np.asarray(data["channel_positions"], dtype=float)[:, :2],
                    np.asarray(data["position_time"], dtype=float),
                    np.asarray(data["position"], dtype=float),
                )
            )
    if not by_probe:
        raise ValueError("no --recording-npz files provided")
    probes: list[tuple[str, int, np.ndarray, np.ndarray, list]] = []
    for probe, entries in by_probe.items():
        per_probe = 4 if probe == "polymer-shank" else 1
        n_full = (len(entries) // per_probe) * per_probe
        if n_full != len(entries):
            print(
                f"WARNING: {probe}: {len(entries) - n_full} trailing run(s) dropped "
                f"(need {per_probe} shanks per probe, got {len(entries)})"
            )
        for replicate, start in enumerate(range(0, n_full, per_probe)):
            chunk = entries[start : start + per_probe]
            position_time, position = chunk[0][3], chunk[0][4]  # shared within probe
            # The shanks of one probe must share the animal's trajectory; a
            # mismatch (e.g. different session lengths mixed into one probe) would
            # silently score against the wrong ground truth.
            for j, member in enumerate(chunk[1:], start=1):
                if not (
                    member[3].shape == position_time.shape
                    and np.allclose(member[3], position_time)
                    and np.allclose(member[4], position)
                ):
                    raise ValueError(
                        f"{probe} replicate {replicate}: shank {j} has a different "
                        "trajectory than shank 0 (cannot share one decode)"
                    )
            shanks = [(t, m, p) for (t, m, p, _, _) in chunk]
            probes.append((probe, replicate, position_time, position, shanks))
    return probes


def _make_real_marks_sim(
    position_time: np.ndarray,
    position: np.ndarray,
    shanks: list,
    k: int,
    train_frac: float,
) -> SimpleNamespace:
    """A ClusterlessSimOutput-shaped adapter from MEArec recording-derived
    (simulated) per-shank marks, each shank's mark restricted to a contiguous block
    of k contacts (window chosen from training spikes only). Duck-typed: it exposes
    only the attributes decode_and_score_shank_marks / the transforms read."""
    split_time = position_time[int(train_frac * position_time.size)]
    spike_times, features, positions_by_shank = [], [], {}
    for i, (times, marks, positions) in enumerate(shanks):
        marks_k, positions_k = _contiguous_k(marks, positions, k, times < split_time)
        spike_times.append(times)
        features.append(marks_k)
        positions_by_shank[i] = positions_k
    return SimpleNamespace(
        position_time=position_time,
        position=position.reshape(-1, 1),
        spike_times=spike_times,
        spike_waveform_features=features,
        ground_truth=SimpleNamespace(contact_positions_by_shank_um=positions_by_shank),
        probe_layout=SimpleNamespace(shank_ids=tuple(range(len(shanks)))),
    )


def _run_real_marks_sweep(args: argparse.Namespace) -> list[SweepResult]:
    """Sweep contacts x bandwidth x transforms on MEArec recording-derived
    (simulated) marks, reusing the same transform/scoring machinery as the template
    path. Each probe is decoded at its actual geometry; per-shank marks are
    restricted to a contiguous block of `contacts_per_shank` contacts (a shorter
    k-contact shank)."""
    results: list[SweepResult] = []
    probes = _real_marks_probes(args.recording_npz)
    contacts = args.contacts or (2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32)
    for probe, replicate, position_time, position, shanks in probes:
        n_shanks = len(shanks)
        contact_counts = {int(m.shape[1]) for _, m, _ in shanks}
        if len(contact_counts) != 1:
            raise ValueError(
                f"{probe} replicate {replicate}: shanks have differing contact "
                f"counts {sorted(contact_counts)} (one probe must be homogeneous)"
            )
        n_contacts = contact_counts.pop()
        for k in [c for c in contacts if c <= n_contacts]:
            sim = _make_real_marks_sim(
                position_time, position, shanks, k, args.train_frac
            )
            condition = SweepCondition(
                name=f"{probe}_{n_shanks}x{k}",
                layout_name=probe,
                contacts_per_shank=k,
                n_shanks=n_shanks,
                total_contacts=n_shanks * k,
                simulator="real_marks",
            )
            for spec in _transform_specs(
                k,
                include_physics=True,
                bandwidth_sweep=args.bandwidth_sweep,
                raw_waveform_stds=args.raw_waveform_stds,
                scaled_waveform_stds=args.scaled_waveform_stds,
                pca_components=args.pca_components,
            ):
                results.append(
                    _run_one_result(
                        sim,  # type: ignore[arg-type]  # duck-typed sim adapter
                        condition,
                        spec,
                        args,
                        replicate,
                        template_source=f"recording:{probe}",
                    )
                )
    return results


def run_sweep(args: argparse.Namespace) -> list[SweepResult]:
    # Recording-derived detected marks bypass the template -> reduced-mark path entirely.
    if getattr(args, "recording_npz", None):
        return _run_real_marks_sweep(args)
    results: list[SweepResult] = []
    condition_filter = set(args.condition or [])
    seeds = args.seeds if args.seeds is not None else (args.seed,)
    # Real MEArec/.npz templates are MANDATORY (the synthetic point-source model
    # was removed): one unit×contact amplitude matrix is reused across the
    # contacts sweep via column subselection. Conditions whose full-probe geometry
    # does not match the template are skipped.
    if not getattr(args, "template_npz", None):
        raise ValueError(
            "A --template-npz amplitude source is required (the synthetic "
            "point-source model was removed). Generate real biophysical templates "
            "with mearec_gen_polymer.py / mearec_gen_dense.py first."
        )
    template_amplitudes = load_npz_template_amplitudes(args.template_npz)
    template_positions = None
    with np.load(args.template_npz, allow_pickle=True) as data:
        has_positions = "contact_positions" in data.files
        if has_positions:
            template_positions = np.asarray(data["contact_positions"], dtype=float)[
                :, :2
            ]
    if not has_positions and not args.allow_unchecked_template_geometry:
        raise ValueError(
            f"{args.template_npz} has no 'contact_positions', so its geometry "
            "cannot be checked against a condition's probe. Regenerate the .npz "
            "with contact_positions, or pass --allow-unchecked-template-geometry "
            "to bypass (NOT recommended)."
        )

    shank_source = f"npz:{Path(args.template_npz).name}"
    # Count conditions whose geometry actually matched the templates, so a
    # --template-npz run that matched ZERO conditions fails loudly instead of
    # silently decoding nothing. Only meaningful when geometry checking is ON
    # (template_positions is not None); with --allow-unchecked-template-geometry
    # every condition decodes unchecked, so the counter stays 0 by design.
    matched_template_conditions = 0

    for seed in seeds:
        if len(seeds) > 1:
            print(f"SEED {seed}")

        for condition, layout in _planned_conditions(args.quick):
            if condition_filter and condition.name not in condition_filter:
                continue
            assert layout is not None
            if template_positions is not None:
                layout_pos = layout.positions_um(dims=2)
                if layout_pos.shape != template_positions.shape or not np.allclose(
                    layout_pos, template_positions, atol=1e-3
                ):
                    reason = (
                        f"--template-npz geometry {list(template_positions.shape)} "
                        f"!= layout {list(layout_pos.shape)} (probe mismatch)"
                    )
                    print(f"SKIP {condition.name}: {reason}")
                    results.append(_skipped_result(condition, seed, reason, args))
                    continue
                matched_template_conditions += 1
            elif template_amplitudes.shape[1] != layout.n_contacts:
                # Geometry checking is OFF (--allow-unchecked-template-geometry),
                # but the template column count must still match this condition's
                # full probe or the simulator raises mid-loop. Pre-skip as a
                # recorded row instead of crashing a multi-condition sweep.
                reason = (
                    f"--template-npz has {template_amplitudes.shape[1]} contacts "
                    f"!= layout {layout.n_contacts} (unchecked geometry)"
                )
                print(f"SKIP {condition.name}: {reason}")
                results.append(_skipped_result(condition, seed, reason, args))
                continue
            sim = _make_shank_mark_sim(
                layout,
                contacts_per_shank=condition.contacts_per_shank,
                n_units_per_shank=args.n_units_per_shank,
                sampling_frequency=args.sampling_frequency,
                n_runs=args.n_runs,
                seed=seed,
                place_soma_coupling=args.place_soma_coupling,
                max_visible_contacts=args.max_visible_contacts,
                common_mode_noise_std=args.common_mode_noise_std,
                amplitude_nuisance_log_std=args.amplitude_nuisance_log_std,
                template_jitter_std=args.template_jitter_std,
                unit_overlap=args.unit_overlap,
                hash_rate=args.hash_rate,
                hash_amplitude=args.hash_amplitude,
                unit_contact_amplitudes=template_amplitudes,
            )
            max_feature_dim = condition.contacts_per_shank
            for spec in _transform_specs(
                max_feature_dim,
                include_physics=True,
                bandwidth_sweep=args.bandwidth_sweep,
                raw_waveform_stds=args.raw_waveform_stds,
                scaled_waveform_stds=args.scaled_waveform_stds,
                pca_components=args.pca_components,
            ):
                results.append(
                    _run_one_result(
                        sim, condition, spec, args, seed, template_source=shank_source
                    )
                )

    if (
        template_amplitudes is not None
        and template_positions is not None
        and matched_template_conditions == 0
    ):
        raise ValueError(
            f"--template-npz {args.template_npz} matched NONE of the requested "
            "conditions' probe geometry, so nothing was decoded with the "
            "templates. Restrict --condition to the matching probe (e.g. the "
            "polymer conditions for a polymer .npz), or regenerate the templates "
            "for the probe you intend to sweep."
        )
    return results


def _annotate_run_config(
    result: SweepResult, args: argparse.Namespace, *, template_source: str
) -> None:
    """Record run-configuration knobs on a result so the JSON is self-describing.

    ``template_source`` is supplied per-result (not derived from ``args``) so a
    SKIPPED row records which template file it would have used.
    """
    result.place_soma_coupling = args.place_soma_coupling
    result.max_visible_contacts = args.max_visible_contacts
    result.common_mode_noise_std = args.common_mode_noise_std
    result.amplitude_nuisance_log_std = args.amplitude_nuisance_log_std
    result.template_jitter_std = args.template_jitter_std
    result.unit_overlap = args.unit_overlap
    result.hash_rate = args.hash_rate
    result.hash_amplitude = args.hash_amplitude
    result.template_source = template_source


def _skipped_result(
    condition: SweepCondition, seed: int, reason: str, args: argparse.Namespace
) -> SweepResult:
    """A recorded SKIPPED row so the results JSON documents dropped conditions
    (e.g. a --template-npz geometry mismatch) instead of only printing to stdout."""
    result = SweepResult(
        condition=condition.name,
        layout=condition.layout_name,
        simulator=condition.simulator,
        transform="-",
        transform_method="-",
        n_components=None,
        waveform_std=float("nan"),
        status="SKIPPED",
        seed=seed,
        contacts_per_shank=condition.contacts_per_shank,
        n_shanks=condition.n_shanks,
        total_contacts=condition.total_contacts,
        feature_dims=[],
        n_spikes=0,
        n_train_spikes=0,
        error=reason,
    )
    _annotate_run_config(
        result, args, template_source=f"npz:{Path(args.template_npz).name}"
    )
    return result


def _run_one_result(
    sim: ClusterlessSimOutput,
    condition: SweepCondition,
    spec: TransformSpec,
    args: argparse.Namespace,
    seed: int,
    *,
    template_source: str,
) -> SweepResult:
    try:
        result = decode_and_score_shank_marks(
            sim,
            condition,
            spec,
            train_frac=args.train_frac,
            decode_stride=args.decode_stride,
            algorithm=args.algorithm,
            position_std=args.position_std,
            block_size=args.block_size,
            sampling_frequency=float(args.sampling_frequency),
            diagnostic_seed=seed,
            seed=seed,
        )
        print(
            f"{condition.name:22s} {spec.name:8s} "
            f"dims={result.feature_dims} rmse_map={result.rmse_map:7.2f} "
            f"med={result.median_abs_err_map:6.2f} "
            f"ess={result.mark_kde_ess_median:7.2f} "
            f"pred={result.predict_seconds:6.2f}s"
        )
        _annotate_run_config(result, args, template_source=template_source)
        return result
    except Exception as exc:  # noqa: BLE001 - sweep records failures as data
        # Broad catch: record numerical failures AS DATA, but keep the exception
        # TYPE so a systemic harness bug (e.g. every row KeyError) is visible in
        # the JSON / summary rather than masquerading as a numerical failure.
        # (KeyboardInterrupt/SystemExit are BaseException and still propagate.)
        print(f"{condition.name:22s} {spec.name:8s} FAIL {exc!r}")
        failure = SweepResult(
            condition=condition.name,
            layout=condition.layout_name,
            simulator=condition.simulator,
            transform=spec.name,
            transform_method=spec.method,
            n_components=spec.n_components,
            waveform_std=spec.waveform_std,
            status="FAIL",
            seed=seed,
            contacts_per_shank=condition.contacts_per_shank,
            n_shanks=condition.n_shanks,
            total_contacts=condition.total_contacts,
            feature_dims=[],
            n_spikes=int(sum(times.size for times in sim.spike_times)),
            n_train_spikes=0,
            error=repr(exc),
            error_type=type(exc).__name__,
        )
        _annotate_run_config(failure, args, template_source=template_source)
        return failure


def _json_ready(result: SweepResult) -> dict:
    data = asdict(result)
    return {
        key: (None if isinstance(value, float) and not np.isfinite(value) else value)
        for key, value in data.items()
    }


def _parse_float_tuple(value: str) -> tuple[float, ...]:
    values = tuple(float(part) for part in value.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError("expected at least one comma-separated float")
    if any(val <= 0 for val in values):
        raise argparse.ArgumentTypeError("waveform stds must be positive")
    return values


def _parse_int_tuple(value: str) -> tuple[int, ...]:
    values = tuple(int(part) for part in value.split(",") if part.strip())
    if not values:
        raise argparse.ArgumentTypeError("expected at least one comma-separated int")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--condition",
        action="append",
        help="Restrict to a condition name. Can be passed multiple times.",
    )
    parser.add_argument("--bandwidth-sweep", action="store_true")
    parser.add_argument(
        "--raw-waveform-stds",
        type=_parse_float_tuple,
        default=(6.0, 12.0, 24.0, 48.0, 96.0),
    )
    parser.add_argument(
        "--scaled-waveform-stds",
        type=_parse_float_tuple,
        default=(0.25, 0.5, 1.0, 2.0, 4.0),
    )
    parser.add_argument(
        "--pca-components",
        type=_parse_int_tuple,
        default=(2, 4, 8),
        help="PCA component counts to sweep (per shank), e.g. 2,3,4,5,6,8,12,16.",
    )
    parser.add_argument(
        "--place-soma-coupling",
        choices=["ordered", "shuffled"],
        default="ordered",
        help="'shuffled' decouples place-field location from soma/probe depth.",
    )
    parser.add_argument(
        "--max-visible-contacts",
        type=int,
        default=None,
        help="If set, each spike is visible on only its top-N contacts (sparse).",
    )
    parser.add_argument(
        "--template-npz",
        type=Path,
        default=None,
        help=(
            "REAL MEArec template amplitudes from an .npz (unit×contact, e.g. "
            "mearec_gen_dense output). A template source is REQUIRED (the synthetic "
            "point-source model was removed); omit only with --recording-npz. "
            "Conditions whose probe geometry does not match are skipped."
        ),
    )
    parser.add_argument(
        "--allow-unchecked-template-geometry",
        action="store_true",
        help="Allow a --template-npz without contact_positions (skips the guard).",
    )
    parser.add_argument(
        "--recording-npz",
        nargs="+",
        default=None,
        help=(
            "Decode MEArec recording-derived (simulated) detected marks instead of "
            "template-reduced amplitude marks (full recording pipeline rather than "
            "the template-amplitude path). Pass per-shank npz from "
            "mearec_gen_recording.py: polymer-shank runs are grouped into 4-shank "
            "probes; tetrode/neuropixels runs are single-shank replicate probes. "
            "Sweeps the same contacts x bandwidth x transform grid."
        ),
    )
    parser.add_argument(
        "--contacts",
        type=_parse_int_tuple,
        default=None,
        help="Contacts-per-shank grid for --recording-npz (contiguous block per "
        "shank). Default: 2,4,6,8,10,12,14,16,20,24,28,32.",
    )
    parser.add_argument(
        "--common-mode-noise-std",
        type=float,
        default=0.0,
        help="Std of per-spike noise shared across contacts (correlated noise).",
    )
    parser.add_argument(
        "--amplitude-nuisance-log-std",
        type=float,
        default=0.0,
        help="Log-std of per-spike multiplicative amplitude nuisance (gain).",
    )
    parser.add_argument(
        "--template-jitter-std",
        type=float,
        default=0.0,
        help="Std of per-spike, per-contact template jitter (within-unit variability).",
    )
    parser.add_argument(
        "--unit-overlap",
        type=float,
        default=0.0,
        help="In [0,1]: blend unit templates toward the shank mean so unit mark "
        "clusters overlap (tests the 'non-separable units defeat PCA' hypothesis).",
    )
    parser.add_argument(
        "--hash-rate",
        type=float,
        default=0.0,
        help="Spikes/s of a low-amplitude, position-untuned multiunit hash "
        "population (the dominant near-threshold blob in real marks).",
    )
    parser.add_argument(
        "--hash-amplitude",
        type=float,
        default=40.0,
        help="Mean peak amplitude of hash spikes (scale to your template units).",
    )
    parser.add_argument("--n-runs", type=int, default=4)
    parser.add_argument("--n-units-per-shank", type=int, default=4)
    parser.add_argument("--sampling-frequency", type=int, default=500)
    parser.add_argument("--decode-stride", type=int, default=8)
    parser.add_argument("--train-frac", type=float, default=0.6)
    parser.add_argument("--position-std", type=float, default=6.0)
    parser.add_argument("--block-size", type=int, default=10000)
    parser.add_argument(
        "--algorithm",
        choices=["clusterless_kde", "clusterless_kde_log"],
        default="clusterless_kde_log",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--seeds",
        type=_parse_int_tuple,
        help="Comma-separated seed replicates. Overrides --seed when provided.",
    )
    args = parser.parse_args()

    results = run_sweep(args)
    args.output.write_text(
        json.dumps([_json_ready(result) for result in results], indent=2)
    )
    print(f"WROTE {args.output}")


if __name__ == "__main__":
    main()
