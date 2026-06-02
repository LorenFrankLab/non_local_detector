"""Clusterless marks from a MEArec gen_recordings simulation (py3.11 env).

Instead of reducing clean biophysical templates to per-contact peak amplitudes
(what mearec_gen_*.py do), this runs MEArec's FULL recording pipeline, then
DETECTS spikes on the noisy trace with the real Frank-Lab/spyglass clusterless
parameters -- so the realism the template path lacks (spatially-correlated
colored noise, bursting, collisions, the near-threshold "hash") emerges from a
real recording + a real detector, not from hand-injected nuisances:

  gen_templates (close somas -> realistic 50-300 uV amplitudes)
  -> position-modulated place-cell spike trains for a DENSE population
  -> gen_recordings (distance-correlated + colored noise, bursting)
  -> detect locally-exclusive negative peaks at a fixed 100 uV threshold
  -> mark = per-channel negative-peak amplitude in a +-0.5 ms window.

Two findings drive the config: (1) MEArec amplitude is set by soma distance, and
MEArec's own recording defaults select 50-300 uV units -- the real tetrode scale;
(2) at a 100 uV threshold the hash is NOT noise but the many poorly-isolated
units just above threshold, so it only appears with a DENSE population. With
N_UNITS=50 the marks reproduce real clusterless structure: a dominant ~100-150 uV
near-threshold blob + a sparse higher-amplitude isolated-unit tail, with real
cross-contact noise correlation (order ~0.7 on a tetrode). The run is
reproducible: MEArec's colored-noise floor and template placement both use the
bare global np.random, so the generator deterministically scans a per-run seed
window (``range(run*50, run*50+20)``; for the default ``run=0`` this is 0..19,
where seed 6 places N_UNITS for the default tetrode config) and records the
chosen seed in the npz meta.

Saves a decoder-ready npz (spike_times, marks, true_position, channel_positions,
fs) and prints realism diagnostics.

    uv run --no-project --python 3.11 --with "NEURON<9" --with MEArec \
        --with LFPy --with MEAutility --with neo --with quantities \
        --with scipy --with numpy \
        python research/curse_of_dim/mearec_gen_recording.py

Exits non-zero on failure.
"""

import json
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np

# Position model mirrors simulate.simulate_position so true positions match the
# rest of the study (back-and-forth on a linear track at constant speed).
TRACK_HEIGHT = 175.0  # cm
SPEED = 15.0  # cm/s
DURATION = 900.0  # s (15 min, realistic session; ~38 round trips at the period)
# Neuropixels is kept SHORT: a 128 c × 900 s recording is ~15–30 GB. Each probe's
# duration is fixed here (and recorded in the npz meta) so a clean reproduction
# regenerates the SAME datasets the research note documents.
NP_DURATION = 120.0  # s — the documented Neuropixels session length


def _duration_for_probe(probe: str) -> float:
    return NP_DURATION if probe == "neuropixels" else DURATION


# A realistic dense population near the probe. At a 100 uV threshold the hash is
# NOT noise — it is the many poorly-isolated units just above threshold, so it
# only emerges with a dense population (a tetrode in CA1 sees ~50-150 neurons).
N_UNITS = 50
PLACE_VAR = 12.5
MAX_RATE = 18.0  # Hz peak place-field rate (hippocampal place cells: ~5-30 Hz)
DEFAULT_PROBE = "tetrode"  # MEArec built-in; 1 shank, 4 dense contacts. Override
# with argv[1] to scale the per-shank contact count for the per-group decode test
# ("polymer-shank" = 32c linear, 26 um; "neuropixels" = 128c 2-col harness layout;
# any MEArec built-in name is also accepted). These linear shanks are what the
# real clusterless pipeline routes a spike's mark onto (one shank/group at a time).
# Clusterless detection / waveform-extraction parameters from the Frank Lab
# spyglass pipeline (Extracting Clusterless Waveform Features): a FIXED 100 uV
# negative-peak threshold (locally exclusive within EXCLUDE_SWEEP_MS), marks =
# per-channel negative-peak amplitude in a +-0.5 ms window.
DETECT_THRESHOLD_UV = 100.0
EXCLUDE_SWEEP_MS = 0.1
MS_BEFORE = 0.5
MS_AFTER = 0.5
# Spike-identity match window: a detection within +/- this of an injected spike is
# attributed to that spike's unit (the same window used for false_positive_fraction).
# Used to persist a detected-spike -> true-unit label for the sorted-decode ORACLE
# baseline (mechanism plan, Phase 0) without snapping unmatched detections to a unit.
MATCH_WINDOW_MS = 1.5

# Phase-2.1 burst-strength presets (MEArec-native bursting only). "baseline" keeps
# the original mild config, whose collision-free single-unit marks are ~Gaussian.
# "strong" drives MEArec's burst amplitude/shape modulation hard so each unit's
# amplitude distribution becomes skewed/heavy-tailed -- the real-data non-Gaussian
# single-unit emission that tests whether GMM underperforms KDE (mechanism plan Q7b).
# Selected via env var MEAREC_BURST; a non-baseline level tags the output npz so the
# bursty variant coexists with the Gaussian baseline cache. The N_UNITS reference
# makes every unit eligible to burst.
BURST_LEVEL = os.environ.get("MEAREC_BURST", "baseline").lower()
# The skewed single-unit amplitude comes from the burst amplitude DECAY (every unit
# bursts; exp_decay sets how hard within-burst amplitude drops; n_burst_spikes
# lengthens bursts -> more decremented spikes in the tail). shape_mod (waveform-shape
# stretching) is DISABLED for strong bursting: combined with the larger burst
# modulation it overflows MEArec's compute_stretched_template (even at the default
# shape_stretch=30), and it modulates shape not peak amplitude, so it is not needed
# for the mark (= peak amplitude) non-Gaussianity we are after.
BURST_PRESETS: dict[str, dict] = {
    "baseline": {},
    "strong": {
        "n_bursting": N_UNITS,
        "exp_decay": 0.5,
        "n_burst_spikes": 15,
        "shape_mod": False,
    },
}
# Soma depth = perpendicular distance to the probe (MEArec docs). Close placement
# gives realistic tetrode amplitudes: a measured xlim [5,15] yields median ~75 uV,
# 31% > 100 uV, up to ~600 uV -- the scale real tetrodes record (default [10,80]
# gives only ~54 uV median, too small for the 100 uV threshold).
SOMA_XLIM = [5, 15]
CACHE = Path(__file__).parent / "_cache"
SUMMARY = Path("/tmp/mearec_gen_recording.json")

# Custom (non-built-in) linear-shank geometries, as MEAutility contact positions
# (N, 3) in um. Mirror the layouts the template generators register so the
# recording geometry matches the rest of the study. A built-in probe name (e.g.
# "tetrode") returns None here and is passed to MEArec directly.
_PITCH_POLYMER_UM = 26.0  # within-shank pitch (polymer 128c-4s reference)
_NP_COLUMN_X_UM = (0.0, 32.0)
_NP_ROW_PITCH_UM = 20.0


def _custom_positions(probe: str) -> np.ndarray | None:
    if probe == "polymer-shank":  # one 32-contact polymer shank (linear)
        return np.array([[0.0, -_PITCH_POLYMER_UM * i, 0.0] for i in range(32)])
    if probe == "neuropixels":  # harness 2-col staggered 128-contact NP
        return np.array(
            [
                [_NP_COLUMN_X_UM[e % 2], -_NP_ROW_PITCH_UM * (e // 2), 0.0]
                for e in range(128)
            ]
        )
    return None


def _paths(probe: str, run: int) -> tuple[Path, Path]:
    """Per-probe template cache + per-run output npz paths. The template cache is
    shared across runs (same biophysical EAP pool; replicates differ only in which
    units are selected + their firing + the noise draw), so only the recording
    npz carries the run index. xlim is in the template name so a soma-distance
    change does not silently reuse stale templates."""
    tag = probe.lower().replace("-", "_")
    xtag = f"{int(SOMA_XLIM[0])}_{int(SOMA_XLIM[1])}"
    # Bursting is a recording-stage param, so the template cache is shared across
    # burst levels; only the recording npz is tagged so variants coexist.
    btag = "" if BURST_LEVEL == "baseline" else f"_burst{BURST_LEVEL}"
    return (
        CACHE / f"templates_recording_{tag}_{xtag}.h5",
        CACHE / f"recording_marks_{tag}{btag}_r{run}.npz",
    )


def _register_probe(name: str, positions: np.ndarray) -> Path:
    """Register a custom geometry as a temporary MEAutility probe by writing its
    yaml into MEAutility's (ephemeral py3.11 env) ``electrodes`` dir, where
    ``return_mea(name)`` reads it. Never touches user config; caller removes it."""
    import MEAutility as mu
    import yaml

    electrodes_dir = Path(mu.__file__).parent / "electrodes"
    if not electrodes_dir.is_dir():
        raise RuntimeError(f"MEAutility electrodes dir not found at {electrodes_dir}")
    yaml_path = electrodes_dir / f"{name}.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "electrode_name": name,
                "description": "harness custom linear shank",
                "pos": positions.tolist(),
                "center": False,
                "plane": "xy",
                "type": "mea",
            }
        )
    )
    return yaml_path


def _position(t: np.ndarray) -> np.ndarray:
    """Linear-track sinusoid; one round trip every 2*height/speed seconds."""
    period = 2.0 * TRACK_HEIGHT / SPEED
    half = TRACK_HEIGHT / 2.0
    return half * np.sin(2.0 * np.pi * t / period - np.pi / 2.0) + half


def _place_spiketrains(rng, duration: float):
    """Position-modulated inhomogeneous-Poisson spike trains (one per unit)."""
    import neo
    import quantities as pq

    dt = 0.001
    t = np.arange(0.0, duration, dt)
    pos = _position(t)
    centers = np.linspace(0.0, TRACK_HEIGHT, N_UNITS, endpoint=False)
    trains = []
    for c in centers:
        rate = MAX_RATE * np.exp(-((pos - c) ** 2) / (2.0 * PLACE_VAR))
        spikes = t[rng.random(t.size) < rate * dt]
        trains.append(
            neo.SpikeTrain(spikes * pq.s, t_start=0 * pq.s, t_stop=duration * pq.s)
        )
    return trains


def _detect_marks(rec: np.ndarray, fs: float):
    """Frank-Lab clusterless detection on the filtered trace (spyglass defaults).

    rec: (n_channels, n_samples) filtered recording. Detect locally-exclusive
    NEGATIVE peaks crossing a fixed DETECT_THRESHOLD_UV microvolt threshold on any
    channel, excluding peaks within EXCLUDE_SWEEP_MS; mark = per-channel
    negative-peak amplitude in a +-(MS_BEFORE/MS_AFTER) window. Returns
    (spike_times_s, marks, peak_channel) where peak_channel is the most-negative
    contact at each peak (used downstream to route a spike to its electrode group).
    """
    from scipy.signal import find_peaks

    n_samp, n_ch = rec.shape[1], rec.shape[0]
    neg = -rec.min(axis=0)  # most-negative across channels (peak_sign='neg')
    distance = max(1, int(EXCLUDE_SWEEP_MS * 1e-3 * fs))
    peaks, _ = find_peaks(neg, height=DETECT_THRESHOLD_UV, distance=distance)
    if peaks.size == 0:
        return np.zeros(0), np.zeros((0, n_ch)), np.zeros(0, dtype=int)
    w_before = max(1, int(MS_BEFORE * 1e-3 * fs))
    w_after = max(1, int(MS_AFTER * 1e-3 * fs))
    # Vectorized window extraction: gather every +-window at once and take the
    # per-channel negative-peak amplitude (clipping indices is equivalent to
    # shrinking the window at the trace edges for a min).
    offsets = np.arange(-w_before, w_after + 1)
    idx = np.clip(peaks[:, None] + offsets[None, :], 0, n_samp - 1)
    marks = -rec[:, idx].min(axis=2).T  # (n_peaks, n_channels)
    peak_channel = rec[:, peaks].argmin(axis=0)  # most-negative contact per peak
    return peaks / fs, marks, peak_channel


def _assign_true_units(
    times: np.ndarray, trains: list, window_s: float
) -> tuple[np.ndarray, np.ndarray]:
    """Label each detected spike with its true unit, for the sorted-decode ORACLE.

    Returns ``(true_unit, n_true_in_window)``. ``true_unit[i]`` is the index of the
    unit whose injected spike is nearest detection ``i`` *within ``window_s``*, or
    ``-1`` if no injected spike is in the window (an unmatched / noise detection —
    deliberately NOT snapped to a unit, so the oracle gets no information the
    clusterless decoder lacks). ``n_true_in_window[i]`` is the number of injected
    spikes within +/- ``window_s`` of the detection; ``>= 2`` flags a collision (two
    cells firing together) so a downstream policy can handle it explicitly rather
    than silently cleaning it. Collisions are labeled by the nearest spike here.
    """
    n = times.size
    unit_t, unit_u = [], []
    for u, st in enumerate(trains):
        ts = np.asarray(st.rescale("s").magnitude, dtype=float)
        unit_t.append(ts)
        unit_u.append(np.full(ts.size, u, dtype=int))
    if not unit_t or n == 0:
        return np.full(n, -1, dtype=int), np.zeros(n, dtype=int)
    all_t = np.concatenate(unit_t)
    all_u = np.concatenate(unit_u)
    order = np.argsort(all_t, kind="stable")
    all_t, all_u = all_t[order], all_u[order]

    right = np.clip(np.searchsorted(all_t, times), 0, all_t.size - 1)
    left = np.clip(right - 1, 0, all_t.size - 1)
    d_left = np.abs(times - all_t[left])
    d_right = np.abs(times - all_t[right])
    nearest = np.where(d_left <= d_right, left, right)
    nearest_dist = np.minimum(d_left, d_right)
    true_unit = np.where(nearest_dist <= window_s, all_u[nearest], -1).astype(int)

    lo = np.searchsorted(all_t, times - window_s, side="left")
    hi = np.searchsorted(all_t, times + window_s, side="right")
    n_true_in_window = (hi - lo).astype(int)
    return true_unit, n_true_in_window


def main() -> None:
    probe = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_PROBE
    run = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    templates_h5, out = _paths(probe, run)
    custom_positions = _custom_positions(probe)
    duration = _duration_for_probe(probe)
    # Single source for the run/provenance metadata: reused for the summary,
    # the failure record, and the npz `meta` blob.
    meta: dict = {
        "probe": probe,
        "run": run,
        "duration_s": duration,
        "n_units": N_UNITS,
        "detect_threshold_uv": DETECT_THRESHOLD_UV,
        "exclude_sweep_ms": EXCLUDE_SWEEP_MS,
        "ms_before": MS_BEFORE,
        "ms_after": MS_AFTER,
    }
    info: dict = dict(meta)
    probe_yaml = None
    try:
        import MEArec as mr

        # Per-run population: the spike-train firing rng and the gen_recordings
        # seed scan both key off `run`, so each run selects a different unit
        # subset from the shared template pool with a different firing/noise draw
        # -> independent replicate populations on the same probe + trajectory.
        rng = np.random.default_rng(run)

        # 1. Biophysical templates on the probe (NEURON+LFPy). Cache to h5 so
        # re-running the recording stage does not pay the ~1 min template cost.
        if templates_h5.exists():
            tempgen = mr.load_templates(str(templates_h5))
        else:
            # Register a custom linear-shank geometry (polymer/NP) if requested;
            # built-in probe names (tetrode) are passed straight through.
            probe_name = probe
            if custom_positions is not None:
                probe_name = f"{probe}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
                probe_yaml = _register_probe(probe_name, custom_positions)
            cell_root = Path(mr.__file__).parent / "cell_models" / "bbp"
            models = sorted(p.name for p in cell_root.iterdir() if p.is_dir())
            tparams = mr.get_default_templates_params()
            tparams["probe"] = probe_name
            tparams["n"] = 8  # ~ 13 models * 8 = many templates to choose from
            tparams["seed"] = 0
            tparams["xlim"] = SOMA_XLIM  # perpendicular soma distance -> amplitude
            if custom_positions is not None:
                # Spread somas along the full shank length (y) so units distribute
                # over its contacts instead of clustering in a default soma box.
                ylo = float(custom_positions[:, 1].min()) - 30.0
                yhi = float(custom_positions[:, 1].max()) + 30.0
                tparams["ylim"] = [ylo, yhi]
            with tempfile.TemporaryDirectory(prefix="rec_cells_") as work_str:
                work = Path(work_str)
                for m in models:
                    shutil.copytree(cell_root / m, work / m)
                tempgen = mr.gen_templates(
                    cell_models_folder=str(work),
                    params=tparams,
                    n_jobs=1,
                    recompile=True,
                    verbose=False,
                )
            CACHE.mkdir(parents=True, exist_ok=True)
            mr.save_template_generator(tempgen, filename=str(templates_h5))

        # 2. Position-modulated spike trains -> SpikeTrainGenerator.
        trains = _place_spiketrains(rng, duration)
        spgen = mr.SpikeTrainGenerator(spiketrains=trains)

        # 3. Recording with realistic noise / hash / bursting.
        rparams = mr.get_default_recordings_params()
        # MEArec's own realistic recording defaults: select recorded units in the
        # 50-300 uV range (min_amp/max_amp), the real tetrode recorded-unit scale.
        # The 50-100 uV units sit below the 100 uV detection threshold -> they form
        # the multiunit hash; 100-300 uV units detect as clusters. Only min_dist is
        # relaxed (a tetrode is one point, so units can be close).
        rparams["templates"]["min_dist"] = 1
        rparams["templates"]["min_amp"] = 50  # MEArec default; realistic floor
        rparams["templates"]["max_amp"] = 300  # MEArec default; realistic cap
        rec = rparams["recordings"]
        rec["noise_mode"] = "distance-correlated"  # spatially-correlated noise
        rec["noise_color"] = True  # colored, experiment-like spike-band noise
        rec["noise_level"] = 10  # MEArec default ~10 uV RMS (realistic)
        rec["far_neurons_n"] = 300  # distant cells -> realistic noise floor (~10 uV)
        rec["bursting"] = True  # bursting with per-spike amplitude/shape decrement
        rec["shape_mod"] = True
        rec["filter"] = True
        # Phase-2.1: drive MEArec's native bursting harder (skewed single-unit
        # amplitude) when MEAREC_BURST != baseline. Baseline leaves MEArec's mild
        # defaults (single-unit emission ~Gaussian).
        if BURST_LEVEL not in BURST_PRESETS:
            raise SystemExit(
                f"unknown MEAREC_BURST={BURST_LEVEL!r}; expected one of "
                f"{sorted(BURST_PRESETS)}"
            )
        for key, value in BURST_PRESETS[BURST_LEVEL].items():
            rec[key] = value
        meta["burst_level"] = BURST_LEVEL
        # MEArec's colored-noise floor AND its template-placement loop both draw
        # from the bare *global* np.random, bypassing the seeds dict above, so the
        # recording is non-deterministic unless we pin the global RNG here too.
        # A fixed global seed makes the run reproducible, but some seeds make the
        # placement of N_UNITS at min_dist fail outright -- so we deterministically
        # scan seeds from a per-run offset and take the first that succeeds,
        # recording it for provenance. Disjoint per-run seed windows make each run
        # select a different unit subset. Template selection happens early in
        # gen_recordings, so a failing seed fails fast.
        recgen = None
        for noise_seed in range(run * 50, run * 50 + 20):
            rparams["seeds"] = dict.fromkeys(rparams.get("seeds", {}), noise_seed)
            np.random.seed(noise_seed)
            try:
                recgen = mr.gen_recordings(
                    params=rparams,
                    tempgen=tempgen,
                    spgen=spgen,
                    verbose=False,
                    n_jobs=0,
                )
                break
            except RuntimeError as e:
                if "could not be selected" not in str(e):
                    raise
        if recgen is None:
            raise RuntimeError(
                f"No seed in {run * 50}..{run * 50 + 19} could place {N_UNITS} units "
                f"at min_dist={rparams['templates']['min_dist']}; use more templates "
                "or fewer units."
            )
        meta["noise_seed"] = noise_seed

        recordings = np.asarray(recgen.recordings)
        if recordings.shape[0] != np.asarray(recgen.channel_positions).shape[0]:
            recordings = recordings.T  # ensure (n_channels, n_samples)
        fs = float(np.asarray(recgen.info["recordings"]["fs"]).ravel()[0])
        chan_pos = np.asarray(recgen.channel_positions, dtype=float)

        # 4. Detect + extract marks.
        times, marks, peak_channel = _detect_marks(recordings, fs)
        true_pos = _position(times)

        # 5. Realism diagnostics.
        noise_samples = recordings[:, :: max(1, recordings.shape[1] // 20000)]
        noise_corr = np.corrcoef(noise_samples)
        offdiag = float(
            np.nanmean(noise_corr[np.triu_indices(noise_corr.shape[0], k=1)])
        )
        # Near-threshold "hash" blob: the dense population of poorly-isolated
        # detections just above threshold (real clusterless marks are dominated by
        # this). Measured as the fraction of detected peaks within 1.5x the
        # detection threshold (100-150 uV) -- this is what the docstring's "hash"
        # refers to, NOT the false-positive rate below.
        peak_amp = marks.max(axis=1) if marks.size else np.zeros(0)
        blob_frac = (
            float(np.mean(peak_amp < 1.5 * DETECT_THRESHOLD_UV))
            if peak_amp.size
            else 0.0
        )
        # Detected-spike -> true-unit labels for the sorted-decode ORACLE baseline,
        # which double as the realism diagnostics: an unmatched detection (no
        # injected spike within MATCH_WINDOW_MS) is a noise/false-positive, and >=2
        # injected spikes in the window is a collision. true_unit == -1 marks the
        # unmatched detections (deliberately not snapped to a unit).
        window_s = MATCH_WINDOW_MS * 1e-3
        true_unit, n_true_in_window = _assign_true_units(times, trains, window_s)
        if times.size:
            false_pos_frac = float(np.mean(true_unit < 0))
            matched_frac = float(np.mean(true_unit >= 0))
            collision_frac = float(np.mean(n_true_in_window >= 2))
        else:
            false_pos_frac = matched_frac = collision_frac = float("nan")

        # Fold the run results + realism diagnostics into meta so the npz is a
        # self-contained audit trail (provenance + what the recording looked
        # like), then mirror the same dict into the JSON summary.
        meta.update(
            status="OK",
            out=str(out),
            fs=fs,
            recording_shape=list(recordings.shape),
            n_detected=int(times.size),
            marks_shape=list(marks.shape) if marks.size else [0, 0],
            noise_offdiag_corr=round(offdiag, 3),
            near_threshold_blob_fraction=round(blob_frac, 3),
            false_positive_fraction=round(false_pos_frac, 3),
            matched_fraction=round(matched_frac, 3),
            collision_fraction=round(collision_frac, 3),
            match_window_ms=MATCH_WINDOW_MS,
            n_true_units=len(trains),
        )

        # Self-describing output: save the position trajectory so the decoder
        # consumer reads ground truth from here instead of re-deriving it from
        # hard-coded constants. peak_channel + channel_positions let the consumer
        # route each spike to its electrode group. meta carries params/diagnostics.
        decode_time = np.arange(0.0, duration, 1.0 / 500.0)
        decode_pos = _position(decode_time)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            out,
            spike_times=times,
            marks=marks,
            peak_channel=peak_channel,
            # Per-detection true unit (-1 = unmatched/noise) and collision count, for
            # the sorted-decode oracle baseline (Phase 0). Older npz lack these keys.
            true_unit=true_unit,
            n_true_in_window=n_true_in_window,
            true_position=true_pos,
            position_time=decode_time,
            position=decode_pos,
            channel_positions=chan_pos,
            fs=fs,
            meta=json.dumps(meta),
        )
        info.update(meta)
    except Exception as e:  # noqa: BLE001
        import traceback

        info.update(status="FAIL", error=repr(e), traceback=traceback.format_exc())
    finally:
        if probe_yaml is not None:
            probe_yaml.unlink(missing_ok=True)
    SUMMARY.write_text(json.dumps(info, indent=2, default=str))
    print(json.dumps({k: info[k] for k in info if k != "traceback"}, indent=2))
    if info.get("status") != "OK":
        print(info.get("traceback", ""), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
