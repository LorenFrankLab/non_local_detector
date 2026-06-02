"""Oracle baseline: does the clusterless mark representation lose information?

Decodes the SAME detected events two ways and compares (mechanism plan, Phase 0):

  * ORACLE  — a sorted-spikes decode using each event's TRUE unit label
    (``true_unit`` persisted by ``mearec_gen_recording.py``), i.e. perfect sorting.
  * CLUSTERLESS — the shipped ``clusterless_kde`` decode using each event's mark.

Both consume an identical event set, the same chronological train/test split, and
the same encoder training window, so they differ ONLY in representation (true label
vs mark). The split is then diagnostic:

  * oracle decodes well AND clusterless is worse  -> the loss is in the MARK
    REPRESENTATION / density estimation (not the information).
  * oracle ~= clusterless                          -> the marks carry the position
    information; the curse (when it appears) is upstream of the estimator.

Unmatched detections (``true_unit == -1``) are dropped from BOTH decoders (never
snapped to a unit, which would give the oracle information clusterless lacks). A
second ``collision-free`` pass also drops collision events (``n_true_in_window >= 2``)
from BOTH, to bound the small privilege the oracle gets at collisions (it has a clean
label where clusterless sees a corrupted superposition).

    uv run python research/curse_of_dim/oracle_decode.py \
        research/curse_of_dim/_cache/recording_marks_tetrode_r0.npz
"""

from __future__ import annotations

import json
import sys

import numpy as np
from phase0_harness import true_position_log_density
from shank_mark_sweep import _contiguous_k, _posterior_to_position_posterior

from non_local_detector.models.decoder import ClusterlessDecoder, SortedSpikesDecoder

TRAIN_FRAC = 0.6
DECODE_STRIDE = 10
CLUSTERLESS_WAVEFORM_STD = 6.0  # the low-contact KDE optimum (Phase-0 validation)
POSITION_STD = 6.0
BLOCK_SIZE = 10000
POLYMER_CONTACTS = (4, 8, 10, 16, 32)


def _clusterless_decoder(fs):
    return ClusterlessDecoder(
        clusterless_algorithm="clusterless_kde_log",
        clusterless_algorithm_params={
            "waveform_std": CLUSTERLESS_WAVEFORM_STD,
            "position_std": POSITION_STD,
            "block_size": BLOCK_SIZE,
            "disable_progress_bar": True,
        },
        sampling_frequency=fs,
    )


def _score(result, position_time, position_1d, decode_time):
    """(MAP RMSE, true-position log-density, degenerate-bin fraction) on test bins."""
    bins, probabilities, degenerate = _posterior_to_position_posterior(result)
    valid = ~degenerate
    truth = np.interp(decode_time, position_time, position_1d)
    decoded_map = bins[np.argmax(probabilities, axis=1)]
    rmse = float(np.sqrt(np.mean((decoded_map[valid] - truth[valid]) ** 2)))
    log_density = true_position_log_density(bins, probabilities[valid], truth[valid])
    return rmse, log_density, float(np.mean(degenerate))


def _decode_pair(npz_path: str, *, drop_collisions: bool) -> dict:
    d = np.load(npz_path, allow_pickle=True)
    if "true_unit" not in d.files:
        raise SystemExit(
            f"{npz_path} has no 'true_unit' — regenerate with the updated "
            "mearec_gen_recording.py (it persists detected-spike -> true-unit labels)."
        )
    times = np.asarray(d["spike_times"], dtype=float)
    marks = np.asarray(d["marks"], dtype=float)
    true_unit = np.asarray(d["true_unit"], dtype=int)
    n_in_window = np.asarray(d["n_true_in_window"], dtype=int)
    position_time = np.asarray(d["position_time"], dtype=float)
    position_1d = np.asarray(d["position"], dtype=float)

    fs = 1.0 / float(np.median(np.diff(position_time)))
    duration = float(position_time[-1])
    is_training = position_time < (TRAIN_FRAC * duration)
    decode_time = position_time[~is_training][::DECODE_STRIDE]

    # Identical event set for both decoders: matched detections, optionally collision-free.
    keep = true_unit >= 0
    if drop_collisions:
        keep &= n_in_window < 2
    times_k = times[keep]
    marks_k = marks[keep]
    units_k = true_unit[keep]
    position_col = position_1d.reshape(-1, 1)

    # ORACLE: per-unit detected spike trains (perfect sorting), sorted-spikes decode.
    unit_ids = np.unique(units_k)
    unit_trains = [times_k[units_k == u] for u in unit_ids]
    oracle = SortedSpikesDecoder(sampling_frequency=fs)
    oracle.fit(position_time, position_col, unit_trains, is_training=is_training)
    oracle_result = oracle.predict(unit_trains, time=decode_time)
    o_rmse, o_logd, o_degen = _score(
        oracle_result, position_time, position_1d, decode_time
    )

    # CLUSTERLESS: the same events as one marked point process (tetrode = 1 group).
    clusterless = _clusterless_decoder(fs)
    clusterless.fit(
        position_time, position_col, [times_k], [marks_k], is_training=is_training
    )
    clusterless_result = clusterless.predict([times_k], [marks_k], time=decode_time)
    c_rmse, c_logd, c_degen = _score(
        clusterless_result, position_time, position_1d, decode_time
    )

    return {
        "n_events": int(keep.sum()),
        "n_units": int(unit_ids.size),
        "oracle": {"rmse_map": o_rmse, "log_density": o_logd, "degen": o_degen},
        "clusterless": {"rmse_map": c_rmse, "log_density": c_logd, "degen": c_degen},
    }


def _load_shanks_with_labels(npz_paths: list[str]):
    """Load a probe's per-shank npz (with true-unit labels), sharing one trajectory."""
    position_time = position_1d = None
    shanks = []
    for path in npz_paths:
        d = np.load(path, allow_pickle=True)
        if "true_unit" not in d.files:
            raise SystemExit(f"{path} has no 'true_unit' — regenerate the marks first.")
        if position_time is None:
            position_time = np.asarray(d["position_time"], dtype=float)
            position_1d = np.asarray(d["position"], dtype=float)
        shanks.append(
            {
                "times": np.asarray(d["spike_times"], dtype=float),
                "marks": np.asarray(d["marks"], dtype=float),
                "chan_pos": np.asarray(d["channel_positions"], dtype=float)[:, :2],
                "true_unit": np.asarray(d["true_unit"], dtype=int),
                "n_in_window": np.asarray(d["n_true_in_window"], dtype=int),
            }
        )
    return position_time, position_1d, shanks


def _decode_polymer(npz_paths: list[str], *, drop_collisions: bool) -> dict:
    """Oracle vs clusterless on a polymer probe (conditionally-independent shanks).

    The ORACLE pools every shank's true-labeled detected spikes into distinct cells
    and is contact-count-independent (it never touches the marks), so it is computed
    once. The CLUSTERLESS decode is swept over contacts-per-shank: as k grows past
    the cliff the marks collapse while the oracle holds, so a growing oracle-vs-
    clusterless gap localizes the curse to the MARK REPRESENTATION, not the
    information."""
    position_time, position_1d, shanks = _load_shanks_with_labels(npz_paths)
    fs = 1.0 / float(np.median(np.diff(position_time)))
    duration = float(position_time[-1])
    is_training = position_time < (TRAIN_FRAC * duration)
    split_time = position_time[int(TRAIN_FRAC * position_time.size)]
    decode_time = position_time[~is_training][::DECODE_STRIDE]
    position_col = position_1d.reshape(-1, 1)

    keeps = []
    for s in shanks:
        keep = s["true_unit"] >= 0
        if drop_collisions:
            keep &= s["n_in_window"] < 2
        keeps.append(keep)

    # ORACLE: one cell per (shank, true unit); independent of contact count.
    cell_trains = []
    for s, keep in zip(shanks, keeps, strict=True):
        units = s["true_unit"][keep]
        times = s["times"][keep]
        cell_trains.extend(times[units == u] for u in np.unique(units))
    oracle = SortedSpikesDecoder(sampling_frequency=fs)
    oracle.fit(position_time, position_col, cell_trains, is_training=is_training)
    o_rmse, o_logd, _ = _score(
        oracle.predict(cell_trains, time=decode_time),
        position_time,
        position_1d,
        decode_time,
    )

    # CLUSTERLESS: per contacts-per-shank, the 4-shank marked point process.
    per_k = []
    for k in POLYMER_CONTACTS:
        spike_times_list, features_list = [], []
        for s, keep in zip(shanks, keeps, strict=True):
            times = s["times"][keep]
            marks_k, _ = _contiguous_k(
                s["marks"][keep], s["chan_pos"], k, times < split_time
            )
            spike_times_list.append(times)
            features_list.append(marks_k)
        decoder = _clusterless_decoder(fs)
        decoder.fit(
            position_time,
            position_col,
            spike_times_list,
            features_list,
            is_training=is_training,
        )
        c_rmse, c_logd, c_degen = _score(
            decoder.predict(spike_times_list, features_list, time=decode_time),
            position_time,
            position_1d,
            decode_time,
        )
        per_k.append(
            {"k": k, "rmse_map": c_rmse, "log_density": c_logd, "degen": c_degen}
        )

    return {
        "n_cells": len(cell_trains),
        "oracle": {"rmse_map": o_rmse, "log_density": o_logd},
        "clusterless_by_k": per_k,
    }


def _probe_of(npz_path: str) -> str:
    with np.load(npz_path, allow_pickle=True) as d:
        return str(json.loads(str(d["meta"])).get("probe", "unknown"))


def main() -> None:
    paths = sys.argv[1:]
    if not paths:
        raise SystemExit("pass one or more recording-marks npz (with true_unit)")

    if _probe_of(paths[0]) == "polymer-shank":
        # All npz form one polymer probe (conditionally-independent shanks).
        for label, drop in [("all matched events", False), ("collision-free", True)]:
            r = _decode_polymer(paths, drop_collisions=drop)
            o = r["oracle"]
            print(
                f"\n=== polymer probe ({len(paths)} shanks, {r['n_cells']} cells) "
                f"[{label}] ==="
            )
            print(
                f"  ORACLE (contact-independent): rmse={o['rmse_map']:.2f} "
                f"logd={o['log_density']:.3f}"
            )
            for row in r["clusterless_by_k"]:
                print(
                    f"  CLUSTERLESS k={row['k']:2d}/shank: rmse={row['rmse_map']:6.2f} "
                    f"logd={row['log_density']:7.3f} degen={row['degen']:.2f} | "
                    f"gap(rmse)={row['rmse_map'] - o['rmse_map']:+6.2f}"
                )
        return

    for npz_path in paths:
        print(f"\n=== {npz_path.split('/')[-1]} ===")
        for label, drop in [("all matched events", False), ("collision-free", True)]:
            r = _decode_pair(npz_path, drop_collisions=drop)
            o, c = r["oracle"], r["clusterless"]
            print(
                f"  [{label:18s}] n={r['n_events']:5d} units={r['n_units']:3d} | "
                f"ORACLE rmse={o['rmse_map']:5.2f} logd={o['log_density']:6.3f} | "
                f"CLUSTERLESS rmse={c['rmse_map']:5.2f} logd={c['log_density']:6.3f} | "
                f"gap(rmse)={c['rmse_map'] - o['rmse_map']:+5.2f}"
            )


if __name__ == "__main__":
    main()
