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

import sys

import numpy as np
from phase0_harness import true_position_log_density
from shank_mark_sweep import _posterior_to_position_posterior

from non_local_detector.models.decoder import ClusterlessDecoder, SortedSpikesDecoder

TRAIN_FRAC = 0.6
DECODE_STRIDE = 10
CLUSTERLESS_WAVEFORM_STD = 6.0  # the low-contact KDE optimum (Phase-0 validation)
POSITION_STD = 6.0
BLOCK_SIZE = 10000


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
    clusterless = ClusterlessDecoder(
        clusterless_algorithm="clusterless_kde_log",
        clusterless_algorithm_params={
            "waveform_std": CLUSTERLESS_WAVEFORM_STD,
            "position_std": POSITION_STD,
            "block_size": BLOCK_SIZE,
            "disable_progress_bar": True,
        },
        sampling_frequency=fs,
    )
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


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("pass one or more recording-marks npz (with true_unit)")
    for npz_path in sys.argv[1:]:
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
