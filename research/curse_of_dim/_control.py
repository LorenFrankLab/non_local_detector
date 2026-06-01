"""Controls that pin down the curse mechanism (independent of MEArec).

(1) Prior-only / shuffled-marks: if RMSE 93.21 at n>=8 is the likelihood going
    uninformative, then SHUFFLING the marks (breaking mark<->time link) at n=4
    should also give ~93.21, and at n>=8 shuffling should change nothing.
(2) Bandwidth test (sigma ~ sqrt(D)): does widening waveform_std with dimension
    delay/avoid the collapse? Tests H1a (fixed bandwidth) vs a deeper manifold
    mismatch.
"""

import json
from pathlib import Path

import numpy as np

from research.curse_of_dim.experiment import decode_and_score, identity_transform
from research.curse_of_dim.physics_sim import (
    linear_probe,
    make_neuron_population,
    simulate_physics_clusterless,
)

OUT = Path(__file__).parent / "_results_control.json"
SPAN, TRACK = 200.0, 175.0


def shuffle_transform(seed: int):
    def _t(X, train_mask):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(X.shape[0])
        return X[perm].astype(np.float64), int(X.shape[1])

    return _t


def make_sim(nc):
    neurons = make_neuron_population(
        20, track_height=TRACK, probe_span_um=SPAN, rng=np.random.default_rng(42)
    )
    probe = linear_probe(nc, span_um=SPAN)
    return simulate_physics_clusterless(
        probe=probe, neurons=neurons, track_height=TRACK, n_runs=8, seed=7
    )


def main():
    res = {"prior_only": [], "bandwidth": []}

    # (1) prior-only / shuffle control
    for nc in (4, 32):
        sim = make_sim(nc)
        raw = decode_and_score(
            sim, transform=identity_transform, transform_name="raw", decode_stride=4
        )
        shuf = decode_and_score(
            sim,
            transform=shuffle_transform(0),
            transform_name="shuffled",
            decode_stride=4,
        )
        res["prior_only"].append(
            {
                "n_contacts": nc,
                "raw_rmse_mean": round(raw.rmse_mean, 3),
                "shuffled_rmse_mean": round(shuf.rmse_mean, 3),
            }
        )
        print(f"[prior] nc={nc} raw={raw.rmse_mean:.2f} shuffled={shuf.rmse_mean:.2f}")

    # (2) bandwidth sweep at n=32
    sim32 = make_sim(32)
    for wf in (24.0, 24.0 * np.sqrt(2), 68.0, 136.0, 200.0, 400.0):
        r = decode_and_score(
            sim32,
            transform=identity_transform,
            transform_name="raw",
            waveform_std=float(wf),
            decode_stride=4,
        )
        res["bandwidth"].append(
            {"waveform_std": round(float(wf), 2), "rmse_mean": round(r.rmse_mean, 3)}
        )
        print(f"[bw] n=32 waveform_std={wf:6.1f} rmse_mean={r.rmse_mean:.2f}")

    OUT.write_text(json.dumps(res, indent=2))
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
