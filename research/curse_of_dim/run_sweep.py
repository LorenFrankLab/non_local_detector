"""Physics-sim n_contacts sweep (idealized control) — curse-of-dimensionality.

DENSE arm: a fixed-span linear probe sampled by an increasing number of contacts
(coverage fixed, sampling denser). The neuron population, trajectory, and spike
times are held FIXED across n_contacts; only the mark dimensionality changes.

For each n_contacts we score the basic ClusterlessDecoder with three feature
treatments: raw marks, PCA-3, and ZCA-whitening. Results -> JSON.
"""

import json
from pathlib import Path

import numpy as np

from research.curse_of_dim.experiment import (
    decode_and_score,
    identity_transform,
    pca_transform,
    whiten_transform,
)
from research.curse_of_dim.physics_sim import (
    linear_probe,
    make_neuron_population,
    simulate_physics_clusterless,
)

OUT = Path(__file__).parent / "_results_physics_sweep.json"

SPAN = 200.0
TRACK = 175.0
N_NEURONS = 20
N_RUNS = 8
N_CONTACTS = [4, 8, 16, 32, 64]
DECODE_STRIDE = 4  # subsample decode bins to keep runtime sane


def main() -> None:
    results = []
    transforms = [
        ("identity", identity_transform),
        ("pca3", pca_transform(3)),
        ("whiten", whiten_transform()),
    ]
    for nc in N_CONTACTS:
        # Population is independent of n_contacts (fixed rng + fixed span).
        neurons = make_neuron_population(
            N_NEURONS,
            track_height=TRACK,
            probe_span_um=SPAN,
            rng=np.random.default_rng(42),
        )
        probe = linear_probe(nc, span_um=SPAN)
        sim = simulate_physics_clusterless(
            probe=probe, neurons=neurons, track_height=TRACK, n_runs=N_RUNS, seed=7
        )
        for tname, t in transforms:
            try:
                r = decode_and_score(
                    sim,
                    transform=t,
                    transform_name=tname,
                    decode_stride=DECODE_STRIDE,
                )
                results.append(vars(r))
                print(
                    f"nc={nc:3d} {tname:8s} dims={r.n_out_dims:3d} "
                    f"rmse_mean={r.rmse_mean:6.2f} rmse_map={r.rmse_map:6.2f} "
                    f"predict={r.predict_seconds:5.2f}s nspk={r.n_spikes}"
                )
            except Exception as e:  # noqa: BLE001
                import traceback

                results.append(
                    {
                        "n_contacts": nc,
                        "transform": tname,
                        "status": "FAIL",
                        "error": repr(e),
                        "traceback": traceback.format_exc(),
                    }
                )
                print(f"nc={nc} {tname} FAIL {e!r}")
    OUT.write_text(json.dumps(results, indent=2, default=str))
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
