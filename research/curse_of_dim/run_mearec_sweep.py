"""n_contacts sweep on MEArec BIOPHYSICAL marks (realism arm).

Loads the dense biophysical amplitude profiles (per unit x contact) produced by
mearec_gen_dense.py, assigns each unit a place field, generates place-field
spike trains, and decodes with the basic ClusterlessDecoder while sweeping the
number of contacts (DENSE arm = evenly-spaced subselection of the dense probe).

Treatments: raw marks, PCA-3, and the physics-aware source-localization latent.
"""

import json
import sys
from pathlib import Path

import numpy as np

from research.curse_of_dim.experiment import (
    decode_and_score,
    identity_transform,
    localization_transform,
    pca_transform,
)
from research.curse_of_dim.physics_sim import (
    simulate_clusterless_from_amplitude_profile,
)

CACHE = Path(__file__).parent / "_cache"
OUT = Path(__file__).parent / "_results_mearec_sweep.json"
TRACK = 175.0
N_CONTACTS = [4, 8, 16, 32, 64, 128]


def main(npz_name: str) -> None:
    data = np.load(CACHE / npz_name, allow_pickle=True)
    amplitude = data["amplitude"]  # (n_units, n_dense_contacts)
    contact_positions = np.asarray(data["contact_positions"])[:, :2]
    n_units, n_dense = amplitude.shape
    place_centers = np.linspace(0.05 * TRACK, 0.95 * TRACK, n_units)

    results = []
    for nc in N_CONTACTS:
        if nc > n_dense:
            continue
        sel = np.linspace(0, n_dense - 1, nc).round().astype(int)
        sel = np.unique(sel)
        amp_sub = amplitude[:, sel]
        pos_sub = contact_positions[sel]
        sim = simulate_clusterless_from_amplitude_profile(
            amplitude_profile=amp_sub,
            place_centers=place_centers,
            contact_positions=pos_sub,
            track_height=TRACK,
            n_runs=8,
            seed=7,
        )
        transforms = [
            ("raw", identity_transform),
            ("pca3", pca_transform(3)),
            ("localization", localization_transform(pos_sub)),
        ]
        for tname, t in transforms:
            try:
                r = decode_and_score(
                    sim, transform=t, transform_name=tname, decode_stride=4
                )
                results.append(vars(r))
                print(
                    f"nc={nc:3d} {tname:12s} dims={r.n_out_dims:3d} "
                    f"rmse_mean={r.rmse_mean:6.2f} nspk={r.n_spikes}"
                )
            except Exception as e:  # noqa: BLE001
                import traceback

                results.append(
                    {"n_contacts": nc, "transform": tname, "status": "FAIL",
                     "error": repr(e), "traceback": traceback.format_exc()}
                )
                print(f"nc={nc} {tname} FAIL {e!r}")
    OUT.write_text(json.dumps(results, indent=2, default=str))
    print("WROTE", OUT)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "templates_Neuropixels-128_13x8.npz"
    main(name)
