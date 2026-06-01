"""How many components? PCA-k sweep at full 128 contacts on MEArec marks.

Finds the accuracy knee to inform the implementation (target latent dim).
"""

import json
from pathlib import Path

import numpy as np

from research.curse_of_dim.experiment import (
    decode_and_score,
    localization_transform,
    pca_transform,
)
from research.curse_of_dim.physics_sim import (
    simulate_clusterless_from_amplitude_profile,
)

CACHE = Path(__file__).parent / "_cache"
OUT = Path(__file__).parent / "_results_pcak.json"
TRACK = 175.0


def main():
    data = np.load(CACHE / "templates_Neuropixels-128_13x8.npz", allow_pickle=True)
    amplitude = data["amplitude"]
    contact_positions = np.asarray(data["contact_positions"])[:, :2]
    n_units = amplitude.shape[0]
    place_centers = np.linspace(0.05 * TRACK, 0.95 * TRACK, n_units)
    sim = simulate_clusterless_from_amplitude_profile(
        amplitude_profile=amplitude,
        place_centers=place_centers,
        contact_positions=contact_positions,
        track_height=TRACK,
        n_runs=8,
        seed=7,
    )
    res = []
    for k in [2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32]:
        r = decode_and_score(
            sim, transform=pca_transform(k), transform_name=f"pca{k}", decode_stride=4
        )
        res.append({"k": k, "rmse_mean": round(r.rmse_mean, 3)})
        print(f"pca{k:2d} rmse_mean={r.rmse_mean:.2f}")
    # localization reference
    rloc = decode_and_score(
        sim, transform=localization_transform(contact_positions),
        transform_name="loc", decode_stride=4,
    )
    res.append({"k": "loc3", "rmse_mean": round(rloc.rmse_mean, 3)})
    print(f"loc rmse_mean={rloc.rmse_mean:.2f}")
    OUT.write_text(json.dumps(res, indent=2))
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
