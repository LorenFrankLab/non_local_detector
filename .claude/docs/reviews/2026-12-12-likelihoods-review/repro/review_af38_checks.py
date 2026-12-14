"""Small checks for two review candidates (read-only against the package)."""

import warnings

import numpy as np

from non_local_detector.environment import Environment
from non_local_detector.likelihoods import clusterless_mark_glm as mark_glm
from non_local_detector.likelihoods import sorted_spikes_diffusion as ssd

warnings.simplefilter("ignore")

# 1. NaN local position in the sorted diffusion/MRF local lookup.
rng = np.random.default_rng(0)
position = np.linspace(0.0, 100.0, 2001)[:, None]
environment = Environment(place_bin_size=5.0).fit_place_grid(position)
is_interior = environment.is_track_interior_.ravel()
n_bins = is_interior.shape[0]
place_fields = rng.uniform(1.0, 20.0, size=(2, n_bins))
query = np.array([[50.0], [np.nan], [0.0]])
for mode in ("nearest", "linear"):
    rates = np.asarray(
        ssd._local_place_field_rates(
            environment, query, place_fields, is_interior, None, mode
        )
    )
    print(mode, "rates at [50, NaN, 0]:\n", rates)
    print(
        "  NaN row finite:",
        bool(np.all(np.isfinite(rates[1]))),
        "| equals row at coordinate 0:",
        bool(np.allclose(rates[1], rates[2])),
    )

# 2. Component pruning under a global rescaling of the spike weights.
marks = np.concatenate(
    [
        rng.normal(loc=center, scale=5.0, size=(300, 2))
        for center in ([0.0, 0.0], [100.0, 0.0], [0.0, 100.0], [100.0, 100.0])
    ]
)
for scale in (1.0, 0.1, 0.01, 0.001):
    mixture = mark_glm.fit_mark_mixture(
        marks, np.full(len(marks), scale), n_components=8
    )
    print(
        f"weight scale {scale:g}: total weight {scale * len(marks):g}, "
        f"kept components {len(mixture.weights)}, weights "
        f"{np.round(np.sort(mixture.weights)[::-1], 3)}"
    )
