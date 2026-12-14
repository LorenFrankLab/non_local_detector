"""Direct local-likelihood calls with a NaN stretch in the predict-time position:
which sorted-spikes algorithms return NaN rows and which return finite rows?"""

import warnings

import numpy as np

from non_local_detector import Environment
from non_local_detector.likelihoods import _SORTED_SPIKES_ALGORITHMS
from non_local_detector.time_edges import time_edges_from_centers

time = np.arange(0.0, 9.5 + 1e-9, 1.0 / 50.0)
position = (10.0 * time)[:, None]
rng = np.random.default_rng(0)
spike_times = [np.sort(rng.uniform(0.0, 9.5, 120)) for _ in range(3)]
environment = Environment(place_bin_size=5.0, position_range=((0.0, 100.0),))
environment = environment.fit_place_grid(position)
bad = position.copy()
bad[300:400] = np.nan

for name in ("sorted_spikes_kde", "sorted_spikes_glm", "sorted_spikes_diffusion"):
    record = _SORTED_SPIKES_ALGORITHMS[name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = record.fit(
                time, position, spike_times, environment, disable_progress_bar=True
            )
            out = np.asarray(
                record.predict(
                    time,
                    bad,
                    spike_times,
                    **model,
                    is_local=True,
                    time_edges=time_edges_from_centers(time),
                )
            )
        except Exception as error:  # noqa: BLE001 -- report whatever is raised
            print(name, "RAISED", type(error).__name__, str(error)[:300])
            continue
    print(
        name,
        "shape",
        out.shape,
        "NaN rows in 310:390:",
        int(np.sum(np.isnan(out[310:390, 0]))),
        "of 80; finite elsewhere:",
        bool(np.all(np.isfinite(out[:290]))),
    )
