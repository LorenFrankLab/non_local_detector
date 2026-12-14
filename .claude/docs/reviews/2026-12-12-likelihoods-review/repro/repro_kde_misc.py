"""Clusterless KDE edge inputs: zero electrodes (local vs non-local) and
mismatched / 1-D spike feature arrays at fit."""

import warnings

import numpy as np

from non_local_detector import Environment
from non_local_detector.likelihoods import _CLUSTERLESS_ALGORITHMS
from non_local_detector.time_edges import time_edges_from_centers

time = np.arange(0.0, 9.5 + 1e-9, 1.0 / 50.0)
position = (10.0 * time)[:, None]
rng = np.random.default_rng(0)
environment = Environment(place_bin_size=5.0, position_range=((0.0, 100.0),))
environment = environment.fit_place_grid(position)
edges = time_edges_from_centers(time)


def attempt(label, function):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out = function()
        except Exception as error:  # noqa: BLE001 -- report whatever is raised
            print(label, "RAISED", type(error).__name__, str(error)[:160])
            return None
    print(label, "OK", getattr(out, "shape", type(out).__name__))
    return out


kde = _CLUSTERLESS_ALGORITHMS["clusterless_kde"]
model = attempt(
    "kde fit, zero electrodes:",
    lambda: kde.fit(time, position, [], [], environment, disable_progress_bar=True),
)
if model is not None:
    for is_local in (False, True):
        attempt(
            f"kde predict zero electrodes, is_local={is_local}:",
            lambda is_local=is_local: kde.predict(
                time,
                position,
                [],
                [],
                **model,
                mark_reference=[],
                is_local=is_local,
                time_edges=edges,
            ),
        )

times = np.sort(rng.uniform(0.0, 9.5, 120))
for name in ("clusterless_kde", "clusterless_diffusion", "clusterless_gmm"):
    record = _CLUSTERLESS_ALGORITHMS[name]
    extra = (
        {"gmm_components_occupancy": 4, "gmm_components_joint": 4}
        if name == "clusterless_gmm"
        else {}
    )
    attempt(
        f"{name} fit, 1-D features:",
        lambda record=record, extra=extra: record.fit(
            time,
            position,
            [times],
            [rng.normal(size=120)],
            environment,
            disable_progress_bar=True,
            **extra,
        ),
    )
    attempt(
        f"{name} fit, 120 times vs 150 feature rows:",
        lambda record=record, extra=extra: record.fit(
            time,
            position,
            [times],
            [rng.normal(size=(150, 2))],
            environment,
            disable_progress_bar=True,
            **extra,
        ),
    )
