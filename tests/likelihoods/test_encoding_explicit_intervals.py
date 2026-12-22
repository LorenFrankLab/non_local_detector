"""Every backend recovers the declared rate when tracking is NaN outside the
declared segment.

The ``EncodingSupport`` cases are in ``tests/test_encoding_time.py``.
"""

import numpy as np

from tests.conftest import (
    FLOAT32_RELATIVE,
    FLOAT64_ROUNDING,
    approx,
    tiny_fixture_warnings,
)

# The fitted mean rate, 4 / 3.25 in float32: measured 3.7e-8 relative. Main's
# bound.
MEAN_RATE_RTOL = 1e-7

pytestmark = tiny_fixture_warnings


def test_all_backends_recover_declared_rate_with_nan_outside_segment():
    from non_local_detector.environment import Environment
    from tests.likelihoods.conftest import (
        ALGORITHMS,
        fit_registered_backends,
    )

    time = np.arange(4.0)
    position = np.zeros((4, 1))
    position[-1] = np.nan
    environment = Environment(
        place_bin_size=1, position_range=((-1.5, 1.5),)
    ).fit_place_grid(np.array([[0.0]]), infer_track_interior=False)
    spikes = np.array([0.0, 1.0, 2.0, 2.6])
    data = {
        "position_time": time,
        "position": position,
        "environment": environment,
        "encoding_spike_times": [spikes],
        "encoding_features": [np.zeros((4, 1))],
    }
    params = {
        name: {
            "valid_position_intervals": [[-0.5, 2.75]],
            "disable_progress_bar": True,
        }
        for name in ALGORITHMS
    }
    params["sorted_spikes_glm"]["emission_knot_spacing"] = 1.0
    params["sorted_spikes_mrf"]["penalty"] = 1.0
    params["clusterless_gmm"].update(gmm_components_occupancy=1, gmm_components_joint=1)
    edges = np.array([0.01, 0.012, 0.016])
    center = np.flatnonzero(
        environment.place_bin_centers_[environment.is_track_interior_.ravel(), 0] == 0.0
    )[0]
    for name, predict, model, clusterless in fit_registered_backends(data, params):
        assert model["encoding_exposure_seconds"] == approx(3.25, FLOAT64_ROUNDING), (
            name
        )
        if "mean_rates" in model:
            np.testing.assert_allclose(
                model["mean_rates"], [4 / 3.25], rtol=MEAN_RATE_RTOL, err_msg=name
            )
        args = [time, np.zeros_like(position), [np.array([])]]
        if clusterless:
            args.append([np.empty((0, 1))])
        likelihood = np.asarray(predict(*args, time_edges=edges, **model))
        np.testing.assert_allclose(
            -likelihood[:, center],
            (4 / 3.25) * np.diff(edges),
            **FLOAT32_RELATIVE,
            err_msg=name,
        )
