"""End-to-end decode validation + posterior-schema probe.

Runs a small physics sim through ClusterlessDecoder.fit/predict and writes the
result Dataset's structure (data_vars, coords, dims) plus a decode-RMSE to JSON.
Self-documents the predict() output schema so the sweep harness can extract the
decoded position correctly.
"""

import json
import time as _time
from pathlib import Path

import numpy as np

from non_local_detector.models.decoder import ClusterlessDecoder
from research.curse_of_dim.physics_sim import (
    linear_probe,
    make_neuron_population,
    simulate_physics_clusterless,
)

OUT = Path("/tmp/validate_decode.json")


def main() -> None:
    info: dict = {}
    try:
        rng = np.random.default_rng(0)
        SPAN = 200.0
        probe = linear_probe(8, span_um=SPAN)
        neurons = make_neuron_population(
            15, track_height=175.0, probe_span_um=SPAN, rng=rng
        )
        sim = simulate_physics_clusterless(
            probe=probe, neurons=neurons, n_runs=3, seed=1
        )
        pt = sim.position_time
        pos = sim.position
        st = sim.spike_times[0]
        X = sim.spike_waveform_features[0]
        info["n_spikes"] = int(st.size)
        info["mark_dim"] = int(X.shape[1])

        train_frac = 0.6
        t_split = pt[int(train_frac * pt.size)]
        is_training = pt < t_split

        dec = ClusterlessDecoder(
            clusterless_algorithm="clusterless_kde",
            clusterless_algorithm_params={
                "waveform_std": 24.0,
                "position_std": 6.0,
                "block_size": 10000,
            },
            sampling_frequency=1000.0,
        )
        dec.fit(pt, pos, [st], [X], is_training=is_training)

        test_mask = ~is_training
        test_time = pt[test_mask]
        # subsample decode bins to keep it quick
        stride = max(1, test_time.size // 2000)
        test_time = test_time[::stride]

        t0 = _time.perf_counter()
        res = dec.predict([st], [X], time=test_time)
        info["predict_seconds"] = _time.perf_counter() - t0

        info["data_vars"] = list(map(str, res.data_vars))
        info["coords"] = {k: list(np.shape(v)) for k, v in res.coords.items()}
        info["dims"] = {k: int(v) for k, v in res.dims.items()}

        # Try to extract decoded position from acausal_posterior.
        post_name = (
            "acausal_posterior"
            if "acausal_posterior" in res.data_vars
            else list(res.data_vars)[0]
        )
        post = res[post_name]
        info["posterior_var"] = post_name
        info["posterior_dims"] = list(map(str, post.dims))

        # posterior is over `state_bins`; the aligned `position` coord gives each
        # bin's track location. Collapse any explicit state dim first.
        da = post
        if "state" in da.dims:
            da = da.sum("state")
        bins = np.asarray(res["position"].values, dtype=float)  # (n_bins,)
        P = np.asarray(da.values, dtype=float)  # (time, n_bins)
        P = P / P.sum(axis=1, keepdims=True)
        decoded_mean = P @ bins
        decoded_map = bins[np.argmax(P, axis=1)]
        true_pos = np.interp(test_time, pt, pos[:, 0])
        info["rmse_mean"] = float(np.sqrt(np.mean((decoded_mean - true_pos) ** 2)))
        info["rmse_map"] = float(np.sqrt(np.mean((decoded_map - true_pos) ** 2)))
        info["true_pos_range"] = [float(true_pos.min()), float(true_pos.max())]
        info["n_position_bins"] = int(bins.size)
        info["status"] = "OK"
    except Exception as e:  # noqa: BLE001
        import traceback

        info["status"] = "FAIL"
        info["error"] = repr(e)
        info["traceback"] = traceback.format_exc()
    OUT.write_text(json.dumps(info, indent=2, default=str))
    print(info.get("status"), info.get("rmse_map"), info.get("error"))


if __name__ == "__main__":
    main()
