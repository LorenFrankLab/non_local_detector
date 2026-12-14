"""Check: the device position-free responsibilities kernel compiles once per
distinct electrode spike count (block = n_spikes when n_spikes < 8192)."""

import time

import numpy as np

import non_local_detector.likelihoods.clusterless_probe_mixture as pm

rng = np.random.default_rng(0)
n_ch = 4
mix = None
fn = pm._position_free_responsibilities_block
for n in [301, 517, 733, 1201, 2047]:
    marks = rng.normal(0, 10, (n, n_ch))
    if mix is None:
        mix = pm._initialize_probe_mixture(
            marks,
            np.ones(n),
            contact_positions=None,
            noise_covariance=None,
            neighborhood_radius=None,
            max_local_channels=16,
            covariance_rank=None,
            n_mark_components=4,
            mark_weight_concentration=None,
            mark_reg_covar=1.0,
            mark_fit_max_spikes=20000,
            mark_max_iter=100,
            mark_tol=1e-3,
            mark_random_state=0,
        )
    t0 = time.perf_counter()
    r = pm._position_free_responsibilities_device(mix, marks, 0.0, np.full(n, -5.0))
    dt = time.perf_counter() - t0
    print(f"n_spikes={n}: cache size {fn._cache_size()}, {dt * 1e3:.0f} ms, shape {r.shape}")
