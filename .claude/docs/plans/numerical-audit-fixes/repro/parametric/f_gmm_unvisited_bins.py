"""Clusterless GMM ground intensity rate*p_gpi/p_occ at interior bins the animal never visited."""

import numpy as np

from non_local_detector.environment import Environment
from non_local_detector.likelihoods.clusterless_gmm import fit_clusterless_gmm_encoding_model

rng = np.random.default_rng(0)
env = Environment(place_bin_size=2.0, position_range=[(0.0, 200.0)]).fit_place_grid(
    np.linspace(0, 200, 101)[:, None]
)
t = np.arange(0, 600, 0.002)
x = 75 + 75 * np.sin(2 * np.pi * t / 20)  # visits 0..150 only
spike_t, marks = [], []
for c, amp in ((40, 60.0), (120, 90.0)):
    rate = 15 * np.exp(-0.5 * ((x - c) / 10) ** 2) + 0.5
    st = t[rng.random(t.size) < rate * 0.002]
    spike_t.append(st)
    marks.append(amp + rng.normal(0, 5, (st.size, 4)))
order = np.argsort(np.concatenate(spike_t))
st = np.concatenate(spike_t)[order]
mk = np.concatenate(marks)[order]
enc = fit_clusterless_gmm_encoding_model(t, x[:, None], [st], [mk], env, disable_progress_bar=True)
gpi = enc["summed_ground_process_intensity"]
centers = np.asarray(enc["interior_place_bin_centers"])[:, 0]
for c in [10, 40, 120, 148, 152, 160, 170, 180, 190, 199]:
    j = np.argmin(np.abs(centers - c))
    print(f"x={centers[j]:6.1f} ground intensity = {gpi[j]:.4g} Hz")
print("mean rate", enc["mean_rates"])

from non_local_detector.likelihoods.clusterless_gmm import (
    predict_clusterless_gmm_log_likelihood, mark_reference_scale)
from non_local_detector.likelihoods.mark_reference import fit_mark_references
from non_local_detector.time_edges import time_edges_from_centers

refs = fit_mark_references([mk], mark_reference_scale())
dec_t = np.arange(0, 2.0, 0.002)
time_edges = time_edges_from_centers(dec_t)
dec_spikes = np.sort(rng.uniform(0, 2.0, 40))
dec_marks = 60.0 + rng.normal(0, 5, (40, 4))
ll = np.asarray(predict_clusterless_gmm_log_likelihood(
    None, None, [dec_spikes], [dec_marks], environment=env,
    **{k: v for k, v in enc.items() if k not in ("environment",)},
    mark_reference=refs, time_edges=time_edges))
print("non-local LL shape", ll.shape)
for c in [119, 147, 159, 169, 179, 199]:
    j = np.argmin(np.abs(centers - c))
    col = ll[:, j]
    print(f"x={centers[j]:6.1f}: n -inf {np.sum(np.isneginf(col))}, n +inf {np.sum(np.isposinf(col))}, n NaN {np.sum(np.isnan(col))}, min finite {np.nanmin(np.where(np.isfinite(col), col, np.nan)) if np.any(np.isfinite(col)) else None}")
# spike term alone at a bin far out: log_rate + log p_joint - log p_occ
from non_local_detector.likelihoods.clusterless_gmm import _gmm_logp
import jax.numpy as jnp
j = np.argmin(np.abs(centers - 190))
pts = np.concatenate([np.full((5, 1), centers[j]), dec_marks[:5]], axis=1)
print("log p_joint at x=190:", np.asarray(_gmm_logp(enc["joint_models"][0], jnp.asarray(pts))))
print("log p_occ at x=190:", float(enc["log_occupancy"][j]), " log p_gpi:", float(_gmm_logp(enc["gpi_models"][0], jnp.asarray(centers[j:j+1, None]))[0]))
