"""Independent float64 reference for one EM iteration vs the package.

Fits a NonLocalSortedSpikesDetector, then compares:
- marginal log likelihood of the first E-step,
- the discrete-transition M-step,
- the initial-condition M-step,
- posterior normalisation,
against a NumPy forward-backward over the full dense transition.
"""

import sys

import numpy as np
from scipy.special import logsumexp

from non_local_detector import (
    Environment,
    NonLocalSortedSpikesDetector,
    time_edges_from_centers,
)

rep = sys.argv[1] if len(sys.argv) > 1 else "dense"
missing = len(sys.argv) > 2 and sys.argv[2] == "missing"

rng = np.random.default_rng(0)
fs = 100.0
n = 1500
t = np.arange(n) / fs
pos = 50 + 40 * np.sin(2 * np.pi * t / 6.0)
centers = np.linspace(10, 90, 6)
spike_times = []
for c in centers:
    rate = 2 + 30 * np.exp(-((pos - c) ** 2) / (2 * 8**2))
    k = rng.poisson(rate / fs)
    st = np.repeat(t, k) + rng.uniform(-0.5 / fs, 0.5 / fs, k.sum())
    spike_times.append(np.sort(st))
# a replay-like burst of random spikes
edges = time_edges_from_centers(t)
is_missing = None
if missing:
    is_missing = np.zeros(n, bool)
    is_missing[300:340] = True
    is_missing[0:3] = True


def make():
    return NonLocalSortedSpikesDetector(
        environments=Environment(place_bin_size=5.0, position_range=((0, 100),)),
        infer_track_interior=False,
        sampling_frequency=fs,
        sorted_spikes_algorithm_params={"disable_progress_bar": True},
        discrete_transition_stickiness=np.zeros(4),
        discrete_transition_concentration=1.0,
        frozen_discrete_transition_rows=None,
    )


kw = dict(
    position_time=t,
    position=pos,
    spike_times=spike_times,
    time_edges=edges,
)
det = make()
det.fit(t, pos, spike_times)
A0 = np.array(det.discrete_state_transitions_)
ic0 = np.array(det.initial_conditions_)
interior = det.state_space_.is_track_interior
C = np.asarray(det.state_space_.continuous_transitions)[np.ix_(interior, interior)]
sind = det.state_space_.interior_state_ind
LL = np.asarray(
    det.compute_log_likelihood(t, pos, spike_times, time_edges=edges), dtype=np.float64
)
if is_missing is not None:
    LL[is_missing] = 0.0
print("LL shape", LL.shape, "n interior bins", interior.sum())


def fb(LL, A, ic):
    T = C * A[np.ix_(sind, sind)]
    print("row sums of full T: min %.12f max %.12f" % (T.sum(1).min(), T.sum(1).max()))
    nt, nb = LL.shape
    filt = np.zeros((nt, nb))
    pred = np.zeros((nt, nb))
    p = ic[interior].astype(float)
    mll = 0.0
    for k in range(nt):
        pred[k] = p
        m = LL[k].max()
        u = p * np.exp(LL[k] - m)
        s = u.sum()
        mll += np.log(s) + m
        filt[k] = u / s
        p = filt[k] @ T
    smooth = np.zeros_like(filt)
    smooth[-1] = filt[-1]
    counts = np.zeros((A.shape[0],) * 2)
    agg = np.eye(A.shape[0])[sind]
    for k in range(nt - 2, -1, -1):
        ratio = np.divide(smooth[k + 1], pred[k + 1], out=np.zeros(nb), where=pred[k + 1] > 0)
        smooth[k] = filt[k] * (T @ ratio)
        xi = filt[k][:, None] * T * ratio[None, :]
        counts += agg.T @ xi @ agg
    return mll, filt, smooth, counts


mll, filt, smooth, counts = fb(LL, A0, ic0)
A1 = counts / counts.sum(1, keepdims=True)
ic1 = np.zeros_like(ic0)
ic1[interior] = smooth[0]

det2 = make()
res = det2.estimate_parameters(
    **kw,
    max_iter=1,
    transition_representation=rep,
    is_missing=is_missing,
    return_outputs="all",
)
print("rep", res.attrs.get("em_transition_representation"))
print("package marginal LLs", res.attrs["marginal_log_likelihoods"])
print("reference first-E-step mll", mll)
print("max |A1 pkg - ref|", np.abs(np.asarray(det2.discrete_state_transitions_) - A1).max())
print("A1 ref\n", np.round(A1, 6))
print("A1 pkg\n", np.round(np.asarray(det2.discrete_state_transitions_), 6))
print("max |ic pkg - ref|", np.abs(np.asarray(det2.initial_conditions_) - ic1).max())
# Final E-step with A1/ic1
mll2, filt2, smooth2, _ = fb(LL, A1, ic1)
print("reference second mll", mll2, "pkg", res.attrs["marginal_log_likelihoods"][-1])
post = res.acausal_posterior.values
print("posterior sums", post.reshape(post.shape[0], -1).sum(1).min(), post.reshape(post.shape[0], -1).sum(1).max())
pkg_smooth = res.acausal_posterior.values.reshape(n, -1)
# convert reference to full state bins (interior all True here)
print("max |acausal pkg - ref|", np.abs(np.nan_to_num(pkg_smooth) - smooth2).max())
print("max |causal pkg - ref|", np.abs(np.nan_to_num(res.causal_posterior.values.reshape(n, -1)) - filt2).max())
sp = res.acausal_state_probabilities.values
print("state probs sum", sp.sum(1).min(), sp.sum(1).max())
