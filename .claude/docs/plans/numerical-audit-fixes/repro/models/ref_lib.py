"""Shared independent float64 forward-backward for checking detectors."""

import numpy as np


def full_model(det):
    ss = det.state_space_
    interior = ss.is_track_interior
    C = np.asarray(ss.continuous_transitions)[np.ix_(interior, interior)]
    sind = ss.interior_state_ind
    return interior, C, sind


def fb(LL, C, A, ic_interior, sind, verbose=True):
    """Float64 forward-backward over the dense joint transition.

    A is (n_states, n_states) or (n_time, n_states, n_states) where A[t]
    maps row t to t+1.
    """
    nt, nb = LL.shape
    stationary = A.ndim == 2
    if stationary:
        T0 = C * A[np.ix_(sind, sind)]
        if verbose:
            rs = T0.sum(1)
            print("  joint T row sums min %.10f max %.10f" % (rs.min(), rs.max()))
    filt = np.zeros((nt, nb))
    pred = np.zeros((nt, nb))
    p = np.asarray(ic_interior, float)
    mll = 0.0
    for k in range(nt):
        pred[k] = p
        m = LL[k].max()
        u = p * np.exp(LL[k] - m)
        s = u.sum()
        mll += np.log(s) + m
        filt[k] = u / s
        T = T0 if stationary else C * A[k][np.ix_(sind, sind)]
        p = filt[k] @ T
    smooth = np.zeros_like(filt)
    smooth[-1] = filt[-1]
    n_states = int(sind.max()) + 1
    agg = np.eye(n_states)[sind]
    counts = np.zeros((n_states, n_states))
    resp = np.zeros((nt - 1, n_states, n_states))
    for k in range(nt - 2, -1, -1):
        T = T0 if stationary else C * A[k][np.ix_(sind, sind)]
        ratio = np.divide(
            smooth[k + 1], pred[k + 1], out=np.zeros(nb), where=pred[k + 1] > 0
        )
        smooth[k] = filt[k] * (T @ ratio)
        smooth[k] /= smooth[k].sum()
        xi = filt[k][:, None] * T * ratio[None, :]
        resp[k] = agg.T @ xi @ agg
        counts += resp[k]
    return dict(mll=mll, filt=filt, pred=pred, smooth=smooth, counts=counts, resp=resp, agg=agg)
