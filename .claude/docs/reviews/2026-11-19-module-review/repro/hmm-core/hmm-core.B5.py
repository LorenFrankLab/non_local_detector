# hmm-core.B5 -- the filtered row at an impossible (all -inf) bin is not
# normalized when the transition loses mass.
#
# Claim: at a zero-normalizer step _condition_on_primal returns the predicted
# vector unchanged (core.py:129), and predictions are never renormalized
# (core.py:1165), so when a transition row sums below 1 (accepted by the drivers;
# the detectors build such rows for bins nothing can leave) the causal posterior
# row at that step sums below 1 while the acausal row sums to 1.
#
# Run from the repository root: uv run python <this file>
#
# Observed (main at 23369aa3, float32):
#   core.filter([.5,.5], [[.5,.5],[0,0]], [[0,0],[-inf,-inf]]):
#     causal_posterior = [[0.5, 0.5], [0.25, 0.25]]  -> row sums [1.0, 0.5]
#     predicted        = [[0.5, 0.5], [0.25, 0.25]]  (the fallback row equals it)
#   core.chunked_filter_smoother, same inputs, one discrete state per bin:
#     causal_state_probabilities[1]  sums to 0.5
#     acausal_state_probabilities[1] sums to 1.0
#   three rows (finite, all -inf, finite), 3 bins, transition with one zero row:
#     causal row sums [1.0, 0.5568, 1.0] (float64 NumPy recursion with the same
#     fallback: 0.556765; package vs that reference max abs difference 3.0e-8).
#     The float64 recursion with the fallback row normalized gives row sums
#     [1.0, 1.0, 1.0], identical rows 0 and 2 (difference 1.4e-17) and smoothed
#     rows that match the package's (max abs difference 6.7e-8), so only the
#     fallback row itself is affected: by the factor 0.5568, the mass kept.
#   control, row-stochastic transition: fallback row sums to 1.0.
#   control, missing bin (zeros) instead of -inf with the lossy transition: 1.0.
import numpy as np

from non_local_detector import core

edges2 = np.arange(3) * 0.002


def unused(*, time_edges, is_missing=None):  # noqa: ARG001
    raise AssertionError("not called when log_likelihoods is given")


initial = np.array([0.5, 0.5], dtype=np.float32)
lossy = np.array([[0.5, 0.5], [0.0, 0.0]], dtype=np.float32)
ll = np.array([[0.0, 0.0], [-np.inf, -np.inf]], dtype=np.float32)

(_, _), (filtered, predicted) = core.filter(initial, lossy, ll)
print("core.filter causal_posterior:", np.asarray(filtered).tolist())
print("core.filter predicted:       ", np.asarray(predicted).tolist())
print("causal row sums:", np.asarray(filtered).sum(axis=1).tolist())

result = core.chunked_filter_smoother(
    edges2, np.array([0, 1]), initial, lossy, unused, (), log_likelihoods=ll
)
print(
    "driver causal_state_probabilities[1] sum:",
    float(result.causal_state_probabilities[1].sum()),
    "| acausal_state_probabilities[1] sum:",
    float(result.acausal_state_probabilities[1].sum()),
)

# Three rows, three bins: does the unnormalized row change anything else?
initial3 = np.array([0.2, 0.3, 0.5], dtype=np.float32)
lossy3 = np.array([[0.6, 0.3, 0.1], [0.0, 0.0, 0.0], [0.2, 0.2, 0.6]], dtype=np.float32)
ll3 = np.array([[-1.0, 0.0, -0.5], [-np.inf] * 3, [0.0, -2.0, -1.0]], dtype=np.float32)
edges3 = np.arange(4) * 0.002
result3 = core.chunked_filter_smoother(
    edges3, np.arange(3), initial3, lossy3, unused, (), log_likelihoods=ll3
)
causal3 = np.asarray(result3.causal_posterior)
acausal3 = np.asarray(result3.acausal_posterior)
print("3-row causal row sums:", np.round(causal3.sum(axis=1), 6).tolist())
print("3-row acausal row sums:", np.round(acausal3.sum(axis=1), 6).tolist())


def reference(initial, transition, log_likelihood, *, normalize_fallback):
    """Float64 forward-backward with the documented fallback at a zero normalizer."""
    initial, transition = initial.astype(np.float64), transition.astype(np.float64)
    n_time = len(log_likelihood)
    predicted, filtered, rows_predicted = initial, [], []
    for t in range(n_time):
        rows_predicted.append(predicted)
        joint = predicted * np.exp(log_likelihood[t].astype(np.float64))
        if joint.sum() == 0:
            row = predicted / predicted.sum() if normalize_fallback else predicted
        else:
            row = joint / joint.sum()
        filtered.append(row)
        predicted = row @ transition
    smoothed = [None] * n_time
    smoothed[-1] = filtered[-1] / filtered[-1].sum()
    for t in range(n_time - 2, -1, -1):
        next_predicted = filtered[t] @ transition
        ratio = np.divide(
            smoothed[t + 1], next_predicted, out=np.zeros(3), where=next_predicted > 0
        )
        row = filtered[t] * (transition @ ratio)
        smoothed[t] = row / row.sum()
    return np.array(filtered), np.array(smoothed)


as_is_filtered, as_is_smoothed = reference(initial3, lossy3, ll3, normalize_fallback=False)
norm_filtered, norm_smoothed = reference(initial3, lossy3, ll3, normalize_fallback=True)
print("float64 reference, fallback as is, causal row sums:", as_is_filtered.sum(axis=1).tolist())
print("float64 reference, fallback normalized, causal row sums:", norm_filtered.sum(axis=1).tolist())
print(
    "package vs as-is reference, max abs causal difference:",
    float(np.abs(causal3 - as_is_filtered).max()),
)
print(
    "rows 0 and 2 of causal, normalized vs as-is reference, max abs difference:",
    float(np.abs(norm_filtered[[0, 2]] - as_is_filtered[[0, 2]]).max()),
)
print(
    "package acausal vs normalized-fallback reference, max abs difference:",
    float(np.abs(acausal3 - norm_smoothed).max()),
)

# Controls.
stochastic = np.array([[0.5, 0.5], [0.3, 0.7]], dtype=np.float32)
(_, _), (filtered_ok, _) = core.filter(initial, stochastic, ll)
print("control, row-stochastic transition, fallback row sum:", float(filtered_ok[1].sum()))
missing = core.chunked_filter_smoother(
    edges2,
    np.array([0, 1]),
    initial,
    lossy,
    unused,
    (),
    is_missing=np.array([False, True]),
    log_likelihoods=ll,
)
print(
    "control, lossy transition with the bin marked missing, causal row sum:",
    float(missing.causal_state_probabilities[1].sum()),
)
