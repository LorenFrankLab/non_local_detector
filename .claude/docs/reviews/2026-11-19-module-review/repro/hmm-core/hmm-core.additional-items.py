# hmm-core, additional one-line items -- three spot checks (not full findings).
#
# 1. core.py:2912 -- n_chunks of 0 or a negative number reaches np.array_split.
# 2. core.py:1821 -- row_slice_aware on a bound method raises a bare
#    AttributeError from setattr.
# 3. core.py:2923 -- the chunked drivers size the state probabilities from
#    max(state_ind) + 1, while the covariate operator takes the number of
#    discrete states from discrete_transition_matrix.shape[-1].
#
# Run from the repository root: uv run python <this file>
#
# Observed (main at 23369aa3):
#   n_chunks 0  -> ValueError "number sections must be larger than 0."
#   n_chunks -1 -> ValueError "number sections must be larger than 0."
#       (NumPy's error, not the ValidationError the n_chunks > n_time case gets)
#   row_slice_aware(bound method) -> AttributeError "'method' object has no
#       attribute 'accepts_row_slice' and no __dict__ for setting"
#   covariate driver with 3 discrete states in D and state_ind = [0, 0, 1]:
#       acausal_state_probabilities.shape == (5, 2); rows sum to 1.0
#       (accepted without error; one column fewer than D has states)
# All three are direct calls into core. No detector builds a discrete state
# without bins; predict(n_chunks=0) was not run through a detector here (no
# check of n_chunks >= 1 was found in src/non_local_detector/models).
import numpy as np

from non_local_detector import core

edges = np.arange(6) * 0.002
initial = np.full(3, 1 / 3)
transition = np.full((3, 3), 1 / 3)
log_likelihoods = np.zeros((5, 3), np.float32)


def unused(*, time_edges, is_missing=None):  # noqa: ARG001
    raise AssertionError("not called when log_likelihoods is given")


for n_chunks in (0, -1):
    try:
        core.chunked_filter_smoother(
            edges,
            np.zeros(3, int),
            initial,
            transition,
            unused,
            (),
            n_chunks=n_chunks,
            log_likelihoods=log_likelihoods,
        )
    except Exception as error:  # noqa: BLE001
        print("n_chunks", n_chunks, "->", type(error).__name__, str(error)[:70])


class Holder:
    def likelihood(self, *, time_edges, is_missing=None, row_slice=None):  # noqa: ARG002
        return None


try:
    core.row_slice_aware(Holder().likelihood)
except Exception as error:  # noqa: BLE001
    print("row_slice_aware(bound method) ->", type(error).__name__, str(error)[:90])

discrete = np.tile(np.full((3, 3), 1 / 3)[None], (5, 1, 1))
continuous = np.full((3, 3), 0.5)
continuous[:, 2] = 1.0  # each row sums to 1 over the bins of each discrete state
result = core.chunked_filter_smoother_covariate_dependent(
    edges,
    np.array([0, 0, 1]),
    initial,
    discrete,
    continuous,
    unused,
    (),
    log_likelihoods=log_likelihoods,
)
print(
    "covariate driver, 3 discrete states in D, state_ind max 1 -> state probabilities shape",
    result.acausal_state_probabilities.shape,
    "| row sums",
    np.round(result.acausal_state_probabilities.sum(axis=1), 4).tolist(),
)
