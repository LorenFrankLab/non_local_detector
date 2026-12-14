# hmm-core.B2 -- the DataError for NaN / +inf log likelihoods reports how many
# time steps were affected but not which ones.
#
# Claim: _accumulate_chunk_degeneracy (core.py:340-341) keeps global indices for
# all -inf rows but reduces the NaN mask to a count, so the DataError raised at
# core.py:479-491 (and the checkpointed twin, checkpointed_inference.py:987)
# names no time bin and carries none on the exception.
#
# Run from the repository root: uv run python <this file>
#
# Observed (main at 23369aa3):
#   chunked_filter_smoother, NaN at rows 7 and 11 of 20:
#     message: "HMM filtering encountered 2/20 time step(s) with NaN or +inf
#               log-likelihoods"
#     no "7" or "11" in str(error); the exception has no public data
#     attribute at all (the script prints "attributes: {}"), so no indices.
#   checkpointed_forward_backward (chunk_size=5), same input: same message.
#   For comparison the all -inf rows of the same pass ARE located:
#     result.degenerate_indices -> [3] for an all -inf row 3.
#   SortedSpikesDecoder.predict (dense) with a replaced likelihood that is NaN
#     in decode bins 7 and 11 of 200: DataError "HMM filtering encountered 2/200
#     time step(s) with NaN or +inf log-likelihoods"; no bin index.
import jax.numpy as jnp
import numpy as np

from non_local_detector import core
from non_local_detector.checkpointed_inference import checkpointed_forward_backward
from non_local_detector.exceptions import DataError

n_time, n_bins = 20, 3
edges = np.arange(n_time + 1) * 0.002
state_ind = np.zeros(n_bins, dtype=int)
initial = np.full(n_bins, 1 / n_bins)
transition = np.full((n_bins, n_bins), 1 / n_bins)
log_likelihoods = np.zeros((n_time, n_bins), dtype=np.float32)
log_likelihoods[7, 1] = np.nan
log_likelihoods[11, 0] = np.nan


@core.row_slice_aware
def callback(*, time_edges, is_missing=None, row_slice=None):  # noqa: ARG001
    rows = slice(None) if row_slice is None else row_slice
    return jnp.asarray(log_likelihoods[rows])


def describe(label, error):
    text = str(error)
    public = {
        name: getattr(error, name)
        for name in dir(error)
        if not name.startswith("_") and not callable(getattr(error, name))
    }
    print(f"{label}: {type(error).__name__}")
    print("  text:", text.replace("\n", " | "))
    print("  attributes:", {k: v for k, v in public.items() if k != "args"})
    print("  names row 7:", " 7" in text or "[7" in text, "| names row 11:", "11" in text)


try:
    core.chunked_filter_smoother(
        edges, state_ind, initial, transition, callback, (), log_likelihoods=log_likelihoods
    )
except DataError as error:
    describe("chunked_filter_smoother", error)

try:
    checkpointed_forward_backward(
        edges,
        initial,
        callback,
        transition_matrix=transition,
        state_ind=state_ind,
        chunk_size=5,
    )
except DataError as error:
    describe("checkpointed_forward_backward", error)

# The all -inf rows of the same pass are located.
finite = np.zeros((n_time, n_bins), dtype=np.float32)
finite[3] = -np.inf
result = core.chunked_filter_smoother(
    edges, state_ind, initial, transition, callback, (), log_likelihoods=finite
)
print("degenerate_indices for an all -inf row 3:", result.degenerate_indices.tolist())

# Detector path: a replaced likelihood with NaN in decode bins 7 and 11 of 200.
from non_local_detector import SortedSpikesDecoder  # noqa: E402

rng = np.random.default_rng(0)
position_time = np.arange(2000) / 500.0
position = 50 + 40 * np.sin(2 * np.pi * position_time / 2.0)
spike_times = [np.sort(rng.uniform(0, position_time[-1], 300)) for _ in range(3)]


class NaNLikelihood(SortedSpikesDecoder):
    def compute_log_likelihood(self, *args, time_edges, is_missing=None, **kwargs):  # noqa: ARG002
        n_state_bins = int(self.state_space_.is_track_interior.sum())
        values = np.zeros((len(time_edges) - 1, n_state_bins), dtype=np.float32)
        values[[7, 11], 0] = np.nan
        return jnp.asarray(values)


detector = NaNLikelihood()
detector.fit(position_time, position, spike_times)
try:
    detector.predict(
        spike_times,
        time_edges=np.linspace(0.0, 0.4, 201),
        position=position,
        position_time=position_time,
    )
    print("detector predict: no error")
except DataError as error:
    describe("SortedSpikesDecoder.predict (dense)", error)
