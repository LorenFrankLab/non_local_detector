# hmm-core.B4 -- checkpointed_forward_backward leaves the result writer's
# temporary directory behind when the row_slice_aware check fails.
#
# Claim: IncrementalResultWriter is constructed at checkpointed_inference.py:839-847
# (its __init__ makes a hidden ".<name>-XXXX" directory beside result_path and
# saves every coordinate array there), _require_row_slice_aware runs at 849-854,
# and the try whose finally calls writer.abort() only starts at line 941.
#
# Run from the repository root: uv run python <this file>
#
# Observed (main at 23369aa3):
#   low-level call, unmarked callback, chunk_size=2, 5 rows, result_path=tmp/out:
#     ValidationError raised; tmp then holds ['.out-XXXXXXXX'] with 7 files
#     (coordinate-is_missing.npy, coordinate-source_row.npy, coordinate-states.npy,
#      coordinate-time.npy, coordinate-time_bin_end.npy, coordinate-time_bin_start.npy,
#      coordinate-time_bin_width.npy); 'out' itself does not exist.
#   three failed attempts leave three hidden directories.
#   control: marked callback that raises inside the forward pass -> parent empty
#     (the try/finally covers that path).
#   detector path: SortedSpikesDecoder with a replaced, unmarked
#     compute_log_likelihood, predict(inference_mode="checkpointed",
#     result_path=..., chunk_size=50) on 200 bins -> ValidationError and one
#     leftover '.result-XXXXXXXX' directory with 8 coordinate files, 9,552 bytes
#     at 200 bins (about 43 bytes per decode bin after the .npy headers: five
#     8-byte time coordinates plus the bool mask, so about 41-43 MB at one
#     million bins).
import tempfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from non_local_detector import core
from non_local_detector.checkpointed_inference import checkpointed_forward_backward
from non_local_detector.exceptions import ValidationError

n_time, n_bins = 5, 3
edges = np.arange(n_time + 1) * 0.002
initial = np.full(n_bins, 1 / n_bins)
transition = np.full((n_bins, n_bins), 1 / n_bins)
state_ind = np.zeros(n_bins, dtype=int)


def unmarked(*, time_edges, is_missing=None):  # noqa: ARG001
    return jnp.zeros((len(time_edges) - 1, n_bins), dtype=jnp.float32)


def listing(folder):
    return sorted(
        (entry.name, sorted(child.name for child in entry.iterdir()) if entry.is_dir() else None)
        for entry in folder.iterdir()
    )


with tempfile.TemporaryDirectory() as tmp_name:
    tmp = Path(tmp_name)
    for attempt in range(3):
        try:
            checkpointed_forward_backward(
                edges,
                initial,
                unmarked,
                transition_matrix=transition,
                state_ind=state_ind,
                chunk_size=2,
                result_path=tmp / "out",
            )
        except ValidationError as error:
            if attempt == 0:
                print("raised:", str(error).splitlines()[0])
    left = listing(tmp)
    print("left in the parent after 3 failed attempts:", len(left), "entries")
    for name, children in left:
        print("  ", name[:5] + "XXXXXXXX", children)
    print("'out' exists:", (tmp / "out").exists())

# Control: a failure inside the forward pass is cleaned up.
with tempfile.TemporaryDirectory() as tmp_name:
    tmp = Path(tmp_name)

    @core.row_slice_aware
    def failing(*, time_edges, is_missing=None, row_slice=None):  # noqa: ARG001
        raise RuntimeError("likelihood failed")

    try:
        checkpointed_forward_backward(
            edges,
            initial,
            failing,
            transition_matrix=transition,
            state_ind=state_ind,
            chunk_size=2,
            result_path=tmp / "out",
        )
    except RuntimeError:
        pass
    print("control (failure inside the pass), parent listing:", listing(tmp))

# Detector path: a replaced, unmarked compute_log_likelihood.
from non_local_detector import SortedSpikesDecoder  # noqa: E402

rng = np.random.default_rng(0)
n_samples = 2000
position_time = np.arange(n_samples) / 500.0
position = 50 + 40 * np.sin(2 * np.pi * position_time / 2.0)
spike_times = [np.sort(rng.uniform(0, position_time[-1], 300)) for _ in range(3)]


class Replaced(SortedSpikesDecoder):
    def compute_log_likelihood(self, *args, time_edges, is_missing=None, **kwargs):  # noqa: ARG002
        n_state_bins = int(self.state_space_.is_track_interior.sum())
        return jnp.zeros((len(time_edges) - 1, n_state_bins), dtype=jnp.float32)


detector = Replaced()
detector.fit(position_time, position, spike_times)
decode_edges = np.linspace(0.0, 0.4, 201)
with tempfile.TemporaryDirectory() as tmp_name:
    tmp = Path(tmp_name)
    try:
        detector.predict(
            spike_times,
            time_edges=decode_edges,
            position=position,
            position_time=position_time,
            inference_mode="checkpointed",
            result_path=tmp / "result",
            chunk_size=50,
        )
        print("detector predict: no error")
    except Exception as error:  # noqa: BLE001
        print("detector predict raised:", type(error).__name__, "-", str(error).splitlines()[0][:90])
    left = listing(tmp)
    total = sum(f.stat().st_size for d in tmp.iterdir() if d.is_dir() for f in d.iterdir())
    print("detector path, left in the parent:", [(n[:8] + "XXXXXXXX", len(c or [])) for n, c in left])
    print("bytes left for 200 decode bins:", total)
