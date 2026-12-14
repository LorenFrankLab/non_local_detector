"""Item 1 extras: compile counts and the streaming (one call per chunk) breakdown.

Usage: python perfb_item1_extras.py MODE
MODE "compiles0" / "compilesBIG": compiles of one 64-row chunked prediction
(fresh process) with the cache off / on, then of a second prediction.
MODE "stream": per-call time of a 64-row request, fresh vs shared preparation.
"""

import logging
import sys
import time
from contextlib import contextmanager

import jax
import numpy as np

sys.path.insert(0, "/private/tmp/claude-501/s/733994116693/scratchpad")
import perfb_common as pc  # noqa: E402

from non_local_detector.likelihoods import clusterless_kde as new  # noqa: E402
from non_local_detector.likelihoods.common import SpikeTimeOrder  # noqa: E402
from non_local_detector.time_edges import _DecodeTimeGrid  # noqa: E402


@contextmanager
def count_compiles():
    compiled = []

    class _Handler(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            if message.startswith("Compiling "):
                compiled.append(message.split(" with ")[0])

    handler = _Handler()
    logger = logging.getLogger("jax")
    logger.addHandler(handler)
    try:
        with jax.log_compiles(True):
            yield compiled
    finally:
        logger.removeHandler(handler)


mode = sys.argv[1]
cfg = dict(n_electrodes=32, n_enc=20_000, n_dims=1, extent=200.0, bin_size=1.0,
           dec_rate_hz=30.0, dec_seconds=4.0)
data = pc.clusterless_data(**cfg)
env = data["environment"]
model = new.fit_clusterless_kde_encoding_model(
    data["position_time"], data["position"], data["enc_times"], data["enc_marks"],
    env, disable_progress_bar=True,
)
model = {**model, "mark_reference": [None] * len(data["enc_times"])}
edges = data["time_edges"]
n_rows = edges.size - 1


def chunked(order, rows=64, limit=None):
    grid = _DecodeTimeGrid(edges)
    out = []
    for s in pc.row_chunks(n_rows, rows)[:limit]:
        out.append(np.asarray(new.predict_clusterless_kde_log_likelihood(
            None, None, data["dec_times"], data["dec_marks"], **model,
            time_edges=edges, row_slice=s, _spike_time_order=order, _time_grid=grid)))
    return out


if mode.startswith("compiles"):
    new._POSITION_FACTOR_CACHE_BYTES = 0 if mode == "compiles0" else 4 * 1024**3
    for label in ("first prediction", "second prediction"):
        t0 = time.perf_counter()
        with count_compiles() as compiled:
            chunked(SpikeTimeOrder())
        print(f"{mode} {label}: {len(compiled)} compiles in "
              f"{time.perf_counter() - t0:.2f} s", flush=True)
        names = sorted(set(compiled))
        print("   ", [n.replace("Compiling ", "") for n in names], flush=True)
elif mode == "stream":
    # One 64-row request per call, as real-time decoding issues it.
    def one_call(order, start, budget):
        new._POSITION_FACTOR_CACHE_BYTES = budget
        s = slice(start, start + 64)
        return np.asarray(new.predict_clusterless_kde_log_likelihood(
            None, None, data["dec_times"], data["dec_marks"], **model,
            time_edges=edges, row_slice=s, _spike_time_order=order))

    shared_tiles_only = SpikeTimeOrder()
    shared_all = SpikeTimeOrder()
    for order, budget in ((SpikeTimeOrder(), 0), (shared_tiles_only, 0),
                          (shared_all, 4 * 1024**3)):
        one_call(order, 0, budget)
    starts = list(range(64, n_rows - 64, 64))
    funcs = {
        "fresh preparation per call (current streaming)": lambda: [
            one_call(SpikeTimeOrder(), s, 0) for s in starts],
        "encoding tiles kept, factors per call": lambda: [
            one_call(shared_tiles_only, s, 0) for s in starts],
        "tiles and position factors kept": lambda: [
            one_call(shared_all, s, 4 * 1024**3) for s in starts],
    }
    times = pc.interleave(funcs, 5, label=f"{len(starts)} calls")
    for k, v in times.items():
        print(f"  {k}: {1e3 * np.median(v) / len(starts):.1f} ms per call")
