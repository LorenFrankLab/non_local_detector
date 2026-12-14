"""Item 1: is the prediction-scoped factor cache released when predict returns?"""

import gc
import sys

import jax
import numpy as np

sys.path.insert(0, "/private/tmp/claude-501/s/733994116693/scratchpad")
import perfb_common as pc  # noqa: E402

from non_local_detector import NonLocalClusterlessDetector  # noqa: E402
from non_local_detector.environment import Environment  # noqa: E402
from non_local_detector.likelihoods import clusterless_kde as new  # noqa: E402

cfg = dict(n_electrodes=4, n_enc=8192, n_dims=1, extent=256.0, bin_size=1.0,
           dec_rate_hz=20.0, dec_seconds=8.0)
data = pc.clusterless_data(**cfg)
det = NonLocalClusterlessDetector(
    environments=Environment(place_bin_size=1.0, position_range=((0.0, 256.0),),
                             infer_track_interior=False),
    clusterless_algorithm_params={"disable_progress_bar": True},
).fit(data["position_time"], data["position"], data["enc_times"], data["enc_marks"])


def live_mib():
    gc.collect()
    return sum(a.nbytes for a in jax.live_arrays()) / 2**20


for budget in (0, 4 * 1024**3):
    new._POSITION_FACTOR_CACHE_BYTES = budget
    before = live_mib()
    for inference_mode, kwargs in (("dense", {"n_chunks": 16}),
                                   ("checkpointed", {"chunk_size": 256, "output_mode": "compact"})):
        result = det.predict(
            data["dec_times"], data["dec_marks"], time_edges=data["time_edges"],
            position=data["dec_position"], position_time=data["dec_position_time"],
            inference_mode=inference_mode, **kwargs)
        posterior = result
        del result
        print(f"budget {budget} {inference_mode}: live device arrays before "
              f"{before:.1f} MiB, after predict {live_mib():.1f} MiB", flush=True)
