"""models-detectors.B6 -- fit_encoding_model before the environments are fitted.

Claim: the public fit_encoding_model reads self.environments_, which only fit
or initialize_environments set. On a detector that has done neither it
validates the inputs and then fails with a bare AttributeError instead of a
NotFittedError that says what to call first.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-detectors/models-detectors.B6.py

Observed (2026-11-19, main at 23369aa3): see the bottom of this file.
"""

import traceback
import warnings

import numpy as np

import non_local_detector
from non_local_detector import ClusterlessDecoder, Environment, SortedSpikesDecoder
from non_local_detector.exceptions import NotFittedError

print("package:", non_local_detector.__file__)

time = np.arange(1_000) / 500.0
position = (50 + 40 * np.sin(time * 3))[:, None]
rng = np.random.default_rng(0)
spike_times = [np.sort(rng.uniform(0, time[-1], 200)) for _ in range(3)]
features = [rng.normal(size=(200, 2)) for _ in range(3)]

for cls, args in (
    (SortedSpikesDecoder, (time, position, spike_times)),
    (ClusterlessDecoder, (time, position, spike_times, features)),
):
    detector = cls(environments=Environment(place_bin_size=5.0))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            detector.fit_encoding_model(*args)
            print(f"{cls.__name__}.fit_encoding_model on an unfitted detector: ok")
        except Exception as error:  # noqa: BLE001 -- the error type is the result
            frame = traceback.extract_tb(error.__traceback__)[-1]
            print(
                f"{cls.__name__}.fit_encoding_model on an unfitted detector: raises "
                f"{type(error).__name__} (NotFittedError: {isinstance(error, NotFittedError)}): "
                f"{error}\n    raised at {frame.filename.split('/')[-1]}:{frame.lineno} in {frame.name}"
            )
    print("    warnings emitted before the error:", [type(w.message).__name__ for w in caught])

    # The documented order works.
    detector = cls(environments=Environment(place_bin_size=5.0))
    detector.initialize_environments(position)
    try:
        detector.fit_encoding_model(*args)
        print("    after initialize_environments(position): ok")
    except Exception as error:  # noqa: BLE001
        print(f"    after initialize_environments(position): raises {type(error).__name__}: {error}")

# Observed output (2026-11-19, main at 23369aa3, macOS arm64, float32):
#
# SortedSpikesDecoder.fit_encoding_model on an unfitted detector: raises AttributeError (NotFittedError: False): 'SortedSpikesDecoder' object has no attribute 'environments_'
#     raised at base.py:2911 in _get_environment_by_name
#     warnings emitted before the error: []
#     after initialize_environments(position): ok
# ClusterlessDecoder.fit_encoding_model on an unfitted detector: raises AttributeError (NotFittedError: False): 'ClusterlessDecoder' object has no attribute 'environments_'
#     raised at base.py:2911 in _get_environment_by_name
#     warnings emitted before the error: []
#     after initialize_environments(position): ok
#
# A fixed detector raises NotFittedError (which is also an AttributeError) with
# a hint naming fit or initialize_environments.
