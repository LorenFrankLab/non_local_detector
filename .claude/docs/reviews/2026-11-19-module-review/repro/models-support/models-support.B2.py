"""models-support.B2 -- NonLocal detectors pickled by a release load without their penalty parameters.

Claim: _PARAMETERS_BEFORE_THEY_EXISTED (models/_persistence.py:113-117) backfills
discrete_transition_prior_weight, frozen_discrete_transition_rows and
local_position_std, but not non_local_position_penalty and non_local_penalty_std,
which NonLocalSortedSpikesDetector / NonLocalClusterlessDetector gained in
b528212b (2026-03-29, after v0.6.9: `git show v0.6.9:src/non_local_detector/
models/non_local_model.py` has neither name). A NonLocal-class pickle from a
release therefore loads, but repr / get_params / clone / set_params and a
refit-then-decode raise AttributeError.

The old pickle is emulated: the state of a current detector without the five
constructor parameters v0.6.9 did not set, restored through __setstate__ as
pickle does. The base class (what Spyglass master builds, and what
tests/compat_data holds for the releases) is the control.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-support/models-support.B2.py

Observed (2026-11-19, main at 23369aa3): see the bottom of this file.
"""

import warnings

import numpy as np
from sklearn.base import clone

import non_local_detector
from non_local_detector import (
    Environment,
    NonLocalSortedSpikesDetector,
    time_edges_from_centers,
)
from non_local_detector.models._persistence import _PARAMETERS_BEFORE_THEY_EXISTED
from non_local_detector.models.base import SortedSpikesDetector
from non_local_detector.simulate.sorted_spikes_simulation import make_simulated_data

print("package:", non_local_detector.__file__)
warnings.simplefilter("ignore")
print("backfilled parameters:", sorted(_PARAMETERS_BEFORE_THEY_EXISTED))

ADDED_SINCE_V069 = (
    "non_local_position_penalty",
    "non_local_penalty_std",
    "discrete_transition_prior_weight",
    "frozen_discrete_transition_rows",
    "local_position_std",
)

_, position, spike_times, time, _, fs, _, _ = make_simulated_data(n_neurons=8, seed=0)
n = 3_000
time, position = time[:n], np.asarray(position)[:n, None]
spike_times = [st[st <= time[-1]] for st in spike_times]
edges = time_edges_from_centers(time)

current = NonLocalSortedSpikesDetector(
    sampling_frequency=float(fs),
    environments=Environment(place_bin_size=5.0, position_range=((0.0, 175.0),)),
    infer_track_interior=False,
    sorted_spikes_algorithm_params={"position_std": 6.0, "disable_progress_bar": True},
)


def restore_old(cls):
    state = dict(current.__getstate__())
    for key in ADDED_SINCE_V069:
        state.pop(key, None)
    old = cls.__new__(cls)
    old.__setstate__(state)
    return old


def attempt(label, call):
    try:
        call()
        print(f"  {label}: ok")
    except Exception as error:  # noqa: BLE001 -- the error type is the result
        print(f"  {label}: raises {type(error).__name__}: {str(error).splitlines()[0][:110]}")


for cls in (NonLocalSortedSpikesDetector, SortedSpikesDetector):
    print(f"\n{cls.__name__} restored from a state without {ADDED_SINCE_V069}:")
    old = restore_old(cls)
    print("  restored:", {name: hasattr(old, name) for name in ADDED_SINCE_V069})
    attempt("repr", lambda old=old: repr(old))
    attempt("get_params", lambda old=old: old.get_params())
    attempt("sklearn.clone", lambda old=old: clone(old))
    attempt(
        "set_params(sampling_frequency=<unchanged>)",
        lambda old=old: old.set_params(sampling_frequency=float(fs)),
    )
    attempt("fit", lambda old=old: old.fit(time, position, spike_times))
    attempt(
        "predict after that fit",
        lambda old=old: old.predict(
            spike_times, time_edges=edges, position=position, position_time=time
        ),
    )

# Observed output (2026-11-19, main at 23369aa3, macOS arm64, float32):
#
# backfilled parameters: ['discrete_transition_prior_weight', 'frozen_discrete_transition_rows', 'local_position_std']
#
# NonLocalSortedSpikesDetector restored from a state without (...):
#   restored: {'non_local_position_penalty': False, 'non_local_penalty_std': False,
#              'discrete_transition_prior_weight': True, 'frozen_discrete_transition_rows': True,
#              'local_position_std': True}
#   repr: raises AttributeError: 'NonLocalSortedSpikesDetector' object has no attribute 'non_local_penalty_std'
#   get_params: raises AttributeError: ... no attribute 'non_local_penalty_std'
#   sklearn.clone: raises AttributeError: ... no attribute 'non_local_penalty_std'
#   set_params(sampling_frequency=<unchanged>): raises AttributeError: ... no attribute 'non_local_penalty_std'
#   fit: ok
#   predict after that fit: raises AttributeError: ... no attribute 'non_local_position_penalty'
#
# SortedSpikesDetector (control) restored from the same state:
#   repr, get_params, sklearn.clone, set_params, fit, predict after that fit: all ok
