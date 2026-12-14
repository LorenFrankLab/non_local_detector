"""models-detectors.B5 -- NonLocal detectors pickled before the penalty parameters existed.

Claim: the unpickle backfill (_PARAMETERS_BEFORE_THEY_EXISTED) restores three
constructor parameters added in 2026-04 but not non_local_position_penalty and
non_local_penalty_std (added 2026-03-29, b528212b; v0.6.9's
NonLocalSortedSpikesDetector.__init__ has neither). A NonLocal*Detector pickled
by a release therefore loads without them.

The old pickle is emulated: the state of a fitted current detector with the
keys removed that v0.6.9's constructor did not set, restored through
__setstate__ as pickle does. (A real v0.6.9 NonLocal-class pickle would settle
the remaining differences; tests/compat_data/v0.6.9 holds only base-class
instances, the way Spyglass master builds them.)

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-detectors/models-detectors.B5.py

Observed (2026-11-19, main at 23369aa3): see the bottom of this file.
"""

import pickle
import warnings

import numpy as np
from sklearn.base import clone

import non_local_detector
from non_local_detector import (
    Environment,
    NonLocalSortedSpikesDetector,
    time_edges_from_centers,
)
from non_local_detector.models.base import SortedSpikesDetector
from non_local_detector.simulate.sorted_spikes_simulation import make_simulated_data

print("package:", non_local_detector.__file__)
warnings.simplefilter("ignore")

_, position, spike_times, time, _, fs, _, _ = make_simulated_data(n_neurons=8, seed=0)
n = 3_000
time, position = time[:n], np.asarray(position)[:n, None]
spike_times = [st[st <= time[-1]] for st in spike_times]
edges = time_edges_from_centers(time)

detector = NonLocalSortedSpikesDetector(
    environments=Environment(place_bin_size=5.0, position_range=((0.0, 175.0),)),
    infer_track_interior=False,
    sampling_frequency=float(fs),
    sorted_spikes_algorithm_params={"position_std": 6.0, "disable_progress_bar": True},
).fit(time, position, spike_times)

ADDED_SINCE_V069 = (
    "non_local_position_penalty",
    "non_local_penalty_std",
    "discrete_transition_prior_weight",
    "frozen_discrete_transition_rows",
    "local_position_std",
)


def restore_without(keys, cls):
    state = dict(pickle.loads(pickle.dumps(detector)).__getstate__())
    for key in keys:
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
    print(f"\n{cls.__name__} restored without {ADDED_SINCE_V069}:")
    old = restore_without(ADDED_SINCE_V069, cls)
    print(
        "  backfilled:",
        {k: (k in vars(old)) for k in ADDED_SINCE_V069},
    )
    attempt("repr()", lambda: repr(old))
    attempt("get_params()", lambda: old.get_params())
    attempt("sklearn clone()", lambda: clone(old))
    attempt("set_params(sampling_frequency=...)", lambda: old.set_params(sampling_frequency=float(fs)))
    attempt(
        "predict()",
        lambda: old.predict(
            spike_times, time_edges=edges, position=position, position_time=time
        ),
    )
    attempt(
        "compute_log_likelihood()",
        lambda: old.compute_log_likelihood(time, position, spike_times, time_edges=edges),
    )

# Observed output (2026-11-19, main at 23369aa3, macOS arm64, float32):
#
# NonLocalSortedSpikesDetector restored without (...five parameters...):
#   backfilled: {'non_local_position_penalty': False, 'non_local_penalty_std': False, 'discrete_transition_prior_weight': True, 'frozen_discrete_transition_rows': True, 'local_position_std': True}
#   repr(): raises AttributeError: 'NonLocalSortedSpikesDetector' object has no attribute 'non_local_penalty_std'
#   get_params(): raises AttributeError: (same)
#   sklearn clone(): raises AttributeError: (same)
#   set_params(sampling_frequency=...): raises AttributeError: (same)
#   predict(): raises AttributeError: 'NonLocalSortedSpikesDetector' object has no attribute 'non_local_position_penalty'
#   compute_log_likelihood(): raises AttributeError: (same)
#
# SortedSpikesDetector restored without (...the same five...):   (control: the class Spyglass master stores)
#   repr(), get_params(), clone(), set_params(), predict(), compute_log_likelihood(): ok
#
# A fixed loader makes every line of the first block print "ok". (A real 0.6
# pickle still cannot decode: its rates are not in Hz, and decoding asks for a
# refit; the emulated state here is a current fit, so predict runs.)
