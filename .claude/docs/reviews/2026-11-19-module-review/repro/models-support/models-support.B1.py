"""models-support.B1 -- a ragged continuous_transition_types grid is accepted by the dense fit.

Claim: the constructor checks only the number of rows of
continuous_transition_types. With the default dense representation a row with
fewer entries than states leaves its missing blocks at zero, so those moves are
impossible, and fit/predict return without an error or warning. The structured
builder (and estimate_parameters, whose default is "auto") refuses the same grid.

Scenario (the reviewer's): [[RandomWalk(), Uniform()], [Uniform()]], so the
Fragmented -> Fragmented block is never written.

Reference: the square grid [[RandomWalk(), Uniform()], [Uniform(), Uniform()]]
on the same data, and the fact that each row of the joint transition
continuous[i, j] * discrete[state(i), state(j)] must sum to 1.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-support/models-support.B1.py

Observed (2026-11-19, main at 23369aa3): see the bottom of this file.
"""

import warnings

import numpy as np

import non_local_detector
from non_local_detector import (
    ContFragSortedSpikesClassifier,
    Environment,
    RandomWalk,
    Uniform,
    time_edges_from_centers,
)
from non_local_detector.simulate.sorted_spikes_simulation import make_simulated_data

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__
warnings.simplefilter("ignore")

_, position, spike_times, time, _, fs, _, _ = make_simulated_data(n_neurons=8, seed=0)
n = 6_000
time, position = time[:n], np.asarray(position)[:n, None]
spike_times = [st[st <= time[-1]] for st in spike_times]
edges = time_edges_from_centers(time)


def make(grid):
    return ContFragSortedSpikesClassifier(
        continuous_transition_types=grid,
        environments=Environment(place_bin_size=5.0, position_range=((0.0, 175.0),)),
        infer_track_interior=False,
        sampling_frequency=float(fs),
        sorted_spikes_algorithm_params={"position_std": 6.0, "disable_progress_bar": True},
    )


def outcome(label, call):
    try:
        value = call()
    except Exception as error:  # noqa: BLE001 -- the error type is the result
        print(f"{label}: raises {type(error).__name__}: {str(error).splitlines()[0][:150]}")
        return None
    print(f"{label}: returns normally")
    return value


ragged = [[RandomWalk(), Uniform()], [Uniform()]]
square = [[RandomWalk(), Uniform()], [Uniform(), Uniform()]]

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    bad = outcome("construct (ragged)", lambda: make(ragged))
    outcome("fit, default dense (ragged)", lambda: bad.fit(time, position, spike_times))
    r_bad = outcome("predict (ragged)", lambda: bad.predict(spike_times, time_edges=edges))
mentions = [str(w.message)[:100] for w in caught if "transition" in str(w.message).lower()]
print("warnings mentioning 'transition' during construct/fit/predict:", mentions)

warnings.simplefilter("ignore")
good = make(square).fit(time, position, spike_times)
r_good = good.predict(spike_times, time_edges=edges)

state_ind = bad.state_ind_
frag = state_ind == 1
print("state names:", bad.state_names, "| bins per state:", np.bincount(state_ind))
print(
    "Fragmented->Fragmented block sum: ragged %.6f, square %.6f"
    % (
        bad.continuous_state_transitions_[np.ix_(frag, frag)].sum(),
        good.continuous_state_transitions_[np.ix_(frag, frag)].sum(),
    )
)
print("discrete transition matrix:\n", np.asarray(bad.discrete_state_transitions_))
for label, det in (("ragged", bad), ("square", good)):
    joint = np.asarray(det.continuous_state_transitions_, dtype=np.float64) * np.asarray(
        det.discrete_state_transitions_, dtype=np.float64
    )[np.ix_(state_ind, state_ind)]
    rows = joint[frag].sum(axis=1)
    print(
        "joint transition row sums from Fragmented bins (%s): min %.6f max %.6f (must be 1)"
        % (label, rows.min(), rows.max())
    )

p_bad = r_bad.acausal_state_probabilities.values
p_good = r_good.acausal_state_probabilities.values
print("result states:", list(r_bad.states.values))
print(
    "mean P(Fragmented): ragged %.4f, square %.4f; max |difference| in a state probability %.4f"
    % (p_bad[:, 1].mean(), p_good[:, 1].mean(), np.abs(p_bad - p_good).max())
)
print(
    "state probabilities sum to 1 per bin (ragged): min %.6f max %.6f"
    % (p_bad.sum(axis=1).min(), p_bad.sum(axis=1).max())
)
# Longest run of bins with P(Fragmented) > 0.5: Fragmented cannot persist on the ragged grid.
def longest_run(mask):
    best = run = 0
    for value in mask:
        run = run + 1 if value else 0
        best = max(best, run)
    return best


print(
    "longest run of bins with P(Fragmented) > 0.5: ragged %d, square %d"
    % (longest_run(p_bad[:, 1] > 0.5), longest_run(p_good[:, 1] > 0.5))
)

print("\n-- the same ragged grid on the other representations --")
outcome(
    "fit(transition_representation='structured')",
    lambda: make(ragged).fit(time, position, spike_times, transition_representation="structured"),
)
outcome(
    "estimate_parameters (default 'auto')",
    lambda: make(ragged).estimate_parameters(
        time, position, spike_times, time_edges=edges, max_iter=1
    ),
)

# Observed output (2026-11-19, main at 23369aa3, macOS arm64, float32):
#
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
# construct (ragged): returns normally
# fit, default dense (ragged): returns normally
# predict (ragged): returns normally
# warnings mentioning 'transition' during construct/fit/predict: []
# state names: ['Continuous', 'Fragmented'] | bins per state: [35 35]
# Fragmented->Fragmented block sum: ragged 0.000000, square 35.000000
# discrete transition matrix:
#  [[0.98 0.02]
#  [0.02 0.98]]
# joint transition row sums from Fragmented bins (ragged): min 0.020000 max 0.020000 (must be 1)
# joint transition row sums from Fragmented bins (square): min 1.000000 max 1.000000 (must be 1)
# result states: ['Continuous', 'Fragmented']
# mean P(Fragmented): ragged 0.0002, square 0.4338; max |difference| in a state probability 0.5032
# state probabilities sum to 1 per bin (ragged): min 1.000000 max 1.000000
# longest run of bins with P(Fragmented) > 0.5: ragged 0, square 67
#
# -- the same ragged grid on the other representations --
# fit(transition_representation='structured'): raises ValueError: transition_types must be an n_states by n_states grid
# estimate_parameters (default 'auto'): raises ValueError: transition_types must be an n_states by n_states grid
