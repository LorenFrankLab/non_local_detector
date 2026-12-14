"""models-detectors.B2 -- a ragged continuous_transition_types grid is accepted.

Claim: the constructor checks only the number of ROWS of
continuous_transition_types. With the default dense fit a short row leaves its
missing blocks all zero, and predict decodes on a transition that forbids those
state changes. The structured build (and so estimate_parameters, whose default
is "auto") refuses the same input; a too-long row raises a bare IndexError.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-detectors/models-detectors.B2.py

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


ragged = [[RandomWalk()], [Uniform(), Uniform()]]
square = [[RandomWalk(), Uniform()], [Uniform(), Uniform()]]

print("\n-- short first row, default dense fit --")
bad = outcome("construct", lambda: make(ragged))
outcome("fit (dense)", lambda: bad.fit(time, position, spike_times))
good = make(square).fit(time, position, spike_times)
state_ind = bad.state_ind_
block = bad.continuous_state_transitions_[np.ix_(state_ind == 0, state_ind == 1)]
good_block = good.continuous_state_transitions_[np.ix_(state_ind == 0, state_ind == 1)]
print(
    "Continuous->Fragmented block sum: ragged %.6f, square %.6f (rows of the square block sum to %.6f)"
    % (block.sum(), good_block.sum(), good_block.sum(axis=1).mean())
)
joint_bad = bad.continuous_state_transitions_ * bad.discrete_state_transitions_[
    np.ix_(state_ind, state_ind)
]
joint_good = good.continuous_state_transitions_ * good.discrete_state_transitions_[
    np.ix_(state_ind, state_ind)
]
print(
    "joint transition row sums from Continuous bins: ragged min %.6f max %.6f; square min %.6f max %.6f"
    % (
        joint_bad[state_ind == 0].sum(axis=1).min(),
        joint_bad[state_ind == 0].sum(axis=1).max(),
        joint_good[state_ind == 0].sum(axis=1).min(),
        joint_good[state_ind == 0].sum(axis=1).max(),
    )
)
r_bad = outcome("predict (ragged)", lambda: bad.predict(spike_times, time_edges=edges))
r_good = good.predict(spike_times, time_edges=edges)
p_bad = r_bad.acausal_state_probabilities.values
p_good = r_good.acausal_state_probabilities.values
print("states:", list(r_bad.states.values))
print(
    "mean P(Fragmented): ragged %.4f, square %.4f; max |difference| in state probabilities %.4f"
    % (p_bad[:, 1].mean(), p_good[:, 1].mean(), np.abs(p_bad - p_good).max())
)
print(
    "marginal log likelihood: ragged %.3f, square %.3f"
    % (
        r_bad.attrs["marginal_log_likelihoods"][-1],
        r_good.attrs["marginal_log_likelihoods"][-1],
    )
)

print("\n-- the same grid on the other paths --")
outcome(
    "fit(transition_representation='structured')",
    lambda: make(ragged).fit(
        time, position, spike_times, transition_representation="structured"
    ),
)
outcome(
    "estimate_parameters (default 'auto')",
    lambda: make(ragged).estimate_parameters(
        time, position, spike_times, time_edges=edges, max_iter=1
    ),
)

print("\n-- too-long row --")
long_row = [[RandomWalk(), Uniform(), Uniform()], [Uniform(), Uniform()]]
too_long = outcome("construct", lambda: make(long_row))
if too_long is not None:
    outcome("fit (dense)", lambda: too_long.fit(time, position, spike_times))

# Observed output (2026-11-19, main at 23369aa3, macOS arm64, float32):
#
# -- short first row, default dense fit --
# construct: returns normally
# fit (dense): returns normally
# Continuous->Fragmented block sum: ragged 0.000000, square 35.000000 (rows of the square block sum to 1.000000)
# joint transition row sums from Continuous bins: ragged min 0.980000 max 0.980000; square min 1.000000 max 1.000000
# predict (ragged): returns normally
# mean P(Fragmented): ragged 0.0057, square 0.4338; max |difference| in state probabilities 0.5037
# marginal log likelihood: ragged -360.326, square -266.876
#
# -- the same grid on the other paths --
# fit(transition_representation='structured'): raises ValueError: transition_types must be an n_states by n_states grid
# estimate_parameters (default 'auto'): raises ValueError: transition_types must be an n_states by n_states grid
#
# -- too-long row --
# construct: returns normally
# fit (dense): raises IndexError: list index out of range
#
# A fixed detector refuses the ragged grid at construction (or at fit) with one
# package error on every path.
