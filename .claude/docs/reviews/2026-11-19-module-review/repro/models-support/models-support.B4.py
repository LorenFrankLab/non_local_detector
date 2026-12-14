"""models-support.B4 (and E2) -- plot_discrete_state_transition(convert_to_seconds=True).

Claim: the conversion applies 1 / (1 - p) / sampling_frequency to every cell
and its own sampling_frequency argument defaults to 1, whatever the detector's
sampling_frequency is. So with the default call the diagonal shows dwell times
in BINS under a colorbar labelled "Seconds", off-diagonal cells show
1 / (1 - p_ij), which is not a duration of anything, and a diagonal of exactly
1 divides by zero.

Reference: the expected dwell of a Markov chain in state i is 1 / (1 - p_ii)
bins, i.e. 1 / (1 - p_ii) / sampling_frequency seconds. It is also measured
here by simulating the chain (plain NumPy, 400,000 steps).

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-support/models-support.B4.py

Observed (2026-11-19, main at 23369aa3): see the bottom of this file.
"""

import warnings
from types import SimpleNamespace

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import non_local_detector
from non_local_detector import Environment, NonLocalSortedSpikesDetector
from non_local_detector.simulate.sorted_spikes_simulation import make_simulated_data

print("package:", non_local_detector.__file__)
warnings.simplefilter("ignore")

FS = 500
_, position, spike_times, time, _, fs, _, _ = make_simulated_data(
    sampling_frequency=FS, n_neurons=8, seed=0
)
n = 3_000
time, position = time[:n], np.asarray(position)[:n, None]
spike_times = [st[st <= time[-1]] for st in spike_times]

detector = NonLocalSortedSpikesDetector(
    environments=Environment(place_bin_size=5.0, position_range=((0.0, 175.0),)),
    infer_track_interior=False,
    sorted_spikes_algorithm_params={"position_std": 6.0, "disable_progress_bar": True},
).fit(time, position, spike_times)
print("detector.sampling_frequency:", detector.sampling_frequency)
print("state names:", detector.state_names)
transitions = np.asarray(detector.discrete_state_transitions_, dtype=np.float64)
print("fitted discrete transition matrix:\n", np.round(transitions, 5))

fig, ax = plt.subplots()
detector.plot_discrete_state_transition(ax=ax, convert_to_seconds=True)
shown = np.asarray(ax.collections[0].get_array()).reshape(4, 4)
print("\nplot_discrete_state_transition(convert_to_seconds=True), default sampling_frequency:")
print("  colorbar label:", fig.axes[1].get_ylabel())
print("  cells drawn:\n", np.round(shown, 3))
print("  annotations of row 0:", [t.get_text() for t in ax.texts[:4]])
plt.close(fig)

dwell_bins = 1.0 / (1.0 - np.diag(transitions))
print("\nclosed-form expected dwell, bins   :", np.round(dwell_bins, 2))
print("closed-form expected dwell, seconds:", np.round(dwell_bins / FS, 4))

# Brute force: simulate the chain and measure run lengths per state.
rng = np.random.default_rng(0)
n_steps = 400_000
cumulative = np.cumsum(transitions, axis=1)
uniform = rng.random(n_steps)
state = np.empty(n_steps, dtype=int)
state[0] = 0
for t in range(1, n_steps):
    state[t] = min(np.searchsorted(cumulative[state[t - 1]], uniform[t]), 3)
change = np.flatnonzero(np.diff(state)) + 1
starts = np.concatenate([[0], change])
lengths = np.diff(np.concatenate([starts, [n_steps]]))
run_state = state[starts]
simulated = np.array([lengths[run_state == k].mean() for k in range(4)])
print("simulated mean dwell, bins         :", np.round(simulated, 2))
print("simulated mean dwell, seconds      :", np.round(simulated / FS, 4))
print(
    "Local cell shown %.3f 'Seconds'; expected dwell %.3f s; ratio %.0f (= sampling_frequency)"
    % (shown[0, 0], dwell_bins[0] / FS, shown[0, 0] / (dwell_bins[0] / FS))
)
print(
    "Local -> No-Spike cell shown %.3f 'Seconds' for p = %.4f (1 / (1 - p); no duration has this value)"
    % (shown[0, 1], transitions[0, 1])
)

# With the rate passed explicitly the diagonal is right; the off-diagonal cells are still 1/(1-p)/fs.
fig, ax = plt.subplots()
detector.plot_discrete_state_transition(ax=ax, convert_to_seconds=True, sampling_frequency=FS)
explicit = np.asarray(ax.collections[0].get_array()).reshape(4, 4)
print("\nwith sampling_frequency=500 passed: diagonal", np.round(np.diag(explicit), 4))
print("  off-diagonal row 0:", np.round(explicit[0, 1:], 5))
plt.close(fig)

# A one-state decoder: the transition matrix is [[1.0]].
one_state = NonLocalSortedSpikesDetector()
one_state.state_space_ = SimpleNamespace(state_names=["Continuous"])
one_state.discrete_state_transitions_ = np.array([[1.0]])
fig, ax = plt.subplots()
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    try:
        one_state.plot_discrete_state_transition(ax=ax, convert_to_seconds=True)
        print(
            "\none-state matrix [[1.0]]: drawn value",
            np.asarray(ax.collections[0].get_array()).ravel().tolist(),
            "| annotation",
            [t.get_text() for t in ax.texts],
            "| warnings",
            sorted({w.category.__name__ + ": " + str(w.message)[:45] for w in caught}),
        )
    except Exception as error:  # noqa: BLE001 -- the error type is the result
        print("\none-state matrix [[1.0]]: raises", type(error).__name__, str(error)[:120])
plt.close(fig)

# Observed output (2026-11-19, main at 23369aa3, macOS arm64, float32):
#
# detector.sampling_frequency: 500.0
# state names: ['Local', 'No-Spike', 'Non-Local Continuous', 'Non-Local Fragmented']
# fitted discrete transition matrix:
#  [[0.99    0.005   0.0025  0.0025 ]
#  [0.00667 0.98    0.00667 0.00667]
#  [0.0175  0.005   0.96    0.0175 ]
#  [0.0175  0.005   0.0175  0.96   ]]
#
# plot_discrete_state_transition(convert_to_seconds=True), default sampling_frequency:
#   colorbar label: Seconds
#   cells drawn:
#  [[100.      1.005   1.003   1.003]
#  [  1.007  50.      1.007   1.007]
#  [  1.018   1.005  25.      1.018]
#  [  1.018   1.005   1.018  25.   ]]
#   annotations of row 0: ['100.000', '1.005', '1.003', '1.003']
#
# closed-form expected dwell, bins   : [100.  50.  25.  25.]
# closed-form expected dwell, seconds: [0.2  0.1  0.05 0.05]
# simulated mean dwell, bins         : [98.97 50.92 24.48 24.7 ]
# simulated mean dwell, seconds      : [0.1979 0.1018 0.049  0.0494]
# Local cell shown 100.000 'Seconds'; expected dwell 0.200 s; ratio 500 (= sampling_frequency)
# Local -> No-Spike cell shown 1.005 'Seconds' for p = 0.0050 (1 / (1 - p); no duration has this value)
#
# with sampling_frequency=500 passed: diagonal [0.2  0.1  0.05 0.05]
#   off-diagonal row 0: [0.00201 0.00201 0.00201]
#
# one-state matrix [[1.0]]: drawn value [inf] | annotation ['inf'] | warnings ['RuntimeWarning: divide by zero encountered in divide']
