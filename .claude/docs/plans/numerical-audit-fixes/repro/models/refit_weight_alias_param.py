"""EM encoding refit weights when position is sampled more coarsely than the bins.

The exact M-step weights each spike by the Local posterior of its own decode
bin and each bin's occupancy by w_t * dt. The package samples the bin
posterior at the position sample times, then re-interpolates to spikes.
"""

import numpy as np

import non_local_detector.models._em as em_mod
from non_local_detector import NonLocalSortedSpikesDetector, calculate_time_edges, time_edges_from_centers
from non_local_detector.encoding_time import EncodingSupport
from non_local_detector.likelihoods.common.weights import (
    interpolate_weights_at_spike_times,
)
from non_local_detector.simulate.sorted_spikes_simulation import make_simulated_data

speed, position, spike_times, time, event_times, fs, is_event, _ = make_simulated_data(
    seed=0, n_neurons=15
)
T = 25.0
keep = time <= T
import sys; step = int(sys.argv[1])
pt = time[keep][::step]
pp = position[keep][::step]
spikes = [s[(s >= pt[0]) & (s <= pt[-1])] for s in spike_times]
edges = time_edges_from_centers(pt) if step == 3 else calculate_time_edges([pt[0], pt[0] + 0.002 * int((pt[-1] - pt[0]) / 0.002)], 500.0)
print("n bins", len(edges) - 1, "position samples", len(pt), "events", event_times[event_times[:, 1] < T])

captured = {}
orig = em_mod._EMMixin._em_update_encoding_model


def spy(self, settings, state, e_step):
    captured["probs"] = np.array(e_step.acausal_state_probabilities)
    captured["centers"] = settings.time_centers
    return orig(self, settings, state, e_step)


em_mod._EMMixin._em_update_encoding_model = spy
orig_refit = em_mod._EMMixin._refit_encoding_model


def refit_spy(self, weights, args):
    captured["weights"] = np.array(weights)
    return orig_refit(self, weights, args)


em_mod._EMMixin._refit_encoding_model = refit_spy

det = NonLocalSortedSpikesDetector(sampling_frequency=500.0,
                                   sorted_spikes_algorithm_params={"disable_progress_bar": True})
det.estimate_parameters(position_time=pt, position=pp, spike_times=spikes, time_edges=edges,
                        estimate_encoding_model=True, max_iter=1, transition_representation="dense")
w_bins = captured["probs"][:, 0]  # Local
w_samples = captured["weights"]
support = EncodingSupport(pt, pp)
centers = captured["centers"]
tot_pkg = tot_exact = diff = 0.0
in_event_pkg = in_event_exact = 0.0
for s in spikes:
    pkg = interpolate_weights_at_spike_times(s, pt, w_samples, encoding_support=support)
    b = np.clip(np.searchsorted(edges, s, side="right") - 1, 0, len(centers) - 1)
    exact = w_bins[b]
    ev = np.zeros(len(s), bool)
    for a, z in event_times:
        ev |= (s >= a) & (s <= z)
    tot_pkg += pkg.sum(); tot_exact += exact.sum(); diff += np.abs(pkg - exact).sum()
    in_event_pkg += pkg[ev].sum(); in_event_exact += exact[ev].sum()
print("total spike weight pkg %.1f exact %.1f  sum|diff| %.1f" % (tot_pkg, tot_exact, diff))
print("spike weight inside replay events: pkg %.1f exact %.1f" % (in_event_pkg, in_event_exact))
occ_pkg = float(np.sum(w_samples * support.exposure))
occ_exact = float(np.sum(w_bins * np.diff(edges)))
print("local occupancy seconds pkg %.3f exact %.3f" % (occ_pkg, occ_exact))
n_ev = sum(int(np.sum(((s[:, None] >= event_times[:, 0]) & (s[:, None] <= event_times[:, 1])).any(1))) for s in spikes)
print("spikes inside events", n_ev)
ev_bins = np.zeros(len(centers), bool)
for a, z in event_times:
    ev_bins |= (centers >= a) & (centers <= z)
print("mean Local posterior in event bins %.3f" % w_bins[ev_bins].mean())
# weights the package gives to event spikes, per spike
