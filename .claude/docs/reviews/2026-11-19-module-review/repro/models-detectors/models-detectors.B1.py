"""models-detectors.B1 -- EM-updated initial conditions vs the multi-bin Local kernel.

Claim: the Local position kernel is scaled to sum to n_interior_bins to cancel a
uniform 1/n continuous initial condition. estimate_parameters
(estimate_initial_conditions=True, the default) replaces Local's initial
condition with the first-bin posterior (one-hot at the training start bin for
local_position_std=0.0). A later predict that starts with the animal in another
bin then gives Local exactly zero probability at the first bin, and on the
training data Local's first-bin evidence is multiplied by n_bins.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/models-detectors/models-detectors.B1.py

Observed (2026-11-19, main at 23369aa3): see the bottom of this file.
"""

import warnings

import numpy as np

import non_local_detector
from non_local_detector import (
    Environment,
    NonLocalSortedSpikesDetector,
    time_edges_from_centers,
)
from non_local_detector.simulate.sorted_spikes_simulation import make_simulated_data

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__

warnings.simplefilter("ignore")

_, position, spike_times, time, _, fs, _, _ = make_simulated_data(n_neurons=12, seed=0)
position = np.asarray(position).reshape(-1, 1)
N_TRAIN = 9_000  # 6 s at 1500 Hz


def window(start, stop):
    t = time[start:stop]
    spikes = [st[(st >= t[0]) & (st <= t[-1])] for st in spike_times]
    return t, position[start:stop], spikes


def make(local_position_std):
    return NonLocalSortedSpikesDetector(
        environments=Environment(place_bin_size=5.0, position_range=((0.0, 175.0),)),
        infer_track_interior=False,
        sampling_frequency=float(fs),
        sorted_spikes_algorithm="sorted_spikes_kde",
        sorted_spikes_algorithm_params={
            "position_std": 6.0,
            "disable_progress_bar": True,
        },
        local_position_std=local_position_std,
    )


t_train, pos_train, spikes_train = window(0, N_TRAIN)
edges_train = time_edges_from_centers(t_train)

# A decode window that starts where the animal is in a different bin.
start = int(np.argmax(np.abs(position[:, 0] - position[0, 0]) > 60.0))
t_test, pos_test, spikes_test = window(start, start + 1500)
edges_test = time_edges_from_centers(t_test)

for std in (None, 0.0, 5.0):
    print(f"\n=== local_position_std={std} ===")
    fit_only = make(std).fit(t_train, pos_train, spikes_train)
    em = make(std)
    # Only the initial conditions are estimated, so the two detectors differ
    # in nothing else.
    em_results = em.estimate_parameters(
        t_train,
        pos_train,
        spikes_train,
        time_edges=edges_train,
        estimate_initial_conditions=True,
        estimate_discrete_transition=False,
        estimate_encoding_model=False,
        max_iter=3,
    )
    is_local = fit_only.state_ind_ == 0
    n_local = int(is_local.sum())
    env = fit_only.environments_[0]
    interior = np.flatnonzero(env.is_track_interior_.ravel())
    bin_train = int(env.get_bin_ind(pos_train[:1])[0])
    bin_test = int(env.get_bin_ind(pos_test[:1])[0])
    print("state names:", fit_only.state_names, " n Local bins:", n_local)
    print(
        "animal bin at training start:",
        bin_train,
        " at decode start:",
        bin_test,
        f" (positions {pos_train[0, 0]:.1f} and {pos_test[0, 0]:.1f})",
    )
    ic_fit = fit_only.continuous_initial_conditions_[is_local]
    ic_em = em.continuous_initial_conditions_[is_local]
    print(
        "fit-only Local continuous IC: min %.5f max %.5f (1/n = %.5f)"
        % (ic_fit.min(), ic_fit.max(), 1 / n_local)
    )
    print(
        "after EM Local continuous IC: max %.5f at interior bin %d, "
        "mass outside that bin %.3e"
        % (
            ic_em.max(),
            interior[int(ic_em.argmax())],
            ic_em.sum() - ic_em.max(),
        )
    )
    print(
        "discrete IC  fit-only:",
        np.round(fit_only.initial_conditions_[is_local].sum(), 4),
        " after EM:",
        np.array2string(np.asarray(em.discrete_initial_conditions_), precision=3),
    )

    kwargs = dict(
        spike_times=spikes_test,
        time_edges=edges_test,
        position=pos_test,
        position_time=t_test,
    )
    r_fit = fit_only.predict(**kwargs)
    r_em = em.predict(**kwargs)
    p_fit = r_fit.acausal_state_probabilities.sel(states="Local").values
    p_em = r_em.acausal_state_probabilities.sel(states="Local").values
    total_em = r_em.acausal_state_probabilities.sum("states").values
    print(
        "after EM, decode bin 0: state probabilities",
        np.array2string(r_em.acausal_state_probabilities.values[0], precision=4),
        "| sum over states min over window %.6f" % total_em.min(),
    )
    print("P(Local) at decode bins 0..5, fit-only:", np.round(p_fit[:6], 4))
    print("P(Local) at decode bins 0..5, after EM:", np.array2string(p_em[:6], precision=4))
    below = np.flatnonzero(p_em < 0.5)
    print(
        "after EM: P(Local) < 0.5 for the first",
        0 if below.size == 0 or below[0] != 0 else int(np.argmax(p_em >= 0.5)),
        "bins of",
        len(p_em),
        "; fit-only min over the same window: %.4f" % p_fit.min(),
    )
    print(
        "max |P(Local) difference| over the window: %.4f, after bin 50: %.2e"
        % (np.abs(p_fit - p_em).max(), np.abs(p_fit - p_em)[50:].max())
    )

    # Same-data effect: the first bin's evidence in the marginal likelihood.
    # Float64 reference for the first bin's normalising constant:
    #   sum_x IC(x) * exp(loglik_0(x)).
    ll0 = np.asarray(
        fit_only.compute_log_likelihood(
            t_train, pos_train, spikes_train, time_edges=edges_train
        )[0],
        dtype=np.float64,
    )
    keep = fit_only.is_track_interior_state_bins_
    z_fit = np.sum(fit_only.initial_conditions_[keep] * np.exp(ll0))
    z_em = np.sum(em.initial_conditions_[keep] * np.exp(ll0))
    local_cols = fit_only.state_ind_[keep] == 0
    m_fit = np.sum(fit_only.initial_conditions_[keep][local_cols] * np.exp(ll0[local_cols]))
    m_em = np.sum(em.initial_conditions_[keep][local_cols] * np.exp(ll0[local_cols]))
    w_fit = fit_only.initial_conditions_[is_local].sum()
    w_em = em.initial_conditions_[is_local].sum()
    print(
        "training first bin, Local evidence per unit of discrete Local prior: "
        "fit-only %.4e, after EM %.4e, ratio %.2f (n Local bins = %d)"
        % (m_fit / w_fit, m_em / w_em, (m_em / w_em) / (m_fit / w_fit), n_local)
    )
    print("first-bin normaliser fit-only %.4e, after EM %.4e" % (z_fit, z_em))

# The default call (transitions estimated too, more iterations), as in open
# issue 232: each EM iteration deflates the other states' first-bin posterior
# by about 1/n, so their initial probability heads to zero.
print("\n=== default estimate_parameters(max_iter=20), local_position_std=5.0 ===")
em = make(5.0)
em.estimate_parameters(t_train, pos_train, spikes_train, time_edges=edges_train, max_iter=20)
print("n_iter_:", em.n_iter_, " converged_:", em.converged_)
print(
    "discrete initial conditions after EM:",
    np.array2string(np.asarray(em.discrete_initial_conditions_), precision=3),
)
r = em.predict(
    spike_times=spikes_test, time_edges=edges_test, position=pos_test, position_time=t_test
)
probs = r.acausal_state_probabilities.values
total = probs.sum(axis=1)
print(
    "predict on the other window: sum over states min %.4g max %.4g, bins with sum < 0.5: %d of %d, NaN bins: %d"
    % (total.min(), total.max(), int((total < 0.5).sum()), len(total), int(np.isnan(total).sum()))
)
print("state probabilities at decode bins 0..2:\n", np.array2string(probs[:3], precision=4))

# Observed output (2026-11-19, main at 23369aa3, macOS arm64, float32):
#
# === local_position_std=None ===   (control: one-bin Local, no kernel)
# animal bin at training start: 0  at decode start: 12  (positions 0.0 and 60.0)
# discrete IC  fit-only: 0.99  after EM: [0.994 0.003 0.002 0.002]
# after EM, decode bin 0: state probabilities [9.9753e-01 8.4583e-04 8.1852e-04 8.0464e-04]
# P(Local) at decode bins 0..5, fit-only: [0.996  0.9922 0.9887 0.9855 0.9825 0.9797]
# P(Local) at decode bins 0..5, after EM: [0.9975 0.9937 0.9902 0.9869 0.9838 0.981 ]
# max |P(Local) difference| over the window: 0.0015, after bin 50: 2.83e-05
# training first bin, Local evidence per unit of discrete Local prior: ratio 1.00 (n Local bins = 1)
#
# === local_position_std=0.0 ===
# fit-only Local continuous IC: min 0.02857 max 0.02857 (1/n = 0.02857)
# after EM Local continuous IC: max 1.00000 at interior bin 0, mass outside that bin 0.000e+00
# discrete IC  fit-only: 0.99  after EM: [1.000e+00 1.626e-06 1.094e-06 1.080e-06]
# after EM, decode bin 0: state probabilities [0.     0.3199 0.3444 0.3357] | sum over states min over window 1.000000
# P(Local) at decode bins 0..5, fit-only: [0.996  0.9923 0.9888 0.9855 0.9825 0.9797]
# P(Local) at decode bins 0..5, after EM: [0.     0.0315 0.0628 0.0937 0.1244 0.1549]
# after EM: P(Local) < 0.5 for the first 17 bins of 1500 ; fit-only min over the same window: 0.5211
# max |P(Local) difference| over the window: 0.9960, after bin 50: 1.98e-02
# training first bin, Local evidence per unit of discrete Local prior: fit-only 9.9151e-01, after EM 3.4703e+01, ratio 35.00 (n Local bins = 35)
#
# === local_position_std=5.0 ===
# after EM Local continuous IC: max 0.81560 at interior bin 0, mass outside that bin 1.844e-01
# discrete IC  fit-only: 0.99  after EM: [1.000e+00 6.966e-06 4.714e-06 4.652e-06]
# after EM, decode bin 0: state probabilities [7.4983e-18 3.1766e-01 3.4640e-01 3.3594e-01]
# P(Local) at decode bins 0..5, fit-only: [0.9959 0.9921 0.9885 0.9851 0.982  0.9792]
# P(Local) at decode bins 0..5, after EM: [7.4983e-18 3.0811e-02 6.1333e-02 9.1582e-02 1.2158e-01 1.5133e-01]
# after EM: P(Local) < 0.5 for the first 18 bins of 1500 ; fit-only min over the same window: 0.5180
# training first bin, Local evidence per unit of discrete Local prior: fit-only 9.9189e-01, after EM 1.8339e+01, ratio 18.49 (n Local bins = 35)
#
# === default estimate_parameters(max_iter=20), local_position_std=5.0 ===
# n_iter_: 6  converged_: True
# discrete initial conditions after EM: [1.000e+00 1.411e-11 2.454e-26 4.988e-27]
# predict on the other window: sum over states min 1 max 1, bins with sum < 0.5: 0 of 1500, NaN bins: 0
# state probabilities at decode bins 0..2:
#  [[7.8647e-15 1.0000e+00 9.2420e-21 1.9351e-26]
#  [3.8189e-02 9.6181e-01 9.3440e-08 3.6758e-13]
#  [7.5869e-02 9.2413e-01 1.8561e-07 7.3052e-13]]
#
# A fixed detector gives the same P(Local) on the other window whether it was
# fit or run through estimate_parameters with only the initial conditions
# estimated (difference of the order of the None control, 0.0015), and a ratio
# of 1.00 on the last line of each block.
