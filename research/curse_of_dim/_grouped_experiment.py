"""Does respecting conditional independence across groups cure the curse?

Our earlier sweep lumped ALL contacts into ONE electrode (one high-dim mark),
which violates the clusterless conditional-independence structure. Here we
instead partition the dense probe's contacts into G conditionally-independent
groups (shanks/tetrodes), assign each spike to its PEAK group (no double
counting), give each group its own low-dim mark, and let the likelihood
factorize (sum of per-electrode log-likelihoods).

Compare decode RMSE as we vary G (G=1 == the old lumped/high-dim case).
"""

import json
from pathlib import Path

import numpy as np

from non_local_detector.models.decoder import ClusterlessDecoder
from research.curse_of_dim.physics_sim import (
    simulate_clusterless_from_amplitude_profile,
)

CACHE = Path(__file__).parent / "_cache"
OUT = Path(__file__).parent / "_results_grouped.json"
TRACK = 175.0
N_GROUPS = [1, 2, 4, 8, 16, 32]


def decode_grouped(
    sim, contact_order, n_groups, *, route="noisy", train_frac=0.6, waveform_std=24.0
):
    """Partition contacts into n_groups bands; one electrode per group; each
    spike belongs to the group containing its peak contact.

    route : {"noisy", "oracle"}
        "noisy"  routes on the observed (noisy) features — what is achievable on
        real data. "oracle" routes on the noise-free amplitude (an upper bound;
        impossible in practice, kept only for comparison).
    """
    pt, pos = sim.position_time, sim.position
    times = sim.spike_times[0]
    X = sim.spike_waveform_features[0]
    routing_features = sim.clean_features if route == "oracle" else X
    n_contacts = X.shape[1]

    # contiguous groups along the probe (contact_order = indices sorted by depth)
    group_of_contact = np.empty(n_contacts, dtype=int)
    splits = np.array_split(contact_order, n_groups)
    group_contacts = []
    for g, idxs in enumerate(splits):
        group_of_contact[idxs] = g
        group_contacts.append(np.sort(idxs))

    peak_contact = np.argmax(routing_features, axis=1)
    peak_group = group_of_contact[peak_contact]

    t_split = pt[int(train_frac * pt.size)]
    is_training_pos = pt < t_split

    spike_times_list, feat_list, wf_std_list = [], [], []
    for g in range(n_groups):
        sel = peak_group == g
        gc = group_contacts[g]
        spike_times_list.append(times[sel].astype(np.float64))
        feat_list.append(X[np.ix_(sel, gc)].astype(np.float64))
        wf_std_list.append(np.full(gc.size, waveform_std, dtype=float))

    # ClusterlessDecoder needs a scalar/array waveform_std shared across
    # electrodes; per-electrode dims are equal here (n_contacts/n_groups) except
    # the last split, so pad by using a scalar std (broadcast).
    dec = ClusterlessDecoder(
        clusterless_algorithm="clusterless_kde",
        clusterless_algorithm_params={
            "waveform_std": float(waveform_std),
            "position_std": 6.0,
            "block_size": 10000,
        },
        sampling_frequency=sim.sampling_frequency,
    )
    dec.fit(pt, pos, spike_times_list, feat_list, is_training=is_training_pos)
    test_time = pt[~is_training_pos][::4]
    res = dec.predict(spike_times_list, feat_list, time=test_time)
    post = res["acausal_posterior"]
    if "state" in post.dims:
        post = post.sum("state")
    bins = np.asarray(res["position"].values, dtype=float)
    P = np.asarray(post.values, dtype=float)
    P = P / P.sum(axis=1, keepdims=True)
    decoded = P @ bins
    true_pos = np.interp(test_time, pt, pos[:, 0])
    rmse = float(np.sqrt(np.mean((decoded - true_pos) ** 2)))
    group_sizes = [int(gc.size) for gc in group_contacts]
    n_spk = [int(a.size) for a in spike_times_list]
    return {
        "n_groups": n_groups,
        "route": route,
        "contacts_per_group_min_max": [min(group_sizes), max(group_sizes)],
        "rmse_mean": round(rmse, 3),
        "spikes_per_group_min_max": [min(n_spk), max(n_spk)],
    }


def main():
    data = np.load(CACHE / "templates_Neuropixels-128_13x8.npz", allow_pickle=True)
    amplitude = data["amplitude"]
    contact_positions = np.asarray(data["contact_positions"])[:, :2]
    n_units = amplitude.shape[0]
    # order contacts by depth (y) so groups are contiguous bands of the shank
    contact_order = np.argsort(contact_positions[:, 1])
    place_centers = np.linspace(0.05 * TRACK, 0.95 * TRACK, n_units)
    sim = simulate_clusterless_from_amplitude_profile(
        amplitude_profile=amplitude,
        place_centers=place_centers,
        contact_positions=contact_positions,
        track_height=TRACK,
        n_runs=8,
        seed=7,
    )
    results = []
    for g in N_GROUPS:
        for route in ("noisy", "oracle"):
            r = decode_grouped(sim, contact_order, g, route=route)
            results.append(r)
            print(
                f"G={g:3d} {route:6s} "
                f"contacts/group={r['contacts_per_group_min_max']} "
                f"rmse={r['rmse_mean']:6.2f} spikes/grp={r['spikes_per_group_min_max']}"
            )
    OUT.write_text(json.dumps(results, indent=2))
    print("WROTE", OUT)


if __name__ == "__main__":
    main()
