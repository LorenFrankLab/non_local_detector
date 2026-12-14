# likelihoods-sorted.B1
#
# Claim: with the default rank=None on a grid that is fine relative to
# position_std, fit_sorted_spikes_diffusion_encoding_model truncates the heat
# kernel at mode weight 1e-6. Only occupancy is cut at FIELD_RESOLUTION; each
# neuron's diffused spike field is not, so its truncation noise is divided by
# occupancy and stored as a firing rate away from the place field, and in
# never-visited bins whose occupancy noise happens to pass the cut.
#
# Reference: a float64 dense heat kernel scipy.linalg.expm(-t L) applied to the
# same binned count fields (L is the package's Laplacian; the claim is about the
# rank truncation and the missing spike-field cut, not about L).
#
# Run from the repository root:
#   uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-sorted/likelihoods-sorted.B1.py
#
# Observed output (2026-11-19, main at 23369aa3, macOS arm64 CPU): see the
# bottom of this file.

import numpy as np
import scipy.linalg

import non_local_detector
from non_local_detector.environment import Environment
from non_local_detector.likelihoods.common import RATE_EPS_HZ
from non_local_detector.likelihoods.diffusion import (
    FIELD_RESOLUTION,
    environment_graph,
    heat_kernel_rank,
)
from non_local_detector.likelihoods.sorted_spikes_diffusion import (
    fit_sorted_spikes_diffusion_encoding_model,
    pixellate_interior_fields,
    predict_sorted_spikes_diffusion_log_likelihood,
)

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__

POSITION_STD = 6.0


def simulate(seed: int = 0):
    rng = np.random.default_rng(seed)
    dt = 0.002
    time = np.arange(20_000) * dt  # 40 s at 500 Hz
    position = np.clip(
        50 + 50 * np.sin(2 * np.pi * time / 4.0) + rng.normal(0, 0.5, time.size),
        0,
        100,
    )
    in_field = (position >= 20.0) & (position <= 30.0)
    spikes = time[in_field & (rng.random(time.size) < 20.0 * dt)]
    return time, position, spikes


def fit(env, time, position, spikes, rank):
    return fit_sorted_spikes_diffusion_encoding_model(
        time,
        position[:, None],
        [spikes],
        env,
        position_std=POSITION_STD,
        rank=rank,
        disable_progress_bar=True,
    )


def reference_rate(env, time, position, spikes):
    """Smoothed counts over smoothed exposure with a float64 dense kernel."""
    environment_graph(env)
    graph, node_order, bin_sizes = environment_graph(env)
    laplacian = env.get_cached("diffusion_laplacian")
    if laplacian is None:  # cache key name is private; fall back to rebuilding
        from non_local_detector.likelihoods.diffusion import build_laplacian

        laplacian = build_laplacian(graph)
    kernel = scipy.linalg.expm(-(POSITION_STD**2 / 2.0) * laplacian.toarray())
    occupancy_field, spike_fields, _ = pixellate_interior_fields(
        time,
        position[:, None],
        [spikes],
        env,
        node_order,
        np.ones(time.size),
        disable_progress_bar=True,
    )
    smoothed_occupancy = kernel @ occupancy_field
    smoothed_spikes = kernel @ spike_fields[0]
    return smoothed_spikes, smoothed_occupancy


def main():
    time, position, spikes = simulate()
    print(f"n_spikes = {spikes.size}, mean rate = {spikes.size / 40.0:.2f} Hz")

    env = Environment(place_bin_size=0.5, infer_track_interior=False)
    env.fit_place_grid(np.linspace(0, 200, 1000)[:, None])
    interior = env.is_track_interior_.ravel()
    n_interior = int(interior.sum())
    centers = env.place_bin_centers_[interior, 0]
    environment_graph(env)
    laplacian = None
    for key in ("diffusion_laplacian", "_diffusion_laplacian"):
        laplacian = env.get_cached(key)
        if laplacian is not None:
            break
    if laplacian is None:
        from non_local_detector.likelihoods.diffusion import build_laplacian

        laplacian = build_laplacian(environment_graph(env)[0])
    resolved = heat_kernel_rank(laplacian, POSITION_STD)
    print(f"n_interior = {n_interior}, heat_kernel_rank(sigma=6) = {resolved}")

    auto = fit(env, time, position, spikes, None)
    full = fit(env, time, position, spikes, n_interior)
    pf_auto = np.asarray(auto["place_fields"])[0, interior]
    pf_full = np.asarray(full["place_fields"])[0, interior]
    occ_auto = np.asarray(auto["occupancy"])
    occ_full = np.asarray(full["occupancy"])

    ref_spikes, ref_occ = reference_rate(env, time, position, spikes)
    ref_rate = np.where(ref_occ > 0, ref_spikes / np.where(ref_occ > 0, ref_occ, 1), 0)

    print(f"RATE_EPS_HZ = {RATE_EPS_HZ:.3g}, FIELD_RESOLUTION = {FIELD_RESOLUTION:.3g}")
    print(
        f"peak rate: auto {pf_auto.max():.3f} Hz, full {pf_full.max():.3f} Hz, "
        f"float64 expm reference {ref_rate[centers < 100].max():.3f} Hz"
    )

    def summarize(label, mask):
        a, f, r = pf_auto[mask], pf_full[mask], ref_rate[mask]
        at_floor_full = np.mean(f == RATE_EPS_HZ)
        at_floor_auto = np.mean(a == RATE_EPS_HZ)
        print(
            f"{label}: {mask.sum()} bins | float64 reference max {r.max():.3g} Hz | "
            f"full rank: max {f.max():.3g} Hz, at floor {at_floor_full:.0%} | "
            f"rank=None: max {a.max():.3g} Hz, median {np.median(a):.3g} Hz, "
            f"at floor {at_floor_auto:.0%}"
        )

    summarize("in field 20-30 cm      ", (centers > 20) & (centers < 30))
    summarize("visited 60-80 cm       ", (centers > 60) & (centers < 80))
    summarize("visited 80-100 cm      ", (centers > 80) & (centers < 100))
    summarize("unvisited 100-115 cm   ", (centers > 100) & (centers < 115))
    summarize("unvisited 115-135 cm   ", (centers > 115) & (centers < 135))
    summarize("unvisited > 135 cm     ", centers > 135)

    rel_occ_auto = occ_auto / occ_auto.max()
    rel_occ_full = occ_full / occ_full.max()
    unvisited = centers > 101.0
    passed_auto = unvisited & (rel_occ_auto >= FIELD_RESOLUTION) & (occ_auto > 0)
    passed_full = unvisited & (rel_occ_full >= FIELD_RESOLUTION) & (occ_full > 0)
    print(
        "unvisited bins (>101 cm) whose occupancy passes the 1e-6 cut: "
        f"rank=None {passed_auto.sum()} (farthest {centers[passed_auto].max():.2f} cm), "
        f"full rank {passed_full.sum()} (farthest {centers[passed_full].max():.2f} cm)"
    )
    far = centers > 116.0
    print(
        f"bins past 116 cm: rank=None max rate {pf_auto[far].max():.3g} Hz at "
        f"{centers[far][np.argmax(pf_auto[far])]:.2f} cm; "
        f"full rank max {pf_full[far].max():.3g} Hz"
    )
    # Nats per decode spike that the spurious rate is worth against the floor.
    worst_visited = (centers > 80) & (centers < 100)
    gain = np.log(pf_auto[worst_visited].max() / RATE_EPS_HZ)
    print(
        "largest log(rate / RATE_EPS_HZ) in visited 80-100 cm at rank=None: "
        f"{gain:.1f} nats per spike; "
        f"log(peak / that rate) = {np.log(pf_auto.max() / pf_auto[worst_visited].max()):.1f} nats"
    )
    for seed in (1, 2, 3):
        t2, p2, s2 = simulate(seed)
        a2 = np.asarray(fit(env, t2, p2, s2, None)["place_fields"])[0, interior]
        f2 = np.asarray(fit(env, t2, p2, s2, n_interior)["place_fields"])[0, interior]
        print(
            f"seed {seed}: past 116 cm, rank=None max {a2[far].max():.3g} Hz, "
            f"full rank max {f2[far].max():.3g} Hz; visited 80-100 cm, "
            f"rank=None max {a2[worst_visited].max():.3g} Hz, "
            f"full rank max {f2[worst_visited].max():.3g} Hz"
        )


def laplacian_of(env):
    from non_local_detector.likelihoods.diffusion import build_laplacian

    return build_laplacian(environment_graph(env)[0])


def reach():
    """Which bin size / bandwidth pairs take the truncated path at rank=None."""
    print("\nreach: heat_kernel_rank at rank=None (None means the dense basis)")
    for bin_size, sigma in (
        (2.0, float(np.sqrt(12.5))),
        (2.0, 6.0),
        (1.0, 6.0),
        (1.0, 10.0),
        (0.5, 6.0),
    ):
        env = Environment(place_bin_size=bin_size, infer_track_interior=False)
        env.fit_place_grid(np.linspace(0, 200, 1000)[:, None])
        n = int(env.is_track_interior_.sum())
        print(
            f"  1-D 200 cm, bin {bin_size} cm, position_std {sigma:.2f}: "
            f"{heat_kernel_rank(laplacian_of(env), sigma)} of {n}"
        )
    grid = np.stack(
        np.meshgrid(np.linspace(0, 80, 60), np.linspace(0, 80, 60)), axis=-1
    ).reshape(-1, 2)
    for bin_size, sigma in (
        (2.0, float(np.sqrt(12.5))),
        (2.0, 6.0),
        (2.0, 8.0),
        (1.0, float(np.sqrt(12.5))),
        (1.0, 6.0),
    ):
        env = Environment(place_bin_size=bin_size, infer_track_interior=False)
        env.fit_place_grid(grid)
        n = int(env.is_track_interior_.sum())
        print(
            f"  2-D 80x80 cm, bin {bin_size} cm, position_std {sigma:.2f}: "
            f"{heat_kernel_rank(laplacian_of(env), sigma)} of {n}"
        )


def decode_effect():
    """Does the noise move a non-local decode? Ten cells tiling the visited half."""
    print("\ndecode effect: 10 cells with fields at 5..95 cm, animal on 0-100 cm")
    rng = np.random.default_rng(10)
    dt = 0.002
    time = np.arange(20_000) * dt
    position = np.clip(
        50 + 50 * np.sin(2 * np.pi * time / 4.0) + rng.normal(0, 0.5, time.size),
        0,
        100,
    )
    field_centers = np.linspace(5, 95, 10)
    spikes = [
        time[
            rng.random(time.size)
            < 20.0 * np.exp(-((position - c) ** 2) / (2 * 5.0**2)) * dt
        ]
        for c in field_centers
    ]
    env = Environment(place_bin_size=0.5, infer_track_interior=False)
    env.fit_place_grid(np.linspace(0, 200, 1000)[:, None])
    interior = env.is_track_interior_.ravel()
    n_interior = int(interior.sum())
    centers = env.place_bin_centers_[interior, 0]
    # Past 116 cm: 16 cm (2.7 position_std) beyond the last visited position,
    # the range the CHANGELOG entry for the occupancy floor reports.
    never = centers > 116.0
    time_edges = np.arange(0.0, 20.0 + 1e-9, 0.02)  # 20 ms bins over the first 20 s
    counts = np.stack(
        [np.histogram(s, time_edges)[0] for s in spikes], axis=1
    ).sum(axis=1)
    for label, rank in (("rank=None", None), ("full rank", n_interior)):
        model = fit_sorted_spikes_diffusion_encoding_model(
            time,
            position[:, None],
            spikes,
            env,
            position_std=POSITION_STD,
            rank=rank,
            disable_progress_bar=True,
        )
        pf = np.asarray(model["place_fields"])[:, interior]
        log_likelihood = np.asarray(
            predict_sorted_spikes_diffusion_log_likelihood(
                None, None, spikes, **model, time_edges=time_edges, is_local=False
            ),
            dtype=np.float64,
        )
        has_spike = counts > 0
        posterior = np.exp(log_likelihood - log_likelihood.max(axis=1, keepdims=True))
        posterior /= posterior.sum(axis=1, keepdims=True)
        mass_never = posterior[:, never].sum(axis=1)
        argmax_never = never[np.argmax(log_likelihood, axis=1)]
        print(
            f"  {label}: max rate past 116 cm {pf[:, never].max():.3g} Hz "
            f"(cell-bins above 1e-3 Hz: {(pf[:, never] > 1e-3).sum()}, "
            f"above floor: {(pf[:, never] > RATE_EPS_HZ).sum()} of {pf[:, never].size}); "
            f"time bins with spikes {has_spike.sum()}, of which likelihood peaks past "
            f"116 cm {argmax_never[has_spike].sum()}, flat-prior posterior "
            f"mass past 116 cm: max {mass_never[has_spike].max():.3g}, "
            f"mean {mass_never[has_spike].mean():.3g}"
        )


def detector_path():
    """The same single-cell scenario through SortedSpikesDecoder.fit."""
    from non_local_detector import SortedSpikesDecoder

    print("\ndetector path: SortedSpikesDecoder(sorted_spikes_diffusion)")
    time, position, spikes = simulate()
    fields = {}
    for label, params in (
        ("rank=None", {"position_std": POSITION_STD}),
        ("full rank", {"position_std": POSITION_STD, "rank": 400}),
    ):
        env = Environment(place_bin_size=0.5, position_range=[(0.0, 200.0)])
        decoder = SortedSpikesDecoder(
            environments=[env],
            sorted_spikes_algorithm="sorted_spikes_diffusion",
            sorted_spikes_algorithm_params=params,
            sampling_frequency=500.0,
            infer_track_interior=False,
        )
        decoder.fit(time, position[:, None], [spikes])
        (model,) = decoder.encoding_model_.values()
        fitted_env = model["environment"]
        interior = fitted_env.is_track_interior_.ravel()
        centers = fitted_env.place_bin_centers_[interior, 0]
        fields[label] = np.asarray(model["place_fields"])[0, interior]
        visited = (centers > 80) & (centers < 100)
        far = centers > 116
        print(
            f"  {label}: n_interior {interior.sum()}, visited 80-100 cm max "
            f"{fields[label][visited].max():.3g} Hz, past 116 cm max "
            f"{fields[label][far].max():.3g} Hz"
        )


if __name__ == "__main__":
    main()
    reach()
    decode_effect()
    detector_path()

# ---------------------------------------------------------------------------
# Observed output (2026-11-19, main at 23369aa3, JAX 0.9.0, macOS arm64 CPU,
# float32):
#
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
# n_spikes = 58, mean rate = 1.45 Hz
# n_interior = 400, heat_kernel_rank(sigma=6) = 57
# RATE_EPS_HZ = 5e-13, FIELD_RESOLUTION = 1e-06
# peak rate: auto 11.760 Hz, full 11.760 Hz, float64 expm reference 11.760 Hz
# in field 20-30 cm      : 20 bins | float64 reference max 11.8 Hz | full rank: max 11.8 Hz, at floor 0% | rank=None: max 11.8 Hz, median 10.9 Hz, at floor 0%
# visited 60-80 cm       : 40 bins | float64 reference max 4.78e-06 Hz | full rank: max 4.78e-06 Hz, at floor 22% | rank=None: max 4.92e-06 Hz, median 1.05e-07 Hz, at floor 35%
# visited 80-100 cm      : 40 bins | float64 reference max 1.18e-15 Hz | full rank: max 5e-13 Hz, at floor 100% | rank=None: max 1.76e-07 Hz, median 5e-13 Hz, at floor 52%
# unvisited 100-115 cm   : 30 bins | float64 reference max 3.72e-29 Hz | full rank: max 5e-13 Hz, at floor 100% | rank=None: max 3.59e-06 Hz, median 4.87e-08 Hz, at floor 47%
# unvisited 115-135 cm   : 40 bins | float64 reference max 9.38e-40 Hz | full rank: max 5e-13 Hz, at floor 100% | rank=None: max 0.0425 Hz, median 5e-13 Hz, at floor 60%
# unvisited > 135 cm     : 130 bins | float64 reference max 1.05e-52 Hz | full rank: max 5e-13 Hz, at floor 100% | rank=None: max 5e-13 Hz, median 5e-13 Hz, at floor 100%
# unvisited bins (>101 cm) whose occupancy passes the 1e-6 cut: rank=None 58 (farthest 129.75 cm), full rank 57 (farthest 129.25 cm)
# bins past 116 cm: rank=None max rate 0.0425 Hz at 129.75 cm; full rank max 5e-13 Hz
# largest log(rate / RATE_EPS_HZ) in visited 80-100 cm at rank=None: 12.8 nats per spike; log(peak / that rate) = 18.0 nats
# seed 1: past 116 cm, rank=None max 0.0624 Hz, full rank max 5e-13 Hz; visited 80-100 cm, rank=None max 2.61e-07 Hz, full rank max 5e-13 Hz
# seed 2: past 116 cm, rank=None max 0.0015 Hz, full rank max 5e-13 Hz; visited 80-100 cm, rank=None max 3.44e-08 Hz, full rank max 5e-13 Hz
# seed 3: past 116 cm, rank=None max 0.078 Hz, full rank max 5e-13 Hz; visited 80-100 cm, rank=None max 3.25e-07 Hz, full rank max 5e-13 Hz
#
# reach: heat_kernel_rank at rank=None (None means the dense basis)
#   1-D 200 cm, bin 2.0 cm, position_std 3.54: None of 100
#   1-D 200 cm, bin 2.0 cm, position_std 6.00: None of 100
#   1-D 200 cm, bin 1.0 cm, position_std 6.00: None of 200
#   1-D 200 cm, bin 1.0 cm, position_std 10.00: 34 of 200
#   1-D 200 cm, bin 0.5 cm, position_std 6.00: 57 of 400
#   2-D 80x80 cm, bin 2.0 cm, position_std 3.54: None of 1600
#   2-D 80x80 cm, bin 2.0 cm, position_std 6.00: None of 1600
#   2-D 80x80 cm, bin 2.0 cm, position_std 8.00: 269 of 1600
#   2-D 80x80 cm, bin 1.0 cm, position_std 3.54: None of 4195
#   2-D 80x80 cm, bin 1.0 cm, position_std 6.00: 441 of 4195
#
# decode effect: 10 cells with fields at 5..95 cm, animal on 0-100 cm
#   rank=None: max rate past 116 cm 17 Hz (cell-bins above 1e-3 Hz: 105, above floor: 176 of 1680); time bins with spikes 361, of which likelihood peaks past 116 cm 56, flat-prior posterior mass past 116 cm: max 0.37, mean 0.0545
#   full rank: max rate past 116 cm 17 Hz (cell-bins above 1e-3 Hz: 70, above floor: 199 of 1680); time bins with spikes 361, of which likelihood peaks past 116 cm 56, flat-prior posterior mass past 116 cm: max 0.362, mean 0.0532
#
# detector path: SortedSpikesDecoder(sorted_spikes_diffusion)
#   rank=None: n_interior 400, visited 80-100 cm max 1.76e-07 Hz, past 116 cm max 0.0425 Hz
#   full rank: n_interior 400, visited 80-100 cm max 5e-13 Hz, past 116 cm max 5e-13 Hz
