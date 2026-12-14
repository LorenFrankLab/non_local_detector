"""likelihoods-common.E2 -- zero-padded spike rows are repaired in log space, and each flagged count compiles.

Claim
-----
``compute_local_log_likelihood`` (clusterless_kde.py:2249-2286) pads each
electrode's spike positions with ZERO rows to a power of two and evaluates the
occupancy density there with ``true_kde_log_density`` (no ``keys``, so every
point is scaled by the kernel's peak). When every occupancy sample is more than
about 11-12 bandwidths from the coordinate origin, each padding row's scaled
sum underflows, the row is flagged, and ``_repair_in_log_space``
(kernel_density.py:896-902) re-evaluates it in log space against every
occupancy sample. The write-back ``values.at[index].set(exact[: index.size])``
uses the UNPADDED index, so it compiles a slice and a scatter for every distinct
flagged count. Padding rows carry the dropped row id, so their densities are
never used.

Nothing is timed. Part A checks the flags on one call. Part B decodes the same
2-D recording twice through ``NonLocalClusterlessDetector.predict``: once with
the arena at [0, 90]^2 and once translated to [105, 195]^2 (same spikes, same
shapes), and counts repaired rows and XLA compilations.

Run from the repository root:

    uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-common/likelihoods-common.E2.py

Observed (main at 23369aa3, 2026-11-19, macOS arm64 CPU, JAX 0.9.0):

    A  zero-padded: flagged real rows 0/600, flagged padding rows 424/424
    A  edge-padded: flagged real rows 0/600, flagged padding rows 0/424
    A  a row farther than 12.1 bandwidths (42 cm at 3.5 cm) from every one of
       2,000 (or 1,000,000) equal-weight samples is always flagged
    B  arena [0, 90]^2: 40 local occupancy calls (electrode x chunk), 164 interior
       state bins, state probabilities sum to 1: True
         calls that repaired rows: 0; padding rows repaired 0, real rows repaired 0
         XLA compilations during predict: 74   (first decode: every shared kernel)
    B  arena [105, 195]^2: 40 local occupancy calls, 164 interior state bins,
       state probabilities sum to 1: True
         calls that repaired rows: 37 (2080 padded spike rows in them); padding
         rows repaired 736, real rows repaired 0; distinct flagged counts 20
         XLA compilations during predict: 164  (all of them new: same shapes as
         the origin decode, which had just compiled everything it shares)
    B  compiled by the translated decode, after the origin decode (name: count):
         broadcast_in_dim 26, add 24, select_n 24, _broadcast_arrays 21,
         scatter 20, dynamic_slice 19, _squeeze 19, gather 6,
         log_space_kde_log_density 5
    B  arena [0, 90]^2, n_chunks=7 (after its n_chunks=10 decode): 89
       compilations (new chunk shapes); padding rows repaired 0
    B  arena [105, 195]^2, n_chunks=7 (after its n_chunks=10 decode and the origin
       arena's n_chunks=7 decode): 78 compilations; padding rows repaired 448,
       distinct flagged counts 21

So translating the arena away from the coordinate origin, with nothing else
changed, makes 35% of the padded spike rows (every padding row) go through a
second, log-space occupancy pass, and compiles about eight small kernels per
distinct flagged count.

Expected after a fix (for example edge padding of the spike positions, or a
scatter through the padded index): the translated arena repairs no padding row
and compiles nothing the first decode did not; the assertions at the bottom
then pass.

To measure the cost at small size: time the second (warm) ``predict`` of each
arena below with 32 electrodes, 20,000 bins and n_chunks=20, and separately the
first ``predict`` with a new n_chunks (new padding counts), on CPU and a GPU.
"""

import logging
from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np

import non_local_detector
import non_local_detector.likelihoods.clusterless_kde as clusterless_kde
import non_local_detector.likelihoods.common.kernel_density as kernel_density
from non_local_detector import time_edges_from_centers
from non_local_detector.environment import Environment
from non_local_detector.likelihoods.common.padding import pad_rows
from non_local_detector.models import NonLocalClusterlessDetector

print("non_local_detector.__file__ =", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__
print("jax", jax.__version__)

# ---------------------------------------------------------------- Part A
rng = np.random.default_rng(0)
samples = rng.uniform(100.0, 200.0, size=(2_000, 2)).astype(np.float32)
real = rng.uniform(100.0, 200.0, size=(600, 2)).astype(np.float32)
std = jnp.full(2, 3.5)
weights = jnp.ones(samples.shape[0])
for label, points in (
    ("zero-padded", pad_rows(real, 1_024)),
    ("edge-padded", np.pad(real, ((0, 424), (0, 0)), mode="edge")),
):
    _, flags = kernel_density._compiled_scaled_kde_log_density(
        jnp.asarray(points), jnp.asarray(samples), std, 1_024, weights, None
    )
    flags = np.asarray(flags)
    print(
        f"A  {label}: flagged real rows {int(flags[:600].sum())}/600, "
        f"flagged padding rows {int(flags[600:].sum())}/424"
    )
# Smallest distance from the origin at which a zero row is flagged, in bandwidths.
tiny, eps = float(np.finfo(np.float32).tiny), float(np.finfo(np.float32).eps)
for n_samples in (2_000, 1_000_000):
    threshold = np.sqrt(-2.0 * np.log(n_samples * tiny / (4 * eps) / n_samples))
    print(
        f"A  a row farther than {threshold:.1f} bandwidths "
        f"({3.5 * threshold:.0f} cm at 3.5 cm) from every one of {n_samples:,} "
        "equal-weight samples is always flagged"
    )

# ---------------------------------------------------------------- Part B
compilations: list[str] = []


class _Compilations(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if message.startswith("Finished XLA compilation of"):
            compilations.append(message.split(" of ")[1].split(" in ")[0])


jax.config.update("jax_log_compiles", True)
jax_logger = logging.getLogger("jax")
for handler in list(jax_logger.handlers):  # JAX's own stderr handler
    jax_logger.removeHandler(handler)
jax_logger.addHandler(_Compilations())
jax_logger.propagate = False

repairs: list[tuple[int, int, int, int]] = []
in_local_occupancy = False
original_repair = kernel_density._repair_in_log_space
original_true_density = clusterless_kde.true_kde_log_density


def counting_repair(values, needs_log_space, points, *args):
    if in_local_occupancy and needs_log_space.any():
        is_padding = np.all(np.asarray(points) == 0.0, axis=1)
        repairs.append(
            (
                int(is_padding.size),
                int(is_padding.sum()),
                int(needs_log_space.sum()),
                int((needs_log_space & is_padding).sum()),
            )
        )
    return original_repair(values, needs_log_space, points, *args)


def local_occupancy_density(*args, **kwargs):
    global in_local_occupancy
    in_local_occupancy = True
    try:
        return original_true_density(*args, **kwargs)
    finally:
        in_local_occupancy = False


kernel_density._repair_in_log_space = counting_repair
clusterless_kde.true_kde_log_density = local_occupancy_density

sampling_frequency, n_time, n_electrodes = 500.0, 6_000, 4
position_time = np.arange(n_time) / sampling_frequency
trajectory = 45.0 + 45.0 * np.stack(
    [
        np.sin(2 * np.pi * 0.37 * position_time),
        np.sin(2 * np.pi * 0.53 * position_time + 0.7),
    ],
    axis=1,
)
spike_times = [
    np.sort(rng.uniform(position_time[1], position_time[-2], size=360))
    for _ in range(n_electrodes)
]
marks = [rng.normal(100.0, 20.0, size=(360, 4)) for _ in range(n_electrodes)]
time_edges = time_edges_from_centers(position_time)


def decode(offset: float, n_chunks: int) -> dict[str, object]:
    position = trajectory + offset
    detector = NonLocalClusterlessDetector(
        environments=[Environment(place_bin_size=10.0)],
        clusterless_algorithm="clusterless_kde",
        clusterless_algorithm_params={"disable_progress_bar": True},
        sampling_frequency=sampling_frequency,
    )
    detector.fit(position_time, position, spike_times, marks)
    repairs.clear()
    compilations.clear()
    results = detector.predict(
        spike_times,
        marks,
        time_edges=time_edges,
        position=position,
        position_time=position_time,
        n_chunks=n_chunks,
    )
    calls = list(repairs)
    state_probabilities = results.acausal_state_probabilities.values
    return {
        "local_calls": n_chunks * n_electrodes,
        "repair_calls": len(calls),
        "rows": sum(call[0] for call in calls),
        "repaired_padding": sum(call[3] for call in calls),
        "repaired_real": sum(call[2] - call[3] for call in calls),
        "distinct_counts": len({call[2] for call in calls}),
        "compiled": Counter(compilations),
        "n_interior_bins": int(detector.state_space_.is_track_interior.sum()),
        "valid": bool(np.allclose(state_probabilities.sum(axis=1), 1.0, atol=1e-4)),
    }


outcome = {}
# The origin arena runs first, so every kernel both decodes share is compiled.
for label, offset in (("arena [0, 90]^2", 0.0), ("arena [105, 195]^2", 105.0)):
    outcome[label] = decode(offset, n_chunks=10)
    result = outcome[label]
    print(
        f"B  {label}: {result['local_calls']} local occupancy calls "
        f"(electrode x chunk), {result['n_interior_bins']} interior state bins, "
        f"state probabilities sum to 1: {result['valid']}"
    )
    print(
        f"     calls that repaired rows: {result['repair_calls']} "
        f"({result['rows']} padded spike rows in them); "
        f"padding rows repaired {result['repaired_padding']}, "
        f"real rows repaired {result['repaired_real']}; "
        f"distinct flagged counts {result['distinct_counts']}"
    )
    print(
        f"     XLA compilations during predict: {sum(result['compiled'].values())}"
    )
translated = outcome["arena [105, 195]^2"]
print("B  compiled by the translated decode, after the origin decode (name: count):")
for name, count in translated["compiled"].most_common():
    print(f"     {name}: {count}")

# A new chunking gives new padding counts: what compiles then, in each arena?
for label, offset in (("arena [0, 90]^2", 0.0), ("arena [105, 195]^2", 105.0)):
    result = decode(offset, n_chunks=7)
    print(
        f"B  {label}, n_chunks=7 (after its n_chunks=10 decode"
        + (" and the origin arena's n_chunks=7 decode" if offset else "")
        + f"): {sum(result['compiled'].values())} compilations; "
        f"padding rows repaired {result['repaired_padding']}, "
        f"distinct flagged counts {result['distinct_counts']}"
    )

# The checks a fix has to pass.
assert translated["repaired_padding"] == 0, "padding rows were repaired in log space"
assert sum(translated["compiled"].values()) == 0, "translation alone compiled kernels"
