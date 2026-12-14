"""clusterless-kde-diffusion.E3: streamed diffusion kernel columns, rebuilt per block through a one-hot matmul.

Claim
-----
When the dense spatial kernel does not fit half of ``memory_budget`` (more than
8,192 bins at the 512 MiB default), ``_log_marked_field`` rebuilds every tile
of kernel columns from the eigenbasis for each spike block of each electrode
and chunk. A rebuild costs about 2 * n_bins * rank * tile flops, and half of
that multiplies the basis by a dense one-hot matrix where a row gather gives
the same numbers.

What this script does (no timing)
---------------------------------
1. Confirms the dense/streamed switch at the default budget.
2. Compares ``_kernel_columns`` with the same columns built from a row gather
   of the basis (no one-hot matrix, no first matmul) on a 2-D grid of 400 bins
   at full rank and a two-component grid.
3. Evaluates, with the package's own sizing helpers, the block size and the
   flop ratio (rebuild / product it feeds) for a 10,000-bin 2-D grid.

The per-block rebuild itself is read from the code: ``add_tile`` (the body of
the tile loop inside ``add_block``, the body of the block loop,
clusterless_diffusion.py:1092-1098 and 1242-1280) calls ``columns_of(start)``,
which is ``_kernel_columns`` whenever ``kernel is None`` (lines 962-975).

Observed (2026-11-19, main at 23369aa3, macOS arm64, JAX 0.9.0)
---------------------------------------------------------------
dense kernel fits at default budget: 8192 bins True, 8193 bins False.
gather-built columns vs _kernel_columns:
  connected 2-D grid, 484 bins, rank 484: bitwise equal True (max |diff| 0)
  two-room grid, 320 bins, 2 components, rank 320: bitwise equal True (0)
auto-selected rank on the 484-bin grid (2 cm bins, position_std sqrt(12.5)):
  484, the full basis, so a 10,000-bin grid of 2 cm bins also needs rank
  10,000 (the cutoff eigenvalue -ln(1e-6) / (position_std**2 / 2) = 2.21 is
  above the 2-D grid Laplacian's largest eigenvalue 8 / 2**2 = 2).
10,000-bin grid, rank 10,000, 24,576 padded encoding samples, 8,192 sources,
512 MiB budget: effective block 512 spikes; rebuild / product flops =
2 * rank / block = 39.1; the one-hot matmul is half of the rebuild.

Not measured: seconds. To measure at small size, time the second non-local
predict on a grid of about 2,000 bins with ``memory_budget`` just above and
just below ``8 * n_bins**2``.

Run: uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-kde-diffusion/clusterless-kde-diffusion.E3.py
"""

import jax
import jax.numpy as jnp
import numpy as np

import non_local_detector
from non_local_detector.environment import Environment
from non_local_detector.likelihoods.clusterless_diffusion import (
    _dense_kernel_fits,
    _effective_block,
    _kernel_columns,
)
from non_local_detector.likelihoods.common import padded_sample_count
from non_local_detector.likelihoods.diffusion import (
    FIELD_RESOLUTION,
    _component_mass_sum,
    cached_eigenbasis,
    cached_heat_kernel_eigenbasis,
    get_device_point_source_basis,
)

print("non_local_detector loaded from:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in (
    non_local_detector.__file__
)
print("jax", jax.__version__)

DEFAULT_BUDGET = 536_870_912
print(
    "dense kernel fits at default budget: 8192 bins",
    _dense_kernel_fits(8192, DEFAULT_BUDGET),
    "| 8193 bins",
    _dense_kernel_fits(8193, DEFAULT_BUDGET),
)

POSITION_STD = float(np.sqrt(12.5))


def gather_columns(eigvals, eigvecs, labels, sources, n_components):
    """``_kernel_columns`` without the one-hot matrix or its matmul."""
    coeff = jnp.exp(-(POSITION_STD**2 / 2.0) * eigvals)
    projected = eigvecs[sources].T  # what eigvecs.T @ onehot evaluates to
    smoothed = jnp.matmul(
        eigvecs, coeff[:, None] * projected, precision=jax.lax.Precision.HIGHEST
    )
    clipped = jnp.clip(smoothed, 0.0, None)
    # A unit mass at the source: 1 in its component, 0 in the others.
    in_mass = (
        jnp.arange(n_components)[:, None] == labels[sources][None, :]
    ).astype(eigvecs.dtype)
    cl_mass = _component_mass_sum(clipped, labels, n_components)
    scale = jnp.where(cl_mass > 0, in_mass / jnp.where(cl_mass > 0, cl_mass, 1.0), 0.0)
    columns = clipped * scale[labels]
    columns = jnp.where(
        columns >= FIELD_RESOLUTION * jnp.max(columns, axis=0, keepdims=True),
        columns,
        0.0,
    )
    return columns / jnp.sum(columns, axis=0, keepdims=True)


def compare(label, environment):
    n_bins = int(np.sum(environment.is_track_interior_))
    cached_eigenbasis(environment, n_bins)
    eigvals, eigvecs, labels, n_components = get_device_point_source_basis(
        environment, n_bins
    )
    sources = jnp.arange(n_bins, dtype=jnp.int32)
    production = np.asarray(
        _kernel_columns(
            eigvals,
            eigvecs,
            labels,
            sources,
            position_std=POSITION_STD,
            n_components=n_components,
        )
    )
    gathered = np.asarray(
        jax.jit(gather_columns, static_argnames="n_components")(
            eigvals, eigvecs, labels, sources, n_components=n_components
        )
    )
    print(
        f"{label}: {n_bins} bins, {n_components} component(s), rank {eigvecs.shape[1]}:"
        f" bitwise equal {np.array_equal(production, gathered)},"
        f" max |diff| {np.max(np.abs(production - gathered)):.3g},"
        f" column sums in [{production.sum(0).min():.6f}, {production.sum(0).max():.6f}]"
    )


grid = np.stack(np.meshgrid(np.arange(1.0, 40, 2), np.arange(1.0, 40, 2)), -1).reshape(
    -1, 2
)
compare(
    "connected 20 x 20 grid",
    Environment(
        place_bin_size=2.0, position_range=[(0.0, 40.0), (0.0, 40.0)]
    ).fit_place_grid(grid, infer_track_interior=False),
)
# Two rooms separated by an unvisited strip: two connected components.
two_rooms = grid[(grid[:, 0] < 16) | (grid[:, 0] > 24)]
compare(
    "two-room grid",
    Environment(
        place_bin_size=2.0, position_range=[(0.0, 40.0), (0.0, 40.0)]
    ).fit_place_grid(two_rooms, infer_track_interior=True),
)

auto_environment = Environment(
    place_bin_size=2.0, position_range=[(0.0, 40.0), (0.0, 40.0)]
).fit_place_grid(grid, infer_track_interior=False)
print(
    "auto-selected rank at position_std sqrt(12.5) on the 484-bin grid:",
    cached_heat_kernel_eigenbasis(auto_environment, POSITION_STD)[1].shape[1],
)

n_bins, rank = 10_000, 10_000
n_enc = padded_sample_count(24_000)
n_sources = padded_sample_count(8_000)
block = _effective_block(DEFAULT_BUDGET, n_enc, n_sources, n_bins, 10_000)
print(
    f"10,000-bin grid, rank {rank}: padded encoding samples {n_enc}, sources "
    f"{n_sources}, effective block {block}; rebuild / product flops = "
    f"2 * rank / block = {2 * rank / block:.1f}"
)
