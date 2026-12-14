"""model-checking.B1 / model-checking.E5 (same defect).

Claim: get_highest_posterior_threshold returns (x / const) * const, which is
not always x. For rows that do not sum to 1 the threshold can land one ulp
above the boundary bin, so ``posterior >= threshold`` drops that bin (and
every bin tied with it) and the region holds less than ``coverage``.

Reference: a float64 brute-force loop that takes the threshold to be the
boundary bin's own mass (no round trip).

Observed (main at 23369aa3, macOS arm64, NumPy from uv.lock), run with
``uv run python <this file>``:

  package file is under /Users/edeno/Documents/GitHub/non_local_detector/src
  float64 [[1.5234375, 0.2265625]], coverage 0.95:
      threshold 0.22656250000000003 (boundary bin 0.2265625), mask [True, False]
      region holds 0.8705 of the row, 1 bin instead of 2
  float32 [[1.52734375, 0.22265625]]: threshold 0.2226562649011612, returned as
      float64 (bin 0.22265625); get_HPD_spatial_coverage -> 1.0 (reference 2.0)
  ties [[0.25, 0.056640625, 0.056640625, 0.07421875]], coverage 0.8:
      threshold 0.05664062500000001; region holds 0.7411, both tied bins dropped
  posterior_consistency_hpd_overlap on the float64 row vs a flat row: 1.0
      (the same number either way here; the region size is what changes)
  rate, 20000 x 50 unnormalised rows (uniform * 0.3, seed 0):
      float64: threshold equals no bin in 8.96% of rows; above the boundary
               bin, and region short of coverage, in 4.45%; min held 0.9392
      float32: 8.69% / 4.32%; min held 0.9365
      the same rows normalised to sum 1: float64 0.00%; float32 0.01% (the
      float32 cumulative sum crossing float32(0.95), not the round trip: the
      density path shows the same 0.01%)
  rate, Dirichlet(1) rows scaled by U(0.1, 0.9) (a per-state slice):
      float64 3.20% of rows short; float32 4.09%
  _highest_density_threshold with unit widths: 0.00% short on unnormalised rows

See model-checking.B1_flat_rows.py for the worst case (all bins tied).
"""

import numpy as np
import xarray as xr

import non_local_detector
from non_local_detector.model_checking.highest_posterior_density import (
    _highest_density_threshold,
    get_highest_posterior_threshold,
    get_HPD_spatial_coverage,
)
from non_local_detector.model_checking.posterior_consistency import (
    posterior_consistency_hpd_overlap,
)

print("package file:", non_local_detector.__file__)
assert non_local_detector.__file__.startswith(
    "/Users/edeno/Documents/GitHub/non_local_detector/src"
)


def reference_threshold(row: np.ndarray, coverage: float) -> float:
    """Boundary bin's own mass: sort descending, accumulate in float64."""
    row = np.asarray(row, dtype=np.float64)
    order = np.sort(row)[::-1]
    total = order.sum()
    running = 0.0
    for value in order:
        running += value
        if running / total >= coverage:
            return float(value)
    return float(order[order > 0][-1])


# --- the reviewer's float64 case -------------------------------------------
p = np.array([[1.5234375, 0.2265625]])
t = get_highest_posterior_threshold(p, 0.95)
mask = p >= t[:, None]
print("float64 case: threshold", repr(float(t[0])), "mask", mask[0])
print("  reference threshold", reference_threshold(p[0], 0.95))
print("  region mass fraction", float((p * mask).sum() / p.sum()))

# --- float32 case -----------------------------------------------------------
p32 = np.array([[1.52734375, 0.22265625]], dtype=np.float32)
t32 = get_highest_posterior_threshold(p32, 0.95)
print("float32 case: threshold", repr(t32[0]), "dtype", t32.dtype, "mask", p32 >= t32[:, None])
post = xr.DataArray(
    p32, dims=("time", "position"), coords={"position": [0.5, 1.5]}
)
print("  get_HPD_spatial_coverage", get_HPD_spatial_coverage(post, t32), "(reference 2.0)")

# --- ties -------------------------------------------------------------------
ties = np.array([[0.25, 0.056640625, 0.056640625, 0.07421875]])
tt = get_highest_posterior_threshold(ties, 0.8)
mt = ties >= tt[:, None]
print("ties: threshold", repr(float(tt[0])), "mask", mt[0], "mass", float((ties * mt).sum() / ties.sum()))

# --- overlap ----------------------------------------------------------------
print(
    "overlap float64 case vs flat row:",
    posterior_consistency_hpd_overlap(p, np.array([[0.5, 0.5]])),
)


# --- how often --------------------------------------------------------------
def rate(q: np.ndarray, coverage: float = 0.95) -> None:
    t = get_highest_posterior_threshold(q, coverage)
    q64 = q.astype(np.float64)
    ref = np.array([reference_threshold(row, coverage) for row in q64])
    held = np.where(q >= t[:, None], q64, 0.0).sum(1) / q64.sum(1)
    above = t.astype(np.float64) > ref
    off = ~(t[:, None] == q).any(1)
    print(
        f"  {q.dtype}: threshold equals no bin {off.mean():.2%}; above boundary "
        f"bin {above.mean():.2%}; region short of coverage "
        f"{(held < coverage - 1e-9).mean():.2%}; min held {held.min():.4f}"
    )
    d = _highest_density_threshold(q, coverage, np.ones(q.shape[1]))
    held_d = np.where(q >= d[:, None], q64, 0.0).sum(1) / q64.sum(1)
    print(f"    density path with unit widths: short {(held_d < coverage - 1e-9).mean():.2%}")


rng = np.random.default_rng(0)
q = rng.random((20000, 50)) * 0.3
print("unnormalised uniform rows:")
rate(q)
rate(q.astype(np.float32))
print("the same rows normalised to sum 1:")
rate(q / q.sum(1, keepdims=True))
qn32 = q.astype(np.float32)
rate(qn32 / qn32.sum(1, keepdims=True))

rng = np.random.default_rng(1)
slice_ = rng.dirichlet(np.ones(50), 20000) * rng.uniform(0.1, 0.9, (20000, 1))
print("Dirichlet rows scaled by a state probability:")
rate(slice_)
rate(slice_.astype(np.float32))
