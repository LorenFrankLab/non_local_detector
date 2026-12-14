# Finding clusterless-gmm-glm.B1
#
# Claim: GMM component means are one float32 contraction over all samples
# (gmm.py:413, jnp.matmul(resp.T, X) / nk), so with 1e5-1e6 nearly equal rows in
# one component (animal sitting at a reward well) the mean is off by 0.1-1 % of
# its coordinate (0.1-2 cm at 300 cm), comparable to the default 1 cm component
# width, and this is reachable through a detector fit (the occupancy mixture).
#
# Run from the repository root (about 1 minute, under 1 GB):
#   uv run python .claude/docs/reviews/2026-11-19-module-review/repro/clusterless-gmm-glm/clusterless-gmm-glm.B1.py
#
# Result (macOS arm64, XLA CPU, JAX 0.9.0, float32): PARTLY CONFIRMED.
# The error is real but its size depends on which matmul kernel the shapes
# select. One component (K=1) is a plain dot product and is off by 0.25 cm at
# 1e5 rows and 1.9 cm at 5e5 rows. With the detector's 32 occupancy components
# and 1-D position it stays below 5e-4 cm up to 2e5 rows in one component and
# reaches 0.04-0.12 cm at 3e5-5e5 rows; with 2-D position it is below 4e-5 cm
# at 1e6 rows. Through NonLocalClusterlessDetector.fit the well component's mean
# is off by 2.3e-4 cm with 183,000 rows (20 min at 500 Hz) and 2.5e-2 cm with
# 366,000 rows (40 min; 2 % of its 1.15 cm sd), which moves the log occupancy at
# the bin centers by at most 0.052 nats.
# The observed output is pasted at the bottom of this file.
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

import non_local_detector
from non_local_detector import Environment, NonLocalClusterlessDetector
from non_local_detector.likelihoods.gmm import (
    GaussianMixtureModel,
    _estimate_gaussian_parameters,
)

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__
print("jax", jax.__version__, "backend", jax.default_backend(), "x64", jax.config.jax_enable_x64)

WELL = 300.37

print("\n[1] _estimate_gaussian_parameters, K=1, all responsibilities one (the claim's check)")
print("    n_rows  jitter sd   float64 mean   float32 M-step mean   abs error (cm)   variance (float64 ref)")
for jitter in (0.01, 0.5):
    for n_rows in (10_000, 100_000, 500_000):
        rng = np.random.default_rng(0)
        X = (WELL + jitter * rng.standard_normal((n_rows, 1))).astype(np.float32)
        reference = X.astype(np.float64).mean()
        _, means, covariances = _estimate_gaussian_parameters(
            jnp.asarray(X), jnp.ones((n_rows, 1), jnp.float32), 0.0, "full"
        )
        print(
            f"  {n_rows:8d}  {jitter:9.2f}  {reference:13.6f}  {float(means[0, 0]):19.6f}  "
            f"{abs(float(means[0, 0]) - reference):14.3e}  "
            f"{float(covariances[0, 0, 0]):.4e} ({X.astype(np.float64).var():.4e})"
        )

print("\n[2] Same function, K one-hot components: component 0 holds n_well rows at")
print("    300.37 +/- 0.5, the others share 100,000 uniform(0, 250) rows, interleaved.")
print("    Error of component 0's mean against the float64 mean of its rows (cm).")
print("      K   n_well   1-D position   2-D position")
for n_components in (2, 32):
    for n_well in (100_000, 200_000, 300_000, 500_000, 1_000_000):
        rng = np.random.default_rng(1)
        well = (WELL + 0.5 * rng.standard_normal((n_well, 1))).astype(np.float32)
        track = rng.uniform(0.0, 250.0, (100_000, 1)).astype(np.float32)
        X = np.concatenate([well, track])
        labels = np.concatenate(
            [np.zeros(n_well, int), 1 + (np.arange(100_000) % (n_components - 1))]
        )
        order = rng.permutation(len(X))
        X, labels = X[order], labels[order]
        resp = np.zeros((len(X), n_components), np.float32)
        resp[np.arange(len(X)), labels] = 1.0
        errors = []
        for n_dims in (1, 2):
            XD = np.repeat(X, n_dims, axis=1)
            _, means, _ = _estimate_gaussian_parameters(
                jnp.asarray(XD), jnp.asarray(resp), 1.0, "full"
            )
            errors.append(
                abs(float(means[0, 0]) - XD[labels == 0, 0].astype(np.float64).mean())
            )
        print(f"    {n_components:3d}  {n_well:7d}  {errors[0]:12.3e}  {errors[1]:13.3e}")

print("\n[3] GaussianMixtureModel.fit, K=2, reg_covar=1.0, 1-D: n_well rows at")
print("    300.37 +/- 0.01 plus 100,000 uniform(0, 250) rows (the claim's second check)")
for n_well in (100_000, 500_000):
    rng = np.random.default_rng(2)
    well = (WELL + 0.01 * rng.standard_normal((n_well, 1))).astype(np.float32)
    track = rng.uniform(0.0, 250.0, (100_000, 1)).astype(np.float32)
    X = np.concatenate([well, track])
    X = X[rng.permutation(len(X))]
    model = GaussianMixtureModel(n_components=2, reg_covar=1.0, random_state=0)
    model.fit(jnp.asarray(X), jax.random.PRNGKey(0), sample_weight=np.ones(len(X)))
    means = np.asarray(model.means_, np.float64)[:, 0]
    k = int(np.argmax(means))
    print(
        f"  n_well={n_well}: well component mean {means[k]:.6f}; float64 mean of the "
        f"well rows {well.astype(np.float64).mean():.6f}; error "
        f"{abs(means[k] - well.astype(np.float64).mean()):.3e} cm; variance "
        f"{float(np.asarray(model.covariances_)[k, 0, 0]):.6f} (expected 1.0001)"
    )

print("\n[4] Detector path: NonLocalClusterlessDetector.fit, clusterless_gmm defaults")
print("    (32 occupancy components). 1-D track 0-310 cm at 500 Hz; of every 40 s the")
print("    animal spends 12 s at each well (10.37 and 300.37 cm, jitter sd 0.5 cm).")
DT = 0.002


def fit_detector(duration):
    rng = np.random.default_rng(3)
    time = np.arange(0.0, duration, DT)
    phase = (time % 40.0) / 40.0
    lap = np.select(
        [phase < 0.3, phase < 0.5, phase < 0.8],
        [10.37, 10.37 + 290.0 * (phase - 0.3) / 0.2, 300.37],
        default=300.37 - 290.0 * (phase - 0.8) / 0.2,
    )
    position = (lap + 0.5 * rng.standard_normal(time.size))[:, None]
    spike_times, marks = [], []
    for center, amplitude in ((80.0, 60.0), (200.0, 90.0)):
        rate = 15 * np.exp(-0.5 * ((position[:, 0] - center) / 10) ** 2) + 0.25
        spiking = rng.random(time.size) < rate * DT
        spike_times.append(time[spiking])
        marks.append(amplitude + rng.normal(0, 5, (int(spiking.sum()), 4)))
    detector = NonLocalClusterlessDetector(
        environments=Environment(place_bin_size=3.0, position_range=((0.0, 310.0),)),
        infer_track_interior=False,
        sampling_frequency=1 / DT,
        clusterless_algorithm="clusterless_gmm",
        clusterless_algorithm_params={"disable_progress_bar": True},
    ).fit(time, position, spike_times, marks)
    (entry,) = detector.encoding_model_.values()
    return position, entry


for duration in (1200.0, 2400.0):
    position, entry = fit_detector(duration)
    occupancy = entry["occupancy_model"]
    # Independent float64 reference: E-step at the fitted parameters, then the
    # M-step means and variances, in NumPy/SciPy float64.
    X32 = np.asarray(position, np.float32)
    x64 = X32.astype(np.float64)[:, 0]
    w = np.asarray(occupancy.weights_, np.float64)
    mu = np.asarray(occupancy.means_, np.float64)[:, 0]
    var = np.asarray(occupancy.covariances_, np.float64)[:, 0, 0]
    log_joint = np.log(w)[None] + norm(mu[None], np.sqrt(var)[None]).logpdf(x64[:, None])
    resp = np.exp(log_joint - logsumexp(log_joint, axis=1, keepdims=True))
    del log_joint
    nk = resp.sum(axis=0)
    means64 = resp.T @ x64 / nk
    var64 = np.einsum("nk,nk->k", resp, (x64[:, None] - means64[None]) ** 2) / nk + 1.0
    # The package's float32 M-step on the same responsibilities.
    _, means32, _ = _estimate_gaussian_parameters(
        jnp.asarray(X32), jnp.asarray(resp.astype(np.float32)), 1.0, "full"
    )
    means32 = np.asarray(means32, np.float64)[:, 0]
    print(
        f"  {duration / 60:.0f} min, {len(x64)} rows; occupancy converged "
        f"{occupancy.converged_} in {occupancy.n_iter_} iterations"
    )
    print("    component  rows (nk)  float64 M-step mean  fitted means_ - ref  float32 M-step - ref  fitted sd")
    for k in np.argsort(-nk)[:3]:
        print(
            f"    {k:9d}  {nk[k]:9.0f}  {means64[k]:19.5f}  {mu[k] - means64[k]:19.3e}  "
            f"{means32[k] - means64[k]:20.3e}  {np.sqrt(var[k]):9.3f}"
        )
    print(
        f"    largest |float32 M-step - float64 M-step| over the 32 components: "
        f"{np.abs(means32 - means64).max():.3e} cm"
    )
    # Effect on what decoding uses: log occupancy at the resolved bin centers.
    centers = np.asarray(entry["interior_place_bin_centers"], np.float64)[:, 0]

    def log_density(means, variances):
        return logsumexp(
            np.log(w)[None]
            + norm(means[None], np.sqrt(variances)[None]).logpdf(centers[:, None]),
            axis=1,
        )

    resolved = np.asarray(entry["log_occupancy"]) >= entry["log_occupancy_threshold"]
    float32_step = np.abs(log_density(means32, var64) - log_density(means64, var64))
    print(
        f"    log occupancy at the {int(resolved.sum())} resolved bin centers, float32 "
        f"M-step means against float64 M-step means (same variances): max "
        f"|difference| {float32_step[resolved].max():.3e} nats, at "
        f"{centers[resolved][np.argmax(float32_step[resolved])]:.1f} cm"
    )
    del resp

# ---------------------------------------------------------------------
# Observed output, 2026-11-19, main at 23369aa3, macOS arm64, XLA CPU, float32:
#
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
# jax 0.9.0 backend cpu x64 False
#
# [1] _estimate_gaussian_parameters, K=1, all responsibilities one (the claim's check)
#     n_rows  jitter sd   float64 mean   float32 M-step mean   abs error (cm)   variance (float64 ref)
#      10000       0.01     300.370063           300.361420       8.643e-03  1.7433e-04 (9.9617e-05)
#     100000       0.01     300.369991           300.118988       2.510e-01  6.3104e-02 (1.0003e-04)
#     500000       0.01     300.370017           302.234528       1.865e+00  3.4790e+00 (1.0023e-04)
#      10000       0.50     300.373156           300.372986       1.699e-04  2.4904e-01 (2.4904e-01)
#     100000       0.50     300.369546           300.295319       7.423e-02  2.5557e-01 (2.5006e-01)
#     500000       0.50     300.370861           301.460968       1.090e+00  1.4389e+00 (2.5058e-01)
#
# [2] Same function, K one-hot components: component 0 holds n_well rows at
#     300.37 +/- 0.5, the others share 100,000 uniform(0, 250) rows, interleaved.
#     Error of component 0's mean against the float64 mean of its rows (cm).
#       K   n_well   1-D position   2-D position
#       2   100000     2.731e-04      7.400e-02
#       2   200000     4.417e-04      2.083e-01
#       2   300000     4.358e-02      2.919e-01
#       2   500000     1.155e-01      1.091e+00
#       2  1000000     1.235e-02      5.561e-01
#      32   100000     2.731e-04      1.573e-06
#      32   200000     4.417e-04      1.611e-05
#      32   300000     4.358e-02      3.125e-05
#      32   500000     1.155e-01      5.929e-06
#      32  1000000     1.235e-02      2.244e-05
#
# [3] GaussianMixtureModel.fit, K=2, reg_covar=1.0, 1-D: n_well rows at
#     300.37 +/- 0.01 plus 100,000 uniform(0, 250) rows (the claim's second check)
#   n_well=100000: well component mean 300.329437; float64 mean of the well rows 300.369986; error 4.055e-02 cm; variance 1.001744 (expected 1.0001)
#   n_well=500000: well component mean 300.134979; float64 mean of the well rows 300.370015; error 2.350e-01 cm; variance 1.055341 (expected 1.0001)
#
# [4] Detector path: NonLocalClusterlessDetector.fit, clusterless_gmm defaults
#     (32 occupancy components). 1-D track 0-310 cm at 500 Hz; of every 40 s the
#     animal spends 12 s at each well (10.37 and 300.37 cm, jitter sd 0.5 cm).
#   20 min, 600000 rows; occupancy converged True in 4 iterations
#     component  rows (nk)  float64 M-step mean  fitted means_ - ref  float32 M-step - ref  fitted sd
#            10     182983             10.40226            3.152e-05            -1.857e-06      1.151
#             3     182933            300.33953           -5.362e-04            -2.310e-04      1.152
#             7       9319            219.68797            1.419e-03            -1.205e-03      4.537
#     largest |float32 M-step - float64 M-step| over the 32 components: 4.098e-03 cm
#     log occupancy at the 102 resolved bin centers, float32 M-step means against float64 M-step means (same variances): max |difference| 1.054e-03 nats, at 305.5 cm
#   40 min, 1200000 rows; occupancy converged True in 5 iterations
#     component  rows (nk)  float64 M-step mean  fitted means_ - ref  float32 M-step - ref  fitted sd
#             1     365818            300.33796           -2.949e-02            -2.537e-02      1.154
#             2     365813             10.40243            9.500e-05            -2.230e-05      1.151
#             8      17860             38.24187           -2.830e-03            -4.537e-04      4.516
#     largest |float32 M-step - float64 M-step| over the 32 components: 3.752e-02 cm
#     log occupancy at the 102 resolved bin centers, float32 M-step means against float64 M-step means (same variances): max |difference| 5.207e-02 nats, at 305.5 cm
