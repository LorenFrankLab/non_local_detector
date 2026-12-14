"""Check: single-tile local-support init stores bases standardized by one noise
variance but reports a different (re-estimated) noise variance."""

import numpy as np

import non_local_detector.likelihoods.clusterless_probe_mixture as pm

rng = np.random.default_rng(0)
n_ch = 16
pitch = 26.0
contacts = np.column_stack([np.zeros(n_ch), np.arange(n_ch) * pitch])
unit_z = np.array([0.0, 60.0, 150.0, 250.0, 330.0, 390.0])
amps = rng.uniform(80, 140, size=len(unit_z))
templates = amps[:, None] * np.exp(
    -0.5 * (contacts[None, :, 1] - unit_z[:, None]) ** 2 / 40.0**2
)
marks = []
for u in range(len(unit_z)):
    n = 150
    g = 1 + rng.normal(0, 0.08, (n, 1))
    marks.append(g * templates[u] + rng.normal(0, 5.0, (n, n_ch)))
marks = np.concatenate(marks)
weights = np.ones(len(marks))

captured = {}
orig = pm._mark_mixture_to_probe_mixture


def wrapper(mixture, **kw):
    captured["mm"] = mixture
    captured["kw"] = kw
    return orig(mixture, **kw)


pm._mark_mixture_to_probe_mixture = wrapper
mix = pm._initialize_probe_mixture(
    marks,
    weights,
    contact_positions=contacts,
    noise_covariance=None,
    neighborhood_radius=None,
    max_local_channels=16,
    covariance_rank=None,
    n_mark_components=8,
    mark_weight_concentration=None,
    mark_reg_covar=1.0,
    mark_fit_max_spikes=20000,
    mark_max_iter=200,
    mark_tol=1e-4,
    mark_random_state=0,
)
mm = captured["mm"]
print("tiles path used single-tile:", "mm" in captured)
print("all_full_support:", mix.all_full_support, "local_width", mix.local_width)
print("support sizes:", mix.support_mask.sum(axis=1))
implied = pm._local_covariances(mix)
max_ratio = []
for k in range(mix.n_components):
    mask = mix.support_mask[k]
    ch = mix.support_indices[k, mask]
    prec = mm.precisions_cholesky[k] @ mm.precisions_cholesky[k].T
    cov = np.linalg.inv(prec)[np.ix_(ch, ch)]
    vals, vecs = np.linalg.eigh(cov)
    intended = (vecs * np.maximum(vals, 1.0)) @ vecs.T
    got = implied[k][np.ix_(mask, mask)]
    r = np.diag(got) / np.diag(intended)
    max_ratio.append((r.min(), r.max()))
    # log density at the component mean + 1 SD along channel 0 under both
    y = mm.means[k].copy()
    from scipy.stats import multivariate_normal

    ld_int = multivariate_normal(mm.means[k][ch], intended).logpdf(y[ch])
    ld_got = multivariate_normal(mm.means[k][ch], got).logpdf(y[ch])
    print(
        f"k={k} |S_k|={mask.sum()} diag ratio implied/intended min {r.min():.3f} "
        f"max {r.max():.3f}; logpdf at mean intended {ld_int:.2f} got {ld_got:.2f}"
    )
print("noise_variance (final):", np.round(mix.noise_variance, 2))
