"""Effect of the single-tile init noise-variance inconsistency on the
iteration-0 (n_em_iterations=0) fit: compare the iteration-0 penalized training
LL per spike with the bases re-standardized by the final noise variance."""

import sys
import warnings

import numpy as np

sys.path.insert(0, ".")
from tests.likelihoods.test_clusterless_probe_mixture import (  # noqa: E402
    _make_dense_probe_recording,
)

import non_local_detector.likelihoods.clusterless_probe_mixture as pm  # noqa: E402

warnings.simplefilter("ignore")
rec = _make_dense_probe_recording(n_channels=16, n_units=6, duration=60.0, seed=2)
orig = pm._mark_mixture_to_probe_mixture


def consistent(mixture, **kw):
    out = orig(mixture, **kw)
    if out.all_full_support:
        return out
    basis = out.basis.copy()
    bvar = out.basis_variances.copy()
    floor = (1.0 if kw["noise_whitener"] is not None else kw["mark_reg_covar"]) if kw[
        "covariance_rank"
    ] is None else None
    for k in range(out.n_components):
        prec = mixture.precisions_cholesky[k] @ mixture.precisions_cholesky[k].T
        cov = np.linalg.inv(0.5 * (prec + prec.T))
        mask = out.support_mask[k]
        ch = out.support_indices[k, mask]
        q, lam = pm._eigendecompose_local_covariance(
            cov[np.ix_(ch, ch)],
            out.noise_variance[ch],
            covariance_rank=kw["covariance_rank"],
            max_rank=out.basis_rank,
            full_rank_floor=floor,
        )
        basis[k] = 0.0
        basis[k, mask] = q
        bvar[k] = lam
    import dataclasses

    return dataclasses.replace(out, basis=basis, basis_variances=bvar)


kw = dict(
    contact_positions=rec["contact_positions"],
    neighborhood_radius=80.0,
    max_local_channels=16,
    n_mark_components=12,
    n_em_iterations=0,
    em_validation_blocks=0,
    mark_max_iter=200,
)
args = (
    rec["position_time"],
    rec["position"],
    rec["spike_times"],
    rec["spike_waveform_features"],
    rec["environment"],
)
for label, fn in (("as is", orig), ("re-standardized", consistent)):
    pm._mark_mixture_to_probe_mixture = fn
    model = pm.fit_clusterless_probe_mixture_encoding_model(*args, **kw)
    mix = model["mark_mixtures"][0]
    tr = model["em_diagnostics"]["train_log_likelihood"]
    print(
        f"{label:16s} all_full={mix.all_full_support} K={mix.n_components} "
        f"iteration-0 train LL/spike {tr[-1]:.4f}"
    )
pm._mark_mixture_to_probe_mixture = orig
print("n spikes", len(rec["spike_times"][0]))
