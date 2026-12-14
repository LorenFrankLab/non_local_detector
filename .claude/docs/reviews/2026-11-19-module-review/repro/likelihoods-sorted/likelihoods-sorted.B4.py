# likelihoods-sorted.B4
#
# Claim: sorted_spikes_mrf fits a neuron with no encoding spikes at
# 5e-4 Hz * exp(-n_iter), n_iter being the Newton iteration count shared by the
# whole population: about 1e-10 to 1e-8 Hz, depending on the exposure and on the
# other neurons in the batch, where the KDE, GLM and diffusion fits store
# RATE_EPS_HZ (5e-13 Hz).
#
# Reference: the closed form. With zero counts the penalized Poisson optimum is
# rate -> 0, so the stored value should be the floor RATE_EPS_HZ; the solver's
# value is predicted as 1e-6 * rate_scale * exp(-mrf_n_iter) with rate_scale 500.
#
# Run from the repository root:
#   uv run python .claude/docs/reviews/2026-11-19-module-review/repro/likelihoods-sorted/likelihoods-sorted.B4.py
#
# Observed output (2026-11-19, main at 23369aa3, macOS arm64 CPU): see the
# bottom of this file.

import warnings

import numpy as np

import non_local_detector
from non_local_detector.environment import Environment
from non_local_detector.likelihoods.common import RATE_EPS_HZ
from non_local_detector.likelihoods.sorted_spikes_diffusion import (
    fit_sorted_spikes_diffusion_encoding_model,
)
from non_local_detector.likelihoods.sorted_spikes_glm import (
    fit_sorted_spikes_glm_encoding_model,
)
from non_local_detector.likelihoods.sorted_spikes_kde import (
    fit_sorted_spikes_kde_encoding_model,
)
from non_local_detector.likelihoods.sorted_spikes_mrf import (
    fit_sorted_spikes_mrf_encoding_model,
)

print("package:", non_local_detector.__file__)
assert "/Users/edeno/Documents/GitHub/non_local_detector/src" in non_local_detector.__file__
warnings.simplefilter("ignore")

rng = np.random.default_rng(0)
dt = 0.002
time = np.arange(50_000) * dt  # 100 s at 500 Hz
position = 50 + 50 * np.sin(2 * np.pi * time / 4.0)


def place_cell(center, peak):
    rate = peak * np.exp(-((position - center) ** 2) / (2 * 8.0**2))
    return time[rng.random(time.size) < rate * dt]


sharp = place_cell(50.0, 20.0)
weak = place_cell(20.0, 2.0)
silent = np.array([])

env = Environment(place_bin_size=2.0)
env.fit_place_grid(position[:, None])
interior = env.is_track_interior_.ravel()
print(f"RATE_EPS_HZ = {RATE_EPS_HZ:.3g}; {interior.sum()} interior bins")


def silent_field(fit, spike_times, sl=slice(None), **params):
    model = fit(
        time[sl],
        position[sl, None],
        [s[(s >= time[sl][0]) & (s <= time[sl][-1])] for s in spike_times],
        env,
        disable_progress_bar=True,
        **params,
    )
    return model, np.asarray(model["place_fields"], dtype=np.float64)[-1, interior]


for name, fit, params in (
    ("sorted_spikes_kde", fit_sorted_spikes_kde_encoding_model, {}),
    ("sorted_spikes_glm", fit_sorted_spikes_glm_encoding_model, {}),
    ("sorted_spikes_diffusion", fit_sorted_spikes_diffusion_encoding_model, {}),
):
    _, field = silent_field(fit, [sharp, silent], **params)
    print(
        f"{name}: silent neuron's interior field min {field.min():.3g} Hz, "
        f"max {field.max():.3g} Hz, all equal to RATE_EPS_HZ: "
        f"{bool(np.allclose(field, RATE_EPS_HZ, rtol=1e-6, atol=0.0))}"
    )

cases = (
    ("with a 20 Hz place cell, 100 s", [sharp, silent], slice(None), {}),
    ("with a 2 Hz place cell, 100 s", [weak, silent], slice(None), {}),
    ("with a 20 Hz place cell, first 50 s", [sharp, silent], slice(0, 25_000), {}),
    ("alone, 100 s", [silent], slice(None), {}),
    ("with a 20 Hz place cell, 100 s, penalty=1.0", [sharp, silent], slice(None), {"penalty": 1.0}),
    ("with a 20 Hz place cell, 100 s, penalty=1e-6", [sharp, silent], slice(None), {"penalty": 1e-6}),
    ("with a 3-spike neuron, 100 s", [sharp[:3], silent], slice(None), {}),
    ("with a 20 Hz place cell, 100 s, max_iter=5", [sharp, silent], slice(None), {"max_iter": 5}),
)
for label, spike_times, sl, params in cases:
    model, field = silent_field(
        fit_sorted_spikes_mrf_encoding_model, spike_times, sl, **params
    )
    predicted = 1e-6 * 500.0 * np.exp(-model["mrf_n_iter"])
    print(
        f"sorted_spikes_mrf, silent neuron {label}: field min {field.min():.3g} Hz, "
        f"max {field.max():.3g} Hz; mrf_n_iter {model['mrf_n_iter']}, "
        f"5e-4 * exp(-n_iter) = {predicted:.3g} Hz; "
        f"log(field / RATE_EPS_HZ) = {np.log(field.max() / RATE_EPS_HZ):.1f} nats per spike"
    )

# ---------------------------------------------------------------------------
# Observed output (2026-11-19, main at 23369aa3, JAX 0.9.0, macOS arm64 CPU,
# float32):
#
# package: /Users/edeno/Documents/GitHub/non_local_detector/src/non_local_detector/__init__.py
# RATE_EPS_HZ = 5e-13; 50 interior bins
# sorted_spikes_kde: silent neuron's interior field min 5e-13 Hz, max 5e-13 Hz, all equal to RATE_EPS_HZ: True
# sorted_spikes_glm: silent neuron's interior field min 5e-13 Hz, max 5e-13 Hz, all equal to RATE_EPS_HZ: True
# sorted_spikes_diffusion: silent neuron's interior field min 5e-13 Hz, max 5e-13 Hz, all equal to RATE_EPS_HZ: True
# sorted_spikes_mrf, silent neuron with a 20 Hz place cell, 100 s: field min 3.1e-09 Hz, max 3.1e-09 Hz; mrf_n_iter 12, 5e-4 * exp(-n_iter) = 3.07e-09 Hz; log(field / RATE_EPS_HZ) = 8.7 nats per spike
# sorted_spikes_mrf, silent neuron with a 2 Hz place cell, 100 s: field min 3.1e-09 Hz, max 3.1e-09 Hz; mrf_n_iter 12, 5e-4 * exp(-n_iter) = 3.07e-09 Hz; log(field / RATE_EPS_HZ) = 8.7 nats per spike
# sorted_spikes_mrf, silent neuron with a 20 Hz place cell, first 50 s: field min 8.41e-09 Hz, max 8.41e-09 Hz; mrf_n_iter 11, 5e-4 * exp(-n_iter) = 8.35e-09 Hz; log(field / RATE_EPS_HZ) = 9.7 nats per spike
# sorted_spikes_mrf, silent neuron alone, 100 s: field min 3.1e-09 Hz, max 3.1e-09 Hz; mrf_n_iter 12, 5e-4 * exp(-n_iter) = 3.07e-09 Hz; log(field / RATE_EPS_HZ) = 8.7 nats per spike
# sorted_spikes_mrf, silent neuron with a 20 Hz place cell, 100 s, penalty=1.0: field min 3.1e-09 Hz, max 3.1e-09 Hz; mrf_n_iter 12, 5e-4 * exp(-n_iter) = 3.07e-09 Hz; log(field / RATE_EPS_HZ) = 8.7 nats per spike
# sorted_spikes_mrf, silent neuron with a 20 Hz place cell, 100 s, penalty=1e-6: field min 4.39e-10 Hz, max 4.51e-10 Hz; mrf_n_iter 14, 5e-4 * exp(-n_iter) = 4.16e-10 Hz; log(field / RATE_EPS_HZ) = 6.8 nats per spike
# sorted_spikes_mrf, silent neuron with a 3-spike neuron, 100 s: field min 3.1e-09 Hz, max 3.1e-09 Hz; mrf_n_iter 12, 5e-4 * exp(-n_iter) = 3.07e-09 Hz; log(field / RATE_EPS_HZ) = 8.7 nats per spike
# sorted_spikes_mrf, silent neuron with a 20 Hz place cell, 100 s, max_iter=5: field min 3.37e-06 Hz, max 3.37e-06 Hz; mrf_n_iter 5, 5e-4 * exp(-n_iter) = 3.37e-06 Hz; log(field / RATE_EPS_HZ) = 15.7 nats per spike
