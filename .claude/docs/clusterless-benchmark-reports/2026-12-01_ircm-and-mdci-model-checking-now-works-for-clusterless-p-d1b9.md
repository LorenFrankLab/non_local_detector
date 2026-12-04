# ircm-and-mdci-model-checking-now-works-for-clusterless-p-d1b9

Agent report recovered from the session transcript (agent `ad1b9bf96877e9bfe`). 1 message(s), 2026-12-01 02:44 to 2026-12-01 02:44 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-01 02:44 UTC)**

IRCM and MDCI model checking now works for `clusterless_probe_mixture`, and for `clusterless_mark_glm` too, because one adapter covers both. Everything is in one local commit; nothing was pushed or posted.

**Branch:** `feat/probe-mixture-model-checking` (from `origin/main` cbbca2c7). Commit 5c13f75e, "feat(model_checking): IRCM and MDCI for the mark GLM and the probe mixture". The code, registry wiring, tests, docs and CHANGELOG are in that one commit, since none of them stands on its own.

**What the adapter computes**
- It is in `/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-ad1b9bf96877e9bfe/src/non_local_detector/model_checking/_clusterless_models.py`: a shared base `_RateMapMixtureElectrode` and two subclasses, `ProbeMixtureElectrode` and `MarkGLMElectrode`. They provide the same methods as the existing adapters.
- The intensity is `sum_k lambda_k(x) g_k(m)`, and the ground intensity is `sum_k lambda_k(x)`.
- **Rates for IRCM:** taken at the position the same way the local predict does it. Positions are snapped with `snap_off_track_positions`, then `exp(B(x) beta_k)` is computed in float64 and floored at the rate floor (`LOG_RATE_EPS_HZ`).
- **Rates for MDCI:** read at the interior bins from the stored `log_rate_maps`, which is what the non-local predict uses.
- **Mark densities:** the mixture's own float64 `log_component_density`. For the probe mixture that already includes local supports, noise completion, the whitener's Jacobian and `tail_df`.
- **Mark CDFs:** a probe component is rebuilt as one full-covariance Gaussian in raw mark units:
  - in whitened coordinates `y = mW`, the mean is the fitted mean on `S_k` and `background_mean` elsewhere;
  - the covariance is `D^½(I + Q diag(λ−1) Qᵀ)D^½` on `S_k` and `noise_variance` on the diagonal elsewhere;
  - mapped back to raw units, the mean is `mu_y W⁻¹` and the covariance is `W⁻ᵀ Σ_y W⁻¹`;
  - for the mark GLM the covariance is `L⁻ᵀL⁻¹`, from its precision Cholesky factor.
  - These Gaussians go to the existing `GaussianMixtureConditionalCDF` and `_log_weighted_mixture_cdf`.

**How closely it matches predict** (six simulated six-contact fits: probe unwhitened and whitened, each with full support and with 25 µm local supports, `tail_df=6`, and the mark GLM)

| Check | Observed | Test tolerance |
|---|---|---|
| Rebuilt Gaussians vs `log_component_density` | ≤ 8.0e-14 relative | 1e-12 |
| Bin log intensity vs float32 non-local predict (one spike per 1 s bin, with minus without) | ≤ 8.4e-6 nats, at log intensities of −28 to −12 | 5e-5 |
| Ground intensity vs the local predict's silent bins | ≤ 3.2e-7 relative | 2e-6 |
| Local per-spike log intensity vs local predict | ≤ 5.3e-6 nats | 5e-5 |

**Uniformity on spikes simulated from each fit** (2,968 spikes, drawn with an independent sampler working from the stored parameters): the smallest per-coordinate KS p-value was 0.032–0.30 under IRCM and 0.054–0.34 under MDCI. Marks shifted by one noise SD, and rates doubled, both give p < 1e-6.

**Speed** (M5 Max, 32-contact whitened probe, 16 fitted components with full covariance, 175k position samples, 13,818 spikes): IRCM took 1.0–1.3 s and MDCI 1.1 s.

**`tail_df`, candidates and background**
- **`tail_df`:** supported when every component spans every channel. Each component is then exactly a 5-point Gaussian scale mixture, so it expands to 5 Gaussians per component. With local supports the transforms raise `ValidationError`, because each off-support channel has its own scale mixture and there is no Gaussian-mixture CDF.
- **`max_candidate_components`:** ignored; model checking always scores every component. The approximated intensity does not integrate over marks to the ground intensity that predict charges, so it doesn't define a marked point process to test. This is documented.
- **Background `beta q(m)`:** left out, like the other adapters (issue #84 was closed as not planned, since beta is 5e-13 Hz).

**Mark GLM:** covered, with the same machinery and tests.

**Other changes**
- `_CLUSTERLESS_ALGORITHMS` now sets `electrode_intensity` to `"MarkGLMElectrode"` and `"ProbeMixtureElectrode"`.
- The "not supported" lines are gone from the `ircm_transform` and `mdci_transform` docstrings, which also gained a note on how rates are evaluated.
- `docs/likelihood_mark_calibration.md` describes the new model and has a new Validation bullet. The CHANGELOG entry holds the numbers above.

**Frozen-mark flat reference: I didn't build it, because it doesn't fit the transforms.** That reference is a baseline for a log-likelihood difference: subtracting the same mixture with flat rate maps cancels the large mark-density and background terms, leaving position information. IRCM and MDCI are absolute calibration tests: a correct model maps the data to uniform points, and no reference model enters anywhere. `v` already tests marks given position, and `u` tests the rate. If someone wants to see a flat model fail, they can run the transforms on an encoding model with constant rate maps; no new code is needed.

**Tests**
- New file `/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-ad1b9bf96877e9bfe/tests/model_checking/test_rate_map_mixture_gof.py`, 39 tests, about 2 s. They failed against the old registry before I wrote the adapter.
- In `tests/model_checking/test_marked_point_process_gof.py`, the "unsupported algorithm" test now temporarily removes the KDE's `electrode_intensity`, so the error path is still exercised.
- Targeted runs all pass:
  - `tests/model_checking` plus `test_algorithm_contract.py`: 402 passed.
  - `test_clusterless_probe_mixture.py` plus `test_warning_categories.py`: 92 passed.
  - Import, public-API, mark-background and GMM-unresolved tests: 166 passed, 20 skipped.
- `ruff check`, `ruff format --check` and strict `mypy` are clean.

**Open decisions**
1. Only 1-D spline rate maps are tested. Track-graph and 2-D eigenmode bases go through the same code path as the local likelihood, but no test covers them.
2. If decoders commonly set `max_candidate_components` below K, should model checking warn that it is testing the exact model, not the approximation? For now it is only documented.
3. Supporting `tail_df` on local supports would need custom sequential CDF code (per-channel scale mixtures in whitened coordinates). I refused it rather than build that.
4. Scratch scripts for the measurements are in `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/` (`measure.py`, `pvalues_timing.py`).
