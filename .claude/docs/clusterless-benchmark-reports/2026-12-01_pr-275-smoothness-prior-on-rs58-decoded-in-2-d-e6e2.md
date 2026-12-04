# pr-275-smoothness-prior-on-rs58-decoded-in-2-d-e6e2

Agent report recovered from the session transcript (agent `ae6e20be0334de82d`). 1 message(s), 2026-12-01 23:32 to 2026-12-01 23:32 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-01 23:32 UTC)**

## PR #275 smoothness prior on RS58 decoded in 2-D

**Bottom line:** On real 2-D data #275 helps, unlike in 1-D. The prior gets rid of the catastrophic Local folds for both models. It also raises the probe mixture's full-detector score by about 8 nats/s on average, and ℓ = 5 is positive on all 5 folds. For the mark GLM the full-score gain is small and mixed (about +1.3 to +1.4 nats/s, 3 of 5 folds positive). REML is no better than a fixed ℓ of 5–10 and costs 5–10× the fit time.

Two items were still running when I lost access to breeze around 15:15 (the VPN appears to have dropped; zephyr is unreachable too). Both are in tmux on breeze and finish without me:
- **Probe fold 4 REML** (all 5 selections done; due about 15:35).
- **A repeat of probe None on fold 0** (`_rep2`, GPU 2), which I added to measure fit-to-fit noise.

To read them: `ssh breeze 'cd /cumulus/edeno/lowocc/pr271 && python3 geo275/aggregate275.py && python3 show_frozen.py geo275/rs58_f0_probe64_ellNone_rep2.json'`

### Setup
- **Package:** `/cumulus/edeno/lowocc/pr271/pkg275/src`, from `git archive` of origin/feat/glm-spatial-smoothness @ dad04f30. Your local working tree was not touched.
- **Logging:** a job-local `geo275/pyhook/sitecustomize.py` on PYTHONPATH logs the REML selections at INFO. No harness or library edits.
- **Harness:** jobs ran through the unchanged `job4.sh`, `MODE=frozen POSITION_2D=1`, with `FLAT_DIAG=1`. The flat check passes on every run: EigenmodeBasis, held-out max |dev| 4e-5 to 1e-4, so the flat is constant at held-out positions.
- **Validation:** mark GLM None on fold 4 reproduced the earlier geo/ run exactly (219.91 / −10,893.45). That supports the claim that default behaviour is unchanged and suggests mark GLM fits are deterministic.
- **Compute:** breeze only, never more than 6 of my fits at once, empty-GPU checks before each launch, tmux session `geo275`.

### 1. Mark GLM (whitened marks, K=32, mark_reg_covar=0.01, eigenmodes, default knots 7.07 cm)
"full" is `info_vs_frozen_flat_per_s` and "Local" is `local_info_vs_frozen_flat_per_s`, both nats/s; d is the paired difference vs the None arm.

| fold | None full / Local | ℓ=10 full / Local (d full) | REML full / Local (d full) | REML ℓ, σ |
|---|---|---|---|---|
| 0 | 194.99 / 95.84 | 196.95 / 103.85 (+1.96) | 197.05 / 103.42 (+2.06) | 13.52, 2.81 |
| 1 | 263.98 / 253.60 | 262.44 / 254.54 (−1.54) | 262.77 / 254.80 (−1.21) | 10.16, 2.18 |
| 2 | 225.91 / 47.44 | 230.89 / 175.46 (+4.98) | 230.73 / 169.22 (+4.82) | 9.86, 2.42 |
| 3 | 257.69 / 229.19 | 256.87 / 236.63 (−0.81) | 257.30 / 236.61 (−0.39) | 9.20, 2.06 |
| 4 | 219.91 / **−10,893** | 221.62 / 81.12 (+1.70) | 221.86 / −0.43 (+1.94) | 9.62, 2.28 |

- **Mean d full:** ℓ=10 +1.26, REML +1.44; 3 of 5 folds positive for each.
- **Local:** improves on every fold.
- **Fit time:** about 85 s for None and ℓ=10, 680–835 s for REML.

### 2. Probe mixture (K=64 full covariance, measured noise, no geometry, eigenmodes, default knots)

| fold | None full / Local | ℓ=5 (d full / d Local) | ℓ=10 (d full / d Local) | REML (d full / d Local) |
|---|---|---|---|---|
| 0 | 225.55 / 102.66 | +10.91 / +14.9 | +14.36 / +21.3 | +14.52 / +22.2 |
| 1 | 315.50 / 300.19 | +4.42 / +6.7 | +2.44 / +6.0 | +0.73 / +4.8 |
| 2 | 265.72 / 182.13 | +9.63 / +38.7 | +10.21 / +42.6 | +9.87 / +43.3 |
| 3 | 306.21 / 271.00 | +4.19 / +12.0 | +0.85 / +12.3 | −0.42 / +11.9 |
| 4 | 254.98 / **−31.36** | +10.49 / +195.1 | +10.63 / +229.5 | pending |

- **Mean d full:** ℓ=5 +7.93 (5/5 positive, range +4.2 to +10.9); ℓ=10 +7.70 (5/5); REML +6.17 on 4 folds (3/4).
- **Local:** improves in every arm and fold.
- **REML selections (5 per fit, one per EM run):** fold 0 ℓ 12.5–14.6 / σ 2.0–2.6 (recorded in `em_diagnostics`: 12.49 / 2.09); fold 1 ℓ 9.9–12.6 / σ 1.7–2.0; fold 2 ℓ 10.4–16.3 / σ 2.0–2.9; fold 3 ℓ 10.1–11.5 / σ 1.8–1.9. None of these is at a search bound.
- **Fit times:** None about 2,000 s on folds 0–1 and 2,600–3,100 s on folds 2–4 (the host got busier). ℓ=5 and ℓ=10 took 2,200–3,000 s, within that host-load variation. REML took 8,800–11,200 s.
- **EM:** every probe fit, with or without the prior, stopped at the 100-iteration cap.
- **Context:** None here is already the best 2-D probe so far (fold 0 225.6 and fold 1 315.5, against 212.6 and 299.0 for the earlier K=64 rank-4 run at 3.5 cm knots).

### Are the catastrophic Local folds fixed? Yes, mostly.
- **Mark GLM:** fold 4 goes from −10,893 to +81 (ℓ=10) or −0.4 (REML); fold 2 from 47 to 169–175.
- **Probe:** it had the same problem, more mildly, on fold 4 (−31). The prior brings it to 164–198.
- **Mechanism (confirmed in the saved models):** with None, 2–4 interior bins have a summed rate in the 1e4 Hz range and above: mark GLM fold 4 reaches 5.0e7 Hz and fold 2 1.0e7 Hz; the probe reaches 4e5 on fold 4 and 2.9e5 on fold 2; the median is about 1.2e3 Hz. With the prior these peaks fall to about 1e4–2e5 Hz (mark GLM fold 4: 1.0e5 at ℓ=10, 2.3e5 under REML).
- **Not fully gone:** mark GLM fold 4 Local (−0.4 / 81) is still well below the other folds. I suspect the remaining extreme bins are why, but I have not checked that the held-out trajectory actually visits those bins.

### Confirmed vs suspected
**Confirmed:**
- The numbers above, the flat check, the reproduction of the earlier None run, the REML selections, and the rate-map extremes.
- The REML search runs 750–778 objective evaluations per selection, against the "about 60" in the changelog. It looks like it is running to Nelder-Mead's maxiter of 200 rather than meeting its 0.01 tolerance. The 2 smoke-run selections that started from a warm point took 58–63.
- The probe repeats the selection in every EM run (the 4 validation runs plus the full run), which is why its REML fits take 4–5× longer.

**Suspected or unknown:**
- I have not measured probe fit-to-fit noise; the `_rep2` repeat will answer that. Folds 0, 2 and 4 gain about +10, which is likely beyond noise. The fold 1 REML (+0.7) and fold 3 ℓ=10 / REML (+0.9 / −0.4) gains may be within it.
- Mark GLM looks deterministic, so its small mixed differences are real, if modest.
- REML picks ℓ of about 10–14 cm for both models, consistent with ℓ=10 doing as well as REML.

### Reading
In sparse 2-D, #275 does what it was designed for: it removes the rate-map blow-ups in poorly visited bins. For the probe mixture that turns into a consistent full-detector gain of about +8 nats/s. A fixed ℓ of 5–10 cm gets all of it; REML adds nothing for 3–5× the fit time. For the mark GLM the full-score gain is small (+1.3) and comes mostly from fold 2, but the protection against catastrophic Local output is worth having.

### Files (all under `/cumulus/edeno/lowocc/pr271/geo275/`)
- `aggregate275.py` prints the per-arm, per-fold table with REML selections and paired means.
- `ratemap_extremes.py` reports the rate-map extremes of saved models.
- For each run: `rs58_f{0-4}_mglm_eig_ell{None,10,reml}.{json,log,_model.pkl}` and `rs58_f{0-4}_probe64_ell{None,5,10,reml}.{json,log,_model.pkl}`.
- 3-stream smoke runs: `rs58_f0_probe64_ell{None,reml}_smoke3.*` (fit 154 s against 1,400 s; d full +1.5).
- Launchers: `common.sh`, `smoke.sh`, `mglm_a.sh`, `mglm_b.sh`, `probe_a.sh`, `probe_b.sh`, `probe_c2.sh` (`probe_c.sh` was a never-launched precursor of probe_c2), `probe_d.sh`, `repeat.sh`.
- Package: `/cumulus/edeno/lowocc/pr271/pkg275`, with the commit recorded in `COMMIT`.
