# Common-mode background component (2026-12-09)

## common_mode final report (fold 0 only; the gate failed, so folds 2/4 and Toby were not run)

**Verdict under the pre-stated rule: the learned common-mode background does not replace the coincident filter.** On fold 0, C (unfiltered plus background) is WORSE than A (filtered) on both deciding scores, on both deciding sessions, and far beyond seed churn. On the RS58 control it matches A. The cause is clear from the diagnostics. EM did not keep the artifacts in the position-constant background. The place components absorbed them, which costs the decoder a lot.

### Validation (all passed before any real B/C fit)
- **G1 (reproduction check):** with the background off, the patched package refit IM-1871 fold 0 on filtered data. The result is bit-identical to the stored A: info 669.8552 vs 669.8552 nats/s, and every rate map and mixture parameter diff is 0.
- **G3 (decode check):** my re-decodes of A reproduce the stored checks2 rows. Worst per-row diff is 5.7e-14 on IM-1871 and on RS58.
- **G2 (simulation):** 3 electrodes; 76% of spikes are planted flat common-mode events (15 Hz plus 2 Hz per cm/s); replay bursts at rest.
  - The background took essentially all of each planted event's intensity (mean r_bg 1.000).
  - It took almost none of the place spikes' intensity: mean r_bg 2e-5 while running, and 7e-5 for replay spikes at the replayed position.
  - Background off matches the unpatched package exactly.
  - Decoder, false non-local while running: A 1.4%, B 41.5%, C 2.4%. Replay detection: A 91%, B 88%, C 87%.
- **Bug:** a missed tuple-unpack in my patch crashed the first two GPU jobs. I fixed it before any fit completed, and the runner retried them.

### Deciding scores, fold 0 (V − A, nats/s, 95% 10 s block bootstrap; churn = seed − A)
| session | score | C − A | B − A | C − B | churn |
|---|---|---|---|---|---|
| IM-1871 | ID | −61.7 [−70.4, −52.7] WORSE | −69.3 [−79.3, −59.2] WORSE | +7.7 [+5.0, +10.6] | +0.9 |
| IM-1871 | RA | −51.7 [−60.1, −42.3] WORSE | −59.2 [−68.3, −49.2] WORSE | +7.5 [+5.0, +10.2] | +1.1 |
| James PFC | ID | −28.3 [−48.6, −13.2] WORSE | −27.9 [−49.8, −11.8] WORSE | −0.4 [−2.3, +2.1] | +0.4 |
| James PFC | RA | −13.9 [−17.8, −10.4] WORSE | −15.2 [−19.2, −11.4] WORSE | +1.3 [+0.4, +2.2] | +0.0 |
| RS58 (control) | ID | +0.5 [−1.2, +1.9] MATCH | −2.1 [−4.6, +0.2] MATCH | +2.7 [+1.1, +4.3] | −0.8 |
| RS58 (control) | RA | −0.4 [−1.5, +0.8] MATCH | +0.1 [−1.5, +1.7] MATCH | −0.4 [−1.7, +0.9] | +0.5 |

**Gate:** the fold-0 gate required C − A not WORSE on ID or RA on IM-1871, James and RS58. It failed on all four IM-1871 and James cells (`out/gate_f0.json`). RS58 passed. The runner then stopped by design and queued nothing more.

### What arm B shows (no new background; β = 5e-13 Hz, never fitted)
- The existing β absorbs nothing.
- Unfiltered spikes cost the place mixture alone 60–70 nats/s on IM-1871 and 15–28 nats/s on James.
- C recovers only a small part of that: +7.5 nats/s on IM-1871 and about 1 nat/s of RA on James.
- On RS58, where the filter removes 2.7% of detections and they are mostly neural, B and C both match A.

### Absorption diagnostics of C (held-out rows, r_bg at the tracked position)
r_bg is the share of a spike's intensity carried by the background components.

| session | class | mean r_bg | share kept as place evidence (r_bg < 0.5) |
|---|---|---|---|
| IM-1871 | CM-removed (n 696k) | 0.024 | 98.6% |
| IM-1871 | CM-kept | 0.052 | 96.6% |
| IM-1871 | local-kept | 0.011 | 99.2% |
| IM-1871 | local-removed | 0.048 (only n = 21) | 95.2% |
| James | CM-removed | 0.215 | 86.9% |
| James | CM-kept | 0.178 | 90.2% |
| James | local-kept | 0.042 | 97.3% |
| RS58 | local-kept | 0.048 | 96.3% |
| RS58 | local-removed | 0.163 | 85.1% |

- **The background failed to hold the artifacts on real data.**
  - The background rates EM settled on are far below the artifact rate. On IM-1871 they are 0.2–15 Hz per electrode in total, while the filter removes about 100 Hz per stream. On James they are 35–80 Hz.
  - Nearly all common-mode events therefore end up explained by place components with position-varying rates.
  - **Own-flat inflation, as flagged:** this is the measured symptom. Own-flat info is IM-1871 B 6896 and C 6821 nats/s, James B 3902 and C 3632, against about 670 for the filtered IM-1871 A. RS58 is near normal (B 776, C 749).
  - Interpretation (not tested): on IM-1871 the artifact rate is strongly speed-dependent (detection study: 20/s at rest, 126/s at 20–40 cm/s). Speed depends on location, so a place-like rate map fits the artifacts better than any constant rate, and EM moves their mass there. The simulation's speed effect was too weak to show this failure.
- **Speed dependence, IM-1871:** r_bg of CM-removed events does not rise with speed: 0.030, 0.024, 0.021, 0.023, 0.038 across 0–4, 4–10, 10–20, 20–40 and > 40 cm/s. The background captures none of the movement-locked part.
- **Non-local guard:** real local spikes inside C's own non-local events are not absorbed. Mean r_bg at the non-local MAP bin vs the tracked bin: IM-1871 0.011 vs 0.012; James 0.046 vs 0.042; RS58 0.044 vs 0.050. The failure is under-absorption of artifacts, not over-absorption of real non-local spikes.
- **RS58 caution:** few seeds there are artifacts. The background still took 3–39 Hz per electrode and 16% of the intensity of the filter-removed local spikes, without a score cost.

### Content (symmetric check, judge J1 only, so per-judge labels; session level incomplete)
- IM-1871:
  - C vs A: BEYOND churn (dG, d|net|) and MORE. Lost 28, gained 98, net +70; seed 38/38/+0.
  - B vs A: BEYOND and MORE. Net +54.
- James:
  - C vs A: BEYOND and MORE. Lost 23, gained 122, net +99; seed 30/33/+3.
  - B vs A: BEYOND and MORE. Net +52.
- RS58:
  - C vs A: BEYOND (dL), not distinguishable. Net −9.
  - B vs A: BEYOND (dL, dG), borderline, not distinguishable.
- Do not read "MORE" as better replay content. The deciding scores collapsed on these same sessions, and the absorption table shows common-mode events driving place evidence. The extra "supported" non-local events are most likely produced by artifacts. This is an interpretation, not tested.

### Resources and paths
- **GPU-h used:** 2.97 (wall time of our GPU jobs, `state/gpu_seconds`), within the 10 GPU-h fold-0 budget. Breeze only, at most 2 GPUs, the lock protocol was followed, and nothing was written outside the study folder.
- **Study folder:** `/cumulus/edeno/lowocc/benchmark/priors/common_mode/`
  - `RULE.md` (sha256 in `state/RULE.sha256`)
  - `pkgs/cm/src` and `pkgs/cm_patch.diff`
  - `data/<session>/` (unfiltered caches, features, labels, build_summary.json)
  - `seeds/` (selected J per electrode)
  - `sim/` (sim_cm.py, report.json)
  - `runs/<session>/unf_{B,C}_pca16_probe_l10_f0.*`, and `runs/james_0914_02_r1_pfc/thr60_pca16_probe_l10_s1_f0.*` (new James seed refit)
  - `runs/repro/` (G1 refit)
  - `ft/` (James fixed-target files)
  - `out/{tables.md, verdict.json, RESULTS_DRAFT.md, gate_f0.json, g1.json, budget_f0.json, absorb/, dec/}`
  - `logs/`
- **Resume command:** `tmux new -d -s common_mode "bash /cumulus/edeno/lowocc/benchmark/priors/common_mode/run_all.sh"`. With the gate failed it will start no new work. Folds 2/4 stay blocked unless the rule is amended.
- **Suggested next step (not run):** the background needs either a rate that is not constant, such as a speed- or time-varying c_j(t) (but covariates are deferred), or a cross-shank shared latent per time bin. Otherwise EM will keep moving the artifacts into place components. Your call.
