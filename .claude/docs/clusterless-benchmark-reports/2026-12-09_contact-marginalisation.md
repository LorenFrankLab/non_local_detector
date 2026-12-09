# Contact flagging and marginalisation in the package (2026-12-09)

Branch `feat/contact-marginalisation` (local, unpushed; base 6905f5a1), commits
f2b06765, a9d55608, 3a4e2663, 4e592b46, 8ba1ff3f, 0846cc8d, 1a259b42.
Server files: `/cumulus/edeno/lowocc/benchmark/priors/contact_flags/`
(pre-stated rule: `2026-12-09_contact-flags-stop-rule.md`; runner output:
`2026-12-09_contact-flags-results-draft.md`).

## What the package now does

- NaN waveform feature = unobserved reading. `clusterless_mark_glm` and
  `clusterless_probe_mixture` integrate it out exactly at predict time (local and
  non-local). Fit unchanged; outputs bit-identical without NaN.
- `model_checking.flag_contacts(encoding_model, electrode, spike_times, features, *,
  window_duration=10, false_flag_rate=1e-3, scale_tolerance=1.5,
  location_tolerance=0.25, min_spikes=30, time_range=None)`: per spike and contact,
  z = Φ⁻¹(predictive CDF of the reading given the other contacts under the fitted
  mixture). Flags a contact-window when the robust spread (median|z|/0.6745) or the
  median of z is outside tolerance beyond sampling error; worst contact first, rest
  retested without it.
- `mask_flagged_contacts` writes NaN into flagged contact-windows; every spike kept.
- Docs page "Failing contacts" (mkdocs Guides); CHANGELOG entry.
- Refused with a clear ValidationError: KDE, GMM, diffusion, probe mixture with
  `tail_df` on local supports. Flow: no closed-form marginal, documented. pca16: each
  contact's PCA block has rank 16/16 on RS58, so no PCA feature is free of any one
  contact — only per-contact features can be integrated out.

## Results

Part A, pre-stated mark-only flag test (spread-only rule, 22 RS58+RS45 shanks, fold 0):
**FAIL**.

| Corruption | New: mean hit | New: worst shank | Old: mean | Old: worst |
|---|---|---|---|---|
| clean (false flags) | 0.0% all shanks | – | 0.2% | 1.8% |
| noisy4x | 99.7% | 94.4% | 87.0% | 0% |
| dead | 96.5% | **24%** (RS58 s6, noise SD 21.6 µV) | 100% | 100% |
| hot | 71.1% (0% on 4 shanks; ≤7.6% false flags elsewhere) | 0% | 75.1% | 0% |
| noisy2x (no verdict) | 92.2% | 36% | 75.1% | 0% |

Dead failure mechanism: scores shifted (median +0.66 to +1.72 per window) more than
they spread (1.12–2.56) → added a location test.

Part B, pre-stated decoder level (RS58 fold 0, both splits, stored probe mixture,
spread-only flags): **PASS**.

| Condition | Recovery, identity running | Recovery, rate-adj full | NL events kept masked vs unmasked (of 785) |
|---|---|---|---|
| noisy4x | 0.975 | 0.970 | 756 vs 728 |
| dead | 0.991 | 0.992 | 753 vs 747 |
| hot (no verdict) | 0.776 | 0.707 | 764 vs 733 |

Hand-masking the target everywhere kept 756. Clean data: nothing flagged, decode identical.

Part C, revised rule (spread + location 0.25) — **post hoc**: tolerance chosen from
clean held-out per-window medians on the same recordings (±0.1 RS58, up to ±0.3 RS45).
Fresh corruption draws (seed 1): noisy4x and dead flagged in 100% of windows on all
22 shanks incl. RS58 s6; clean false flags ≤0.4% held-out, ≤0.3% training, ≤0.6% other
contacts; noisy2x 89.7% mean (worst 28%); hot 71.9% (0% on three RS58 shanks, up to
12% false flags) — not reliable. Spread tolerance 1.25 would give noisy2x 97.0%, hot
89.9% with no more clean false flags here; default not changed. Clean RS45 training
windows reach medians ±0.46 and escape only because they hold few spikes (docs tell
users to check `score_scale`/`score_median` on a known-clean stretch). The revised rule
has not been through the decoder.

## Open

- Independent check of the revised rule on a recording not used to choose tolerances
  (SC104 or IM-1871 from the panel baselines), defaults frozen (0.25/1.5/1e-3),
  thresholds written first (STOP_RULE A: ≥90% target hit for noisy4x and dead on every
  shank, ≤1% false flags), clean false flags on held-out windows.
- KDE marginalisation not implemented (~1 day: virtual electrode per missing-contact
  pattern using observed columns and `waveform_std[observed]`, local and non-local).
- Hot contacts: masking hides the reading but the spurious detections stay as spikes,
  and detection is unreliable.
