# Decoder test: 16-dimensional supervised projection against pca16

Subagent report, saved 2026-12-05. Text is the agent's own; reading only, nothing was run.

---

## Decoder test: SIR16 against pca16 (probe_l10, RS58 fold 0, 60 µV)

I ran both fits and scored them. The result is appended to `/cumulus/edeno/lowocc/benchmark/priors/clip_information/AGENT_REPORT.md` under "2026-12-05: decoder test". Everything is under `priors/clip_information/decoder_test/`; the full tables are in `compare.md`.

**Verdict.** On the deciding common-events (fixed-target) score, SIR16 ties pca16 at matched K under both judges:

| K | probe judge | markglm judge |
|---|---|---|
| 64 | +1.0 [−2.2, +3.8] | +1.1 [−1.5, +3.5] |
| 128 | −0.8 [−4.4, +2.5] | +0.0 [−3.1, +2.8] |

Its two parts move in opposite directions, consistently at both K and under both judges:
- **Identity while running** (the gain-robust part) rises: +9.2 [+5.9, +12.0] and +8.9 [+5.2, +12.6] with the probe judge.
- **Count** falls: −3.7 [−4.5, −2.9] and −4.0 [−5.0, −3.1].

**Own-flat information** is +27.0 [+9.9, +43.1] at K = 64 and +6.0 [−11.8, +22.4] at K = 128. At K = 64 it has the same sign as the common-events score (only own-flat is significant). At K = 128 the signs differ, but both are ties.

**Setup checks.**
- **Settings.** The queue lines copy the baselines' own lines, adding only `--feature-dir` and `sir16`. The K = 64 fit is pinned with `--package pr275`, the snapshot its baseline used; the harness default for probe_l10 has since changed to `pr275_emcost`, which K = 128 uses, as its baseline did. Both ran through `eval/run_queue.sh` on 2 GPUs.
- **Baseline reproduced through my path.** The copied fixed-target decode of the stored K = 64 pca16 fit gives 133.9, with per-row arrays matching checks2 to 3e-7. My per-row own-flat recomputation gives 727.669 against the JSON's 727.671 (K = 64) and 768.551 against 768.553 (K = 128).
- **SIR16 features.** Fitted per shank on training-fold running spikes, on the training PCA's first 128 whitened PCs, d = 16 fixed, then applied to every spike. The recomputed pca16 matches the stored features to at most 1.5e-5.
- **Noise floor.** The noise covariance is V′ cov_st V, the harness's exact propagation for pca16 (its pca16 noise reproduces to 6e-9). Projected spike-free noise-bank windows agree to 3–7%, with diagonal ratios 0.93–1.00. Condition numbers are ≤ 10.4. probe_l10 takes raw marks plus `noise_covariances` for both feature sets, so the floor is treated identically.
- **Fairness check.** Per SIR dimension, noise SD over total SD is 0.31–0.80. The share of variance above noise (median over shanks, held-out spikes) runs 0.86 → 0.57 across dims 1–16, against 0.98 → 0.77 for pca16; the worst SIR dimension is 0.33. No SIR dimension sits within a few percent of noise.

**Other measures, SIR16 − pca16, K = 64 / K = 128:**

| measure | K = 64 | K = 128 |
|---|---|---|
| own-flat info, running (nats/s) | +78.5 [+58, +99] | +43.3 [+29, +59] |
| own-flat info, immobile | −3.9 (n.s.) | −16.3 (n.s.) |
| Local, all | +64 | +67 |
| Local, running | +108 | +83 |
| 95% coverage, running | +0.003 | +0.018 |
| median MAP error, running (cm) | −0.41 (5.94 → 5.53) | −0.34 |
| P(non-local), running | −0.03 | −0.04 |
| ripple-proxy P(non-local) | 0.84 → 0.81 | 0.84 → 0.80 |
| pca16 non-local events kept | 89% | 87% |
| full common-events score, running | +5.6 | +5.0 |
| full common-events score, still | −1.8 (n.s.) | −4.2 |

- **Per-spike Local evidence by amplitude.** It rises in every class: about +29 / +14 / +16 / +6 / +3 nats/s for 60–80 / 80–100 / 100–150 / 150–250 / > 250 µV (all states, K = 64; K = 128 is similar). It is almost entirely the identity component.
- **Cost.**

| | GPU minutes | peak GPU memory |
|---|---|---|
| K = 64 | 51 vs 48 | 2.69 GB, same |
| K = 128 | 29 vs 38 | 5.0 vs 5.3 GB |

**What it implies (inference).** SIR16 should not be adopted: it ties on the deciding score. The cross-fitted Pillai measure correctly predicted gains in tracked-position (Local) information and in the gain-robust identity part. It does not predict the full common-events score, because that score also depends on count / shared-gain content, which position-supervised marks slightly reduce. So Pillai is a guide to identity information at the tracked position, not to the decision metric. A plausible but untested reading is that marks supervised on tracked position pull the decoder toward Local.

**Not run (stop rule):**
- other folds, to replicate the identity gain and count loss;
- SIR fitted on all states;
- SIR appended to pca16 rather than replacing it.

**Process notes.**
- The UCSF hosts were unreachable from 09:05 to 09:42 PST. The fits had already finished server-side, so nothing was lost.
- The FT scoring used copies of the checks2 scripts in `scripts/ft_copy/` that read checks2's cached judges and write only under `decoder_test/`. Since `sir16` is not in checks2's per-shank feature list, the decode needed `--assume-per-shank-features`; SIR16 is built from the shank's own clips only.
- No sessions or GPU locks are left running.
