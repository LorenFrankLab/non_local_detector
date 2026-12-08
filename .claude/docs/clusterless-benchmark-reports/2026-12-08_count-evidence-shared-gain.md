# count-evidence-shared-gain

Subagent report, saved 2026-12-08. Text is the agent's own (agent `a2cafe7f42df5ae3f`); working folder `/cumulus/edeno/lowocc/benchmark/priors/count_evidence/`.

---

# Count evidence: face value vs negative-binomial shared gain vs count conditioned out (RS58 and SFA03 CA1, 60 µV pca16 probe K=64 l10, folds 0/2/4)

**Status.** All decodes for the six main cells finished and were tabulated. The UCSF VPN then dropped (about 00:30 PST, Dec 8; breeze and zephyr both time out, general internet works). I retried for about 2 h without reconnecting.
- **Not written:** `AGENT_REPORT.md` on breeze. This message is the report.
- **Not tabulated:** the RS58 100 µV contrast. Its decodes were finishing in tmux `count_evidence` at the drop.
- Every number below comes from `out/tables_test.md`, generated at about 23:20 PST from the complete 60 µV outputs.

**To finish once the VPN is back:**
1. Run `tail logs/q1.log logs/q3.log` and look for `QUEUE DONE`.
2. In `/cumulus/edeno/lowocc/benchmark/priors/count_evidence/`, run `nice -n 19 taskset -c 88 /cumulus/edeno/clusterless_high_d/.venv/bin/python scripts/cetable.py > out/tables.md`. That adds the 100 µV cell.
3. Save this text as `AGENT_REPORT.md`.
4. Run `tmux kill-session -t count_evidence`.

## Short answer
- **The count carries real position evidence, but face value over-weights it.**
- **Removing the count's position dependence (`cond`) fails.** On RS58 it costs −8.4 nats/s of rate-adjusted full score and −18.6 of identity while still. It also loses the most non-local content.
- **Every negative-binomial discount improves both deciding scores on both sessions.** This holds for every strength tried and every fold. So part of the count evidence is shared rate.
- **The training-chosen gain strength fails the content check.** It loses supported non-local events beyond ordinary churn on both sessions.
- **A weaker fixed gain (a = 8, gain CV 0.35) passes every part of the rule.** But I picked it after seeing the curve, not by a training criterion. It is a hypothesis to confirm, not a result.

## Reproduction check (measured)
- **Common-events decodes (A-restricted, face value) against the stored checks2 per-row scores.** 37 files: 60 µV decoders, K=128 fits and reference flats, all folds and both directions.
  - Largest per-bin difference: s_full 1.3e-6, identity 1.5e-6, count 4.7e-7, gain-adjusted full 2.8e-14 nats.
  - State probabilities match to ≤ 6.1e-6. RS58 fold 0 matches exactly.
- **All-shank decodes, RS58 folds 0/2/4.** Marginal likelihoods match the pilot JSONs within 0.3 nats out of 1.15e7, for the decoder and the flat.
  - Fold 0 info vs own flat: 727.7 nats/s (pilot 727.67).
  - Coverage 0.594 and MAP error 5.9 cm (pilot 0.594, 5.94 cm).
- **SFA03 all-shank** is not comparable to the pilot: the pilot decoded the full 687 s, here the first 300 s, as checks2 does. The A-restricted checks cover SFA03.
- **NB fit check:** the all-shank fit on RS58 fold 0 gives a = 3.60, matching the nb_gain report's 3.6.

## Variant definitions (exact)

**Notation, per 2 ms bin and state column s:**
- λ_s(e, m) is the intensity on shank e for mark m, including the β·q(m) background.
- Λ_s is its total over the decoder's shanks; μ_s = Δ·Λ_s is the expected count.
- N is the total count on the decoder's shanks in the bin.
- p_s(e, m) = λ_s(e, m) / Λ_s.

**The package likelihood:**
- LL_s = Σ_j log(Δ λ_s(e_j, m_j)) − μ_s = Σ_j log p_s(e_j, m_j) [identity] + N log μ_s − μ_s [count].
- LL comes from the fit's own `compute_log_likelihood` with the spikes; μ from the same call with no spikes.
- Each variant's LL is passed to the fit's own `predict()`. Transitions, initial conditions and encoding are untouched. Missing bins stay 0.

**States:**
- Local is evaluated at the tracked position.
- Non-Local Continuous and Non-Local Fragmented have one column per interior bin.
- No-Spike has intensity no_spike_rate·q_e(m) on every shank, so its expected count is n_shanks·rate·Δ.

**1. `face`:** LL unchanged, every state.

**2. NB shared gain (`nb_train`; curve `nb_a32`, `nb_a8`, `nb_a2`, `nb_a0.5`):**
- One gain per bin, g ~ Gamma(a, b), multiplies every shank and every state (Local, No-Spike and non-local alike). Independent across bins (γ = 0). Integrated out:
  LL_s + μ_s + a log b − (a+N) log(b+μ_s) + lgamma(a+N) − lgamma(a).
- The identity part is unchanged; only the count part is discounted.
- **Training criterion for `nb_train`:** (a, b) maximize the NB predictive likelihood of the decoder's total count in every observed training bin (all folds except the decoded one). The mean is the fit's own Local expected count at the tracked position. This is the nb_gain criterion with γ = 0.
- One (a, b) per fit and per decoding half:
  - RS58: a = 4.2–4.5 (gain CV ≈ 0.48); training gain over Poisson 0.055–0.068 nats/bin.
  - SFA03: a = 1.67–1.78 (CV ≈ 0.76); 0.076–0.085 nats/bin.
  - The fitted prior mean gain a/b is 0.997–0.998.
- Curve points use b = a. Gain CV is 0.18 at a = 32, 0.35 at 8, 0.71 at 2 and 1.41 at 0.5.

**3. `cond`, count conditioned out of position (diagnostic):**
- **Local, NL-Continuous, NL-Fragmented:** Σ_j log p_s(e_j, m_j | x) + N log μ̄ − μ̄.
  - μ̄ = Δ × the total intensity of the decoder's own frozen-mark flat. It is position-free and the same for all three spatial states.
  - So position evidence comes only from which shank and mark fired, normalized by Λ(x). The count says nothing about where, or about Local vs non-local.
- **No-Spike:** unchanged. Its count term carries no position, and keeping it lets the dynamics still tell silence from firing.
- **Zero-spike bins:** the spatial states all get −μ̄; No-Spike gets its face-value −n_shanks·rate·Δ.
- **On a frozen flat this variant is the identity** (measured: flat marginal likelihood −11730330.6 vs −11730330.7).
- The "drop the count in every state, No-Spike included" version is the a → 0 limit of the NB family; `nb_a0.5` is near it.

**References:**
- **Own-flat information:** the flat is decoded with the same treatment and the same (a, b).
- **Common-events score:** the main tables keep the stored fixed reference (the A-restricted thr100 probe_l10 frozen flat, as in the standard tables), so paired differences are pure decoder differences.
- **Reference shift:** I also decoded that reference with each treatment ((a, b) fitted the same way on its thr100 half). For `cond` the shift is 0 by construction (measured).

## Common-events score: paired differences, variant − face value

Pooled over folds 0/2/4 (mean of fold estimates; interval from the mean of fold 10 s block-bootstrap draws). Units are nats/s, both directions, probe_l10 judge. The effects have the same sign and similar size in each fold.

**RS58.** Face levels (pooled, from the count-split report): count part 63.3, raw full 115.5, rate-adjusted full 89.9. Fold 0 face: identity running 34.7, identity still 118.5.

| variant | identity running | identity still | rate-adjusted full | rate-adj. full, running | raw full | count part |
|---|---|---|---|---|---|---|
| nb_a32 | +1.6 [1.4, 1.8] | +1.1 [0.9, 1.3] | +1.1 [1.0, 1.3] | +1.5 | −0.5 | −1.2 |
| nb_a8 | +4.4 [3.8, 5.0] | +3.6 [2.8, 4.4] | +3.0 [2.4, 3.6] | +3.8 | −2.2 | −4.0 |
| **nb_train** | **+6.0 [5.2, 6.8]** | +5.5 [4.3, 6.7] | **+3.9 [3.0, 4.8]** | +4.7 | −4.0 [−5.2, −2.9] | −6.5 |
| nb_a2 | +7.5 [6.4, 8.7] | +8.3 | +4.4 [3.2, 5.6] | +5.1 | −7.8 | −11.0 |
| nb_a0.5 | +8.5 [7.1, 9.9] | +11.5 | +3.2 [1.6, 4.7] | +4.3 | −16.0 | −19.5 |
| cond | +6.5 [5.0, 8.0] | **−18.6 [−21.5, −16.0]** | **−8.4 [−10.7, −6.2]** | +2.6 | −19.1 | −21.4 |

**SFA03 CA1.** Fold 0 face: identity running 20.6, identity still 24.6, rate-adjusted full 16.1, raw full 34.4, count part 20.7.

| variant | identity running | identity still | rate-adjusted full | rate-adj. full, running | raw full | count part |
|---|---|---|---|---|---|---|
| nb_a32 | +0.7 [0.6, 0.8] | +1.3 | +1.0 [0.9, 1.2] | +0.8 | +0.5 | −0.1 |
| nb_a8 | +2.3 [2.0, 2.6] | +4.6 | +3.4 [3.0, 4.0] | +2.6 | +1.5 | −0.4 |
| **nb_train** | **+5.4 [4.6, 6.2]** | +13.7 [11.9, 15.4] | **+9.1 [7.9, 10.3]** | +6.1 | +2.7 [1.9, 3.7] | −1.8 |
| nb_a2 | +5.1 | +12.5 | +8.4 | +5.8 | +2.6 | −1.6 |
| nb_a0.5 | +7.4 | +22.5 | +13.1 | +8.1 | +1.4 | −5.1 |
| cond | +5.4 [4.1, 6.8] | +4.9 [2.6, 7.2] | +5.7 [4.2, 7.5] | +8.2 | −3.6 | −9.9 |

**nb_train against the variant-treated reference (measured).**
- Shift of the reference itself (identity running / rate-adjusted full / raw full / count part):
  - RS58: +0.5 / +3.3 / +1.9 / +1.3.
  - SFA03: +2.0 / +2.3 / +1.3 / +1.0.
- Paired difference with both decoder and reference treated:
  - RS58: identity running +5.4 [4.6, 6.3], rate-adjusted full **+0.6 [−0.4, 1.7]**.
  - SFA03: identity running +3.5 [2.7, 4.2], rate-adjusted full +6.8 [5.7, 8.0].
- The rule ("no worse than face value") still holds under the matched reference.

## Own-flat information and running posterior (all shanks; reported, not deciding)

| | info vs own flat (nats/s) | cov95 running | HPD95 (cm²) | MAP error (cm) | P(NL) running / still / ripple | events kept of face |
|---|---|---|---|---|---|---|
| RS58 face | 775.1 [737, 814] | 0.587 | 115 | 6.3 | 0.760 / 0.400 / 0.852 | 1666 |
| RS58 nb_a8 | 646.8 | 0.622 | 130 | 6.3 | 0.693 / 0.366 / 0.824 | 1474 |
| RS58 nb_train | 591.7 | 0.638 | 130 | 6.2 | 0.671 / 0.351 / 0.802 | 1400 (84%) |
| RS58 cond | 485.3 | 0.666 | 144 | 6.3 | 0.635 / 0.340 / 0.770 | 1316 |
| SFA03 face | 364.5 [336, 395] | 0.681 | 261 | 8.4 | 0.690 / 0.469 / 0.935 | 2396 |
| SFA03 nb_a8 | 329.6 | 0.708 | 296 | 8.4 | 0.652 / 0.451 / 0.927 | 2241 |
| SFA03 nb_train | 300.0 | 0.734 | 340 | 8.4 | 0.616 / 0.445 / 0.919 | 2088 (87%) |
| SFA03 cond | 280.3 | 0.763 | 428 | 8.4 | 0.596 / 0.488 / 0.908 | 1988 |

- Own-flat information falls with every discount: −24% (RS58) and −18% (SFA03) for nb_train.
- This repeats the nb_gain finding. It should not decide, because own-flat information rewards following shared rate.
- MAP error is unchanged.

## Non-local content check (A-restricted decodes, both directions, folds pooled)

**Definitions:**
- An event is P(non-local) > 0.8 for ≥ 40 ms.
- Support of a face-value event = the sum over its bins of B's identity score under the face-value posterior minus under Local at the tracked position. Supported if > 0.
- Lost = no variant event overlaps it.
- Churn = the stored K=128 fit at face value against K=64.

**RS58: 2820 face events (1767 supported).**

| | kept | lost supported (face beats variant on B identity) | lost unsupported | support lost (share) | lost supported running / still | NL MAP within 10 cm of face | P(NL) ripple |
|---|---|---|---|---|---|---|---|
| nb_a32 | 97.0% | 36 (18) | 50 | 0.3% | 26 / 10 | 98.0% | 0.777 |
| nb_a8 | 90.9% | 107 (57) | 150 | 1.0% | 74 / 33 | 93.9% | 0.767 |
| nb_train | 87.5% | **152 (86)** | 201 | **1.5%** | 99 / 53 | 91.2% | 0.760 |
| nb_a2 | 84.1% | 185 (115) | 262 | 1.9% | | 87.3% | 0.754 |
| nb_a0.5 | 80.4% | 223 (158) | 331 | 2.3% | | 82.5% | 0.750 |
| cond | 78.4% | 248 (181) | 360 | 2.5% | 162 / 86 | 79.6% | 0.749 |
| churn K128 | 92.5% | **97 (64)** | 115 | **1.2%** | 66 / 31 | 77.3% | 0.785 |

- Face P(NL) at ripple rows: 0.783.

**SFA03: 3343 face events (2057 supported).**

| | kept | lost supported (face beats variant) | lost unsupported | support lost (share) | lost supported running / still | NL MAP within 10 cm | P(NL) ripple |
|---|---|---|---|---|---|---|---|
| nb_a32 | 98.0% | 36 (22) | 31 | 0.4% | 15 / 21 | 98.7% | 0.910 |
| nb_a8 | 94.1% | 104 (70) | 94 | 1.1% | 48 / 56 | 95.6% | 0.907 |
| nb_train | 86.3% | **237 (166)** | 221 | **3.2%** | 111 / 126 | 87.8% | 0.893 |
| nb_a2 | 86.8% | 226 (160) | 216 | 3.1% | | 88.7% | 0.895 |
| nb_a0.5 | 80.7% | 334 (241) | 312 | 4.9% | | 79.6% | 0.871 |
| cond | 77.5% | 394 (302) | 359 | 5.6% | 190 / 204 | 73.2% | 0.847 |
| churn K128 | 90.8% | **148 (107)** | 158 | **2.2%** | 51 / 97 | 73.5% | 0.908 |

- Face P(NL) at ripple rows: 0.911.

**What the content check shows:**
- **NB changes whether, not where.** The median non-local MAP shift is 0 cm and 88–99% of shared non-local bins stay within 10 cm, against 73–77% for churn.
- **On many lost events the variant predicts B better.** On events nb_train loses, its own B identity score beats face value in 72% (RS58) and 60% (SFA03) of events; the medians are +0.6 and +0.2 nats. Churn: 63% and 59%.

## Decision against the pre-stated rule
**Rule:** identity while running and rate-adjusted full no worse than face value on both sessions, and no loss of supported non-local content beyond ordinary churn.

- **nb_train (strength chosen on training data): not a candidate.**
  - The scores pass on both sessions (all intervals above 0).
  - It loses more supported events than churn on both sessions:
    - RS58: 152 vs 97 events, 86 vs 64 where face beats the variant, 1.5% vs 1.2% of support.
    - SFA03: 237 vs 148 events, 166 vs 107, 3.2% vs 2.2% of support.
- **nb_a8 (fixed a = 8): passes every part.**
  - Scores: identity +4.4 / +2.3, rate-adjusted full +3.0 / +3.4, all above 0.
  - Content within churn:
    - RS58: 107 vs 97 events (face-better 57 vs 64), 1.0% vs 1.2% of support.
    - SFA03: 104 vs 148 events, 1.1% vs 2.2% of support.
  - **Caveat:** a = 8 was chosen after seeing the curve. Treat it as a candidate to confirm, not a training-chosen setting.
- **nb_a32: passes, small gains** (identity +1.6 / +0.7).
- **cond: fails.** On RS58: rate-adjusted full −8.4, identity still −18.6, the largest content loss.

**Inferred reading:**
- The training count likelihood prefers a strong over-dispersion (a ≈ 4.4 on RS58, 1.7 on SFA03). At that strength the decoder gives up some supported non-local events.
- So the right answer looks like a moderate shared-gain prior, weaker than the training criterion picks, not removal of the count.
- A training criterion that targets this point does not exist yet.

## Caveats
- Two sessions and one model (pca16 probe K=64 l10, 60 µV).
- The RS58 100 µV contrast was decoded but not tabulated.
- γ = 0 only (no gain memory).
- "Supported" uses one judge (thr100 probe) and a lenient > 0 threshold.
- Churn is a single kind (K=128 vs K=64).
- SFA03 folds are decoded over their first 300 s.
- The NB training criterion uses in-sample Local expected counts. It does not see the held-out over-prediction of immobile counts.
- Events are found on concatenated observed rows.
- Measured: every table value. Inferred: the readings above ("discount, not remove"; "a moderate prior").

## Files (on breeze, `/cumulus/edeno/lowocc/benchmark/priors/count_evidence/`)
- Scripts: `scripts/cedecode.py` (re-decode with the variants), `scripts/cetable.py` (tables), `scripts/runq.sh`, `scripts/q1.txt` / `q2.txt` / `q3.txt`, `scripts/env.sh`.
- Outputs: `out/<dataset>/f<fold>/{alt_AB,alt_BA,full}/*.npz`, `out/tables_test.md` (60 µV, complete), `logs/`.
- Resources: CPU only, cores 84–87, `nice 19` / `ionice` idle. Nothing outside this folder was written.

---

**Addendum (2026-12-08, after the VPN returned): RS58 100 µV contrast**, from `out/tables.md` (regenerated by `cetable.py`; face value reproduces stored per-bin scores to ≤7.2e-6). Paired differences vs face value, pooled folds 0/2/4, nats/s: nb_a8 identity running +0.9 [0.7, 1.0], identity still +2.8, rate-adjusted full +0.8 [0.7, 1.0]; training-chosen +1.1 / +3.7 / +1.1; nb_a0.5 +4.1 / +21.0 / +3.7; cond +1.5 / −33.8 / −19.1. Same signs as at 60 µV, roughly a quarter of the size: at 100 µV the count term over-weights less. Content check not tabulated for this cell.
