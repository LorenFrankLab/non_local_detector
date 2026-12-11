# Judging harness v2, steps C and B: inner-tuned KDE and transition-only EM refits, RS58 and SFA03 CA1 (2026-12-10)

These are the same sessions, folds (0/2/4), shank-split decodes, four counted judges, intervals and label rules as
`2026-12-10_judging-v2.md`.
- **Counted judges:** the probe-mixture judge, the 6 cm KDE judge, and the curated-unit GLM and KDE judges.
- **Labels:** **better / worse** means all four judges agree. **judge-dependent** means anything else short of all four
  giving 0 (**not distinguishable**).
- **Units:** all scores are paired differences against the K=64 seed mean, in nats/s, with [95% block + seed]
  intervals.
- **Pre-registration:** RULE.md Amendment 4 was written before any C or B result existed and was not changed
  afterwards (sha256 1ed63da1…).
- **Outputs:** on breeze in `/cumulus/edeno/lowocc/benchmark/priors/judging_v2/out/`.
  - Comparison 1: `RESULTS_DRAFT_tunedkde.md`, plus `_tunedkde_3seeds` for the three-seed supplement.
  - Comparisons 2 and 3: `RESULTS_DRAFT_trrefit.md`.
  - Fits, refits and timing: `CB_SUMMARY.md`.
  - Matching `results_*.json` files.

## Answers to the pre-registered questions

1. **Comparison 1: mixture vs inner-tuned KDE, all arms on the same fixed default transitions.**
   - **RS58:** the inner-tuned KDE is **worse** under all four judges for identity while running and rate-adjusted
     running.
     - Identity while running: −99.0 / −25.3 / −162.2 / −141.5 (probe / 6 cm KDE / curated GLM / curated KDE).
     - Its other three scores are judge-dependent. Only the 6 cm KDE judge dissents in rate-adjusted all; the 6 cm KDE
       judge gives + and one curated judge gives 0 in both immobile scores.
   - **SFA03:** every score is **judge-dependent**, and the split runs along judge family.
     - Identity while running: −9.3 / **+12.5** / −4.5 / **+6.7**.
     - The probe-mixture and curated GLM judges rate the tuned KDE worse; the 6 cm KDE judge and, while running, the
       curated KDE judge rate it better.
   - **Across both sessions,** only the probe-mixture judge gives a negative sign on both sessions in every score.
     The curated GLM judge does so in 4 of 5 (0 on SFA03 rate-adjusted running).
   - **Three seeds:** adding K=64 seed 2 to the baseline leaves every inner-tuned KDE label unchanged.
2. **Comparisons 2 and 3: do the conclusions survive transition-only EM refits?**
   - **Yes.** With the transitions refitted on both sides, the inner-tuned KDE is again **worse** on RS58 for identity
     while running and rate-adjusted running. Rate-adjusted all now joins them: the 6 cm KDE judge moved from 0 to −6.0
     [−11.3, −1.1].
   - **SFA03** stays judge-dependent with the same family split: identity while running −12.9 / +11.6 / −8.4 / +6.7.
   - **The refit barely moves the mixtures.** Refit minus stored is ≤ 3.9 nats/s in magnitude for the K=64 seeds and
     ≤ 5.6 for the shared gain.
   - **It moves the KDEs more, and mostly down.**
     - On SFA03 the inner-tuned KDE loses 1.5–10.5 nats/s under every judge in every score.
     - On RS58 the benchmark KDE loses 12–42 nats/s under the 6 cm and 2 cm KDE judges while running and overall (2–5
       while immobile), but gains 5–11 under the probe-mixture judge and both curated judges for identity while running.
   - **Reading rule** (Amendment 4: "the mixture beats a tuned KDE baseline" needs the tuned KDE labelled worse in both
     comparisons for that score and session):
     - The claim **holds on RS58 for identity while running and rate-adjusted running**.
     - It does not hold for any other RS58 score.
     - It does not hold for any SFA03 score. There the result is judge-dependent in both comparisons.

## Labels (sign pattern probe / 6 cm KDE / curated GLM / curated KDE)

| comparison | arm | session | identity running | rate-adj. all | identity immobile | rate-adj. running | rate-adj. immobile |
|---|---|---|---|---|---|---|---|
| 1 (default transitions) | inner-tuned KDE | RS58 | **worse** | judge-dep. (−0−−) | judge-dep. (−+−0) | **worse** | judge-dep. (−+−0) |
| | | SFA03 | judge-dep. (−+−+) | judge-dep. (−+−0) | judge-dep. (−+−−) | judge-dep. (−+0+) | judge-dep. (−+−−) |
| | benchmark KDE (same as primary) | RS58 | **worse** | judge-dep. (−0−−) | judge-dep. (−+00) | **worse** | judge-dep. (−+−0) |
| | | SFA03 | judge-dep. (0+++) | judge-dep. (0+++) | not dist. | judge-dep. (0+++) | judge-dep. (−000) |
| 2 (all refitted) | inner-tuned KDE | RS58 | **worse** | **worse** | judge-dep. (−+−0) | **worse** | judge-dep. (−+−−) |
| | | SFA03 | judge-dep. (−+−+) | judge-dep. (−+−−) | judge-dep. (−0−−) | judge-dep. (−+0+) | judge-dep. (−0−−) |
| | benchmark KDE | RS58 | **worse** | **worse** | judge-dep. (−+00) | **worse** | judge-dep. (−+−−) |
| | | SFA03 | judge-dep. (0+++) | judge-dep. (0+00) | judge-dep. (−0−0) | judge-dep. (0+++) | judge-dep. (−000) |
| | shared gain a=8 | RS58 | judge-dep. (+0++) | judge-dep. (+0++) | **better** | judge-dep. (+−++) | judge-dep. (+0++) |
| | | SFA03 | **better** | **better** | **better** | **better** | **better** |

Identity while running (nats/s, [95%] where needed; probe / 6 cm KDE / curated GLM / curated KDE):

| comparison | arm | RS58 | SFA03 |
|---|---|---|---|
| 1 | inner-tuned KDE | −99.0 / −25.3 / −162.2 / −141.5 | −9.3 [−12.8, −5.5] / +12.5 [+9.0, +16.6] / −4.5 [−7.4, −1.2] / +6.7 [+4.4, +9.1] |
| 1 | benchmark KDE | −116.8 / −31.7 / −183.7 / −171.0 | −0.6 / +9.7 / +3.1 / +3.4 |
| 2 | inner-tuned KDE | −96.0 / −32.9 / −155.9 / −139.1 | −12.9 [−16.9, −8.9] / +11.6 [+7.8, +15.4] / −8.4 [−11.4, −5.2] / +6.7 [+4.1, +9.5] |
| 2 | benchmark KDE | −112.2 / −51.4 / −172.0 / −164.5 | −0.7 / +10.8 / +4.1 / +5.8 |
| 2 | shared gain a=8 | +4.7 / −0.2 / +11.0 / +8.1 | +3.4 / +2.6 / +4.2 / +3.6 |
| seed spread (SS), K=64 stored / refitted | | 1.1 / 0.1 / 1.7 / 0.5 ; 0.5 / 0.3 / 1.0 / 0.0 | 1.0 / 0.8 / 0.5 / 0.7 ; 0.8 / 0.7 / 0.5 / 0.8 |

## Confirmed vs fragile

**Confirmed: the same label in both comparisons and, where checked, with three seeds.**
- **RS58, inner-tuned KDE:** worse for identity while running and rate-adjusted running under all four judges.
  - The two comparisons agree.
  - The deficit is large: 25–162 nats/s, against a seed spread of ≤ 1.7.
- **RS58, benchmark KDE:** worse for the same two scores.
- **SFA03, inner-tuned KDE:** the family split appears in every score of both comparisons.
  - The probe-mixture judge always gives −, by 7–14 nats/s.
  - The 6 cm KDE judge gives + or 0, never −.
  - The curated judges follow their own family: the GLM judge sides with the probe judge, and the KDE judge, while
    running, sides with the 6 cm KDE judge.

**Fragile: labels that change with the seed set, the transitions or a single judge.**
- **The two-seed vs three-seed baseline** changes only two labels, both for the benchmark KDE on SFA03:
  - identity immobile: 0000 → 0+00;
  - rate-adjusted immobile: −000 → −+00.
  - The 6 cm KDE judge sits near its threshold in both cells.
- **Stored vs refitted transitions** changes several labels:
  - **RS58 inner-tuned and benchmark KDE, rate-adjusted all:** judge-dependent → worse. The 6 cm KDE judge crossed
    to −, because the refit lowers the KDE arms under that judge and not the mixtures.
  - **Shared gain:** RS58 identity immobile becomes better, and SFA03 identity running and rate-adjusted running
    become better. These are shifts between comparisons, not confirmed gains.
  - **SFA03 benchmark KDE, identity immobile:** not distinguishable → −0−0.
- **Comparison 2 has no three-seed supplement.** Refitting seed 2 would have taken the total past 32 GPU-h, and the
  user's cap for C+B was 32 GPU-h.

**Descriptive, not labelled.**
- **The inner selection's choice did not carry over to the held-out shank-judged score on SFA03.**
  - Inner Local information (at the tracked position, against a flat refit) favours the tuned KDE over the benchmark
    KDE in every cell: by 96–118 nats/s on RS58 and 17–30 nats/s on SFA03.
  - On RS58 the tuned KDE also does better on the held-out score: −99.0 against −116.8 under the probe judge,
    identity while running.
  - On SFA03 it does worse under the probe-mixture and curated GLM judges: −9.3 against −0.6, and −4.5 against +3.1.
  - The difference between the two KDE arms has no interval of its own; both are measured against the same baseline.

## Do any labels depend on the three non-converged refits?

Three refits reached the 100-iteration cap, flagged by the package's "EM did not converge" warning.

| refit | final objective change per bin | final transition change |
|---|---|---|
| RS58 fold 4, K=64 seed 0 | 4.8e-8 | 3.9e-4 |
| RS58 fold 4, K=64 seed 1 | 5.0e-8 | 4.3e-4 |
| SFA03 fold 2, shared gain a=8 | −1.3e-8 | 1.2e-4 |

- **What failed:** the objective test (1e-5 per bin) was met. Only the transition test (every probability changing by
  less than 1e-4) was not.
- **Usage:** per Amendment 4 they are used as they stand. The two RS58 refits are the refitted baseline's fold 4 in
  comparison 2.
- **Check:** I recomputed every labelled cell's per-fold estimates in comparison 2 with the affected fold left out:
  fold 4 for every RS58 arm, and fold 2 for SFA03's shared gain.
- **Result:** in every labelled cell, the mean of the other two folds keeps the label's sign beyond the seed spread.
  **No label depends on the non-converged refits.**
  - Example, RS58 inner-tuned KDE, identity running, probe judge: per fold −97.0 / −89.6 / −101.5.
  - Example, SFA03 shared gain, identity running, probe judge: +4.0 / +3.0 / +3.2.
- **Two refits that are not flagged:** the SFA03 fold 2 K=64 seed 0 and seed 1 refits converged at iterations 99 and
  100. My first summary flagged them by iteration count; the package's warning is the right test.

## What C and B fitted

**Inner-tuned KDE choices.** Inner folds 1 and 3; Local information against a flat refit (position kernel 10⁴ cm),
first 300 s, in nats/s.

| session | fold | chosen mark width w (noise SD) | chosen position kernel p (cm) | inner information | benchmark (3, 2 cm) |
|---|---|---|---|---|---|
| RS58 | 0 / 2 / 4 | 4.5 / 4.5 / 4.5 | **2** / **2** / **2** | 470 / 447 / 433 | 374 / 339 / 315 |
| SFA03 | 0 / 2 / 4 | 3 / 3 / 3 | 3.5 / 6 / 6 | 112 / 88 / 91 | 95 / 62 / 62 |

- **RS58 sits at the grid edge.** Its tuned KDE uses the lower edge of the grid, p = 2 cm. Amendment 4 allows no lower
  extension, because 2 cm is already below the 3 cm place bin. The RS58 tuned KDE is therefore tuned only as far as
  the grid allows.
- **No other edge extension applied:** no chosen width was at 2 or 6, and no chosen kernel was at 12 cm.
- **Check C0 passed:** the refit at (3, 2 cm) reproduced the stored benchmark KDE exactly (relative difference 0).

**Transition refits.** Diagonals of the refitted 4×4 matrix; the stored matrix is 0.990 / 0.980 / 0.960 / 0.960.

| arm | RS58 Local / No-Spike / Non-Local Continuous / Non-Local Fragmented | SFA03 |
|---|---|---|
| K=64 seeds 0 and 1 | 0.981–0.983 / 0.980 / 0.955–0.960 / 0.64–0.66 | 0.968–0.972 / 0.980 / 0.955–0.960 / 0.20–0.32 |
| shared gain a=8 | 0.987–0.989 / 0.980 / 0.959–0.962 / 0.69–0.72 | 0.978–0.979 / 0.980 / 0.956–0.960 / 0.28–0.34 |
| benchmark KDE | 0.993–0.994 / 0.980 / 0.974–0.976 / 0.49–0.54 | 0.988–0.991 / 0.980 / 0.972–0.980 / 0.23–0.27 |
| inner-tuned KDE | 0.990 / 0.980 / 0.958–0.962 / 0.48–0.52 | 0.988–0.991 / 0.980 / 0.982–0.983 / 0.28–0.34 |

- **Fragmented state:** EM shortens its dwell in every arm. Its self-transition falls from 0.96 to 0.20–0.72, which is
  a mean dwell of 2.5–7 ms at 2 ms bins, against 50 ms stored.
- **No-Spike row:** it stayed at its stored values in every refit, as designed: the package's EM freezes the No-Spike
  states' rows by default (`frozen_discrete_transition_rows="no_spike"`), so their self-transition cannot collapse
  to fit stray gaps between spikes.
- **Iterations to converge:**
  - RS58 KDE refits: 16–21.
  - RS58 mixture refits: 60–81, apart from the two at the cap.
  - SFA03 refits: 25–100, one of them (shared gain, fold 2) at the cap.

## Wrong-trajectory test (pre-registered primary metric)

This is the non-local mass within 10 cm of the true position, on running rows at least 30 cm from the supplied
position. Values are arm minus the K=64 seed mean, with [95% block interval].

| session | inner-tuned KDE, comparison 1 | inner-tuned KDE, comparison 2 | benchmark KDE, comparison 2 |
|---|---|---|---|
| RS58 | −0.117 [−0.132, −0.101] | −0.089 [−0.104, −0.075] | −0.103 [−0.117, −0.090] |
| SFA03 | −0.033 [−0.054, −0.012] | −0.019 [−0.040, +0.003] | +0.078 [+0.063, +0.094] |

- **RS58:** both KDEs follow the wrong supplied trajectory more than the mixture, with or without refitted
  transitions.
- **SFA03:**
  - The inner-tuned KDE is slightly worse with default transitions and not distinguishable after the refit.
  - The benchmark KDE stays better, as in the primary study: +0.065 stored, +0.078 refitted.

## Gates and checks

- **Gates:** 168/168 pass in all three scores (comparison 1 with two seeds and with three, comparisons 2/3). This
  covers G1 judge rebuilds, G2 reproduction of stored decodes, G3 review numbers and G4 stored gain.
- **G2 does not apply to the arms fitted in this step,** because they have no stored decode.
- **The updated v2score** (with arm, wrong-arm, suffix and pairs options) reproduces the primary `results.json` with
  default arguments: 5,742 of 5,742 values identical.

## GPU time and cost per step

The total is **26.62 GPU-h** of lock-held time against the 32 GPU-h cap, including the smoke tests and 0.22 GPU-h of
zephyr smokes. Wall time was 12:14–19:08 PST. All GPU work ran on breeze A100 80GB cards with snapshots "main" and
"pr275", JAX 0.7.2.

| step | n | GPU s each (median, range) | peak GPU memory | GPU-h |
|---|---|---|---|---|
| inner selection (48 evaluations each) | 6 | 783 (713–855) | 1.4–1.9 GB | 1.31 |
| inner-tuned KDE fit | 6 | 214 (146–291) | up to 64 GB (XLA pool) | 0.36 |
| transition refit, RS58 KDE | 6 | 561 (521–625) | 33.7 GB | |
| transition refit, RS58 mixture | 9 | 1253 (1103–1711) | 33.7 GB | |
| transition refit, SFA03 KDE | 6 | 2917 (1745–4741) | 62 GB | |
| transition refit, SFA03 mixture | 9 | 4845 (4276–5241) | 62 GB | |
| transition refits, all (including the stopped 2025 s smoke refit) | 31 | | | 21.95 |
| decodes (split and wrong-trajectory) | 102 | 98 (39–156) | 5.0–10.0 GB | 2.74 |
| check C0, zephyr smokes | 3 | | | 0.27 |

- **Peak GPU memory** is nvidia-smi `memory.used` on the claimed card, which includes XLA's pool. For the RS58 refits,
  JAX's own peak was 15 GB.
- **Peak host memory** ranged from 3.4 GB (inner selection) to 49 GB (SFA03 inner-tuned KDE refit).
- **Where the time went:** refits of SFA03's 1.37 million training bins (2,748 s) on its 972-bin state space cost
  about 50 s per EM iteration. The package warned that dense EM there needs about 43 GB.

## Procedural notes

These are in `work/PROCEDURAL_NOTES.md` and `logs/run_all.log`. None changes a model, the data, a score or a tolerance.

1. **Smoke SFA03 refit stopped at 30 min of EM** at the coordinator's instruction, before the full run was approved.
   It stopped at iteration 37 and was rerun from scratch in the full run, where it converged at iteration 82.
2. **First full-run launch: shell function bug.** run_cb.sh defined a shell function named `tr`, which shadowed the
   `tr` command and made the GPU-cap check recurse. No GPU was claimed. The function was renamed and the run
   relaunched.
3. **GPU claim rule relaxed, for this C+B run only (user-approved).** From 16:56 PST no breeze GPU met the claim rule
   (under 500 MiB used, 0% utilisation), because another user's Jupyter kernels held idle CUDA contexts of about 1.3 GB
   on every card. The rule became under 2048 MiB at 0% utilisation in two samples 3 s apart. The runner was stopped by
   its tmux window with no GPU step running, then restarted as run_cb3.sh / gpulib3.sh with all markers kept.
4. **Zephyr approved but not used (MAX_GPUS raised to 20).**
   - A smoke decode of the stored K=64 arm on zephyr passed G2 (state 1.9e-5, identity ≤ 1.9e-4).
   - But it ran about 2.8× slower than breeze, with host load about 280 on 96 cores, so by the coordinator's 2× rule
     every C+B step ran on breeze.
   - My first zephyr smoke ran on busy cores, and its wrapper mis-redirected the judge inputs. The second used
     verified idle cores.
5. **Comparison-1 scores ran early.** The coordinator, at the user's request, started `score_tunedkde` and
   `score_tunedkde_3seeds` at 18:33:56 PST, before the lanes ended. Their inputs were complete, and the step names were
   the runner's own. The order does not affect the pre-registered scores.
6. **Iteration logging added.** trrefit.py began logging every EM iteration after the RS58 fold 0 K=64 smoke refit.
   That refit's objective trace is in its JSON (`em_attrs`) only.
7. **Seed-2 refits not run:** they would have taken the total past 32 GPU-h.
8. **Earlier report corrected:** `2026-12-10_judging-v2.md` now says every arm in the primary study used the same
   fixed default transitions.

## Caveats

- **Two CA1 probe sessions** (RS58 and SFA03), three scored folds each, as in the primary study.
- **SFA03 is judged on only part of its scored folds:** the first 300 s of each, but refits use every non-scored row.
- **The RS58 inner-tuned KDE sits at the 2 cm edge** of the position-kernel grid.
- **On SFA03 the inner selection criterion did not pick the KDE** that the probe judge scores best.
- **Comparison 2 rests on two seeds;** its seed term comes from the refitted seeds 0 and 1 only.
- **Per-shank PCA-8 KDE was not tested** (deferred in Amendment 4).
