# Probe-mixture EM defaults on the hippocampal panel (interim60 vs default)

2026-12-10. Study `priors/em_convergence`, stage 5, on breeze.

## Verdict

**The panel FAILS the pre-stated rule.** IM-1994 fails; SC104, IM-1871 and RS45 pass.

There are two separate problems:

1. **IM-1994 shows a small loss that is not under-fitting.** interim60 loses 0.6 nats/s of identity while running (ID) on IM-1994. The loss has the same sign on all three folds. The interval excludes 0. Yet every IM-1994 fit ran to the cap and reached a higher training objective than default.
2. **One validation run stops too early.** The single SQUAREM inner-validation run stopped on held-out noise in 4 of 18 fits. Those fits are under-fitted. Where it happened on the panel (IM-1871 fold 2), it cost up to 1.4 nats/s on ID.

## Setup

- **Arms.** Both arms use pca16, 60 µV, K=64 and a 10 cm smoothness prior.
  - interim60: SQUAREM, `em_validation_runs=1`, `n_em_iterations=60`. It was fitted with the package snapshot `pkgs/cc496fea`, commit cc496feaa14aef5c5d16516363684101a5db4c4b. The fit flags were the panel's own, including `--mask-artifact-union`.
  - default: the panel's stored K=64 fits (plain EM, 4 validation blocks, cap 100), scored through their stored decodes (`panel_kde_churn` `k64_repro`).
- **Churn.** Churn is the stored seed-1 refit minus stored K=64.
- **Pass rule.** It was written to STATUS.md at 2026-12-09 19:35 PST, before any number. For each session, on ID and on rate-adjusted full (RA):
  - the pooled difference must be at least −|seed churn|;
  - the 95% interval must include 0 or lie above it;
  - no fold may fall below −1.5 on ID.

  The coordinator's literal wording was "≥ churn". Where churn is positive, that would require interim60 to beat default. I used the churn magnitude instead. The literal version is reported in the table too.
- **Comparability gate: passes.** I refitted default with the snapshot on RS45 fold 0. Against the stored K=64 decode it differs by −0.000 nats/s on ID and RA.

## Deciding results

Paired differences in nats/s. Intervals are 95% 10 s block-bootstrap. Pooled = mean of folds 0/2/4.

| session | measure | interim60 − default per fold (f0 / f2 / f4) | pooled | seed churn | within churn | interval ok | verdict |
|---|---|---|---|---|---|---|---|
| SC104 CA1 | ID | −0.1 / −0.1 / −0.1 | −0.1 [−0.4, +0.2] | +0.5 | yes | yes | PASS |
| SC104 CA1 | RA | −0.0 / +0.2 / +0.0 | +0.0 [−0.1, +0.2] | +0.6 | yes | yes | |
| IM-1871 | ID | +0.6 / −1.4 / −0.3 | −0.4 [−1.3, +0.5] | +0.4 | yes (borderline) | yes | PASS |
| IM-1871 | RA | +0.3 / −1.4 / −0.1 | −0.4 [−1.0, +0.2] | +0.5 | yes | yes | |
| RS45 | ID | −0.0 / −0.5 / +0.0 | −0.2 [−0.5, +0.3] | −1.4 | yes | yes | PASS |
| RS45 | RA | −0.3 / −0.4 / +0.1 | −0.2 [−0.4, +0.0] | −1.0 | yes | yes | |
| IM-1994 | ID | −0.8 / −0.2 / −0.9 | −0.6 [−1.0, −0.3] | −0.7 | yes | **NO** | **FAIL** |
| IM-1994 | RA | −0.4 / −0.1 / −0.5 | −0.35 [−0.66, −0.03] | −0.29 | **NO** | **NO** | |

The literal "≥ churn" version passes only RS45 and IM-1994 ID.

## Reported, not deciding

- **j16 tetrodes (amp features).**
  - Default here means the stored pilot fits, decoded here. A snapshot refit of fold 2 reproduces the stored pilot fit to 0.000.
  - interim60 − default on ID: f0 +0.0, f2 +0.0, f4 −0.0; pooled −0.0 [−0.2, +0.2].
  - There is no RA score and no churn for j16.
- **James PFC.** There are no judge files for James, so it has no deciding scores. On fold 0 the fit ran to the cap and matched default. On folds 2 and 4 validation stopped it early: own-flat info was 1.3–1.5 nats/s lower (about 46 nats/s for default), and the objective 0.007 nats/spike lower.
- **Toby0319: skipped.** There is no default fit and there are no judge files. Building them was outside this stage.

## How each fit stopped

**Stopped by the cap (21 SQUAREM cycles, about 63 maps), with held-out likelihood still rising:**
- all SC104, RS45 and IM-1994 folds;
- IM-1871 fold 0;
- j16 (fold 4's full run used the best cycle, 18);
- James fold 0.

In all of these, the final objective is +0.0005 to +0.0026 nats/spike above default's at map 100. The one exception is SC104 fold 4, at −0.003.

**Stopped by the validation run:**

| fit | cycles | maps | objective vs default (nats/spike) | own-flat info vs default (nats/s) | Local vs default |
|---|---|---|---|---|---|
| IM-1871 fold 2 | 8 | 24 | −0.038 | −20 | −10 |
| IM-1871 fold 4 | 10 | 30 | −0.031 | −8 | −9 |
| James fold 2 | 15 | 45 | −0.007 | −1.3 | – |
| James fold 4 | 15 | 45 | −0.007 | −1.5 | – |

**Fit time.** interim60 takes 15–25% of the stored default fit time. The stored times come from older package snapshots, so they overstate the saving. Against a default refitted with the snapshot (RS45 fold 0), interim60 takes 34%: 148 s vs 430 s.

| session | interim60 fit s (f0 / f2 / f4) | stored default fit s |
|---|---|---|
| SC104 | 362 / 326 / 333 | about 2100 |
| IM-1871 | 229 / 172 / 186 | about 980 |
| RS45 | 148 / 128 / 152 | about 690 |
| IM-1994 | 168 / 164 / 161 | about 1095 |
| j16 | 317 / 309 / 296 | about 6000 (package pr275) |
| James | 133 / 154 / 151 | about 590 |

## Reading of the failures

**IM-1994.** This is not under-fitting. All three fits reached a higher training objective than default. Own-flat info is about equal: −0.5, +1.3 and +2.9 nats/s. Even so, ID is lower on every fold. The pooled loss (−0.6) is about the size of the seed churn (−0.7). But IM-1994's churn varies a lot across folds (f0 −0.2, f2 +2.7, f4 −4.6), while the paired interim60 difference is tight and has the same sign on every fold. So this looks like a small, consistent shift: SQUAREM ends in a slightly different optimum from plain EM. It is small next to refit noise, but the rule catches it.

I cannot say whether converged EM shows the same shift on IM-1994. On RS58 and SFA03, converged EM had no ID loss. IM-1994 was only run for 500 plain-EM maps, without decoding.

**IM-1871 folds 2 and 4, and James folds 2 and 4: one validation run is a noisy stopping rule.**
- On IM-1871 fold 2, held-out changes per cycle after cycle 6 were +40.8, −7.3, +25.8, −7.8, −46.4, +10.4, +26.7, +9.2 (×1e-4 nats/spike). Training gain over the same cycles stayed at +4e-3 to +1e-2.
- With patience 5, one dip of −4.6e-3 at cycle 10 left the cumulative total 8e-4 short of the best (cycle 8) at the patience limit, so the run stopped. The trace was already recovering.
- IM-1871 fold 4 is the same: it stopped 8e-4 short.
- James is different: held-out declined slowly and steadily, by about 6.6e-4 in total from cycle 15. That may be a real but tiny overfit, and it cost little.
- Plain EM with 4 validation blocks ran all 100 maps on these folds. Averaging over 4 blocks smooths this noise; one SQUAREM validation run does not.
- The resulting under-fit (−0.03 to −0.04 nats/spike on the objective) drives IM-1871 fold 2's −1.4 on ID and RA. That fold is the session's borderline point.
- On RS58 and SFA03 in stage 4, this early stop never fired.

## What this means for the default change

As specified, interim60 does not meet the bar the user set. Its fits are 3–5 times faster, and it matches default on 3 of 4 hippocampal sessions and on j16. Possible remedies are below. **None of them has been tested**, and the user said not to try other settings unasked:
- **Turn off early stopping** (`em_validation_blocks=0`) with a cap of 60 maps. This removes the noisy stop, which looks like the main risk. With the smoothness prior, converged fits did not overfit on RS58 and SFA03.
- **Make the validation stop less noisy**, for example with more validation runs or a larger patience.

Neither remedy addresses the IM-1994 shift. That shift appears in fits that ran to the cap, where the stop never fired.

**Unknowns:**
- whether the IM-1994 shift persists with converged EM, or with plain EM continued past map 100;
- whether this ID loss on IM-1994 matters for replay content;
- how often the noisy stop fires on other sessions.

## Cost and housekeeping

- Stage 5 used about 1.5 GPU-h: 18 interim60 fits plus one default refit, on at most 2 GPUs. Over the whole study, across separately approved stages: stages 1–3 about 13–14 GPU-h, stage 4 about 0.6, stage 5 about 1.5.
- The breeze connection dropped overnight. The stage-5 launch was redone on 2026-12-10 at 04:35 PST and finished at 05:45 PST with no failed jobs.
- No package code was changed. No push. The feat/probe-mixture-em-defaults branch was not touched.

## Paths (breeze, under `/cumulus/edeno/lowocc/benchmark/priors/em_convergence/`)

- Results: `out/PANEL_RESULTS.md`, `out/panel_scores.json`, `out/RESULTS_DRAFT.md`
- Rule, sizing and outcome: `STATUS.md`
- Scripts: `scripts/jobs.py` (with `STAGE5`), `scripts/panel_tables.py`, `scripts/pdecode.py`, `scripts/emtrace.py`, `scripts/runner.py`, `scripts/stage5_edit.py`
- Fits: `runs/<dataset>/thr60_*_interim60_f*`
- Decodes: `out/dec/<dataset>/f<fold>/<split>/`
- Stored default decodes and churn: `priors/panel_kde_churn/out/dec/`
- Stored default fits: `pilot/runs/`, `pilot/runs_pfc/`
