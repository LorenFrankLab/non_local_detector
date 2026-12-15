# Handoff: clusterless literature audit, detection-truncation study, next-direction options (2026-12-14/15)

## Goal
1. Audit `.claude/docs/clusterless-literature.md` against the Zotero PDFs, code and reports; apply corrections.
2. Test whether the detection threshold distorts the probe-mixture mark densities (p_k check, then a predict-time
   decode screen).
3. Answer "what should we do next" for the clusterless likelihoods (options only; nothing launched).

## Current state
- Literature doc: corrected and committed (`ed34fed6`, `5e94a9aa`).
- Detection truncation: done; report `.claude/docs/clusterless-benchmark-reports/2026-12-14_detection-truncation.md`
  (commit `d30b8627`). Verdict under the frozen rule: NO MEASURABLE EFFECT. RS58 within ±0.12 nats/s; SFA03
  +0.5 to +1.0 under every judge, below the 1.0 floor (one seed, fold 0). Separately, the fitted Gaussians
  under-predict the spike pile-up just above threshold 1.6-1.9x; only a truncated M-step (refits) could address
  that; not run.
- No jobs running. Server folder: `/cumulus/edeno/lowocc/benchmark/priors/truncation_pk/` (`STATUS.md`, `RULE.md`,
  `RULE.sha256`, `RESULTS_DRAFT.md`, `dec/screen_f0.json`, `out/*.json` p_k per component, `scripts/`).

## Branches
- `docs/clusterless-benchmark-findings`: my commits `ed34fed6`, `5e94a9aa`, `d30b8627`, all on GitHub (contained
  in `origin/docs/clusterless-benchmark-findings`, head `71442a52` as of 2026-12-15 16:10 EST). Nothing of mine
  uncommitted. Not mine, left alone: `.vscode/settings.json` (modified); the `2026-12-14_component-projection.md`
  report was untracked when this session started (another session's).

## Running jobs
None (tmux `truncpk` and `truncpk_screen` on breeze finished; `markers/all.done` and `markers_dec/all.done` exist).

## Next steps (all waiting on Eric's choice; none approved)
Eric rejected as next steps: the 3-seed ensemble re-score, time-varying rate maps with a joint E-step, and more
truncation work. Options offered after that, in my order:
1. Overlap-conditional mark noise: inflate each spike's noise covariance when another detection falls inside its clip
   (residual 2.4-2.7x noise vs 1.37-1.40x isolated; 14-44% of running 60 uV spikes overlap). Predict-time screen
   on stored pca16 fits with the truncation_pk harness, ~1 h CPU.
2. Slow latent population gain in the HMM (Markov gain levels, seconds time constant). Close to the deferred
   covariate work; say so.
3. Spatial matched-filter detection with the fit's templates (60 uV unit recall only 58/68/78% RS58/SFA03/j16).
   First a CPU recall-vs-false-crossing check.
4. Confirmation of the current default on the reserve sessions (needs Eric's approval to open them).
Backlog explained on request: Louis-corrected Laplace rate-map uncertainty, soft cross-shank coincidence term (the
dependence diagnostics and the sequential-calibration test disagree about cross-shank over-counting: settle first),
copy-vs-coincidence duplicate term (clip-level simulator is the safety gate), split-merge component allocation.

## Decisions waiting on Eric
- Which (if any) of the options above to run.

## Gotchas
- The decode harness for predict-time changes: `truncation_pk/scripts/pkdec.py` is built from
  `priors/defensive_background/scripts/bgdec.py` by `make_pkdec.py` (asserts each anchor once); `pk_inject.py` shifts
  `log_rate_maps` (non-local spike term only) and wraps `_add_electrode_local_terms` (Local spike term). Its
  `--check-rows` mode is an exactness test; a uniform shift must also shift the background term or
  background-dominated spikes (~1 in 3,000 rows on RS58) break the check.
- `bgscore.py` runs unchanged with `--seeds 0 --labels ""` for clean-only, one-seed screens.
- The pca16 detection region cannot be rebuilt (PCA basis not stored in the feature files); p_k exists for amplitude
  fits only.
- The figure "Laplace curvature understates variance 1.5-8x" (in my 2026-12-14 brainstorm, repeated by an outside
  evaluation) has no source; do not cite it. The measured anchor is mark ambiguity 0.30-0.36 (variance understated
  >= ~1.4-1.6x in aggregate).
