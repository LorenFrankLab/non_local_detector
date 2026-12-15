# Handoff: probe mixture default prior / validation (draft PR #347)

## Goal
Choose the best defaults for `clusterless_probe_mixture` (no users yet, so behaviour over compatibility): the
10 cm log-rate smoothness prior (`log_rate_smoothness_length`) and inner validation (`em_validation_blocks`).
User asked (2026-12-15) for a PR changing the defaults "with evidence", then an adversarial review of code and evidence.

## Current state
- Draft PR #347 open: "Probe mixture defaults: 10 cm smoothness prior in 2-D without a track graph, no inner
  validation with a prior". Both options default to `"auto"`: length 10.0 in 2-D+ without a track graph, None
  otherwise; validation blocks 0 with a prior, 4 without.
- Adversarial review done; its findings were verified against stored outputs and are at the TOP of the PR
  description. Summary: direct new-vs-old default fails the pre-stated all-rows rule in 2 of 4 capped animals;
  branch run lost on animal B (detector, all rows -2.4) and animal F's median error got 8.7 cm worse; the
  validation/prior coupling is not supported (equal loss rates at n=7 vs 16; without validation error worse in 5/7,
  coverage lower 6/7); section-1 detector gains shrink once early-stopped no-prior fits are replaced by refits
  (B +18.0 -> +3.3); evidence environments are mazes decoded in 2-D, not open arenas; the prior lowers P(non-local)
  on burst rows. Supported: better encoding model at the animal (running and still). Not shown: a better detector.
- My recommendation to Eric (not a decision): don't merge as is; drop the validation coupling; don't make the prior
  default until a burst-row decode check; CHANGELOG on the branch still states the older, stronger case and must be
  rewritten once scope is decided.

## Branches
- `feat/probe-mixture-prior-defaults`, head 34454920 (on GitHub, = origin). Nothing uncommitted. Commits: 6a01fdf0
  (defaults + tests + CHANGELOG), 34454920 (test-comment fix from the review).
- Older on-hold `feat/probe-mixture-em-defaults` (different EM bundle, failed panel 2026-12-10): do not push.

## Running jobs
None. All of this work's tmux sessions on breeze have finished (prior_defaults_pr, prior_cap, prior_capdiag,
prior_noval, prior_counts).

## Files (all on /cumulus)
- Confirmation run of the branch: `/cumulus/edeno/lowocc/benchmark/priors/prior_defaults_pr/` — STATUS.md (readout +
  outcome), out/RESULTS_DRAFT.md, runs/, pkgs/6a01fdf0/src, scripts/ (jobs.py, runner.py, pr_tables.py, errcov.py).
- Reviewer's recomputations: `.../prior_defaults_pr/review/` (recompute.py, iters_both.py, pnl.py, info.py, *_out.txt).
- Current PR description source: `.../prior_defaults_pr/pr_body_347.md` (edit and `gh pr edit 347 --body-file`).
- Evidence study: `/cumulus/edeno/lowocc/benchmark/priors/prior_heldout/` — STATUS.md (rules written before scoring,
  all outcomes), out/RESULTS_*_DRAFT.md, out/scores*.json, per-row out/hll, out/hllcap, out/counts, out/noval_cap.
  out/diag (9.9 GB) and out/diagcap (1.4 GB) can be deleted once no longer needed (ask Eric).
- Earlier no-validation refits: `/cumulus/edeno/lowocc/benchmark/priors/no_validation/`.

## Next steps (in order, after Eric decides)
1. If Eric picks "close + check": close #347 (ask first), then burst-row decode check (~26 CPU re-decodes on breeze,
   full posteriors on burst rows, both arms): where each fit puts non-local mass on burst rows (fraction in bins
   with < 0.5 s training occupancy), and whether burst rows are ripples (ripple times for these sessions: unknown
   whether they exist). Write the readout in a STATUS.md before decoding.
2. If Eric picks "narrow": drop the validation coupling (em_validation_blocks back to 4), keep the prior auto rule,
   rewrite the CHANGELOG and PR description to the narrowed scope, re-run targeted tests
   (tests/likelihoods/test_clusterless_probe_mixture.py, test_eigenmode_rate_basis.py, test_mixture_rate_cap.py).
3. Either way: the reviewer's code nits — "auto" -> 0 blocks silently ignores a passed em_validation_runs;
   log_rate_smoothness_std passed in 1-D with the default length raises an error naming
   log_rate_smoothness_length=None, which the caller did not pass.

## Decisions waiting on Eric
- Close #347 and run the burst-row check, or narrow #347 to the prior alone with validation kept at 4 blocks.
- Whether to delete prior_heldout/out/diag and out/diagcap.

## Gotchas
- PR is public: recordings anonymised A=rs58, B=sfa03 CA1, C=j16 (tetrodes), D=rs45, E=im1994, F=im1871,
  G=sc104 CA1. Keep real names out of GitHub.
- prior_heldout/STATUS.md line 52 once said "1-D decodes"; wrong, corrected (evaluate2.py decodes 2-D, 3 cm, no
  track graph).
- Stored evidence fits predate main's rate cap (cap applied at decode via /cumulus/edeno/nld-ratecap-275/src);
  their inner validation scored uncapped rates.
- Pushes and PR state changes need Eric's OK.
