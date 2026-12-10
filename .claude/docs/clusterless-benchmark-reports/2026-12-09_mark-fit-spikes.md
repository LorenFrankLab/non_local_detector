# mark_fit_spikes: how many spikes should the mark density be fitted on?

Folder: /cumulus/edeno/lowocc/benchmark/priors/mark_fit_spikes (rule in RULE.md, written before any fit; tables
scripted by scripts/mftable.py into out/RESULTS_DRAFT.md and out/verdict.json; run_all.sh finished 2026-12-09 13:27 PST,
before the 15:33 PST tmux loss, so nothing here was cut short).

Package: pkg/src = perf/mixture-speed at cc496fea (JAX float64 port of the variational mark-mixture fit; same
updates as scikit-learn's to ~1e-12). 60 uV, pca16, fold 0. probe_l10 (K=64, 10 cm prior) and markglm_l10 (K=32,
10 cm prior). Variants: mark_fit_max_spikes 20k (default), 100k, all; plus 20k with mark_random_state=1 (seed churn).

Sanity: this package's cap20k probe fit equals the stored pr275 face fit in identity (0.00 [0.00, 0.00]) on RS58
and SFA03, so the JAX port does not move decoding.

## Verdict (RULE.md)

No variant passes on both deciding sessions, and none "costs nothing" on both: the result is parked (null), not
rejected. Keep the 20k default.

- Mark GLM: a larger cap is worse on RS58 (identity while running cap100k -3.26 [-5.80, -1.04], capall -2.50
  [-4.27, -0.89]; rate-adjusted full -1.65 and -1.32, intervals below 0) and better on SFA03 (identity +4.31
  [+0.73, +8.92] and +3.78 [+1.18, +6.84]; capall rate-adjusted full +1.34 [+0.27, +2.63]). Content passes on both.
  The sign flips with the session; the RS58 seed churn alone (cap20k_s1) moves identity by -1.97 [-3.45, -0.40].
- Probe mixture: no score is worse anywhere, but content fails: on RS58 cap100k and capall lose 23 and 27 supported
  events against the churn's 15 (capall also gains rate-adjusted full +1.59 [+0.43, +2.81]); on SFA03 34 and 25
  against 21. EM on all spikes already refines the densities, so the initial subsample matters about as much as
  the subsample seed (RS58 own-flat info: cap20k 727.7, cap20k_s1 735.8, cap100k 728.2, capall 724.8).
- SC104 (reported only): mark GLM identity while running worse at 100k (-5.52) and all (-4.89); probe no
  significant score change, capall content within churn.

## Cost (fit seconds, A100, cap20k / cap100k / capall)

- probe_l10: RS58 587 / 629 / 659; SFA03 859 / 896 / 925; SC104 1146 / 1089 / 1190 (peak GPU 9.3-9.6 GB, RSS
  31-32 GB).
- markglm_l10: RS58 15 / 17 / 26; SFA03 30 / 34 / 42; SC104 28 / 33 / 46.
- Peak host RSS stayed under 32 GB in every fit; SC104 fitted without memory trouble.

## Next steps (not run)

Folds 2 and 4 only if someone wants to pursue the mark GLM's SFA03 gain; the RS58 loss and the seed churn of the
same size argue against a default change. Fitting the density on more spikes is not a free improvement.
