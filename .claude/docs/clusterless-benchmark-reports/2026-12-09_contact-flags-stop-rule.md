# Contact flags: criterion stated before scoring (2026-12-08)

Written before any held-out (test-fold) flag scoring or full decode. Calibration so far used training spikes only
(RS58 s3, RS45 s6) and one 20-s decoder smoke test; neither is scored below.

## Flag rule under test
`non_local_detector.model_checking.flag_contacts` with its defaults: 10-s windows, false_flag_rate 1e-3,
scale_tolerance 1.5, min_spikes 30. Compared with the prototype circuits rule (far-peak robust SD ratio vs training,
flag if > 1.4 or < 0.5) on the same windows.

## A. Mark-only harness (flag_eval.py)
Fold 0 held-out spikes, all 22 RS58 + RS45 shanks with a circuits gmm64 fit (s0-s10 each), target = the contact with
most training peak detections, corruptions from cflib.corrupt (noisy2x, noisy4x, dead, hot; seed 0).
A contact-window is tested when it has >= 30 spikes.

PASS (new rule) requires all of:
1. noisy4x and dead: target flagged in >= 90 % of its tested windows on every shank.
2. clean: false-flag rate (flagged contact-windows / tested contact-windows) <= 1 % on every shank.
3. noisy4x and dead: non-target false-flag rate <= 1 % on every shank.

Reported with a separate verdict, same thresholds: hot (noise x2 plus 50 Hz spurious detections on the target).
Reported only (no verdict): noisy2x, and every old-rule number.

## B. Decoder level (robdecode_pkg.py)
Stored detector thr60_amp_probe_l10_f0, RS58 fold 0, both split directions summed, flags from flag_contacts on the
stored probe mixtures applied per window with mask_flagged_contacts (NaN = unobserved, every spike kept).
Scores and bootstrap as circuits robtable.py (10-s blocks, 2000 draws).

PASS requires, for noisy4x_marg and dead_marg: recovery (marg - full) / (clean - full) >= 0.8 on identity-while-running
and rate-adjusted full, with the 95 % CI of (marg - full) excluding 0.
Reported only: hot_marg, clean_flagged vs clean (cost of false flags on clean data), drop (oracle target masking),
non-local events kept vs the clean decode.
