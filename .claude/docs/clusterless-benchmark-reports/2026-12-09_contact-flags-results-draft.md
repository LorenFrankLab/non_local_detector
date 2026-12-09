# Contact flags: results draft (scripted by make_results.py)

Package commit: 3a4e2663d0667413bfd57b53133229f86d28fdcc. Criterion: STOP_RULE.md.

## A. Mark-only harness (22 of 22 shanks finished)

- Verdict primary (clean, noisy4x, dead): **FAIL**: rs58_06_r3 s6 dead target hit 24.0%
- Verdict hot: **FAIL**: rs45_06_r3 s0 hot target hit 83.3%; rs45_06_r3 s1 hot target hit 76.5%; rs45_06_r3 s1 hot non-target false 5.3%; rs45_06_r3 s10 hot target hit 77.8%; rs45_06_r3 s10 hot non-target false 7.6%; rs45_06_r3 s2 hot target hit 70.6%; rs45_06_r3 s4 hot target hit 72.2%; rs45_06_r3 s4 hot non-target false 1.3%; rs45_06_r3 s5 hot target hit 44.4%; rs45_06_r3 s5 hot non-target false 1.7%; rs45_06_r3 s7 hot target hit 88.9%; rs45_06_r3 s8 hot target hit 0.0%; rs45_06_r3 s9 hot target hit 50.0%; rs58_06_r3 s10 hot target hit 0.0%; rs58_06_r3 s7 hot target hit 0.0%; rs58_06_r3 s9 hot target hit 0.0%

Target hit % of tested windows (new / old). Clean column: false-flag % of all tested contact-windows (new / old). 'nt' = non-target false-flag % (new / old).

| shank | D | target | noise SD µV | windows | clean false | noisy2x hit | noisy4x hit | noisy4x nt | dead hit | dead nt | hot hit | hot nt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rs45_06_r3 s0 | 32 | 0 | 12.6 | 24 | 0.0 / 0.3 | 88.9 / 0.0 | 100.0 / 0.0 | 0.0 / 0.4 | 100.0 / 100.0 | 0.0 / 0.0 | 83.3 / 0.0 | 0.2 / 0.0 |
| rs45_06_r3 s1 | 31 | 7 | 9.7 | 24 | 0.0 / 1.8 | 93.8 / 12.5 | 100.0 / 56.2 | 0.0 / 0.4 | 100.0 / 100.0 | 0.0 / 3.5 | 76.5 / 12.5 | 5.3 / 6.0 |
| rs45_06_r3 s10 | 28 | 1 | 13.0 | 24 | 0.0 / 0.0 | 100.0 / 90.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.2 | 77.8 / 90.0 | 7.6 / 0.0 |
| rs45_06_r3 s2 | 32 | 4 | 11.5 | 24 | 0.0 / 0.2 | 88.2 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.8 | 70.6 / 100.0 | 0.6 / 0.0 |
| rs45_06_r3 s3 | 32 | 4 | 19.4 | 24 | 0.0 / 0.2 | 100.0 / 81.2 | 100.0 / 100.0 | 0.0 / 0.4 | 100.0 / 100.0 | 0.0 / 3.3 | 100.0 / 81.2 | 0.0 / 0.0 |
| rs45_06_r3 s4 | 32 | 8 | 11.7 | 24 | 0.0 / 0.0 | 94.1 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.0 | 72.2 / 100.0 | 1.3 / 0.4 |
| rs45_06_r3 s5 | 31 | 15 | 12.6 | 24 | 0.0 / 0.4 | 88.9 / 100.0 | 94.4 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.0 | 44.4 / 100.0 | 1.7 / 0.0 |
| rs45_06_r3 s6 | 32 | 4 | 24.2 | 24 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.0 |
| rs45_06_r3 s7 | 31 | 15 | 11.3 | 24 | 0.0 / 0.2 | 83.3 / 81.2 | 100.0 / 100.0 | 0.0 / 0.6 | 100.0 / 100.0 | 0.0 / 6.5 | 88.9 / 81.2 | 0.0 / 11.2 |
| rs45_06_r3 s8 | 31 | 7 | 12.6 | 24 | 0.0 / 0.6 | 83.3 / 6.2 | 100.0 / 18.8 | 0.0 / 0.2 | 100.0 / 100.0 | 0.0 / 0.2 | 0.0 / 6.2 | 0.0 / 0.2 |
| rs45_06_r3 s9 | 32 | 0 | 13.0 | 24 | 0.0 / 0.0 | 83.3 / 0.0 | 100.0 / 38.9 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.2 | 50.0 / 0.0 | 0.0 / 0.0 |
| rs58_06_r3 s0 | 31 | 16 | 12.6 | 25 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.0 |
| rs58_06_r3 s1 | 31 | 18 | 13.6 | 25 | 0.0 / 0.0 | 100.0 / 83.3 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 83.3 | 0.0 / 0.0 |
| rs58_06_r3 s10 | 32 | 19 | 13.2 | 25 | 0.0 / 0.0 | 36.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.0 | 0.0 / 100.0 | 0.0 / 0.0 |
| rs58_06_r3 s2 | 30 | 14 | 14.3 | 25 | 0.0 / 0.0 | 100.0 / 96.0 | 100.0 / 100.0 | 0.0 / 0.1 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 96.0 | 0.0 / 0.0 |
| rs58_06_r3 s3 | 32 | 18 | 13.3 | 25 | 0.0 / 0.1 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.1 | 100.0 / 100.0 | 0.0 / 0.1 | 100.0 / 100.0 | 0.0 / 0.0 |
| rs58_06_r3 s4 | 26 | 10 | 13.2 | 25 | 0.0 / 0.2 | 100.0 / 96.0 | 100.0 / 100.0 | 0.0 / 0.2 | 100.0 / 100.0 | 0.0 / 0.2 | 100.0 / 96.0 | 0.0 / 0.2 |
| rs58_06_r3 s5 | 30 | 18 | 13.7 | 25 | 0.0 / 0.0 | 100.0 / 80.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 80.0 | 0.0 / 0.0 |
| rs58_06_r3 s6 | 28 | 3 | 21.6 | 25 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 4.4 | 24.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.0 |
| rs58_06_r3 s7 | 32 | 15 | 13.2 | 25 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.0 | 0.0 / 100.0 | 0.0 / 0.0 |
| rs58_06_r3 s8 | 32 | 16 | 13.6 | 25 | 0.0 / 0.3 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.3 | 100.0 / 100.0 | 0.0 / 0.3 | 100.0 / 100.0 | 0.0 / 0.4 |
| rs58_06_r3 s9 | 31 | 15 | 13.9 | 25 | 0.0 / 0.3 | 88.0 / 25.0 | 100.0 / 100.0 | 0.0 / 0.1 | 100.0 / 100.0 | 0.0 / 0.9 | 0.0 / 25.0 | 0.0 / 0.1 |

Pooled over shanks (mean of per-shank rates, new / old; min over shanks for hits):

| condition | mean target hit | min target hit | mean non-target false | max non-target false |
|---|---|---|---|---|
| clean | - | - | 0.0 / 0.2 | 0.0 / 1.8 |
| noisy2x | 92.2 / 75.1 | 36.0 / 0.0 | 0.0 / 0.1 | 0.0 / 0.6 |
| noisy4x | 99.7 / 87.0 | 94.4 / 0.0 | 0.0 / 0.3 | 0.0 / 4.4 |
| dead | 96.5 / 100.0 | 24.0 / 100.0 | 0.0 / 0.7 | 0.0 / 6.5 |
| hot | 71.1 / 75.1 | 0.0 / 0.0 | 0.8 / 0.8 | 7.6 / 11.2 |

Target robust score scale (median over windows; 1 = as the model predicts) and non-target scale quantiles 1/50/99 %, new rule:

| shank | clean | noisy2x | noisy4x | dead | hot | clean non-target q01/q50/q99 |
|---|---|---|---|---|---|---|
| rs45_06_r3 s0 | 0.97 | 2.02 | 3.67 | 6.21 | 1.85 | 0.82/0.98/1.20 |
| rs45_06_r3 s1 | 1.05 | 2.43 | 4.56 | 8.01 | 3.66 | 0.79/0.99/1.17 |
| rs45_06_r3 s10 | 0.98 | 2.60 | 5.16 | 11.45 | 4.69 | 0.86/0.99/1.14 |
| rs45_06_r3 s2 | 0.96 | 1.77 | 3.24 | 4.25 | 1.72 | 0.84/0.98/1.10 |
| rs45_06_r3 s3 | 0.94 | 3.19 | 6.12 | 6.85 | 3.92 | 0.76/0.98/1.21 |
| rs45_06_r3 s4 | 1.11 | 2.14 | 4.09 | 4.42 | 2.43 | 0.74/0.99/1.20 |
| rs45_06_r3 s5 | 1.08 | 1.93 | 3.38 | 5.89 | 1.70 | 0.75/0.99/1.27 |
| rs45_06_r3 s6 | 0.94 | 4.29 | 9.40 | 5.39 | 4.60 | 0.83/0.99/1.17 |
| rs45_06_r3 s7 | 1.05 | 1.87 | 3.46 | 7.93 | 2.07 | 0.77/0.99/1.22 |
| rs45_06_r3 s8 | 0.89 | 1.91 | 3.56 | 6.23 | 1.40 | 0.73/1.00/1.26 |
| rs45_06_r3 s9 | 0.99 | 1.76 | 3.06 | 5.80 | 1.61 | 0.79/0.98/1.19 |
| rs58_06_r3 s0 | 1.01 | 3.19 | 6.36 | 11.86 | 4.20 | 0.83/0.97/1.06 |
| rs58_06_r3 s1 | 0.95 | 2.44 | 4.57 | 6.82 | 2.69 | 0.87/0.98/1.08 |
| rs58_06_r3 s10 | 0.92 | 1.59 | 2.56 | 4.71 | 1.44 | 0.84/0.96/1.04 |
| rs58_06_r3 s2 | 0.94 | 2.41 | 4.64 | 6.32 | 2.50 | 0.86/0.97/1.05 |
| rs58_06_r3 s3 | 0.97 | 2.99 | 5.69 | 7.54 | 3.62 | 0.86/0.97/1.06 |
| rs58_06_r3 s4 | 0.95 | 2.09 | 3.84 | 7.11 | 2.23 | 0.88/0.98/1.08 |
| rs58_06_r3 s5 | 0.96 | 1.91 | 3.53 | 4.71 | 1.91 | 0.85/0.98/1.05 |
| rs58_06_r3 s6 | 0.86 | 2.00 | 3.69 | 1.32 | 1.85 | 0.87/0.96/1.03 |
| rs58_06_r3 s7 | 0.98 | 1.64 | 2.71 | 5.44 | 1.49 | 0.81/0.97/1.04 |
| rs58_06_r3 s8 | 0.93 | 2.11 | 3.90 | 5.26 | 1.99 | 0.81/0.96/1.05 |
| rs58_06_r3 s9 | 0.98 | 1.73 | 2.74 | 4.69 | 1.43 | 0.86/0.97/1.05 |

## B. Decoder level, RS58 fold 0, thr60_amp_probe_l10_f0, both splits

- Verdict: **PASS**

Paired difference vs the clean decode (nats/s, 95 % block-bootstrap CI):

| condition | identity running | identity still | rate-adjusted full | raw full | count |
|---|---|---|---|---|---|
| clean | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| clean_flagged | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] |
| drop | -2.88 [-4.04, -1.76] | -1.50 [-2.67, -0.52] | -2.02 [-3.10, -1.05] | -2.16 [-3.43, -1.05] | -0.18 [-0.39, +0.02] |
| noisy4x_full | -115.20 [-130.52, -97.87] | -34.97 [-40.17, -30.19] | -68.25 [-78.45, -58.47] | -69.95 [-79.03, -61.52] | -6.08 [-9.24, -3.10] |
| noisy4x_marg | -2.88 [-4.04, -1.76] | -1.50 [-2.67, -0.52] | -2.02 [-3.10, -1.05] | -2.16 [-3.43, -1.05] | -0.18 [-0.39, +0.02] |
| dead_full | -303.94 [-348.86, -256.23] | -106.69 [-123.44, -92.71] | -202.30 [-230.95, -173.97] | -204.93 [-231.53, -179.05] | -24.94 [-28.83, -21.21] |
| dead_marg | -2.81 [-3.81, -1.79] | -0.67 [-2.10, +0.97] | -1.67 [-2.72, -0.51] | -1.48 [-2.66, -0.26] | +0.04 [-0.23, +0.29] |
| hot_full | -20.21 [-25.83, -15.03] | -9.51 [-13.10, -5.52] | -25.43 [-29.00, -22.07] | -37.62 [-46.32, -30.39] | -15.58 [-22.36, -9.68] |
| hot_marg | -4.53 [-6.77, -2.27] | +4.53 [+2.14, +6.89] | -7.44 [-9.00, -6.04] | -17.47 [-22.38, -13.34] | -10.84 [-15.33, -6.84] |

| repair | score | recovery | repair - full |
|---|---|---|---|
| noisy4x_marg | id_run | 0.975 | +112.32 [+95.09, +128.07] |
| noisy4x_marg | id_still | 0.957 | +33.47 [+28.34, +38.85] |
| noisy4x_marg | gfull | 0.970 | +66.23 [+55.75, +76.63] |
| dead_marg | id_run | 0.991 | +301.12 [+253.63, +346.24] |
| dead_marg | id_still | 0.994 | +106.01 [+92.02, +122.30] |
| dead_marg | gfull | 0.992 | +200.64 [+172.73, +229.10] |
| hot_marg | id_run | 0.776 | +15.68 [+11.83, +20.25] |
| hot_marg | id_still | 1.476 | +14.04 [+10.72, +17.07] |
| hot_marg | gfull | 0.707 | +17.98 [+15.02, +20.89] |

Non-local events (P(NL) > 0.8 for >= 20 rows) of the clean decode kept by each condition:

| condition | clean events | kept | lost supported | lost unsupported | P(NL) running | P(NL) still |
|---|---|---|---|---|---|---|
| clean | 785 | 785 | 0 | 0 | 0.543 | 0.384 |
| clean_flagged | 785 | 785 | 0 | 0 | 0.543 | 0.384 |
| drop | 785 | 756 | 13 | 16 | 0.534 | 0.380 |
| noisy4x_full | 785 | 728 | 32 | 25 | 0.705 | 0.446 |
| noisy4x_marg | 785 | 756 | 13 | 16 | 0.534 | 0.380 |
| dead_full | 785 | 747 | 20 | 18 | 0.846 | 0.596 |
| dead_marg | 785 | 753 | 14 | 18 | 0.536 | 0.392 |
| hot_full | 785 | 733 | 28 | 24 | 0.616 | 0.464 |
| hot_marg | 785 | 764 | 11 | 10 | 0.600 | 0.438 |

Flags raised per decoder electrode (contact: flagged windows / windows), per split:

- alt_AB clean_flagged: `{"0": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}, "2": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}, "4": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}, "6": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}, "8": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}, "10": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}}`
- alt_AB noisy4x_full: `{"0": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "2": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "4": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "6": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "8": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "10": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}}`
- alt_AB noisy4x_marg: `{"0": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "2": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "4": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "6": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "8": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "10": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}}`
- alt_AB dead_full: `{"0": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "2": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "4": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "6": {"target_hit": 0.24, "others_false": 0.0, "n_windows": 25}, "8": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "10": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}}`
- alt_AB dead_marg: `{"0": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "2": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "4": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "6": {"target_hit": 0.24, "others_false": 0.0, "n_windows": 25}, "8": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "10": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}}`
- alt_AB hot_full: `{"0": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "2": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "4": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "6": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "8": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "10": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}}`
- alt_AB hot_marg: `{"0": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "2": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "4": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "6": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "8": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "10": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}}`
- alt_BA clean_flagged: `{"1": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}, "3": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}, "5": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}, "7": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}, "9": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}}`
- alt_BA noisy4x_full: `{"1": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "3": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "5": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "7": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "9": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}}`
- alt_BA noisy4x_marg: `{"1": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "3": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "5": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "7": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "9": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}}`
- alt_BA dead_full: `{"1": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "3": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "5": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "7": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "9": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}}`
- alt_BA dead_marg: `{"1": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "3": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "5": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "7": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "9": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}}`
- alt_BA hot_full: `{"1": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "3": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "5": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "7": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}, "9": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}}`
- alt_BA hot_marg: `{"1": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "3": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "5": {"target_hit": 1.0, "others_false": 0.0, "n_windows": 25}, "7": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}, "9": {"target_hit": 0.0, "others_false": 0.0, "n_windows": 25}}`

## C. POST-HOC revised rule (spread + centre test), 22 of 22 shanks

Written after section A failed; not covered by STOP_RULE. Revised = flag_contacts with the median-score location test (location_tolerance 0.25). False flags on clean TRAINING spikes (in-sample); hits on held-out spikes with fresh corruption draws (seed 1). Same thresholds as STOP_RULE A applied for reference.

- scale_tolerance 1.5: clean/noisy4x/dead pass; hot below 90% or nt > 1%: rs45_06_r3 s0 61.1%; rs45_06_r3 s1 100.0%; rs45_06_r3 s10 70.6%; rs45_06_r3 s2 58.8%; rs45_06_r3 s3 100.0%; rs45_06_r3 s4 66.7%; rs45_06_r3 s5 33.3%; rs45_06_r3 s7 94.4%; rs45_06_r3 s8 55.6%; rs45_06_r3 s9 77.8%; rs58_06_r3 s0 100.0%; rs58_06_r3 s1 100.0%; rs58_06_r3 s10 0.0%; rs58_06_r3 s4 92.0%; rs58_06_r3 s7 0.0%; rs58_06_r3 s8 72.0%; rs58_06_r3 s9 0.0%
- scale_tolerance 1.25: clean/noisy4x/dead pass; hot below 90% or nt > 1%: rs45_06_r3 s0 88.9%; rs45_06_r3 s1 100.0%; rs45_06_r3 s10 94.1%; rs45_06_r3 s2 70.6%; rs45_06_r3 s3 100.0%; rs45_06_r3 s4 83.3%; rs45_06_r3 s5 44.4%; rs45_06_r3 s7 94.4%; rs45_06_r3 s8 72.2%; rs45_06_r3 s9 77.8%; rs58_06_r3 s0 100.0%; rs58_06_r3 s1 100.0%; rs58_06_r3 s4 100.0%; rs58_06_r3 s8 92.0%; rs58_06_r3 s9 64.0%

| shank | train false (1.5 / 1.25) | train scale q0.1/q99.9 | train median q0.1/q99.9 | clean false | noisy2x hit | noisy4x hit | dead hit | dead nt | hot hit | hot nt |
|---|---|---|---|---|---|---|---|---|---|---|
| rs45_06_r3 s0 | 0.0 / 0.0 | 0.80/1.13 | -0.13/+0.12 | 0.0 / 0.0 | 88.9 / 88.9 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 61.1 / 88.9 | 1.1 / 1.1 |
| rs45_06_r3 s1 | 0.0 / 0.0 | 0.70/1.25 | -0.35/+0.28 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 12.0 / 12.0 |
| rs45_06_r3 s10 | 0.0 / 0.0 | 0.75/1.30 | -0.29/+0.39 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 70.6 / 94.1 | 11.1 / 11.1 |
| rs45_06_r3 s2 | 0.0 / 0.0 | 0.78/1.08 | -0.21/+0.15 | 0.0 / 0.0 | 82.4 / 94.1 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 58.8 / 70.6 | 2.5 / 2.7 |
| rs45_06_r3 s3 | 0.0 / 0.0 | 0.78/1.08 | -0.14/+0.17 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 1.8 / 1.8 |
| rs45_06_r3 s4 | 0.2 / 0.2 | 0.75/1.18 | -0.45/+0.31 | 0.0 / 0.0 | 88.2 / 94.1 | 100.0 / 100.0 | 100.0 / 100.0 | 0.2 / 0.2 | 66.7 / 83.3 | 6.5 / 7.3 |
| rs45_06_r3 s5 | 0.0 / 0.1 | 0.73/1.17 | -0.26/+0.21 | 0.4 / 0.4 | 83.3 / 88.9 | 100.0 / 100.0 | 100.0 / 100.0 | 0.6 / 0.6 | 33.3 / 44.4 | 5.4 / 7.0 |
| rs45_06_r3 s6 | 0.0 / 0.0 | 0.85/1.08 | -0.13/+0.15 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.0 |
| rs45_06_r3 s7 | 0.1 / 0.1 | 0.73/1.12 | -0.36/+0.30 | 0.2 / 0.2 | 88.9 / 88.9 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 94.4 / 94.4 | 4.8 / 4.8 |
| rs45_06_r3 s8 | 0.0 / 0.0 | 0.78/1.13 | -0.24/+0.24 | 0.0 / 0.0 | 83.3 / 94.4 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 55.6 / 72.2 | 0.0 / 0.0 |
| rs45_06_r3 s9 | 0.3 / 0.3 | 0.85/1.12 | -0.46/+0.31 | 0.2 / 0.2 | 77.8 / 88.9 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 77.8 / 77.8 | 0.7 / 0.7 |
| rs58_06_r3 s0 | 0.0 / 0.0 | 0.81/1.08 | -0.15/+0.13 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 1.1 / 1.1 |
| rs58_06_r3 s1 | 0.0 / 0.0 | 0.84/1.07 | -0.13/+0.21 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 5.9 / 5.9 |
| rs58_06_r3 s10 | 0.0 / 0.0 | 0.82/1.04 | -0.14/+0.14 | 0.0 / 0.0 | 28.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 0.0 / 96.0 | 0.1 / 0.0 |
| rs58_06_r3 s2 | 0.0 / 0.0 | 0.83/1.07 | -0.09/+0.10 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.0 |
| rs58_06_r3 s3 | 0.0 / 0.0 | 0.84/1.06 | -0.09/+0.10 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.4 / 0.4 |
| rs58_06_r3 s4 | 0.0 / 0.0 | 0.88/1.10 | -0.21/+0.21 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 92.0 / 100.0 | 2.9 / 2.9 |
| rs58_06_r3 s5 | 0.0 / 0.0 | 0.83/1.09 | -0.08/+0.07 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.0 |
| rs58_06_r3 s6 | 0.0 / 0.0 | 0.82/1.04 | -0.08/+0.09 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 100.0 / 100.0 | 0.0 / 0.0 |
| rs58_06_r3 s7 | 0.0 / 0.0 | 0.79/1.05 | -0.07/+0.09 | 0.0 / 0.0 | 76.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 0.0 / 100.0 | 0.0 / 0.0 |
| rs58_06_r3 s8 | 0.0 / 0.0 | 0.82/1.06 | -0.08/+0.11 | 0.0 / 0.0 | 100.0 / 100.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 72.0 / 92.0 | 3.5 / 3.0 |
| rs58_06_r3 s9 | 0.0 / 0.0 | 0.83/1.06 | -0.10/+0.20 | 0.0 / 0.0 | 76.0 / 96.0 | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 0.0 / 64.0 | 0.7 / 0.5 |

Pooled (mean of per-shank rates; scale_tolerance 1.5 / 1.25):

| condition | mean target hit | min target hit | mean false (non-target; clean: all) | max |
|---|---|---|---|---|
| clean | - / - | - / - | 0.0 / 0.0 | 0.4 / 0.4 |
| noisy2x | 89.7 / 97.0 | 28.0 / 88.9 | 0.0 / 0.0 | 0.7 / 0.7 |
| noisy4x | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 0.6 / 0.6 |
| dead | 100.0 / 100.0 | 100.0 / 100.0 | 0.0 / 0.0 | 0.6 / 0.6 |
| hot | 71.9 / 89.9 | 0.0 / 44.4 | 2.7 / 2.8 | 12.0 / 12.0 |
