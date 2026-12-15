# judge_response (2026-12-14): the 6 cm KDE judge does not register how sharp the posterior is near the animal

CPU diagnostic on the stored RS58 (`rs58_06_r3`) fold-0 decodes, running rows only, both shank-split directions.
No fit, no decode, no GPU. It asks why the 6 cm KDE judge stays at "0" on identity while running when the other
three counted judges move. It re-scores no arm and changes no verdict or rule.

- Server folder: `/cumulus/edeno/lowocc/benchmark/priors/judge_response/` (breeze).
- Rule: `RULE.md`, sha256 `279e0095…c0349`, frozen 2026-12-14 18:10:33 PST after the simulation (`out/sim.json`)
  and a gate-only run on the real files (`out/CHECKS.md`), before any study quantity. Hash and script hashes
  verified after the run.
- Scripted outputs: `out/RESULTS_DRAFT.md`, `out/results.json`, `out/verdict.json`; post hoc check
  `out/posthoc_blur.txt` (`dev/posthoc_blur.py`, not in the rule).
- Run 18:10-18:17 PST, about 10 CPU-minutes on 8 cores.

## Answer

1. **Measured: the 6 cm KDE judge is unresponsive to changes in the posterior within about 20 cm of the animal.**
   Blurring the non-local posterior by 6 cm, or by 10 cm, leaves its score unchanged while the other three judges
   lose 18-46 nats/s. Moving a quarter of the near mass out to remote positions does not lower its score.
2. **Measured: it does respond to removing remote mass**, about as much as the other judges relative to its
   threshold.
3. **Inferred: on running identity the four-judge rule can pass only changes that fix remote (>= 20 cm) errors.**
   About 85% of the posterior mass while running lies within 20 cm of the animal (Local 0.35, non-local within
   20 cm 0.50), and the three near-miss projection changes move mass toward the animal by one to five points.
4. **Measured: for position-dependent means the judges disagree about specific remote mass.** The other three
   judges credit the remote mass that change removes; the 6 cm KDE judge does not, although it credits a generic
   remote correction.
5. **Not obtained: what share of each real gain is relocation and what share is fine pattern.** The decomposition
   gives a different answer in each order for every change and judge, so that reading has no label.

One session, one fold, 90.7 s of running per direction (25 ten-second blocks). Every statement is about RS58
fold 0.

## Planted changes (applied to K=64 seeds 0-2, paired; nats/s, [95% block interval])

| change | mass moved per row | probe-mixture judge | 6 cm KDE judge | curated GLM judge | curated KDE judge |
|---|---|---|---|---|---|
| blur the non-local posterior, sigma 3 cm | 0.200 | -4.40 [-6.77, -2.03] | +0.42 [-0.37, +1.09] | -2.91 [-6.72, +0.80] | -4.17 [-8.46, +0.06] |
| blur, sigma 6 cm | 0.326 | -18.06 [-23.69, -12.68] | +0.25 [-2.05, +2.17] | -22.60 [-31.18, -14.42] | -18.85 [-28.08, -9.85] |
| blur, sigma 10 cm | 0.403 | -33.70 [-42.14, -25.70] | -1.35 [-5.54, +2.27] | -45.99 [-58.12, -34.42] | -38.70 [-51.77, -26.26] |
| near sharpening: 25% of the 6-20 cm mass into < 6 cm | 0.075 | +6.24 [+5.37, +7.04] | +2.31 [+1.91, +2.77] | +12.76 [+11.17, +14.60] | +8.63 [+7.45, +9.85] |
| near blurring: 25% of the < 6 cm mass out to 6-20 cm | 0.050 | -2.54 [-3.29, -1.83] | -0.47 [-0.78, -0.19] | -5.44 [-6.51, -4.46] | -3.03 [-4.02, -2.14] |
| remote correction: 25% of the >= 20 cm mass into < 20 cm | 0.037 | +8.03 [+5.70, +10.34] | +7.63 [+4.80, +10.45] | +13.43 [+8.80, +17.94] | +13.98 [+9.29, +18.45] |
| remote error: 25% of the < 20 cm mass out to >= 20 cm | 0.125 | -8.96 [-11.01, -6.93] | +2.93 [-0.11, +5.89] | -15.07 [-17.87, -12.28] | -14.00 [-17.21, -10.83] |
| non-local to Local, 25% | 0.162 | +15.04 [+11.88, +18.34] | +10.63 [+8.00, +13.34] | +33.43 [+27.68, +39.61] | +22.35 [+16.51, +28.01] |
| Local to non-local, 25% | 0.087 | -0.67 [-1.63, +0.26] | +4.36 [+2.93, +6.10] | -4.83 [-6.76, -3.14] | -1.47 [-3.01, +0.09] |

The 10% and 50% sizes are in `out/RESULTS_DRAFT.md`.

**Reading A (pre-stated).** Detectability is response / T_j, with T_j each judge's threshold for a three-seed arm
on this fold (1.993, 2.881, 3.863, 3.586 nats/s, from the published component_projection intervals). r is the 6 cm
KDE judge's detectability over the median of the other three; "comparable" is 0.67-1.5.

| family | r | label |
|---|---|---|
| near sharpening | 0.256 | less responsive |
| remote correction | 0.679 | comparable (the band's lower edge is 0.67) |
| non-local to Local | 0.489 | less responsive |
| blur, 6 cm | -0.015 | less responsive |

**Post hoc (not in the rule), K=64 seed 0, exact log-sum-exp.**
- The blur result reproduces: probe -18.6, 6 cm KDE +0.1, curated GLM -23.0, curated KDE -18.8 nats/s.
- Under every judge about a third of rows gain from the blur and the rest lose. Under the 6 cm KDE judge both
  sums are two to four times smaller (gains +9.4 / +9.7, losses -10.3 / -8.6 in the two directions) and cancel.
- Its log-likelihood varies less across the bins within 20 cm of the animal: median SD 0.14-0.20 nats, against
  0.38-0.87 for the other three.

## What the real changes do to the posterior (judge-free; mean mass while running)

| decodes | Local | No-Spike | non-local < 6 cm | 6-20 cm | 20-50 cm | >= 50 cm |
|---|---|---|---|---|---|---|
| K=64 seeds 0-2 | 0.3472 | 0.0034 | 0.2016 | 0.2986 | 0.0817 | 0.0675 |
| supervised projection | 0.3920 | 0.0033 | 0.2010 | 0.2900 | 0.0655 | 0.0481 |
| component-separating projection | 0.3606 | 0.0034 | 0.2011 | 0.2951 | 0.0760 | 0.0637 |
| confusion-weighted projection | 0.3612 | 0.0034 | 0.1960 | 0.2917 | 0.0785 | 0.0692 |
| K=64 seeds 0-2, refitted transitions | 0.3772 | 0.0022 | 0.1815 | 0.2895 | 0.0840 | 0.0656 |
| position-dependent means (arm B) | 0.3715 | 0.0024 | 0.1988 | 0.2971 | 0.0795 | 0.0507 |

- Supervised projection: Local +4.5 points, >= 20 cm -3.6 points.
- Component-separating projection: Local +1.3, >= 20 cm -1.0.
- Confusion-weighted projection: Local +1.4, >= 20 cm -0.2.
- Position-dependent means (against the refitted-transition baseline): non-local within 20 cm +2.5,
  Local -0.6, >= 20 cm -1.9.

## Decomposition of the real changes (reading B has no label; reading C has one)

Each change's total was split, per row and judge, into state allocation, the near/remote split, the four rings and
the within-ring pattern, in two orders. Totals reproduce the published differences within 0.08 nats/s.

| change | judge | total | state allocation | near/remote | rings | pattern (forward) | pattern first (reverse) |
|---|---|---|---|---|---|---|---|
| supervised projection | curated GLM | +19.46 | +10.25 | +4.39 | +3.33 | +1.50 | +10.08 |
| | 6 cm KDE | +3.33 | +1.86 | +1.35 | +1.00 | -0.88 | +3.31 |
| component-separating | curated GLM | +7.95 | +3.73 | +2.66 | +2.12 | -0.56 | +5.84 |
| | 6 cm KDE | +1.65 | +1.13 | +0.43 | +1.02 | -0.94 | +2.58 |
| position-dependent means | curated GLM | +6.27 | +2.63 | +3.38 | +1.51 | -1.25 | +3.60 |
| | 6 cm KDE | -1.78 | +1.40 | -0.75 | -0.05 | -2.38 | +0.82 |
| K=64 seed 2 minus seed 0 (no real change) | curated GLM | -2.30 | +0.83 | -0.05 | +0.20 | -3.28 | +1.85 |
| | 6 cm KDE | -0.82 | +0.68 | +0.76 | +0.09 | -2.35 | +0.54 |

- **Reading B: order-dependent in all 15 classified cells.** Coarse-to-fine puts the gain in relocation and makes
  the pattern term zero or negative; pattern-first puts half or more in the pattern term. The seed-against-seed
  pairs show the same shape with no real change (pattern -0.6 to -3.3 forward, +0.1 to +2.2 reverse), so a hybrid of
  one decode's masses and another's shapes scores below both. Individual terms carry an offset of 1-3 nats/s.
- **Reading C.** For the three projection changes the largest shortfall of the 6 cm KDE judge is state allocation
  in the forward order and the pattern term in the reverse order: order-dependent. For position-dependent means it
  is the near/remote term in both orders (+3.96 forward, +3.23 reverse): the curated judges read +3.0 to +3.4
  there and the 6 cm KDE judge -0.75 [-1.94, +0.29].

## Gates and checks

- Simulation (before any real number): terms sum exactly in both orders (6e-17), mass is conserved (9e-16), a pure
  planted change lands only in its own term (2e-15), and two judges of the same kind give ratios 0.90-1.09 in 10
  of 10 replicates. A judge with a planted 6 cm kernel gave 0.54-0.57 on near sharpening, so the "comparable" band
  was tightened from 0.5-2 to 0.67-1.5 before freezing. The simulation did **not** predict the blur result: its
  wide judge read 0.96-1.05 on the blur.
- Reconstruction: scores recomputed from the stored posteriors match the stored per-row scores to 0.135 nats/s or
  better per decode and judge (limit 0.15). My first limit was 0.05; the stored position marginals are 16-bit and
  a few rows lose score to rounding (largest single row 11.7 nats). The limit was reset after the gate-only run
  and before any study quantity.
- Harness: 24 published identity-while-running differences reproduce (csp16, cwp16, each position-means seed, the
  supervised projection).
- The NL-C and NL-F identity columns of all four judges are equal.
- Erratum in the frozen rule: section 7 gives the gate-only run as 18:05-18:12 PST; it ended about 18:09, before
  the freeze at 18:10:33.

## Limits

- One session, one fold; 25 blocks; intervals are block-only.
- Planted changes are generic: they move mass in every row by the same rule, where a real change moves it in
  chosen rows.
- Remote correction is "comparable" at 0.679 against a band edge of 0.67.
- The readings' band and the 2/3 shares are conventions.

## What this leaves open

- Whether the same holds on SFA03 and on folds 2 and 4. The planted part needs only the stored baseline decodes
  and judges, which exist for both sessions and all three folds.
- Whether the 6 cm KDE judge's "0" should count against a change on running identity. That is a rule decision
  for the user; nothing here changes it.
- Why the KDE-family judges credit the remote mass that position-dependent means removes.
