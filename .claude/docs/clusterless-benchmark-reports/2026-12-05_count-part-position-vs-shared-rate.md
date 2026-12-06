# Count part of the common-events score: position versus shared population rate

Subagent report, saved 2026-12-05. Text is the agent's own; reading only, nothing was run.

---

## Count part of the fixed-target score: how much is position, how much is shared population rate

**Short answer: on RS58 the count part is almost all shared-rate tracking, not position.**
- A predictor that never sees the posterior or the position, using only the decoding half's own spike count, predicts the target half's counts better than any decoder does, in every fold.
- When I destroy each decoder's position information but keep its link to the decoding-half count, the whole count part survives.
- So the raw count part, and with it the raw full score, should not decide between models.
- Identity while running is the column that measures position information on the other shanks.

**Where things are:**
- Scripts: `checks2/scripts/{cs_prep,cs_decode,cs_table}.py`.
- Tables: `checks2/out/count_split/tables.md` (per fold, pooled, state and Local/non-local breakdowns, external decoders).
- `checks2/README.md` has a new section with the definitions and the recommendation.
- The re-decodes ran on breeze, 2 cores (62–63), nice 19 / ionice idle. Before building the tables I checked that all 36 output files load and are finite.

### What I did, and the method changes from your brief
- **Posteriors.** The FT decodes never saved posteriors, so I re-ran my own A-restricted decodes. This added no fits.
  - RS58 60 µV, folds 0/2/4, both split directions: flat reference, pca16 probe K64, probe K128, flow_l10, and the 100 µV probe.
  - SFA03 CA1 fold 0: flat, 60 µV and 100 µV probe.
  - Each re-decode reproduces the saved FT count part to 7e-15.
- **A fixed reference cannot answer the paired question.** Subtracting any fixed reference (the gain-aware one included) shifts every decoder equally, so model differences do not change. To split differences I used the count-matched shuffle and a gain-adjusted judge. The gain-only reference is still useful as a level.
- **Shuffle Local mass moves too.** In the count-matched shuffle a swapped posterior's Local mass goes to the tracked position of the bin it came from. Otherwise the Local state would keep "where the animal is" through the shuffle.

### Column definitions
All values are nats/s, acausal, with the probe_l10 judge, both split directions summed, and 10 s block-bootstrap 95% intervals. "Flat" means A's frozen-mark flat decoder, the FT reference that scores 0.

- **count part:** the decoder's log predictive probability of B's ≥100 µV count in each bin, under the judge's Poisson count model averaged over the decoder's posterior, minus the same for the flat decoder.
- **gain-only ref − flat:** a position-free Poisson regression of B's count on the decoding half's own 60 µV count, minus the flat decoder.
  - Features: the count in the bin, and the count over the previous 24 ms in training quintiles.
  - It is fitted on training folds only and uses no posterior and no position.
  - This decoding-half count also carries the position-driven part of the population rate. "Position-free" therefore means "uses no position", not "contains no position information".
- **carried by count:** the decoder's count part after its posterior is swapped with that of another held bin from the same stratum, minus the flat decoder after the same swap.
  - Stratum: same running/still state, same decoding-half count in the bin, same 24 ms quintile.
  - It is the part explained by what the decoding half's count and state say.
- **carried by where:** the count part minus "carried by count".
  - Equivalently, the decoder's own loss under the swap minus the flat decoder's loss under the swap.
  - It is what the decoder's posterior location adds beyond the flat decoder's credit for sitting in Local at the tracked position.
- **gain-adjusted count:** the judge's expected counts are multiplied, for both decoder and flat, by a gain g fitted on training folds as a function of the decoding-half count, with the tracked-position Local expected count as offset.
  - The reference is the flat decoder under the same adjusted judge, so a flat posterior scores 0 by construction (checked: 0.000).
- **gain-adjusted, where:** "carried by where" computed under the gain-adjusted judge, with the same swaps.
- **gain-adjusted full:** the whole judge (identity part + gain-adjusted count) for the decoder, minus the same for the flat decoder.
- **oracle:** the count part of "Local at the tracked position" with probability 1, minus flat.

### RS58, 60 µV pca16 probe K64
| Fold | Count part | Gain-only ref − flat | Count part vs gain-only ref | Carried by count | Carried by where (all / running / still) | Gain-adjusted count | Oracle, running |
|---|---|---|---|---|---|---|---|
| f0 | 66.3 [48.5, 88.3] | 91.8 | −25.5 [−30.2, −20.9] | 75.2 | −8.9 / +10.5 / −20.6 | 30.4 | −10.7 |
| f2 | 63.5 [55.1, 71.7] | 85.5 | −22.0 | 69.8 | −6.3 / +11.3 / −24.0 | 35.0 | −16.0 |
| f4 | 60.2 [51.5, 70.8] | 85.1 | −24.9 | 68.9 | −8.7 [−16.2, −1.5] / +10.8 / −26.8 | 36.3 | −13.5 |

Means over the three folds:

| Decoder | Count part | Gain-only ref − flat | Carried by count | Carried by where | Gain-adjusted count | Full score | Gain-adjusted full | Gain-adjusted full, running |
|---|---|---|---|---|---|---|---|---|
| 60 µV pca16 probe K64 | 63.3 | 87.5 (138% of the count part) | 71.3 | −8.0 | 33.9 | 115.5 | 89.9 | 45.5 |
| 60 µV probe K128 | 63.2 | 87.5 | 70.8 | −7.7 | 33.5 | 117.7 | 91.9 | 47.1 |
| 60 µV flow_l10 | 63.9 | 87.5 | 71.7 | −7.9 | 34.3 | 117.6 | 91.9 | 46.5 |
| 100 µV probe K64 | 46.1 | 87.5 (190%) | 48.5 | −2.4 | 24.6 | 93.2 | 75.1 | 37.4 |

**It holds across folds.**
- The position-free predictor beats the count part in all three folds.
- The oracle is negative while running in all three folds.
- "Carried by where" is about −6 to −9 overall, +10.5 to +11.3 while running and −21 to −27 while still.
- Training fits agree. Given the decoding-half count, the tracked-position rate adds only about 1.4 nats/s for predicting B's counts: 74.2 → 75.6 on f0, with exponent 0.24–0.26 on the position rate.

**Why "where" is negative while still.** It comes from the still, Local-dominated bins (34–36% of time). It is not a failure of the tracked-position rate maps there.
- In those bins the tracked position predicts B's immobile counts well: oracle +44 to +80.
- The flat decoder collects that through its Local mass: flat position term 68–99.
- The decoder collects less through position (18–28), because it moves mass off the tracked position. It collects far more through the count-linked part (122–134).
- So "carried by where" there is −49 to −72: the decoder trades tracked-position credit for following population bursts.
- Where the tracked-position maps do mispredict is the non-local-dominated bins.
  - Still non-local bins (14–28% of time): oracle −88 to −118.
  - Running non-local bins: oracle −17 to −27.
  - In both, the decoder's location does help ("where" +19 to +41).
- The negative oracle while running comes entirely from those non-local running bins. Local-dominated running bins are +1 to +2.

### Paired differences (my decoders, per fold)
- **100 − 60 µV, count part.**
  - Raw: −22.8 / −14.9 / −14.0.
  - Carried by count: −31.2 / −17.7 / −19.4.
  - Carried by where: +8.5 / +2.8 / +5.4. The 100 µV decoder is slightly *better* on where.
  - Gain-adjusted count: −9.4 / −8.1 / −10.3.
  - Gain-adjusted full: −18.8 / −13.3 / −12.1.
  - So on RS58 most of the 60 µV count gain is count-carried. A gain-adjusted advantage of about 9 (count) and about 15 (full) survives, mostly while still.
- **K128 − K64:** raw count about 0. Gain-adjusted full +3.3 [1.3, 5.4] / +0.3 / +2.4 [0.6, 4.1].
- **flow_l10 − probe:** gain-adjusted full +3.2 [0.9, 5.5] / +1.6 [0.3, 2.9] / +1.3 [0.1, 2.6].
- **Ranking under gain-adjusted full:** K128 ≈ flow (91.9) > K64 (89.9) ≫ 100 µV (75.1). This is the same order as the raw full score.

### SFA03 CA1, fold 0
- Count part 20.7 against gain-only 37.2.
- Carried by count 8.1, carried by where +12.5 [9.8, 15.3]: here "where" is positive.
- The gain-adjusted count is about 0 (0.2).
- The 60 − 100 µV advantage is +9.4 [6.7, 12.1] on the raw full score and **+0.4 [−2.5, 3.4] on gain-adjusted full**. On this session the 60 µV gain on other shanks is shared rate.

### Identity-improving models (existing per-row files, fold 0 unless noted)
**What is missing:** those folders save per-row scores and state probabilities but not posteriors. The shuffle and gain-adjusted splits cannot be computed for them, so I did not re-decode, as briefed. Producing them would take `cs_decode.py` on each run stem: about 3.5 min per direction on 2 cores, so about 7 min per model. It writes only under `checks2/`. That would settle the open question below.

Count difference against our 60 µV pca16 K64, overall and in bins where pca16 is Local-dominated vs non-local-dominated:

| Model | Δ count, all | Local-dominated | Non-local-dominated |
|---|---|---|---|
| SIR16 replaced | −3.7 [−4.5, −2.9] | −1.2 | −5.8 |
| SIR16 all states | −4.1 | −1.2 | −6.7 |
| Appended (pca16 + residual SIR16) | −0.0 | +0.2 | −0.3 |
| Unsupervised pca32 control | **+1.7 [1.2, 2.2]** | +1.0 | +2.3 |
| Hybrid 60 µV (f0 / f2 / f4) | −3.2 / −3.1 / −3.0 | −0.7 to −0.8 | −5.4 to −6.1 |
| Sorted-matched 60 µV | −19 to −29 | −1 to −3 | −40 to −52 |
| Sorted all | −20 to −24 | about −4 | about −40 |

- A fixed gain-aware reference leaves all of these differences unchanged, by construction.
- The losses sit mainly in the non-local-dominated bins. In our decomposition those bins carry both large count-carried terms (15–86) and the positive "where" terms (19–41). So I cannot yet say whether these models lose position or gain-tracking there.
- I also tried splitting the losses by how strongly the decoding-half count predicted a departure from the position rate (|log g| deciles). It is not diagnostic: our 100 µV decoder, whose loss we know is count-carried, does not show the expected signature.

### Verdict on which score to use
- **The raw count part and the raw full score mostly measure shared population rate on RS58.** A position-free count regression beats every decoder's count part by 22–26 nats/s, and the count part survives position-destroying swaps.
- **Identity while running is the cleanest measure of position information on the other shanks.** It is gain-free by construction.
- **Gain-adjusted full is a reasonable secondary full score:** flat = 0, and it removes about half the count part. Even so, its count part is still mostly count-carried on RS58 ("where" under the gain-adjusted judge −2 to −7 overall, +8 to +10 while running).
- **Ranking:** under gain-adjusted full (and the raw full score) it is K128 ≈ flow ≥ K64 ≫ 100 µV. For the projections and the hybrid it cannot be computed from existing files. Their decision should rest on identity while running (from their reports: replaced +8 to +9, appended +3.8) until their posteriors are scored.

### Checks
- Gain-adjusted score of the flat decoder against itself: 0.000 by construction.
- Identity-permutation (no swap): the re-decoded count part matches the saved FT values to 7e-15.
- One-stratum shuffle (no stratum: the posterior of a random held bin): count carried 41 / 60 / 75 per fold. This is less than the fine-stratum value, as expected.

### Queue
The j16 FT queue (4 cores, tmux `checks2` window `ft` on breeze) is still running: j16 pilot cells are at line 372. The count-split runner has finished.
