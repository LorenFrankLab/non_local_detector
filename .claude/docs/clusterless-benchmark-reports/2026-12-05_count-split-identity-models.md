# Count split for the identity-improving mark models

Subagent report, saved 2026-12-05. Text is the agent's own; reading only, nothing was run.

---

## Count split for the identity-improving models (RS58, 60 µV, fold 0)

**Short answer:** in every 16-D projection model the raw count loss is lost rate-tracking, not lost location information. The location term is about zero in every one. On the gain-adjusted full score, the replaced and all-states projections at K=64 and the appended variant at K=64 beat pca16 with intervals excluding zero.

Results are in `checks2/out/count_split/tables.md`, section "identity-improving models, paired against pca16 at matched K". The README count-split section is updated.

**Method.** Each stored fit in `priors/clip_information/decoder_test/runs/` was re-decoded read-only with `cs_decode.py`: A-restricted, both directions, 2 cores on breeze at nice 19 / ionice idle, writing only under `checks2/`. All 12 decodes ran without error.

**Same decodes as that folder.** I added an option to `cs_decode.py` that compares against another folder's saved per-row scores. Every re-decode matches `decoder_test/ft` to at most 7e-7 for the count part and 1e-5 for the full score, which is float32 storage precision.

### Paired against pca16 at matched K, fold 0
"Gain-adj" = gain-adjusted. "Carried by count" is the part that survives swapping the posterior with another bin of the same decoding-half count. "Carried by where" is the rest. Both directions are summed, nats/s, with 10 s block-bootstrap 95% intervals.

| model − baseline | Δ count part | Δ carried by count (all / run / still) | Δ carried by where (all / run / still) | Δ gain-adj count | Δ gain-adj full (all / run) | Δ identity running | Δ raw full |
|---|---|---|---|---|---|---|---|
| replaced SIR16 K64 − pca16 K64 | −3.7 [−4.5, −2.9] | −3.2 / −2.6 / −3.5 | −0.5 [−1.3, 0.2] / −0.7 [−1.5, 0.3] / −0.4 | −1.0 [−1.6, −0.5] | **+3.6 [0.6, 6.3]** / +8.5 [5.4, 11.2] | +9.2 [5.9, 12.0] | +1.0 [−2.2, 3.8] |
| replaced SIR16 K128 − pca16 K128 | −4.0 [−5.0, −3.1] | −3.2 / −2.0 / −3.8 | −0.9 [−1.9, 0.1] / −1.6 [−2.4, −0.8] / −0.4 | −1.2 | +2.0 [−1.2, 5.0] / +8.0 [4.6, 11.4] | +8.9 [5.2, 12.6] | −0.8 [−4.4, 2.5] |
| all-states SIR16 K64 − pca16 K64 | −4.1 [−5.2, −3.1] | −3.5 / −2.5 / −4.1 | −0.6 [−1.6, 0.3] / −0.9 / −0.4 | −1.2 | **+3.8 [0.8, 6.4]** / +7.5 [4.6, 10.3] | +8.2 [5.0, 11.1] | +1.0 [−2.2, 3.6] |
| appended K64 − pca16 K64 | −0.0 [−0.5, 0.4] | −0.5 / −0.3 / −0.6 | +0.4 / +0.7 [0.1, 1.3] / +0.3 | +0.1 | **+1.5 [0.1, 2.9]** / +4.1 [1.5, 6.3] | +3.8 [1.4, 6.0] | +1.4 [−0.2, 2.8] |
| appended K128 − pca16 K128 | 0.0 [−0.4, 0.5] | +0.3 / +0.4 / +0.2 | −0.3 / −0.4 / −0.2 | −0.1 | +1.0 [−1.3, 2.9] / +3.7 [−0.5, 7.1] | +4.6 [0.7, 7.9] | +1.1 [−1.1, 3.0] |
| pca32 control K64 − pca16 K64 | +1.7 [1.2, 2.2] | +0.9 / +1.2 / +0.7 | +0.8 [0.4, 1.3] / +1.2 / +0.6 | +0.6 | **−2.4 [−4.2, −0.6]** / −3.7 [−6.7, −0.3] | −4.3 [−7.3, −1.0] | −1.4 [−3.3, 0.5] |
| **appended K64 − pca32 control K64** | −1.8 [−2.2, −1.4] | −1.4 / −1.4 / −1.3 | −0.4 [−0.8, −0.0] / −0.5 / −0.3 | −0.6 | **+4.0 [2.1, 5.8]** / +7.8 [5.0, 10.3] | +8.1 [5.5, 10.3] | +2.8 [0.9, 4.8] |

### Answer for each model
- **Replaced 16-D projection, K=64**
  - Its count loss (−3.7) is lost rate-tracking: −3.2 is carried by count, and the location term (−0.5) has an interval including zero.
  - It beats pca16 on gain-adjusted full: +3.6 [0.6, 6.3]. While running it is +8.5.
- **Replaced 16-D projection, K=128**
  - Same picture: −3.2 of the −4.0 count loss is carried by count.
  - The location term is −1.6 [−2.4, −0.8] while running, but −0.9 [−1.9, 0.1] overall.
  - Gain-adjusted full is +2.0 [−1.2, 5.0], which includes zero. While running it is +8.0 [4.6, 11.4].
- **All-states projection**
  - Its count loss (−4.1) is lost rate-tracking: −3.5 is carried by count, and the location term is −0.6, interval includes zero.
  - It beats pca16 on gain-adjusted full: +3.8 [0.8, 6.4].
- **Appended variant, K=64:** no count loss. It beats pca16 on gain-adjusted full: +1.5 [0.1, 2.9].
- **Appended variant, K=128:** no count loss. Gain-adjusted full is +1.0 [−1.3, 2.9], which includes zero.
- **Unsupervised pca32 control:** it gains a little count (+1.7, about half rate-tracking and half location). It loses identity (−4.3) and loses on gain-adjusted full: −2.4 [−4.2, −0.6].
- **Appended vs pca32 control:** the appended variant wins on identity while running (+8.1 [5.5, 10.3]), gain-adjusted full (+4.0 [2.1, 5.8]) and raw full (+2.8 [0.9, 4.8]). Its count is lower (−1.8, mostly rate-tracking). So the gain comes from the supervised residual directions, not from having 32 dimensions.

### Not run
The 60 µV hybrid and all-spikes sorted decoders in `priors/sorted_reference/b2/` are not single pilot detectors. The sorted decoder uses unit rate maps sliced from a separate model, and the hybrid sums a mixture's and sorted units' likelihoods in one HMM. `cs_decode.py` cannot decode them without new code, so I left them.

### Queue
The j16 fixed-target queue is still running in tmux `checks2`, window `ft`, on breeze cores 56–59. This re-decode runner has finished.
