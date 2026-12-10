# Non-local events clusterless decoding misses, with curated units as an independent detector (miss, 2026-12-10)

**Short answer.** Clusterless decoding misses few of the events the curated units find. The clusterless K64 decoder on the A shanks misses 11.3% [8.9, 14.0] of the curated-unit decoder's events on RS58 and 18.0% [15.1, 21.4] on SFA03 CA1. A second clusterless decode tells you what is normal: the same K64 fit on the B shanks has its events missed by K64 on A more often, 18.8% and 24.4%. So curated-unit events are missed 7.5 [5.7, 9.5] and 6.5 [4.1, 8.8] points less often than clusterless events. This holds in each fold and in each event-duration bin. About two-thirds of the misses (64%) are a shank-coverage effect: clusterless K64 on the same B shanks finds them. Only 4.1% (RS58) and 6.5% (SFA03) of curated-unit events are missed by both clusterless decodes. The missed events are short (median 56–66 ms against 112–138 ms), less often during running, and carried by fewer units. They do not rely more on sub-threshold spikes. Most are near misses: in 61% (RS58) and 57% (SFA03) of them, the clusterless decoder's P(non-local) goes above 0.5, against 34% and 31% for shifted chance windows. The reverse is the large gap: the curated-unit decoder makes half as many events and misses 43–52% of the clusterless-A events. Its misses are short, more often during running, and decoded closer to the animal.

**Design.** The rule was frozen before any number was computed: `RULE.md`, sha256 737265a3…, at 05:29 PST. There are three decoders. All use the K64 fit's own predict, with its EM-fitted transitions and state space, and differ only in the likelihood:
- **Clusterless K64 on A shanks:** the stored face decodes.
- **Clusterless K64 on B shanks:** the same fit restricted to B. This is the stored face decode of the other split.
- **Curated units on B shanks:** the J4 judge's sorted-spikes likelihood (GLM, smoothness length 10 cm, B-shank units only), refitted exactly as sjudge.py does and injected into K64's predict.

Events are P(non-local) > 0.8 for at least 40 ms. An event counts as detected if it shares an observed row with any event of the other decoder. Results are pooled over folds 0/2/4 and both split directions. Intervals are a paired 10 s block bootstrap within fold (2000 draws).

**Gates: all 38 pass.**
- Clusterless event counts re-detected from the stored states equal sorted_judge's counts in all 24 cells.
- The curated log likelihood reproduces the stored J4 identity matrices to at most 6.5e-6 nats per row, with the same unit counts in all 12 cells.
- Decoding clusterless-A through the same injection path reproduces the stored states exactly (difference 0) on fold 0 of both sessions.

There was no separate interim message, because scoring finished 30 s after the last gate.

## Miss rates (fraction of the source's events with no overlapping event of the target)

| | RS58 | SFA03 CA1 |
|---|---|---|
| events: curated-B / clusterless-A (= clusterless-B), per s | 1456 / 2820 (1.00 / 1.94) | 1737 / 3343 (0.97 / 1.86) |
| **curated-B → clusterless-A** (folds 0 / 2 / 4) | **11.3 [8.9, 14.0]%** (12.2 / 11.1 / 10.6) | **18.0 [15.1, 21.4]%** (17.0 / 16.9 / 19.7) |
| baseline: clusterless-B → clusterless-A (same by symmetry in reverse) | 18.8 [16.1, 21.7]% | 24.4 [21.7, 27.4]% |
| difference, curated − baseline, pp (folds 0 / 2 / 4) | −7.5 [−9.5, −5.7] (−8.1 / −7.9 / −6.7) | −6.5 [−8.8, −4.1] (−8.6 / −7.1 / −4.3, fold 4 CI to +0.5) |
| curated-B → clusterless-B (same shanks) | 6.7 [5.0, 8.8]% | 11.4 [9.2, 13.9]% |
| clusterless-A → curated-B (reverse) | 42.6 [37.3, 48.1]% | 52.0 [47.9, 56.5]% |
| reverse minus clusterless-A → clusterless-B, pp | +23.8 [+20.5, +27.2] | +27.6 [+24.4, +30.7] |
| curated-B events: miss rate if detection were chance (shifted windows) | 58.3% | 64.5% |
| curated-B events missed by clusterless-A that clusterless-B detects | 105/164 = 64.0 [55.4, 72.4]% | 199/312 = 63.8 [57.1, 70.8]% |
| curated-B events missed by both clusterless decodes | 59 (4.1%) | 113 (6.5%) |

**Duration check (post hoc).** Curated-unit events are longer, and longer windows overlap by chance more often. So after reading the table above I added a duration-stratified check, `out/posthoc_duration.md`, which was not pre-stated. The curated − baseline gap holds in every bin:
- RS58, 40–80 ms: 22.0% vs 35.5%.
- SFA03, 40–80 ms: 29.1% vs 41.5%.
- Above 320 ms, both curated and baseline miss rates are at most 3.3%.

## What distinguishes curated-B events that clusterless-A misses (missed vs detected; means [95%])

| feature | RS58 missed / detected | difference | SFA03 missed / detected | difference |
|---|---|---|---|---|
| duration, median ms (mean s) | 56 / 138 (0.076 / 0.283) | −0.21 s [−0.25, −0.16] | 66 / 112 (0.093 / 0.186) | −0.09 s [−0.11, −0.07] |
| running (fraction) | 0.37 / 0.56 | −0.18 [−0.27, −0.08] | 0.23 / 0.37 | −0.13 [−0.21, −0.06] |
| B units active | 37 / 55 | −17.5 [−19.9, −15.0] | 16 / 22 | −5.1 [−5.8, −4.5] |
| B curated spikes per s | 1275 / 1256 | +19 [−104, +151] | 437 / 513 | −76 [−117, −30] |
| decoded distance from animal, cm (median 11 / 11 and 25 / 25) | 24.7 / 25.2 | −0.5 [−5.0, +3.9] | 43.9 / 44.7 | −0.8 [−6.6, +4.8] |
| fragmented-dominant (fraction) | 0.01 / 0.03 | −0.02 [−0.03, +0.01] | 0.04 / 0.06 | −0.02 [−0.04, +0.00] |
| event spikes with no 60 µV detection | 0.361 / 0.386 | −2.5 pp [−4.0, −0.8] | 0.277 / 0.282 | −0.5 pp [−2.0, +1.0] |
| event spikes from units with mean peak < 60 µV | 0.473 / 0.493 | −2.0 pp [−3.6, −0.2] | 0.296 / 0.307 (amplitude known for 59% of units) | −1.1 pp [−2.8, +0.4] |
| event spikes from units mostly below threshold (< 50% detected) | 0.413 / 0.437 | −2.4 pp [−4.0, −0.7] | 0.296 / 0.308 | −1.2 pp [−3.2, +0.8] |
| clusterless-A max P(non-local) in the event | 0.61 / 1.00 | | 0.56 / 1.00 | |

**Clusterless-A signal during missed events, against shifted chance windows** (max P(non-local); RS58 then SFA03):
- Above 0.8 but shorter than 40 ms: 45.7% vs 22.4% chance; 35.3% vs 16.9%.
- Between 0.5 and 0.8 (near miss): 15.2% vs 11.7%; 22.1% vs 14.5%.
- Between 0.2 and 0.5: 14.0% vs 11.1%; 15.1% vs 16.1%.
- At most 0.2 (no signal): 25.0% vs 54.7%; 27.6% vs 52.5%.

**Low-amplitude dependence, by the pre-stated rule: not shown.**
- Against clusterless-A, missed events lean slightly *less* on sub-threshold spikes on RS58 (−2.5 pp), and no differently on SFA03.
- B-unit spikes with no 60 µV detection make up 38.5% of curated-event spikes against 39.8% of all spikes on RS58, and 28.1% against 30.3% on SFA03. So curated events are not enriched for sub-threshold spikes.
- The only positive case: on SFA03, curated events missed by clusterless K64 on the *same* B shanks have 3.0 pp [1.5, 4.5] more undetected spikes (0.310 vs 0.280), and 2.3 pp [0.6, 3.9] more from mostly sub-threshold units. That is a small effect on 198 events. On RS58 the same difference is 0.0 [−2.6, +2.9].

**The reverse direction.** The curated-unit decoder misses 1201 (RS58) and 1738 (SFA03) clusterless-A events. Compared with the clusterless-A events it detects, these are:
- shorter: 0.12 vs 0.26 s and 0.12 vs 0.21 s;
- more often during running: 0.66 vs 0.53 and 0.44 vs 0.37;
- decoded closer to the animal: 20.7 vs 28.1 cm and 35.3 vs 43.0 cm (difference about −7.5 cm [−11, −3]).

In most of them the curated decoder shows no signal: its mean max P(non-local) is 0.31–0.32.

## Reading
- **Measured:**
  - Against the shank baseline, the curated units find no events beyond what clusterless decoding finds. By the pre-stated rule this is "fewer misses than the baseline" on both sessions.
  - What clusterless-A misses is mostly short events that a clusterless decode on the other shanks does catch, with sub-threshold clusterless-A non-local probability.
  - About 4–6.5% of curated-unit events are missed by both clusterless decodes.
- **Inferred:**
  - Under this event definition, the ~40% of curated spikes below 60 µV do not carry a class of events that clusterless decoding misses. The missed events are not enriched for those spikes.
  - The curated-unit decoder is the more conservative detector: half the event rate, and longer events. That is why the miss rates are asymmetric.
  - Short theta-like events near the animal while running are where the two representations disagree most. Clusterless decodes many that the curated units do not.

**Caveats.**
- Curation is automatic only (nn_noise_overlap ≤ 0.1).
- The curated decoder uses K64's transitions, which were EM-fitted for clusterless data. I chose this so the decoders differ only in likelihood; a decoder with its own transitions might set a different event rate.
- Miss rates depend on the target's event density. Chance detection and the post hoc duration bins are reported for that reason.
- SFA03 covers the first 300 s of each fold, and unit amplitudes are known for only 59% of its B units. The undetected-spike and detected-fraction measures cover all units on both sessions.
- One event definition (0.8, 40 ms).

**Resources.** CPU only on breeze cores 80–83, nice 19, ionice idle: 12 decodes of 86–152 s, scoring 32 s, about 20 core-minutes in total. No GPU, no package changes, no Spyglass access, nothing written outside `miss/`. The tmux session is `miss_analysis` and has finished. The first launch failed two steps on a read-only-array bug in the path check, and the scorer once on a missing pair; both were fixed and rerun idempotently. The pass-1/2 log is kept as `logs/run_all.pass1-2.log`.

**Paths** (all in `/cumulus/edeno/lowocc/benchmark/priors/sorted_judge/miss/` on breeze)
- `RULE.md`, `RULE.sha256`, `RULE.frozen_at`
- `run_all.sh`
- `scripts/` (`cudecode.py`, `mscore.py`, `posthoc_duration.py`, `lib.sh`)
- `out/dec/<ds>/f<f>/<sp>/curated.npz` (curated-unit decodes: state, MAP bin, concentration, B-unit spikes with 60 µV detection flags, checks)
- `out/tables.md` (= `out/RESULTS_DRAFT.md`, all tables), `out/results.json`, `out/posthoc_duration.md`
- `logs/`, `markers/run_all.done`
