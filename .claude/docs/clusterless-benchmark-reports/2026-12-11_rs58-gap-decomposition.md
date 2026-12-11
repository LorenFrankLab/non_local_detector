# Where the mixture-minus-KDE gap lives: RS58 against SFA03 (part 1, 2026-12-11)

Part 1 of three: what the gap is made of. Part 2 looks for settings that close it, part 3 tests generalization.
RS58 and SFA03 are the development pair. Every statement about why is a **hypothesis** to be checked on other
sessions. Five confirmation sessions (SC104, IM-1871, RS45, IM-1994, j16) were run only through a breakdown frozen in
advance, and are reported separately in (c). Server folder: `/cumulus/edeno/lowocc/benchmark/priors/gap_decomp/`
(`AGENT_REPORT.md` holds the freeze, commands and files). CPU only, no refits except reading stored fits.

## Answer

1. **At the tracked position, the mixture's advantage is mark identity during running, on all seven sessions.**
   Mixture minus benchmark KDE, first 120 s of fold 0, nats/s:
   - Development pair: RS58 **+570** [264, 838], SFA03 **+93** [46, 139].
   - Confirmation sessions: +269 to +1753, every interval above 0.
   - The count (place-field) term is small on every session (|difference| ≤ 46 nats/s) because its spike and
     silent-row parts cancel.
2. **The benchmark KDE's evidence for where the animal is, is often worse than no position information.** During
   running, its mean identity per spike is negative on six of seven sessions (RS58 −0.105, IM-1994 −0.240 nats).
   SFA03 is the exception (+0.099). The mixture's is positive on all seven.
3. **Two parts, on every session.**
   - A **tail**: 0.25–1.4% of running spikes get KDE identity below −5 nats (down to about −80). They carry 35–68% of
     the difference. The mixture never goes below −5, because its broad components always give some density.
   - A **bulk deficit**: flooring both models at −5 nats still leaves 56–82% of the difference.
   - Both grow where the KDE's mark neighbourhood is thin. Spikes with fewer than 10 effective training neighbours
     gain 2.4–7.7 nats each, against ≤ 0.12 at ≥ 1000 neighbours. They also grow with the distance to the nearest
     training mark, at low-occupancy positions and at high own-electrode local rate (bursts, overlaps). All seven
     sessions show each of these.
4. **This explains RS58's judged gap but not SFA03's.**
   - On RS58, the negative evidence for the true position drives the KDE decoder to remote positions on 18% of running
     rows. That one class carries 59% of the probe judge's judged gap and all of the 6 cm KDE judge's (a1).
   - On SFA03, both decoders' remote claims are rare and balanced. The sign follows the near-content term, which
     follows judge family. The mixture's own remote claims (8.9% of rows, penalised by every judge) are not explained
     by its evidence at the true position (a4).
   - The inner-tuned KDE removes about 60% of the tracked-position gap on both sessions, but only 15–20% of RS58's
     judged gap. On SFA03 the judged difference does not narrow: +0.6 → +9.3 under the probe judge, −9.7 → −12.5
     under the 6 cm KDE judge (b3). **Evidence at the true position is not the whole story. Evidence at the
     positions that compete with it decides the judged score**, and part 1 did not measure it.
5. **Generalization (hypothesis).** The per-spike gap is smallest where the KDE has the most training data per
   position: Spearman ρ −0.79 against mean training seconds per visited bin, n = 7. This relation was found after
   the freeze. None of the pre-listed recording properties predicts it (|ρ| ≤ 0.54): channels per shank, noise SD,
   common-mode fraction, spike rate, arena size. The trailing-PC effect held on the five ~32-channel and tetrode
   sessions, and reversed on the two IM sessions.
6. **Part-2 priorities**, in order (details at the end):
   1. Measure evidence at the competing positions.
   2. Use an adaptive, neighbourhood-dependent mark bandwidth for the KDE.
   3. Subsample training data on SFA03 to test the data-per-position hypothesis.
   4. Mix the position-free mark density into the KDE (bounds the tail).
   5. Reduce mark dimension per shank (recording-dependent).

## (a) Which held rows carry the judged gap (stored decodes, no refits)

**Method.** Per held row, the judged difference is the K=64 seed mean minus the KDE, for each judge and score, summed
over the two split directions. A cell's contribution is its rows' sum divided by the window's seconds of one direction.
Cells therefore add up to the judging-v2 pooled estimate exactly. The totals reproduce the published numbers (RS58
identity running −99.0 / −25.3 / −162.2 / −141.5 for the tuned KDE, here with the opposite sign because the difference
is taken as mixture minus KDE). Intervals are 10 s blocks within fold (block term only, no seed term). The seed-1 minus
seed-0 churn is cut the same way and is ≤ 1 nats/s in every cell shown. Comparison 1 (inner-tuned KDE, default
transitions) is the main table. Comparison 2 (all refitted) and the benchmark KDE give the same pattern.

### a1. The gap sits in rows where one decoder claims a remote position and the other does not

Per direction and running row, each decoder is classed as Local (P(non-local) < 0.5), near non-local (non-local MAP
< 20 cm from the tracked position) or remote non-local (≥ 20 cm). This cut was defined after looking at a nine-class
table, so it is **exploratory**.

Identity while running, inner-tuned KDE, nats/s [95% block interval] (share of running time):

| session | group | probe judge | 6 cm KDE judge | curated GLM | curated KDE |
|---|---|---|---|---|---|
| RS58 | KDE remote, mixture Local or near (18.0%) | **+58.8** [52.1, 66.3] | **+31.6** [25.9, 37.9] | **+88.1** | **+89.5** |
| | mixture remote, KDE Local or near (4.3%) | −0.8 [−1.7, 0.1] | −4.9 [−6.2, −3.5] | −0.4 | −2.9 |
| | both remote (12.4%) | +9.7 | +7.2 | +16.9 | +18.9 |
| | near disagreement or both near (48.7%) | +30.5 [27.5, 33.4] | **−6.4** [−7.9, −5.0] | +55.7 | +34.5 |
| | both Local (16.6%) | +0.9 | −2.1 | +2.0 | +1.5 |
| | **total** | **+99.0** | **+25.3** | **+162.2** | **+141.5** |
| SFA03 | KDE remote, mixture Local or near (5.8%) | **+5.1** [3.5, 6.7] | **+3.8** [2.6, 5.1] | **+5.4** | **+4.7** |
| | mixture remote, KDE Local or near (8.9%) | **−4.2** [−5.3, −3.2] | **−9.0** [−11.9, −6.7] | **−6.1** | **−7.0** |
| | both remote (7.5%) | +2.4 | −0.3 | −0.1 | −0.3 |
| | near disagreement or both near (41.7%) | **+6.3** [4.8, 7.7] | **−5.8** [−6.8, −4.9] | **+5.9** | **−3.0** |
| | both Local (36.0%) | −0.3 | −1.2 | −0.5 | −1.1 |
| | **total** | **+9.3** | **−12.5** | **+4.5** | **−6.7** |

- **Every judge agrees on remote claims.** In every session, arm and judge, rows where only the KDE decodes a remote
  position favour the mixture, and rows where only the mixture does favour the KDE. The penalty per second of such
  rows is large: +100 to +600 nats when the KDE alone is remote on RS58, −40 to −140 when the mixture alone is remote.
- **The judges disagree on near content.** Where at least one decoder is near non-local and neither is remote, the
  probe and curated GLM judges favour the mixture and the 6 cm KDE and curated KDE judges favour the KDE, on both
  sessions.
- **RS58:** the KDE alone decodes a remote position on 18% of running rows (benchmark KDE: 23%), against 4% for the
  mixture alone. That one class carries 59% of the gap under the probe judge, 125% under the 6 cm KDE judge and 54–63%
  under the curated judges. It is why all four judges agree on RS58.
- **SFA03:** remote claims are balanced (KDE alone 5.8%, mixture alone 8.9%), so the judge-robust parts nearly cancel
  (+0.9 probe, −5.2 6 cm KDE). The sign then follows the near-content term, which follows judge family. This is the
  SFA03 family split.
- **Refitted transitions (comparison 2) and the benchmark KDE** give the same structure. Under the probe judge, RS58 KDE
  alone remote is +57.0 (refit) and +72.7 (benchmark); SFA03 mixture alone remote is −4.1 and −4.2.
- **Where the KDE's remote claims happen on RS58:** their rate rises with speed, from 13.5% of rows at 4–10 cm/s to
  21% above 40 cm/s. It is 20% in the low-occupancy tertile and 7% in the high one. On SFA03 neither model's rate
  depends much on speed (KDE alone 5–7%, mixture alone 8–10%).

### a2. Covariate cuts

Identity while running, inner-tuned KDE, nats/s (share of running time in brackets).

| cut | RS58 probe judge | RS58 6 cm KDE judge | SFA03 probe judge | SFA03 6 cm KDE judge |
|---|---|---|---|---|
| speed > 40 cm/s | +57.3 (35%) | +20.2 (35%) | +1.8 (17%) | −3.0 (17%) |
| speed 4–10 cm/s | +10.7 (26%) | +0.3 (26%) | +2.9 (38%) | −2.3 (38%) |
| low-occupancy tertile | +54.0 (51%) | +15.1 (51%) | +5.0 (62%) | −8.5 (62%) |
| high-occupancy tertile | +1.6 (5%) | −0.6 (5%) | +1.5 (16%) | −0.8 (16%) |
| ≥ 40 cm from a well | +58.6 (44%) | +20.9 (44%) | — | — |
| < 5 cm from a well | +9.4 (21%) | −1.5 (21%) | +6.8 (49%) | −4.6 (49%) |
| 3–6 cm from a wall | +52.8 (44%) | +16.8 (44%) | +3.5 (27%) | −2.2 (27%) |
| ≥ 5 decoder spikes in the bin | +93.3 (76%) | +23.3 (76%) | +7.1 (29%) | −8.5 (29%) |
| ≥ 3 judged spikes in the bin | +71.6 (41%) | +17.1 (41%) | +5.4 (6%) | −4.6 (6%) |

- **Definitions.**
  - Occupancy is the session's tracking outside the scored span, per 3 cm bin. Tertile edges are 1.7 / 79 s (RS58)
    and 25 / 136 s (SFA03).
  - Wells are behaviour-only proxies: immobility stays of ≥ 2 s, merged within 10 cm, kept with ≥ 10 stays. That gives
    3 wells on RS58 and 5 on SFA03.
  - Wall distance is to the nearest boundary bin of the interior grid, plus half a bin.
  - Spike counts are the decoder group's 60 µV spikes and the judged group's ≥ 100 µV spikes, both directions summed.
- **RS58:** the gap is spread over time but concentrated in fast running away from wells.
  - 95% of 10 s blocks favour the mixture under the probe judge, and the top 10% of blocks carry 18%.
  - 58% of the gap comes from running above 40 cm/s (35% of running time).
  - 59% comes from ≥ 40 cm from a well, and almost none (2%) from the high-occupancy tertile.
  - 94% comes from bins with ≥ 5 decoder spikes (76% of running time). These are the fast-running bins, so this is not
    a separate effect.
  - All four judges show the same ordering.
- **SFA03:** each judge family's total is spread differently.
  - Under the 6 cm KDE judge, 90% of 10 s blocks favour the KDE.
  - Under the probe judge only 58% of blocks favour the mixture. The top 0.1% of rows carry 46% of its total, and
    removing them takes it from +9.3 to +6.9. One row in a multi-shank burst (19 decoder spikes, fold 4) contributes
    +172 nats on its own.
  - Removing the 1% of rows with the most decoder spikes changes the totals by ≤ 2 nats/s under every judge.
- **Rate-adjusted, all rows.**
  - RS58 6 cm KDE judge: the near-zero total (+0.8) is the sum of +7.4 above 40 cm/s and −7.8 at 0–2 cm/s.
  - SFA03 probe judge: 63% of the +8.1 comes from immobile rows at 0–2 cm/s near wells.

### a3. Which held-out shanks are judged

For the clusterless judges, each row is split over the judged shanks by their ≥ 100 µV counts.

- **RS58, probe judge, identity while running:** every judged shank favours the mixture. The largest shares are sg5
  26%, sg8 16% and sg10 14%.
  - Per judged spike the gain is largest on the low-rate shanks: sg0 0.22, sg9 0.16, sg10 0.16 nats.
  - It is smallest on the high-rate shanks: sg11 0.03, sg4 0.06, sg8 0.06 nats.
- **RS58, 6 cm KDE judge:** 9 of 11 shanks favour the mixture. sg4 (−0.7) and sg11 (−2.9) favour the KDE. These are
  two of the three highest-count shanks (41k and 72k judged spikes).
- **SFA03:**
  - Probe judge: 9 of 12 shanks favour the mixture, each by ≤ 2 nats/s.
  - 6 cm KDE judge: 11 of 12 favour the KDE while running (sg1 −0.2 [−0.7, +0.4] is the exception).
  - Over all rows, sg1 is the only shank favouring the mixture under both judges (+2.2 probe, +1.5 6 cm KDE).
- **No shank-level cut exists for the curated judges:** their counts are unit spikes, not shank spikes.

### a4. Bridge to (b): what the decoder group's spikes say in each class of row

Within the first 120 s of fold 0 (the span of (b)), each running row's decoder-group spikes carry the per-spike
identity evidence of (b) at the tracked position. Classes are from the inner-tuned KDE decodes, identity from the same
inner-tuned KDE fit (b3) and the K=64 seed-0 mixture. Probe judge:

| session, split | class (time share) | judged difference, nats per row-second | mixture id per decoder spike | KDE id per decoder spike |
|---|---|---|---|---|
| RS58 AB | KDE remote only (20%) | +161 | +0.03 | **−0.10** |
| | near (57%) | +28 | +0.02 | −0.00 |
| | both Local (9%) | −0.1 | +0.19 | +0.08 |
| RS58 BA | KDE remote only (11%) | +102 | +0.04 | **−0.09** |
| | mixture remote only (9%) | −29 | −0.04 | −0.06 |
| SFA03 AB | mixture remote only (7%) | −17 | +0.03 | +0.08 |
| SFA03 BA | mixture remote only (10%) | −46 | +0.12 | +0.12 |
| | both Local (26%) | +0.2 | +0.25 | +0.19 |

- On RS58, rows where only the KDE claims a remote position are rows where the KDE's mark evidence for the true
  position is negative per spike. About 1% of those rows contain a spike with KDE identity below −5, so the remote
  claims are not single catastrophic spikes. They follow a run of mildly negative evidence that the HMM integrates.
  The benchmark KDE's evidence gives the same picture, more strongly (−0.24 and −0.22 per spike in those rows).
- On SFA03, rows where only the mixture claims a remote position are not rows where the mixture's evidence for the
  true position is poor. It is as good as the KDE's there. Those claims must come from other positions scoring
  higher, or from the transitions. (b) does not explain them; they are open.

## (b) What each encoding model says about each spike at the tracked position

**Method.** `scripts/encbreak.py` evaluates each fitted model's package code on every held-out spike in the first
120 s of fold 0. It evaluates every electrode, never merges or drops a spike, and puts each spike in its own bin.
Then `scripts/enccombine.py` splits the Local log likelihood, relative to the model's own occupancy-weighted
position-free version, into two parts:

- **identity** `log p(m | x*) − log p̄(m)`: is this mark more typical of the tracked position than of the session?
- **count** `log Λ(x*) − log Σπ Λ` per spike, plus `−dt Σ_e (Λ_e(x*) − Λ̄_e)` per row: the place-field term.

x* is the tracked interior bin and π is the training occupancy. The mark-space Jacobian cancels in identity, so the
whitened-mark KDE and the raw-PCA mixture are comparable there. Their raw log mark densities are not.

Models: the stored K=64 seed-0 probe mixture and the stored benchmark KDE (noise SD 3.0, 2 cm), as stored for the
pilot. The judging-v2 inner-tuned KDEs (RS58 4.5 noise SD and 2 cm; SFA03 3.0 noise SD and 3.5 cm) were run
afterwards on the development pair only; see b3.
Running means speed > 4 cm/s. Intervals are 10 s blocks.

Checks:
- The per-spike log mark intensity reproduces the earlier mixture-vs-KDE work files to 3.7e-5 on RS58 e0 (2000
  spikes).
- Every value is finite.
- Mixture and KDE runs agree exactly on rows, bins, occupancy and spike times (asserted).
- Spot checks are listed in `out/enc/dev/*_show.txt`.

### b1. Development pair: identity, not count, and running, not immobility

nats/s, mixture minus benchmark KDE [95% block interval]:

| | RS58 run (35 s) | RS58 immobile (85 s) | SFA03 run (49 s) | SFA03 immobile (71 s) |
|---|---|---|---|---|
| identity, mixture | +171 [−75, 409] | −273 | +310 [257, 361] | +41 |
| identity, KDE | **−399** [−516, −273] | −72 | +217 [193, 239] | +78 |
| **identity difference** | **+570** [264, 838] | **−201** [−324, −57] | **+93** [46, 139] | **−37** [−60, −7] |
| count difference (spike part, row part) | +27 [−14, 66] (+492, −465) | −138 (+388, −526) | +13 [−3, 25] (+162, −149) | −20 (−1, −19) |
| identity difference per running spike | +0.150 nats | | +0.042 nats | |

- **The mixture's advantage is in mark identity during running.** The count term is small because its two parts
  cancel: the mixture's place fields are sharper, so spikes gain and silent rows lose. During immobility the KDE
  has better identity evidence on both sessions.
- **On RS58, the KDE's identity evidence for the true position is negative during running.** Its mean per running
  spike is −0.105 nats, against +0.045 for the mixture. The KDE says the marks are less typical of where the animal
  is than of the session as a whole. The stored full-held-span diagnostics agree on the direction:
  - Local information while running, benchmark KDE (vs a refit flat model): **−105** nats/s.
  - Local information while running, mixture (vs a frozen-mark flat model): **+740** nats/s.
  - On SFA03 both are positive: KDE +284, mixture +396.
- **This is the mechanism a1 sees.** Negative evidence for the true position pushes a decoder to other positions:
  RS58's KDE claims remote positions on 18% of running rows. SFA03's KDE does not, and its gap at the tracked
  position (+0.04 nats per spike) is a quarter of RS58's.

### b2. Which spikes carry the identity difference (running)

Per spike (nats) and share of the running identity difference:

| cut | RS58 per spike | RS58 share | SFA03 per spike | SFA03 share |
|---|---|---|---|---|
| KDE effective neighbours < 3 | +4.18 (mixture +0.36, KDE −3.82) | 26% (0.9% of spikes) | +4.56 (+0.55, −4.01) | 47% (0.4%) |
| 3–10 | +1.43 | 16% | +0.91 | 13% |
| 10–30 | +0.64 | 12% | +0.17 | 4% |
| 30–100 | +0.19 | 5% | −0.08 | −3% |
| 100–1000 | +0.03 | 2% | **−0.21** | **−35%** |
| ≥ 1000 | +0.07 | 40% (82% of spikes) | +0.04 | 75% (89%) |
| nearest training mark, q1 (closest) | **−0.13** | −17% | **−0.03** | −12% |
| nearest training mark, q5 (farthest) | +0.50 | 67% | +0.11 | 51% |
| occupancy tertile low / high | +0.24 / +0.02 | 52% / 4% | +0.08 / −0.01 | 62% / −11% |
| trailing PCs (5–15) energy share q1 / q5 | +0.07 / +0.25 | 9% / 33% | −0.01 / +0.09 | −5% / 44% |
| own-electrode local rate q1 / q5 | +0.004 / +0.29 | 0.5% / 41% | +0.02 / +0.12 | 10% / 61% |
| amplitude 60–80 µV | +0.12 | 41% | +0.05 | 64% |
| amplitude ≥ 400 µV | +0.43 | 4% (1.3%) | +2.32 | 16% (0.3%) |

Nearest-neighbour distances are in noise SD of the whitened marks. RS58 quintile edges are 3.1 / 3.7 / 4.5 / 5.7
and SFA03 2.7 / 3.2 / 3.8 / 4.7. Local-rate edges are 250–570 Hz on RS58 and 130–370 Hz on SFA03. Occupancy is the
training seconds in the tracked 3 cm bin; tertile edges are 1.4 / 2.4 s on RS58 and 3.2 / 16.6 s on SFA03.

- **A tail the mixture does not have.**
  - RS58: running spikes with KDE identity below −5 nats are 0.53% of spikes and carry 35% of the difference.
  - SFA03: they are 0.25% of spikes and carry 64%.
  - The mixture's identity is never below −5 (0.1% quantile −3.0 on RS58, −2.6 on SFA03). The KDE's 0.1% quantile is
    −12.4 and −8.4.
  - Flooring both models at −5 nats keeps 82% (RS58) and 62% (SFA03) of the difference. RS58's gap is therefore
    mostly a bulk shift, and SFA03's mostly the tail.
- **Sparse mark neighbourhoods.** The difference is concentrated where the KDE has few effective training
  neighbours, or where the nearest one is far away.
  - Where the nearest neighbour is closest (quintile 1), the KDE is better on both sessions.
  - SFA03 neighbourhoods of 30–1000 effective neighbours also favour the KDE. That is where its finer mark resolution
    pays.
- **Positions and dimensions.**
  - Low-occupancy positions carry most of it. High-occupancy ones carry almost none.
  - Spikes whose mark energy sits in trailing PCs favour the mixture more. Mark-dimension rank correlations are
    weak: ρ 0.02–0.10 on RS58 and |ρ| < 0.05 on SFA03.
  - Spikes at high local rate (bursts and overlaps) favour the mixture more.
- **Shanks.**
  - RS58: sg11 (29%) and sg5 (24%) carry most of it, at +0.38 and +0.23 nats per spike, then sg8 (15%) and sg10 (9%).
    sg5, sg8 and sg11 are three of the four busiest shanks in the window; the fourth, sg6, carries 7%.
  - SFA03: sg3 carries 34% at +0.21 nats per spike, mostly through one burst (below). sg4, sg6 and sg12 add 12–15%
    each. sg2 favours the KDE.
- **Spot checks.**
  - RS58's most extreme spikes are a cluster of sg10 spikes within 10 ms at 32 cm/s. KDE identity is −45 to −57 and
    the mixture's −3; the KDE has 28–164 effective neighbours, so this is not only sparse marks.
  - Five of SFA03's eight most extreme spikes are one sg3 burst within 3 ms at 64 cm/s, 141–1450 µV, at a
    well-visited bin (28 s). Each has about one effective KDE neighbour. KDE identity is −48 to −81, the mixture's
    +0.7 to +1.7.
  - The KDE's largest leads are 5.6 (RS58) and 6.7 (SFA03) nats per spike: KDE identity +2 to +5, the mixture's
    −3 to −0.1. They also sit in sparse neighbourhoods (1–30 effective neighbours). Sparse marks are where the KDE
    is most often wrong, but they are also its largest wins: its upside there is about +5 nats, its downside −80.
  - Typical spikes (median difference) sit at thousands to 10⁵ effective neighbours, with both identities within
    0.15 nats of 0.

### b3. Inner-tuned KDE (development pair only)

Same extraction, with the inner-tuned KDE fits that the judging-v2 decodes use. Running, nats/s, mixture minus KDE:

| | RS58 benchmark (3.0 SD, 2 cm) | RS58 tuned (4.5 SD, 2 cm) | SFA03 benchmark (3.0 SD, 2 cm) | SFA03 tuned (3.0 SD, 3.5 cm) |
|---|---|---|---|---|
| KDE identity | −399 [−516, −273] | −54 [−112, −0.2] | +217 | +270 |
| **identity difference** | **+570** [264, 838] | **+225** [−12, 434] | **+93** [46, 139] | **+40** [2, 78] |
| count difference | +27 | +27 | +13 | +46 |
| identity difference, immobile | −201 | −313 | −37 | −35 |
| KDE identity < −5: share of spikes, share of difference | 0.53%, 35% | 0.12%, 18% | 0.25%, 64% | 0.10%, 68% |
| **judged, probe judge, identity while running** (judging v2, 3 folds) | +116.8 | +99.0 | +0.6 | +9.3 |
| judged, 6 cm KDE judge | +31.7 | +25.3 | −9.7 | −12.5 |

- **Tuning closes most of the gap at the tracked position, but little of the judged gap.**
  - RS58: tuning removes 61% of the tracked-position identity gap. It removes 15% of the probe judge's judged gap and
    20% of the 6 cm KDE judge's.
  - SFA03: tuning removes 57% of the tracked-position gap. The probe judge's judged difference grows (+0.6 → +9.3)
    and the 6 cm KDE judge's falls (−9.7 → −12.5).
- **What tuning fixes.** Wider marks on RS58 bring the KDE's running identity evidence for the true position from
  clearly negative to about zero. They also shrink its tail, but leave the mixture ahead in the same cells: sparse
  neighbourhoods, distant nearest neighbours, low occupancy, trailing PCs and high local rate. P4–P8 still hold.
- **The judged gap therefore depends on evidence at positions other than the true one.** A model can be right enough
  about the true position and still let a wrong position win. b1–b2 measure only the true position. This matches the
  earlier finding that correctness, not sharpness, carries the mixture's lead (mixture-vs-KDE stage 3). The direct
  measurement is part 2's first diagnostic (below).

## (c) Confirmation sessions: the frozen breakdown

The hypotheses, cuts and pass rules were written to `AGENT_REPORT.md` at 06:04 PST, before any confirmation output
existed. The run used the same code, span (first 120 s of fold 0), stored fits (K=64 seed 0, benchmark KDE) and
intervals. `scripts/predcheck.py` evaluates the rules mechanically.

| prediction (hypothesis) | rule | SC104 | IM-1871 | RS45 | IM-1994 | j16 |
|---|---|---|---|---|---|---|
| P1 mixture better identity while running (all) | interval above 0 | **+751** [516, 954] | **+269** [131, 452] | **+584** [429, 746] | **+1753** [1389, 2111] | **+311** [196, 449] |
| P2 tail share (H1) | KDE id < −5 carries ≥ 25% | 49% | 68% | 35% | 51% | 63% |
| P3 no mixture tail (H1) | mixture id < −5 in < 0.05% | 0.0004% | 0 | 0 | 0 | 0 |
| P4 sparse neighbourhoods (H2) | neff < 10 > 5× neff ≥ 1000, per spike | 3.16 vs 0.07 | 3.50 vs 0.04 | 3.03 vs 0.12 | 3.93 vs 0.10 | 7.73 vs 0.08 |
| P5 nearest-neighbour gradient (H2) | q5 > q1 and q1 ≤ 0 | pass | pass | pass | **fail** (q1 0.000, q5 1.06) | **fail** (q1 +0.011, q5 0.84) |
| P6 occupancy (H2) | low > high tertile | 0.30 > −0.01 | 0.28 > 0.07 | 0.31 > 0.02 | 0.44 > 0.16 | 0.41 > 0.05 |
| P7 trailing PCs (H3) | q5 > q1 | 0.21 > 0.12 | **fail** 0.12 < 0.29 | 0.27 > 0.10 | **fail** 0.33 < 0.35 | 0.36 > 0.27 |
| P8 local rate (H4) | q5 > q1 | 0.31 > 0.005 | 0.29 > 0.04 | 0.44 > −0.005 | 0.53 > 0.17 | 0.28 > 0.16 |
| P9 running-time effect (H5) | immobile < running | −167 < 751 | +91 < 269 | −203 < 584 | +545 < 1753 | +19 < 311 |
| P10 identity, not count (H6) | abs(count) < abs(identity) | 8 < 751 | 31 < 269 | 38 < 584 | 25 < 1753 | 21 < 311 |
| **passed** | | 10/10 | 9/10 | 10/10 | 8/10 | 9/10 |

Other measurements on the confirmation sessions (descriptive, no rule):

| | SC104 | IM-1871 | RS45 | IM-1994 | j16 |
|---|---|---|---|---|---|
| running (s), spikes/s | 46.5, 4793 | 67.0, 1859 | 49.3, 2982 | 76.6, 6018 | 37.1, 1307 |
| identity per running spike: difference, mixture, KDE | +0.157, +0.084, −0.072 | +0.145, +0.097, −0.048 | +0.196, +0.182, −0.014 | +0.291, +0.051, −0.240 | +0.238, +0.181, −0.058 |
| KDE id < −5: share of spikes | 0.71% | 0.97% | 0.67% | 1.40% | 1.03% |
| share kept with both floored at −5 | 72% | 60% | 81% | 72% | 56% |
| count difference while running | +8 [−27, 42] | −31 | −38 | −25 | −21 |
| identity difference while immobile | −167 [−275, −68] | +91 [−48, 254] | −203 [−287, −117] | +545 [212, 937] | +19 [−29, 84] |
| top shanks (share) | sg16 15%, sg8 13%, sg20 12% | sg18 27%, sg14 27%, sg10 26% | sg7 48%, sg10 19% | sg31 32%, sg11 28%, sg1 19% | sg11 27%, sg14 20% |

- **The core holds on every session:** mixture better on identity while running, a tail of the KDE that the mixture
  does not have, and a bulk deficit concentrated in sparse neighbourhoods, low occupancy and high local rate. That is
  P1–P4, P6, P8 and P10: 35 of 35.
- **Two refinements fail.**
  - P5's second clause: on IM-1994 and j16 the closest-neighbour quintile is neutral (0.000, +0.011) rather than
    KDE-favoured. The gradient itself holds.
  - P7, trailing PCs: it reverses on both IM sessions. Those are the two recordings that are not ~32-channel shanks
    or tetrodes (IM-1871 has a median of 10 channels per stream; IM-1994 has 48 channels with mean noise correlation
    0.13). Trailing-PC energy is therefore not a general marker of where the KDE fails.
- **"The KDE is better during immobility" held on the development pair, but not in general.** It also holds on SC104
  and RS45, the two other ~32-channel shank sessions. On IM-1994 the mixture is better during immobility too (+545),
  and IM-1871 and j16 are undecided. (P9 only asked for immobile < running, which passes everywhere.)
- **The count term reverses sign.** It is −21 to −38 nats/s on four confirmation sessions (KDE ahead) and +13 to +27
  on the development pair. It stays small against identity.
- **Spot checks.**
  - SC104's most extreme spikes are a multi-shank coincidence: sg7, sg19 and sg22 within 3 ms at a well-visited bin
    (194 s). It resembles SFA03's sg3 burst.
  - On the other sessions the extremes are single spikes at low-occupancy positions (0.1–4.5 s) with about 1–6
    effective KDE neighbours, often at high speed.
  - KDE identity for the worst spikes clusters at −80 to −83 nats on three sessions (SFA03, SC104, IM-1994). These
    spikes sit on or just above the package's background floor, but the floor is not a clip on identity (checked post hoc, see
    (d3)).
  - Typical spikes have thousands of neighbours and both identities near 0.

## (d) Part 2, item 1: evidence at the competing positions (H7)

**Summary.**
- **Remote claims follow the claiming model's evidence for remote positions.** On the development pair, in rows
  where only one decoder claims a remote position, that model's 100 ms window evidence puts more weight on remote
  bins than the other model's, in 8 of 8 cells. This includes SFA03's mixture-only remote claims, which part 1
  could not explain (a4).
- **Whether the KDE or the mixture lets remote bins compete more is session-dependent.** It does not follow the
  tracked-position deficit as predicted: the frozen check passed 13 of 21.
- **The robust confirmation-session result is per spike.** The KDE's single-spike evidence is closer to its best
  remote competitor than the mixture's on 7 of 7 sessions.
- **Over 100 ms windows the direction splits by recording.**
  - The KDE is less often beaten by a remote bin, and less often remote-dominated, on SFA03 and SC104.
  - It is more often remote-dominated on IM-1994 (+0.35) and, less clearly, on IM-1871, RS45 and RS58.

**Method.**
- `encbreak.py --margins` keeps, per spike and per model, two quantities over visited bins:
  - the rank of the tracked bin and its margin over the best other bin;
  - the margin over the best bin farther than 20 cm from the tracked position.
  - Both use the spike's log intensity `nl` and its identity part `nl − log Λ`.
- It also stores per-row sums of `nl` per electrode, so any electrode group's position evidence can be composed.
- `margbreak.py` sums each group's evidence `S(r, b) = Σ_spikes nl − dt Σ_e Λ_e(b)` over windows of 1, 10 and 50
  rows (2, 20 and 100 ms). It compares the window sum along the tracked trajectory with every bin. Per window:
  - **P(far wins):** some bin more than 20 cm from the window centre beats the trajectory.
  - **far mass:** the share of the window's flat-prior posterior on those bins.
  - **far-dominated:** far mass > 0.5.
- Running windows only (centre row > 4 cm/s, all rows observed and tracked); 10 s block intervals.
- The development decodes' decoder groups are the judging-v2 splits: on SFA03, 6 + 6 of 14 shanks.
- Checks: `nlx` matches part 1 exactly (RS58 e0, 1034 spikes). On single-spike rows the stored row sum equals the
  spike's `nl` to 2e-6.

### d1. The bridge, redone with competing-position evidence (development pair, post hoc)

Mean far mass of the 100 ms window evidence, decoder group of each split. The KDE column is the inner-tuned KDE that
produced the class labels.

| session, split | class (share of running rows) | mixture | inner-tuned KDE |
|---|---|---|---|
| RS58 AB | KDE remote only (20%) | 0.16 | **0.57** |
| | mixture remote only (5%) | **0.37** | 0.21 |
| | near (57%) | 0.07 | 0.12 |
| | both Local (9%) | 0.03 | 0.07 |
| RS58 BA | KDE remote only (11%) | 0.15 | **0.45** |
| | mixture remote only (9%) | **0.44** | 0.14 |
| SFA03 AB | KDE remote only (4%) | 0.36 | **0.48** |
| | mixture remote only (7%) | **0.34** | 0.13 |
| | near (61%) | 0.04 | 0.03 |
| | both Local (26%) | 0.10 | 0.08 |
| SFA03 BA | KDE remote only (5%) | 0.10 | **0.26** |
| | mixture remote only (10%) | **0.44** | 0.19 |

- **The claiming model's own evidence favours remote bins, in every cell.** The benchmark KDE's evidence gives the
  same 8 of 8. The HMM does not invent the remote claims; each model's 100 ms evidence already points there.
- **On SFA03 this is what a4 missed.** Where the mixture alone claims a remote position, its evidence for the true
  position is as good as the KDE's (a4), but its evidence for remote positions is higher (0.34–0.44 against
  0.13–0.19).
- **Session totals follow the judged sign on both sessions.** Far-dominated windows, all electrodes, 100 ms:
  - RS58: mixture 0.067, benchmark KDE 0.091, tuned KDE 0.113. Tuned minus mixture is +0.13 [0.07, 0.19] on the AB
    decoder group (which had 20% KDE-only remote rows) and +0.02 [−0.04, 0.09] on BA.
  - SFA03: mixture 0.054, both KDEs 0.017. The difference is −0.037 [−0.055, −0.017].
  - The judged gap has the same sign on both sessions: mixture ahead on RS58, not on SFA03. With two sessions this
    is a hypothesis, not a demonstration.
- **The KDE is sharper where it is right.** Its trajectory beats every far bin more often (benchmark KDE, P(far
  wins) RS58 0.35 against 0.47; SFA03 0.15 against 0.42). Its median far margin per spike is also closer to 0. Its remote-dominated
  windows are therefore fewer but more confident. The two measures (any far bin wins vs posterior mass) can disagree,
  as on RS58.

### d2. Confirmation sessions: the frozen H7 check

The predictions, with pass rules, were written to `AGENT_REPORT.md` at 12:36 PST, before any confirmation margins
output existed. They are based on the development pair only. The run used `run_marg_conf.sh` once, unchanged, and
`predcheck_h7.py`.

| prediction | rule | SC104 | IM-1871 | RS45 | IM-1994 | j16 |
|---|---|---|---|---|---|---|
| Q1 KDE sharper over 100 ms | P(far wins) KDE − mixture, interval below 0 | **pass** −0.27 [−0.32, −0.23] | fail −0.01 [−0.08, 0.05] | fail −0.03 [−0.06, 0.01] | **fail +0.21** [0.16, 0.25] | fail −0.00 [−0.08, 0.08] |
| Q2 KDE sharper per spike | median far margin per spike, KDE > mixture | pass −0.98 > −1.45 | pass −0.95 > −1.82 | pass −0.84 > −1.26 | pass −0.58 > −1.18 | pass −1.27 > −1.55 |
| Q3 far dominance follows the tracked-position deficit (KDE identity < 0 on all five, so KDE more far-dominated) | sign of far-dominated KDE − mixture, 100 ms | **fail −0.037** [−0.063, −0.014] | pass +0.051 [−0.005, 0.098] | pass +0.038 [−0.006, 0.087] | pass **+0.354** [0.293, 0.418] | pass +0.008 [−0.084, 0.126] |
| Q4 the same at 20 ms | as Q3 | fail −0.110 | pass +0.017 | pass +0.029 | pass +0.148 | fail −0.081 |
| **passed** | | 2/4 | 3/4 | 3/4 | 3/4 | 2/4 |

- **Q5 (dose-response):** Spearman over the 7 sessions of the part-1 identity difference per spike against the
  far-dominated difference is +0.46. The rule was ≥ +0.5: fail.
- **Total: 13 of 21.**
- **What held: per-spike sharpness (Q2, 5/5).** A single spike's evidence for the true position is closer to its
  best remote competitor under the KDE on every session. The KDE's narrow kernels make single spikes more decisive.
- **What did not hold: the session-level window measures.**
  - SC104 behaves like SFA03: the KDE is less remote-dominated, although its identity at the true position is
    negative (−0.072 per spike).
  - IM-1994 is the opposite extreme. The KDE is remote-dominated in 55% of 100 ms windows against 20% for the
    mixture, and is more often beaten by a remote bin (+0.21).
  - IM-1871, RS45 and j16 lean towards the KDE being more remote-dominated, but their intervals include 0.
  - The tracked-position deficit alone does not set the sign (Q3, Q5).
- **No recording property separates the sessions cleanly.**
  - The two sessions where the KDE is clearly better at excluding remote positions, SFA03 and SC104, are 32-channel
    shank sessions.
  - So are RS58 and RS45, which lean the other way.
  - The clearest opposite case, IM-1994, has the most channels (48), the lowest noise correlation (0.13), the
    highest spike rate and the largest tracked-position gap.
  - Which property matters is a question for part 3.
- **Halves (descriptive).**
  - IM-1994: both halves more KDE-dominated (+0.17, +0.34).
  - SC104: both halves less (−0.05, −0.07).
  - RS45: one half +0.09 [0.03, 0.16], the other +0.00.

### d3. The −80 to −83 nats KDE identities: the background floor, not a clip on identity (post hoc)

The package snapshot of the KDE fits is `/cumulus/edeno/lowocc/pr271/wfprobe/pkg/src` (commit cbbca2c7; line
numbers are from that snapshot).
- `likelihoods/common/numerics.py:7` `EPS = 1e-15`; `:10` `LOG_EPS = np.log(EPS)`; `:13`
  `RATE_REFERENCE_SECONDS = 0.002`; `:16` `LOG_RATE_EPS_HZ`; `:19` `RATE_EPS_HZ` (5e-13 Hz).
- The KDE predict passes `log_background_floor=LOG_EPS` (`likelihoods/clusterless_kde.py:2340`, in its per-2-ms
  units). The mixture, GMM and mark GLM pass `LOG_RATE_EPS_HZ` (e.g. `clusterless_probe_mixture.py:4181`). Both
  give the same floor in Hz.
- `background_log_intensity` (`likelihoods/mark_reference.py:263`) returns `log_rate + reference.log_density(marks)`.
- Each spike's term is `jnp.logaddexp(log_joint, log_background[:, None])` (`clusterless_kde.py:651`, in
  `_supported_spike_terms`).

Measured (`scripts/floorcheck.py`, `floorshare.py` → `out/enc/floorcheck.txt`):
- **The worst spikes are on or just above the floor.** Take the six worst KDE spikes of each of five sessions. The
  KDE's log intensity at the tracked bin minus `log q(m)` equals `log(5e-13 Hz)` = −28.32 (±0.05) in 25 of 30. The
  other five are 2–6 nats above it, including SFA03's two −80.8 spikes. None is below it.
- **The floor does not set the identity value.** Identity is then `log(5e-13) − log Λ(x*) − [ref − log q(m)] +
  log ΣπΛ`, so its value depends on how typical the mark is elsewhere (`ref − log q(m)` from +19 to +59 nats). The
  −80 to −83 cluster is four spikes whose marks are typical elsewhere (SC104 and IM-1994 on the floor, SFA03's two
  just above it), not a constant clip.
- **Few spikes sit on the floor.** On the KDE, 0.006–0.054% of running spikes do, carrying 1–12% of the identity
  difference (12% SFA03, 10% j16, ≤ 4% elsewhere).
- **The rest of the tail is real density.** The KDE identity < −5 tail is 0.25–1.4% of spikes, almost all above the
  floor.
- **The mixture is on the floor only for marks atypical everywhere**, where it is also on the floor at the
  competing bins. Identity is then ≈ 0, which is why the mixture has no tail.
- **So the floor is a numerical minimum-density guard (β = 5e-13 Hz × q(m)), not a modelled background.** It caps
  the KDE's per-spike downside only near −80 nats. Part-2 item 4 (a defensive background of realistic size) is the
  modelled version.

### d4. What this changes for part 2

1. **Score candidate settings on competing-position evidence, not on tracked-position identity.**
   - The tracked-position gap is a poor guide: tuning closed 60% of it and little of the judged gap (b3).
   - The windowed far-dominance measure tracked the judged sign on both development sessions.
   - But it rests on two sessions, and the confirmation sessions show its direction is recording-dependent.
   - New first step, before the adaptive-bandwidth GPU work: run judging-v2-style decodes on SC104 and IM-1994,
     the two confirmation extremes (GPU; needs approval). They test whether far dominance predicts the judged
     sign beyond the development pair. If it does, it becomes a cheap CPU screen for items 2–5.
2. **Adaptive mark bandwidth (item 2) stays, with a sharper target.** The KDE's per-spike decisiveness (Q2) is an
   asset; its failure is a minority of windows where the evidence is confidently remote (IM-1994, RS58's AB group).
   The setting should widen kernels only in thin neighbourhoods and keep them narrow elsewhere.
3. **The defensive background (item 4) moves up.** The present floor (5e-13 Hz) does nothing in practice (d3). A
   realistic β·q(m) bounds exactly the confident-remote spikes, and it is one parameter. It can be screened on CPU
   with the stored row sums: add `log(1 + β q / λ)` per spike before composing windows. That requires the per-spike
   `nl` rows, which are not stored; storing them for the development pair is about 0.7 GB per model.
4. Items 3 (training subsample) and 5 (mark dimension) are unchanged.

## Generalization: which recording properties go with the gap

Per running spike, first 120 s of fold 0 (properties from `out/recprops.json` and the fits):

| session | role | channels per stream | noise SD (µV) | mean noise correlation | 60 µV rate per stream (Hz) | mean training s per visited bin | identity difference per spike | KDE identity per spike |
|---|---|---|---|---|---|---|---|---|
| SFA03 | dev | 32 | 11.6 | 0.62 | 106 | 6.25 | +0.042 | +0.099 |
| IM-1871 | conf | 10 | 14.1 | 0.64 | 46 | 2.64 | +0.145 | −0.048 |
| RS58 | dev | 31 | 11.1 | 0.54 | 232 | 1.89 | +0.150 | −0.105 |
| SC104 | conf | 32 | 10.1 | 0.47 | 153 | 4.99 | +0.157 | −0.072 |
| RS45 | conf | 32 | 9.6 | 0.48 | 124 | 2.58 | +0.196 | −0.014 |
| j16 | conf | 4 | 9.6 | 0.64 | 37 | 1.55 | +0.238 | −0.058 |
| IM-1994 | conf | 48 | 13.8 | 0.13 | 488 | 1.59 | +0.291 | −0.240 |

Spearman ρ of the per-spike difference against each property (n = 7, descriptive, no test):

| property | ρ |
|---|---|
| channels per stream | +0.22 |
| noise SD | −0.36 |
| mean noise correlation | −0.54 |
| top-eigenvector share | −0.39 |
| spike rate per stream | +0.29 |
| arena extent | +0.07 |
| mean training s per visited bin (post hoc) | **−0.79** |
| median training s per visited bin (post hoc) | −0.61 |

Each candidate cause, and whether it appears beyond the development pair:

| candidate cause (hypothesis) | beyond RS58/SFA03? | recording property that would predict differences |
|---|---|---|
| KDE tail at the true position (H1) | yes, all 5 | data per position. Amplitude and multi-shank events add extremes (SFA03, SC104). |
| bulk deficit in sparse mark neighbourhoods (H2) | yes, all 5 | training data per position (ρ −0.79, post hoc). More spikes per stream also mean more marks in each neighbourhood, but raw rate alone does not predict (ρ +0.29). |
| low-occupancy positions (H2) | yes, all 5 | arena coverage and session length: SFA03's high-occupancy tertile starts at 16.6 s per bin, j16's at 0.74 s |
| trailing PCs (H3) | yes on 32-channel shanks and tetrodes, reversed on both IM sessions | channels per stream and noise correlation (ρ −0.54): it reverses where channels are few (IM-1871) or nearly independent (IM-1994) |
| bursts and overlaps (H4) | yes, all 5 | firing rate and density per channel; IM-1994 (488 Hz per stream) has the largest local-rate effect (q5 0.53 nats per spike) |
| KDE better during immobility (H5) | only on the ~32-channel shank sessions | unknown. It splits by probe type here: SC104 and RS45 like the dev pair; the IM sessions and j16 not. |
| judged gap via remote claims (a1) | not tested (no judging-v2 decodes) | the size of the deficit at the true position. The stored full-held-span KDE Local information while running is negative on RS58 (−105 nats/s), IM-1871 (−62) and IM-1994 (−1086), and positive on SFA03, SC104, RS45 and j16. The first three are where RS58-like remote claims would be predicted. |

The dimension of the mark space (1-D vs 2-D environment) cannot be separated here: every session was decoded in 2-D.

## Hypotheses and part-2 tests, in priority order

1. **H7 (new): the judged gap is decided by evidence at the competing positions.** Done as part-2 item 1; see (d)
   for results and the revised order. The tuned KDE closes most of the
   true-position gap but little of the judged gap (b3), and SFA03's mixture remote claims happen with good
   true-position evidence (a4).
   - Test: extend `encbreak.py` to keep, per spike, the identity at the decoded non-local MAP and the rank of the true
     bin among all bins. It already computes the full per-bin row; it does not store it. Then repeat the bridge (a4)
     for the evidence margin (true bin minus best wrong bin) by class.
   - CPU, about as costly as (b).
2. **H2: the KDE's mark bandwidth is too narrow where neighbourhoods are thin and fine where they are dense.** The
   difference is largest at few effective neighbours and large nearest-neighbour distances. On SFA03 it reverses for
   30–1000 neighbours, and a global widening (RS58 tuned, 4.5 noise SD) shrinks but does not remove it.
   - Test: an adaptive KDE whose per-training-mark bandwidth grows with the distance to its k-th neighbour, in noise-SD
     units. Score it on the judged scores, RS58 + SFA03, then the confirmation sessions.
   - GPU decodes needed.
3. **H8 (post hoc): the gap shrinks with training data per position.**
   - Test: refit the KDE and the mixture on SFA03 with training cut to RS58's seconds per visited bin, and rerun (b).
     If the gap grows to RS58's size, data per position is causal; if not, something about SFA03 itself is.
   - GPU fits (K=64 EM).
4. **H1: an unbounded KDE downside.** A defensive mixture `(1 − ε) p_KDE(m | x) + ε p̄(m)` can be evaluated exactly
   from the stored identities.
   - At the tracked position, ε 0.05 removes 31% of RS58's difference (+570 → +391) and 50% of SFA03's (+93 → +47).
     It also helps the mixture slightly.
   - Its effect on remote claims needs decodes. It is cheap to add (one parameter), so test it alongside 2.
5. **H3: mark dimension.** Per-shank PCA-8 closed RS58's judged gap by +81 earlier and cost SFA03 −19.5 (stage 3).
   Here the trailing-PC effect is recording-dependent.
   - Test only with a held-out choice of dimension per recording, not one global setting.
6. **H4 and the SFA03/SC104 bursts.** The extreme spikes include multi-shank coincidences at well-visited positions.
   - Test: check whether those events are artefacts or real (waveforms across shanks).
   - Under the artefact-robustness rule, this belongs in the model, not in dropping spikes.

## Caveats

- (b) and (c) cover the first 120 s of fold 0 only: 35–77 s of running per session, one mixture seed and one fold.
  Intervals are 10 s blocks within that span (no seed or fold term). The direction agrees with the stored
  full-held-span Local-information diagnostics, but the sizes differ.
- (b) is evaluated at the tracked position, which is a diagnostic, not the criterion. The judged held-out-shank scores
  are the criterion, and exist only for RS58 and SFA03.
- a1's class split was chosen after looking at a finer table (exploratory). a4 uses the first 120 s of fold 0 only.
- Occupancy in (b) and (c) is the fit's training seconds in the tracked 3 cm bin. In (a) it is the cache's tracking
  outside the scored span. The tertile edges differ accordingly.
- Effective neighbours and nearest-neighbour distances use the KDE fit's own mark kernel, in whitened noise-SD units.
- Post hoc results are marked: H8 and the training-occupancy ρ, a4, and the tuned-KDE run (b3, development pair
  only).

## Files

Server, `priors/gap_decomp/`:
- `scripts/`: scorebreak, showbreak, compact_a, rowcheck, stategroups (a); encbreak, enccombine, showenc, tails,
  predcheck (b, c); bridge (a4); recprops.
- `out/scorebreak/`: (a) jsons and row files, `compact_kdet.txt`, `stategroups.json`, `bridge_kdet*.txt`.
- `out/enc/dev/`: RS58 and SFA03 (benchmark and `_kdet` tuned), with tails and predcheck.
- `out/enc/conf/`: the five confirmation sessions, `predcheck_conf.txt`.
- `out/enc/session_level.txt`, `out/recprops.json`.
- Runners `run_dev.sh`, `run_kdet.sh`, `run_conf.sh`; `AGENT_REPORT.md`.

Not run, with the reason:
- Jacob 0618: cache, but no stored fits.
- Toby 0319 07_r4: caches, no stored fits.
- L14 0604: no cache.
- Running them needs GPU fits.
