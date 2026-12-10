# Why the probe mixture beats the KDE (2026-12-10)

Everything is complete on disk, so nothing needed relaunching. Stage 1, the stage 1 amendment (identity-only class swaps), stage 2 and stage 2b all finished, and their tables were regenerated after the last runs. I rebuilt the figures this morning to fix overlapping titles and legends. Nothing of this study is running, and no `mixture_vs_kde` tmux session exists.

**Answer in brief.** The mixture's lead is in how it scores which unit a spike came from, not in its ground rate. It comes from spikes in sparse mark regions, owned by spatially selective, spread-out components, recorded in low- and middle-occupancy bins. The mixture wins by being correct, not by being sharp. None of the four ingredients I tested explains most of the gap; about 80% is unexplained by any single swap.

**1. What part of the model carries the gap (hybrid decoders, deciding scores)**

RS58, pooled over folds 0, 2 and 4:
- Gap (K64 − KDE): ID +117 [+108, +127], RA +63 [+57, +68] nats/s. Seed-refit churn is −1.1 / −0.4.
- The identity part alone gives +105 ID / +53 RA, which is 89% / 84% of the gap.
- Swapping in K64's ground intensity hurts: −36 ID / −14 RA.

Other sessions (identity part / gap, ID then RA):

| Session | Identity part | Gap |
|---|---|---|
| SC104 | +14 / +21 | +15 / +20 |
| IM-1871 | +28 / +21 | +28 / +21 |
| RS45 | +39 / +16 | +41 / +16 |
| IM-1994 | +122 / +93 | +122 / +97 |
| SFA03 (3 folds) | −2.5 / −1.2 | +1.0 / −0.2 (a tie) |

**2. Where in mark space (identity-only class swaps, RS58 fold 0, forward and reverse)**
- **Density:** the sparsest quintile gives +72 forward and +32 reverse. That is 51% of the identity part from 20% of spikes (×2.0 enriched on ID, ×2.6 on RA). The densest quintile is slightly negative (−7 / −2).
- **Owning component:**
  - Selective owners carry +104 / +100, essentially all of it. Broad owners carry +2 / −1.
  - Diffuse owners give +96 and tight owners −0.4 (forward only).
- **Occupancy (forward only):** the low tertile gives +67 (×1.4), the middle +44, the high −4.
- **Far marks:** spikes beyond the 90% Mahalanobis quantile carry 3% of the gain. They gain a lot per spike but are only 0.6% of spikes, so the background term for far marks is not the story.
- **Amplitude:** roughly proportional to spike count: 60–80 µV 47%, 80–150 µV 36%, 150–400 µV 14% (×1.4), ≥400 µV 1%.
- **The swaps are not additive.** Forward sums are about 186 against an identity part of about 102; reverse sums are about 25. One class swapped alone gains a lot, but the classes overlap in effect.
- **Other sessions (forward only)** show the same pattern. The sparse quintile is enriched ×2.7 to ×13 in RS58, SC104, IM-1871 and RS45; in IM-1994 the third and fourth quintiles lead (×2.5). The dense quintile is near zero or negative everywhere.
- **Not done:** per-shank swaps can't be scored, because each shank sits in only one decoder group. Per spike, RS58 electrodes 10 and 5 carry the most (+235 and +218 nats per running second).

**3. Sharpness or correctness: correctness**
- Per spike (running spikes), the verdict is correctness on every session and fold except IM-1871. IM-1871's full term gets a sharpness verdict, but its identity-only term is also correctness.
- RS58 fold 0: Δinfo +1,068 per running second. Sharpness is −1,877 and correctness +2,945.
  - K64's maps are broader: 1,452 vs 831 cm².
  - They are better calibrated: the truth's HPD level is 0.60 vs the KDE's 0.67, and the KDE is overconfident.
- The tail matters. Spikes with fewer than 30 effective KDE neighbours are 5.6% of spikes and carry about 32% of the per-spike gain. The top 5% of spikes carry 53%.
- Spot checks: the largest single gaps (+48 to +83 nats) are spikes with one or two training neighbours. The KDE then puts the animal about 30 cm away, at that neighbour's position.

**4. Which ingredient explains the gap (stage 2, RS58 fold 0)**

Here the gap is ID +117 and RA +48.5, and churn is −0.8 / +0.5.

| Ingredient | Effect, ID / RA (nats/s) | Fraction of gap | Verdict (pre-stated rule) |
|---|---|---|---|
| Full covariance vs. noise plus one direction per unit (`covariance_rank=1`) | +9.6 [5.3, 13.9] / +7.6 [5.0, 10.2] | 8% / 16% | explains part |
| Rate-map smoothness prior | +8.2 [5.5, 11.0] / +2.2 [0.04, 4.3] | 7% / 4% | small part; RA barely passes |
| Smoothing the KDE's position kernel to 4 cm | −8 / −22 | none | KDE gets worse |
| Smoothing the KDE's position kernel to 8 cm | +4 (n.s.) / −30 | none | KDE gets worse |
| More components: K128 / K256 (stored fits) | gap widens by 2.7 / 3.3 and 4.9 / 3.2 | (context) | — |

- No ingredient "explains most". About 80% of the gap is not explained by any single swap.
- That leaves the mixture structure itself: each spike's position estimate pools over its whole unit-shaped component rather than over a few local neighbours. This fits the stage 1 results but was not isolated as an arm.
- The package refuses `covariance_rank=0`, so noise-only covariances could not be fitted. I amended RULE.md with a timestamp to use rank 1 before anything was scored.
- Stage 2 used 10,008 GPU-seconds, about 2.8 of the 6 hours allowed.

**5. What differs on SFA03**
- Fold 0 gap: ID −4.0, RA −6.4, so the KDE is ahead. Pooled over 3 folds it is a tie.
- Per spike the mixture still gains (+226 per running second on fold 0), but this does not reach the deciding scores.
- 63% of SFA03's running spikes are owned by broad (hash-like) components, against 23% on RS58.
- Fold-0 identity swaps favour the KDE on broad-owner spikes (−9.4, 76% of the identity part) and on 60–80 µV spikes (−8.2).
- The sparse-region gain seen on other sessions is small here.
- SFA03's largest per-spike gaps are huge, isolated spikes on electrode index 3 (−140 to −1,450 µV, far from any training spike). They barely move the deciding scores (≥400 µV: −0.2).
- Every stage 2 ingredient moved SFA03 the same way as RS58 or not at all:
  - KDE smoothing hurt the KDE: −13 / −8 at 4 cm, −25 / −17 at 8 cm.
  - The prior helped K64 on ID (+7.3, RA +0.2).
  - Rank 1 was not significant (+5.2 [−1.0, 14.3]).
  - K128 vs the KDE: −0.6 / −3.3.

**6. Changes and incidents you should know about**
- **The 15:33 kill on breeze was very likely my mistake.** A `pkill -f` pattern I ran contained `||`, which matched every process I own, including the user's systemd manager and tmux. I told you at the time.
- **Stage 1 amendment (in RULE.md, timestamped).** The pre-registered whole-term class swaps put K64's spike rates next to the KDE's expected-count term. On RS58 the spike-only swap is −772 ID / −1,506 RA, with an interaction of +903 / +1,573, so those rows measure the ground-rate mismatch. They stay in the tables, labelled as such, and I drew no conclusions from them. I added identity-only class swaps before running any of them.
- **Per-spike bins.** Spikes just over 1 ms apart created gap bins of about 1e-14 s, which the package refused; IM-1871 and IM-1994 first failed on this. Gaps under 1e-7 s are now closed. Earlier I had wrongly blamed same-time spikes; that change is still in but harmless.
- **SFA03 K64 rebuild gate.** It failed at first through float32 cancellation on wide bins. I narrowed the per-spike bins to at most 1 ms; the gate now passes at 8.6e-5. The tolerance was not changed.
- **Peak amplitude** is negative-going; the amplitude classes use |peak|.
- **All gates pass:** rebuild ≤ 2.2e-4 nats per row, and the hybrid K and P arms reproduce the stored rows to within 0.0001 nats/s.
- No spikes were merged or dropped. There were no package changes, pushes or Spyglass writes.
- Covariates (speed, theta) are deferred, as briefed.

All files are on breeze.

Figures, in `/cumulus/edeno/lowocc/benchmark/priors/mixture_vs_kde/out/figs/`:
- `fig1_attribution.png` — identity-only class swaps, RS58 and SFA03 fold 0
- `fig2_density_amp.png` — per-spike gain by neighbour density and amplitude, all 6 sessions
- `fig3_markspace.png` — mark-space views of the top 3 electrodes per session, coloured by per-spike Δ
- `fig4_sharp_correct.png` — sharpness vs correctness by class

Results and scripts, in `/cumulus/edeno/lowocc/benchmark/priors/mixture_vs_kde/`:
- `out/RESULTS_DRAFT.md` and `out/results.json` — stage 1
- `out/RESULTS2_DRAFT.md` and `out/results2.json` — stage 2
- `out/hyb/` (hybrid rows), `out/desc/` (per-spike stats), `out/dec/` (stage 2 decodes), `runs2/` (stage 2 fits)
- `RULE.md` with `RULE.sha256` (stage 1, stage 2, and the two timestamped amendments), `STATUS.md`, `logs/run_all.log`
- Scripts: `scripts/{terms,hybrid,describe,tables,tables2,figs,spotcheck}.py` and `scripts/run_{all,stage2,stage2b,extra,ident}.sh`
