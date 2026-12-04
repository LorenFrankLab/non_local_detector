# farfield-background

Agent report recovered from the session transcript (agent `a83ddff0a1550a44d`). Working folder: `/cumulus/edeno/lowocc/benchmark/priors/farfield_background/`. 1 message(s), 2026-12-03 17:35 to 2026-12-03 17:35 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-03 17:35 UTC)**

## Prior 7, far-field ("hash") background: not promising

Above threshold, the near-threshold spikes behave like many small place-tuned units, and the probe mixture already models them that way. Turning them into a background density discards real held-out information. Generic rate-map shrinkage gets the same calibration more cheaply. The hash that really acts as background is below threshold, as state-dependent noise (noise_state agent's result).

REPORT.md was not written: the harness blocks subagents from writing .md report files, so the full report is here. Everything else is in `/cumulus/edeno/lowocc/benchmark/priors/farfield_background/`. Work ran in tmux `prior_farfield`, CPU only on zephyr cores 84–87, under nice 19 / ionice idle, with no package edits.

**The current background term.** q(m) is a fixed Student-t (df 3) over the training marks (`likelihoods/mark_reference.py`). β is not fitted at all: it is the constant `RATE_EPS_HZ` = 1e-15 / 0.002 s = 5e-13 Hz (`common/numerics.py`). So "β collapses to 5e-13" is by construction. q only matters as a heavy-tail sink for marks far from every component.

### Test 1: what the near-threshold population is
`t1_characterize.py`; fold-0 `thr60_amp_probe` fits; "hash components" have mean peak below 100 µV.

| | RS58 | SFA03 | j16 |
|---|---|---|---|
| held-out spikes that are 60 µV-only | 68% | 82% | 79% |
| hash components per shank (median) | 43 of 64 | 46 of 64 | 9 |
| summed weight of hash components | 0.72 | 0.89 | 0.80 |
| 60-only spikes assigned to hash components | 96% | 98% | 97% |
| share of per-spike Local evidence (vs frozen flat) from 60-only spikes | 60% | 74% | 55% |
| mean Local evidence per spike, 60-only vs thr100 (nats) | 0.19 vs 0.33 | 0.22 vs 0.31 | 0.27 vs 0.35 |
| held-out population place info, 60-only vs thr100 (bits/spike) | 0.035 vs 0.036 | 0.018 vs 0.076 | 0.128 vs 0.123 |
| footprint SD, 60-only vs control (µm) | 106 vs 56 | 119 vs 99 | n/a (tetrodes) |

- **Not noise crossings.** Noise SD is 11–13 µV, so 60 µV is about 5σ. That predicts well under 1 Hz of false crossings per shank, against about 170 Hz of 60-only spikes.
- **Spatially broader than small copies of the large units.** The control is thr100 waveforms rescaled to the same amplitudes plus measured noise. That fits far-field sources.
- **Place-modulated as a population**, so a position-free background is the wrong description.
- **Hash components carry about half the component information.** Their Skaggs information is about 0.75 bits/spike vs about 1.5 for unit components.

### Test 2: mark-only background next to the frozen components
`t2_markonly.py`; 4 shanks per dataset; π and the background fitted by EM on 30k training spikes, scored on 30k held-out spikes.

- **Fitted alongside the components, the background gets no weight.** π ≤ 0.0009 on the probes and ≤ 0.003 on j16 (β ≤ 0.4 Hz, against 100–300 Hz per shank). Held-out gain is within ±0.005 nats/spike on 10 of 12 shanks at 60 µV.
- **The two exceptions are outliers, not hash.** RS58 e0 (+0.07 nats/spike) and SFA03 e9 (+0.10) gain from rare large thr100 outliers (RS58 e0: +0.34 per thr100 spike, +0.003 per 60-only spike). That is locality's artifact population.
- **A free full-covariance Gaussian overfits:** negative held-out gain.
- **One broad density cannot replace the hash components.** Swapping all of them for one smooth Gaussian costs 1.5–8.7 nats/spike on the probes and 1.0–2.4 on j16; a full-covariance Gaussian costs 0.4–3.8.

### Test 3: post-hoc re-decode of the full held-out fold 0
`t3*_decode.py`, using `checks/scripts/decodelib.py`, on `thr60_amp_probe_l10` fits. Only rate maps change and each component keeps its training mean rate, so the frozen flat is identical. The CPU `orig` reproduces the pilot JSON exactly (RS58 650.9 info / 262.7 Local / 0.633 coverage).

Variants:
- **hashflat:** hash components get a flat rate. This is β·q with q = the hash mixture and a flat β.
- **hashpool:** hash components share one position-modulated rate Λ(x), i.e. a background with β(x).
- **shrink τ:** every log rate map pulled toward its own mean by factor τ.
- **Controls:** unit components flattened; random equal-weight component sets flattened or pooled (they lose more information and give larger errors than the hash sets).

Each cell is info vs flat (nats/s) / 95% HPD coverage while running / median MAP error (cm) / Local score (nats/s).

| variant | RS58 | SFA03 | j16 |
|---|---|---|---|
| orig | 651 / .633 / 5.9 / 263 | 455 / .619 / 8.0 / 232 | 256 / .813 / 8.8 / 196 |
| hashflat | 229 / .785 / 6.8 / 129 | 151 / .857 / 8.3 / 102 | 112 / .851 / 14.8 / 94 |
| thr100 model, same span | 228 / .776 / 7.0 / 119 | 128 / .880 / 8.1 / 91 | 107 / .854 / 15.7 / 91 |
| hashpool | 427 / .707 / 6.5 / 178 | 255 / .738 / 8.8 / 134 | 188 / .822 / 11.8 / 144 |
| shrink 0.5 | 435 / .759 / 6.0 / 284 | 288 / .723 / 8.4 / 187 | 167 / .878 / 10.7 / 155 |
| shrink 0.7 | 554 / .697 / 5.75 / 308 | 376 / .668 / 8.2 / 224 | 214 / .844 / 9.3 / 186 |

- **A flat background turns the 60 µV model into the 100 µV model** on all three datasets. It recovers coverage only by discarding 65–75% of the 60 µV information gain.
- **A position-modulated background does no better than generic shrinkage.**
  - On RS58, shrink 0.5 has about the same info as hashpool and better coverage, error and Local.
  - On SFA03, shrink 0.5 is better on info, error and Local; coverage is about the same.
  - On j16, shrink 0.7 beats hashpool on every column.
- **Non-local check.** hashflat lowers P(non-local) while running (RS58 0.69 → 0.44, SFA03 0.68 → 0.41) and while still (RS58 0.48 → 0.36), to the thr100 model's level. Still-period population events stay at 0.96–0.99. It discounts non-local evidence carried by hash spikes exactly as dropping those spikes would.
- **Coverage caveat.** Coverage at the tracked position while running is biased by theta-sweep offsets, and more spikes sharpen the posterior. The held-out info and Local scores are unbiased, and every variant that removes the hash scores lower on them.

### What the full version would look like, and why I wouldn't build it
λ(x, m) = Σ_k λ_k(x) g_k(m) + β(x)·q_bg(m), with q_bg a truncated, spatially smooth far-field density (a continuum of templates over source depth plus Σ_noise) and β(x) a smooth GLM map. Both would be fitted inside the joint EM. The code change replaces the fixed `RATE_EPS_HZ` background with a fitted per-electrode term in `clusterless_probe_mixture.py` (E-step around lines 1417–1460, predict around 3480). Cost is about one extra component per electrode. Tests 2 and 3 already bound its value: a broad q_bg cannot replace the hash components, gets no weight beside them, and a pooled β(x) is no better than shrinkage.

noise_state's RS58 table points elsewhere: spike-free noise variance is +11–27% while running and −4 to −11% when quiet, tracks the 60 µV MUA rate (Spearman 0.79), and about 40% of the excess is common-mode. If background belongs in the model, it is a state- or MUA-rate-dependent noise covariance in the mark kernels.

### Next decisive tests
- **Settles the far-field idea itself:** refit `probe_l10` at 60 µV with β·q_bg inside EM (flat and smooth β(x)) on RS58 folds 0/2/4, scored against shrink 0.5–0.7. Cost: 3 GPU fits of about 20 min plus about half a day prototyping the M-step on a branch. I expect π → 0 again.
- **Cheaper, and where the evidence points:** re-whiten each spike with a speed- or MUA-dependent noise covariance on the existing fits and re-decode on CPU, about 2 h.

### Not done
- Joint uniformity tests were not rerun, since with π ≈ 0 the mark model is unchanged.
- I did not cross-check the high-background-share outliers against locality's `pfar`/`pco` artifact labels.
- The SFA03 probe (non-l10) 120 s span was not redone after I found that output names collided across datasets. Those files are now prefixed with the dataset name.

### Coordination
- **locality:** agreed split — I take near-threshold neural hash, they take artifacts. I gave them the t2 outlier result.
- **checks:** I used their `decodelib.py` for the re-decodes.
- **noise_state:** I sent my findings and received their RS58 per-shank noise table, which I cite above.

### Files
In `/cumulus/edeno/lowocc/benchmark/priors/farfield_background/`:
- **Test 1:** `t1_characterize.py` → `t1_{rs58,sfa03,j16}_thr60_amp.json` and `_percomp.npz`; summary via `summarize_t1.py`. `t1_bank/` is the first run, with a noise-bank footprint control; same conclusions.
- **Test 2:** `t2_markonly.py` → `t2_*.json`; summary via `summarize_t2.py`.
- **Test 3:** `t3/*.json|npz`; table via `summarize_t3.py`.
  - Scripts: `t3_decode.py`, `t3b_decode.py` (adds shrink), `t3c_decode.py` (exact pooled bin maps), `t3d_decode.py` (pooled Local fit constrained at bin centres; used for SFA03/j16 hashpool).
  - `t3_oldpool/` holds superseded pooled runs, whose maps extrapolated to inf rates at unvisited bins.
- **Figures:** `figs/components_peak_vs_weight.png`, `figs/decode_info_vs_coverage.png`.
- **Local copies of the scripts:** `/private/tmp/claude-501/-Users-edeno-Documents-GitHub-non-local-detector/165b6f86-7563-488d-8b22-654ceef745b7/scratchpad/farfield/`.
