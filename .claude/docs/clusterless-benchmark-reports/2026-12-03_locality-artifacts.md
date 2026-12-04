# locality-artifacts

Agent report recovered from the session transcript (agent `a14ebf8543e87b775`). Working folder: `/cumulus/edeno/lowocc/benchmark/priors/locality/`. 2 message(s), 2026-12-03 15:47 to 2026-12-03 17:36 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 2 (2026-12-03 15:47 UTC)**

## Prior 5 (locality): can spatial extent tell artifacts from spikes?

**Verdict: promising, but not as a per-spike locality filter. The real damage is in the fit: on SFA03 the probe mixture has learned head-motion artifacts as place-tuned components.** Full write-up with tables and figures: `/cumulus/edeno/lowocc/benchmark/priors/locality/REPORT.md`; figures are in `figs/` in the same directory. All runs were on zephyr: CPU only, no refits, nice 19, ≤ 4 cores (60–63). The tmux session is `prior_locality`; it is idle and all jobs have finished.

### What I built
1. **A locality score for every spike** of `cache_thr100` (RS58 and SFA03 CA1). It has four parts:
   - **breadth** (`pfar`): the share of noise-corrected energy more than 200 µm from the peak contact, ranked within shank and amplitude decile;
   - **cross-shank coincidence** (`pco`): the share of other shanks with a detection within ±0.5 ms;
   - **common-mode far-field z** (`zcm`), computed with the measured noise covariance; the far-field χ² is calibrated (median 1.03–1.21 per degree of freedom);
   - the **remaining far energy** (`qres`).

   I scored it against four independent labels: the GOF classes, the raw cross-shank signal, the SFA03 accelerometer, and still-period ripples (from the LFP the checks agent extracted).
2. **Synthetic artifacts, then re-decode.** I injected artifact bursts at 0.5 per second into the held-out span: synthetic broad cross-shank (K1), real broad marks (K2), and single-shank (K3). I re-decoded with the saved `thr100_amp_probe_f0` fits, using the checks agent's `decodelib`; the clean decode reproduces 215.42 exactly. Each run was repeated with spike-dropping rules, against random-drop controls.
3. **Safety on real data.** The same rules on the clean span. I also made the artifact-like components position-free, and dropped all spikes in ±10 ms windows around artifacts, each against matched random controls.

### Key numbers
**Test 1: the scores**
- **Class (b) vs reference:** AUC 0.65–0.83 for breadth and `qres`; 0.75–0.92 for (b) spikes with a raw cross-shank signal.
- **Class (a) is flagged too** (AUC 0.6–0.78), so none of these scores is clean.
- **Ripple confound:** breadth flags 3.6–11× more spikes in still ripples than at other still times, because overlapping spikes look broad.
- **Common-mode on SFA03 is the artifact-specific score.** Of the top 0.1% of spikes, 79% fall within ±20 ms of a jerk event (base rate 3.7%), and the flag is not enriched in ripples. On RS58 it detects nothing artifact-like (there is no accelerometer to check against) and flags ripples 6×.

**SFA03 component audit and re-decodes (300 s span)**
- **12 of 893 components are artifact-like.** 75–100% of their spikes fall near a jerk event, they have 2.8–5.9 bits/spike (median component 0.93), and peak rates reach 717 Hz.
  - Making them position-free costs **−14.9 info (11% of 133.6)** and −3.0 Local. Twelve random matched components cost −0.9 and −1.4 info.
  - Dropping the common-mode-flagged spikes costs −13.1 info; dropping as many random spikes costs −4.3.
  - So part of SFA03's benchmark score is artifact-based position prediction, not neural.
- **At artifact-component spikes the decoder is non-local** (P(non-local) 0.99, remote 67%), against 0.46 and 10% at other spike times. Remote here means the most likely non-local position is more than 25 cm from the animal.

| Fix tried at those moments | P(non-local) | Remote | Info cost |
|---|---|---|---|
| None (clean decode) | 0.99 | 67% | — |
| Drop flagged spikes, or flatten the 12 components | 0.97–0.98 | 39–47% | −13 to −15 |
| Drop every spike within ±10 ms of a flagged spike (3.7% of spikes) | 0.08 | 2.5% | −27 (Local −6) |
| Same number of random ±10 ms windows | 0.98 | 66% | −5.7 |

- The whole artifact moment is corrupted, not only the flagged spikes. Part of the window drop's effect is generic: emptying any window lowers P(non-local) there. Head motion by itself is not non-local: P(non-local) is 0.40 in jerk windows against 0.45 elsewhere while running.

**Injected artifacts**
- Broad cross-shank bursts make 26–31% (RS58) and 53–56% (SFA03) of events spuriously non-local, mostly remote. The peak effect on P(non-local) is +0.25 to +0.67, lasting about 50 ms.
- **Dropping by cross-shank coincidence removes all of it.** On SFA03 it costs 111 real spikes and −0.2 info, because the cache's coincident filter already removed most such events. On RS58 it costs −2.1 info, and the spikes it drops are 35× enriched in ripples.
- Single-shank bursts barely matter (0.7–4% of events spurious).
- Injected artifacts can raise the score itself: +14.4 info for K1 on SFA03.

**Safety**
- Ripple P(non-local) is unchanged by every rule: 0.716 on RS58 and 0.997 on SFA03. But the spans hold only 10 and 9 still ripples, so this is weak evidence.
- Still-period P(non-local) moves by less than 0.002 under the per-spike rules, and by 0.006–0.007 for window drops (the same for random windows).
- On RS58 every per-spike rule costs about what random removal of the same number of spikes costs: −2.0 to −4.1 info against −1.8 to −3.6.
- GOF class (a) spikes dropped: 0 of 6 (SFA03) and 2 of 26 (RS58) in the spans. However, class (a) on SFA03 is itself contaminated: 82% of its common-mode-flagged spikes fall near jerk events.

### What the full version would look like
A per-spike artifact term in the intensity: λ = Σ_k λ_k(x) g_k(m) p_N(ℓ) + α_e(t) A_e(m) p_A(ℓ).
- **ℓ** is a set of locality covariates computed at extraction: `zcm`, `qres` and `pco`. Under the "local source plus noise" hypothesis their distributions are known from the noise covariance.
- **A_e(m)** is a position-free, broad mark density: a Gaussian with covariance = measured noise + a common-shift term + a gradient term along the shank.
- **α_e(t)** is a rate, optionally modulated by accelerometer jerk.
- **Where it goes:** `clusterless_probe_mixture.py` already puts `log_background` into the E-step (from `background_log_intensity` in `mark_reference.py`). The change is to replace the fixed `LOG_RATE_EPS + log q(m)` with this term, fit it in the M-step, and add a per-spike covariate input.
- **The aim is to keep artifacts out of the place-tuned components during fitting.** The current Student-t background cannot do this: its rate is fixed near 5e-13 Hz, it has no spatial structure and no covariate. The farfield agent independently found that a broad background without a covariate gets weight ≤ 0.003.
- **Safety condition:** the artifact term must be driven by common-mode signal, cross-shank coincidence or motion, never by breadth alone, because breadth is ripple-enriched.

### Next decisive test and its cost
Refit the SFA03 fold-0 probe mixture with and without the artifact term, same seed. Success means:
- the 12 artifact components disappear;
- info falls by about 15 nats/s while running Local and coverage hold;
- remote non-local at artifact moments falls from 67% toward 10%;
- ripple P(non-local) is unchanged.

Cost: a package change plus two GPU fits of about 20 min each (or about 8–10 h on 4 CPU cores).

A cheaper intermediate needs no package change: refit only the mark mixtures of shanks 0, 2 and 3 (8 of the 12 artifact components) with the common-mode-flagged training spikes removed, then re-decode. It is also worth auditing the other SFA03 pilot fits (KDE, mark GLM, flow) for artifact components, since the model differences on SFA03 may partly be artifact modelling.

### Coordination
- **farfield:** agreed split (they take near-threshold neural hash, I take artifacts). I sent them the label paths and the exclusion rule `pfar > 0.995 OR pco ≥ 0.5`, with the ripple caveat.
- **footprint:** their fitted decay (a(100)/a(0) ≈ 0.01) supports breadth as a locality measure.
- **axonal:** breadth does not separate their waveform classes, so our flags don't overlap.
- **superposition, noise_state, line_lfp_leak:** told them where my labels are and which ripple and common-mode confounds touch their work.
- **incremental-info:** told them which flag keys to use and how they are indexed.

### Files
In `/cumulus/edeno/lowocc/benchmark/priors/locality/`:
- `REPORT.md` — the full write-up
- `labels/{rs58_06_r3,sfa03_0904_08_r4_ca1}_thr100_{locality,locality_score,cm}.npz` — per-spike features; rows follow `cache_thr100` per stream
- `labels/sfa03_0904_08_r4_ca1_jerk_events.npz` — accelerometer jerk event times
- `out/decode*/summary.json` — re-decode results
- `out/test1*.json` — test 1 results
- `figs/test1_auc.png`, `test1_jerk_enrichment.png`, `test1_profiles.png`, `test1c_context.png`, `test2_event_locked_decode.png`, `test2_event_locked_decode_sfa03.png`
- `scripts/`: `locality_features_v2.py`, `locality_cm.py`, `locality_decode.py` and `locality_decode_v2.py` (v2 adds the window drop), `flatten_decode.py`, `analyze_decodes.py`, `artifact_components.py`, `perspike_evidence.py`, `tables.py`

**Not run:** the planned injection runs at 2 events per second. Zephyr's load was 50–66, which slowed each decode to 4–9 min, so I dropped them.

---

**Message 2 of 2 (2026-12-03 17:36 UTC)**

## Addendum to my locality (Prior 5) report: a noise caveat

The noise_state agent measured that background noise changes with behaviour; the session-wide noise covariance my common-mode score uses does not.
- **RS58, running:** noise variance is +14%, and about 40% of that excess is common-mode. The top generalized eigenvalue (running against the whole session) is about 1.5.
- **SFA03:** noise variance is +3% while running and +15% in ripple bins. The top generalized eigenvalue in ripple bins is about 2.

Because my common-mode score is computed against the static session covariance, it is inflated by about 1.07–1.2× in standard deviation while running on RS58. During SFA03 ripples the inflation reaches about 1.4× in the common-mode direction.

**What this changes:**
- It probably explains part of the RS58 common-mode flags during running and ripples (6× enriched in ripples).
- It does not explain the SFA03 head-motion result. 79% of the top 0.1% common-mode spikes fall within ±20 ms of a jerk event, against 3.7% for all spikes, and the flag is not enriched in SFA03 ripples.

**For the full version:** compute the artifact covariate with a covariance that changes with behavioural state. The noise_state agent's per-0.1 s-bin covariances are at `/cumulus/edeno/lowocc/benchmark/priors/noise_state/out/bins_<ds>_sg<sg>.npz`.

I've appended this caveat to `/cumulus/edeno/lowocc/benchmark/priors/locality/REPORT.md`. The rest of my earlier report stands.
