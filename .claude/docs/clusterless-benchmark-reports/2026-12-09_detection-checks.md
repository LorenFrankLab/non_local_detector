# Detection checks: Lily cortex noise and the coincident filter (2026-12-09)

## Detection checks on breeze (both done; CPU only; nothing outside the work folder was changed)

Work folder: `/cumulus/edeno/lowocc/benchmark/priors/detection_checks/`. It holds `scripts/`, `out/` (JSON and NPZ), `figs/`, `logs/` and the runners `run_check1.sh`, `run_local.sh`, `run_raw.sh`. Every job ran under `nice -n 19 ionice -c3 taskset -c 52-55`. The tmux session `detection_checks` has exited. The `extract_new4` runner was left alone.

### Check 1: Lily cortex at 60 µV is mostly real spikes, but 15–30% are noise crossings

Data: the 8 × 10 s prescan chunks of the v0 folders, read directly, with the panel's detection rule. sg8 contact 271 was dropped, as in the spec.

- **(a) Positive crossings can't serve as a noise floor here.** Positives are 52–66% of negatives at 60 µV and 14–22% at 100 µV. But they are inflated by a shared signal:
  - The across-shank median explains 45% of each cortex contact's variance. Subtracting it (CAR) drops the robust SD from 18–19 to 10–12 µV.
  - Positive crossings coincide across shanks within 1 sample for 50–60% of events, against 19–20% expected by chance.
  - In the hippocampal control, positives exceed negatives on 3 of 8 shanks.
  - Likely cause (inference): the v0 reference contact (electrode 33, on HF sg1) puts its own spikes, inverted, on every contact.
- **Gaussian floor.** A Gaussian with the data's spectrum, spatial correlation and robust SD gives 206–368 Hz per shank at 60 µV. That is 16–28% of detections. At 100 µV it is about 0%.
- **Local/common split.** I split each detection into the shared part and the local part (the trace minus the shared median).
  - At 60 µV, 58–77% have a local trough below −5 σ_loc and 10–13% fall between −4 and −5 σ_loc. The remaining 13–29% are noise-like.
  - At 100 µV, 93–100% are local spikes and at most 2% are noise-like.
  - The local signal crosses 5 σ_loc at 1,050–1,130 Hz per shank. The Gaussian floor at that level is 0.2–0.4 Hz. So the activity is dense and real.
- **(b) Waveforms.** The mean waveform of 60–80 µV detections matches that of detections above 100 µV, including the slow repolarisation. Sign-flipped positives look different: they have a large lobe before the trough, so they are spike after-lobes.
- **(c) Spatial footprint.** Relative to the peak contact, mean amplitude is:

| detections | at 40 µm | far floor |
|---|---|---|
| 60–80 µV | 0.44–0.53 | ~0.20 |
| > 100 µV | 0.32–0.42 | 0.03–0.05 |
| positive crossings | 0.53–0.58 | 0.27–0.32 |

  The 0.20 floor for near-threshold detections is the shared-signal contribution.
- **Estimated noise fraction per shank** (03_r2 / 07_r4):

| sort group | noise at 60 µV | noise at 100 µV |
|---|---|---|
| sg8 | 22–25% / 28–29% | ≤ 2% |
| sg9 | 15–20% / 18–19% | ≤ 1% |
| sg10 | 13–16% / 19% | ≤ 1% |
| sg11 | 15–16% / 18–19% | ≤ 1% |

  Another 10–13% at 60 µV are marginal.
- **(d) The hippocampal control is not clean either.**
  - The shared signal explains 40–84% of hippocampal variance.
  - At 60 µV, sg3–7 have 9–23% noise-like detections, but sg0, sg1 and sg2 have 34–59%.
  - sg1 contact 47 has an SD of 36–39 µV, 2.7–2.9× the shank median, just under the 3× drop rule. It carries 56–64% of sg1's detections, and sg1 is noisy even at 100 µV (29–43%).

**Recommendation:** keep cortex at 100 µV. That is about 5.3 SD, has ≤ 2% noise, and still gives 435–556 Hz per shank. A 5 SD rule (89–97 µV) is equivalent. Don't keep 60 µV on the current traces. If the shared signal is removed first (CAR, or a model term), 60 µV becomes about 5–6 σ and would be usable. Don't drop cortex.

**Side finding (needs your decision before the Lily caches are used):** the coincident filter on the 4-stream cortex cache means "any 2 of 4 shanks". Projected removal is 48–51% at 60 µV, of which 35–36% is chance. On Lily hippocampus (8 streams) it is 15–17%, against 2.1–2.4% chance.

### Check 2: what the coincident filter removes

Method: rerun the filter from `work/sg*_det.npz`; removed counts match `summary.json` exactly. I also read raw traces from 4 × 10 s chunks per session: Toby from the v0 folders; James, IM-1871 and RS58 through their recording ids, read-only.

- **James (64% removed): common-mode.**
  - 96.5% of removed events have the same waveform on all 256 contacts and all 8 shanks at once: a −53 µV trough with +20–28 µV shoulders at ±1 ms.
  - Contact-median traces agree across shanks to about 1 µV.
  - Chance share of the removed set is 1.7%.
  - 15.5% of kept events are also flat, so common-mode is left in the kept set (0.5% on RS58).
  - There is no speed dependence.
- **IM-1871 (61% removed): common-mode, tied to movement.**
  - 98.6% of removed events are flat, on all 21 streams at once (−70 µV trough).
  - Chance share is 1.3%. About 22% of kept events are flat.
  - The rate of removed clusters rises with speed: 20/s at rest, 88/s at 4–10 cm/s, 126/s at 20–40 cm/s.
- **Toby (57% removed): not reference common-mode, but a hardware-like artifact on a fixed set of contacts.**
  - The median over all contacts is only −6 µV at the event, so it is not on every contact.
  - 90% of removed events peak on about 25 specific contacts across all 8 shanks of both probes. These are the 12 dropped noisy contacts, their immediate neighbours, and flagged contacts 24 and 244. The same within-shank positions repeat on both probes.
  - On those contacts the shared event is −56 to −115 µV, amplitude-matched across shanks (median max/min 1.34).
  - Those contacts lose 79–95% of their detections to the filter.
  - Only 5.8% of removed events are local spikes off those contacts, close to the 3.4% expected by chance.
  - About 23% of kept events still peak on those contacts.
  - The rate is flat with speed.
- **Common to all three:** shuffled chance removal is 0–3.6% of detections. Removed events repeat at about 2 ms intervals. That pattern suggests a filtered broadband transient (inference, not confirmed).
- **RS58 control (2.7% removed): mostly plausible neural.**
  - Removed events have local footprints like kept events, sit on the same contacts, and are not amplitude-matched (max/min 2.0).
  - They track population rate with speed. Only 4.5% are flat.
  - Shuffled chance is 0.25% (1.2% with 0.5 ms jitter).

**Recommendation (nothing changed):** keep the filter for the current panel. On James, IM-1871 and Toby it removes more than 94% artifact while losing 1–3% of real spikes. But the rule is the wrong tool:
- It leaves 15–23% artifact in the kept events.
- Its threshold depends on how many streams a session has, which is what breaks Lily cortex.

Change the rule to a per-event test (flatness across the shank, or correlation with the cross-shank median), and handle Toby's contact family separately. Longer term, move common-mode into the model: a position-independent background component for flat marks. That fits your principle of not dropping spikes.

Figures:
- `figs/noise_lily_1219_03_r2_ctx.png` (also `_07_r4_ctx`, `_03_r2_hpc`, `_07_r4_hpc`)
- `figs/coinc_toby_0319_07_r4_hpc.png`, `figs/coinc_james_0914_02_r1_pfc.png`, `figs/coinc_im1871_0804_00_r1.png`, `figs/coinc_rs58_06_r3.png`

Numbers, all in `out/`: `noise_*.json`, `local_*.json`, `car_*.json`, `coinc_*.json`, `coinc_channels_*.json`, `classify_*.json`, `coinc_lily_projection.json`.
