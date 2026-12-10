# Mixture speed, round 2 (2026-12-09)

## Round-2 report: mixture speed (perf/mixture-speed), the large-session scaling point, the JAX mark-mixture port and the mark_fit_max_spikes study

Everything is finished. I have nothing running on breeze and hold no GPU lock. Nothing was pushed and no PR was opened.

### What the 15:33 PST tmux loss affected
Very little:
- **Lost:** nothing. The GPU queue (jobs17) had finished at 09:33 PST, the CPU queue at 07:14 PST and the study at 13:27 PST, all before the loss.
- **Failed earlier, not from the kill:** two head2 GPU jobs, `off_sfa03_new_probe_l10_r2` and `emopt_sfa03_squarem_v1`, failed with `CUDA_ERROR_STREAM_CAPTURE_INVALIDATED`. I reran both once, in tmux sessions `ms_j18` to `ms_j21`. Stale locks were checked first, and MAX_GPUS and PAUSE were respected.

**The failure was a real bug in my port, cc496fea.** Since the variational fit runs in JAX, the probe mixture's initialization thread pool sends GPU work from several threads at once. XLA records an executable's first runs as a CUDA graph, and GPU work from another thread during that recording can break it. It hit 2 of about 10 SFA03 probe fits.
- **Fix (commit 2ec7165f):** on a GPU, the pool's threads take turns on the device behind one lock (`_accelerator_turn`). On the CPU they still run in parallel.
- **Not reproduced on demand:** the failure did not recur in 8 init-only trials, so the fix rests on the mechanism, not on a reproduction.
- **Fitted arrays are bit-identical** before and after (RS58 probe, SFA03 probe and mark GLM).
- **Cost:**
  - SFA03 probe initialization alone: 32–35 s → 54–58 s.
  - End-to-end probe fits are within noise: RS58 515 s, SFA03 519 s.
  - SFA03 mark GLM fit: 16.4–16.8 s → 21.1–21.7 s.
- Fitting all shanks in one batched device call would win the time back; I did not build it.

### Commits since 5415cdd9
1. 3d21c5f5 – mark GLM predict passes its fitted terms to the kernels as host arrays (bit-identical).
2. f0317eae – the same for the probe mixture (bit-identical). It touches the probe predict path, so it may conflict with the other agent's contact-marginalisation work.
3. 5dc7b3d4 – thread pools sized by the CPUs the process may use (identical results).
4. 14036a16 – eigenmode grid values kept on the GPU once per float type (bit-identical).
5. f3a4381f – the GLM Hessian sums only its distinct entries (rounding level; see flags).
6. e8e31fff – stencil safety checks cached per eigenmode basis (bit-identical).
7. cc496fea – the variational mark-mixture fit ported to JAX in float64; the NumPy/scikit-learn classes are deleted.
8. 2ec7165f – threaded GPU work takes turns (the fix above).
9. 0dc3d42a – CHANGELOG entries for all of the above, with the numbers.

Commits 1 and 2 were made before the clarification to keep streaming out of the package. They are bit-identical and help small batches most; their offline effect is within noise. Drop them if you want only offline changes on this branch.

### Speed table: baseline (5415cdd9) against final
A100 GPU with 4 host cores at nice 19, 16 PCA features, fold 0. Ranges are over 2–6 alternating runs. RS58 is at 60 µV. The SFA03 end-to-end runs used the 100 µV cache; the study and scaling runs are 60 µV.

**Offline, GPU**

| Model | Session | Fit (s) | Batch predict (s) | Peak GPU / host RAM (GB) | Held-out info (nats/s) |
|---|---|---|---|---|---|
| mark GLM | RS58 | 22.2–25.8 → 13.8–15.3 | 21.0–22.4 → 20.3–22.6 | 2.7 / 6.7 → 2.7 / 6.4 | 613.9496 → 613.9495 |
| mark GLM | SFA03 | 30.3–30.4 → 21.1–21.7 | 44–49 → 43–45 | 6.7 / 23.0 → 6.7 / 22.4 | 132.4218 → 132.4214 |
| probe (smoothness 10, 100 EM iterations) | RS58 | 629–656 → 508–580 | 25.2–26.5 → 22.1–25.3 | 4.3–4.5 / 15.6–15.9 → 4.3–4.4 / 12.8–13.1 | 727.6731 → 727.6729 |
| probe | SFA03 | 655–658 → 507–519 | 43.7–44.8 → 39.4–39.5 | 6.7 / 27.0–27.2 → 6.7 / 24.9 | 134.1956 → 134.1972 |
| probe, K=64 | SC104 (9.09 M spikes) | 1294 → 1089 | 55.7 → 44.4 | 9.3 / 38.2 → 9.4 / 31.2 | 1139.6835 → 1139.6895 |
| probe | IM-1994 (4.6 M spikes) | 655 → 567 | 21.8 → 18.4 | 5.4 / 21.1 → 5.4 / 16.8 | 906.8954 → 906.8954 |
| KDE (reference) | SFA03 | 5.4 | 50.7 | 6.9 / 21.7 | 120.34 |

- **Scaling:** the SC104 fit takes about 18 min now, against 21.6 min on baseline and the panel's 35–36 min on the older package. Host RAM peaks at 31 GB, well under the 100 GB limit.
- **CPU, RS58 mark GLM:** fit 42.5–45.4 s → 36.3–36.8 s. Predict is 52–58 s either way, of which 37–42 s is the HMM and output assembly, not the mixture.
- **Where batch predict time goes:** in a cold GPU predict, about 11 s of 24 s is compilation. A JAX persistent compilation cache would help offline users; I did not add it.

**Streaming, measured in the study folder only**

These are medians on RS58 after warm-up: one 2 ms bin per call (non-local / Local), then a 50-bin batch per bin. The benchmark calls the likelihood functions directly. It bypasses the HMM, the No-Spike state, validation and time-grid construction.

| Model | GPU baseline | GPU final | CPU (4 cores) baseline | CPU final |
|---|---|---|---|---|
| mark GLM | 19.1–22.4 / 37.4–44.4 ms; 0.62–0.67 ms per bin | 11.2–11.3 / 24.4–24.7 ms; 0.46–0.50 ms | 16.1–17.6 / 28.1–28.6 ms; 0.49–0.82 ms | 12.7 / 21.2 ms; 0.42 ms |
| probe | 30.7–32.7 / 52.4–62.9 ms; 0.82–1.15 ms | 11.0–12.1 / 26.3–28.9 ms; 0.32–0.46 ms | 25.1 / 42.0 ms; 1.04 ms | 15.4 / 23.8 ms; 0.85 ms |
| KDE | 764 / 748 ms; 16.1 ms | – | 15.1 s / 1.8 s; 469 ms | – |

- **Per spike, non-local, GPU:** mark GLM 1.16 ms, probe 1.13–1.26 ms, KDE 85.7 ms.
- **Compile time:** KDE 15.3 s; the mixtures 0.8–1.3 s.
- **Ideas that would only pay off in streaming (not built):**
  - Keep the model arrays resident on the GPU. A single-kernel test: 0.79 ms with everything on the device, against 1.08–1.33 ms with host arguments.
  - Batch the electrodes into one call.

### EM options (options only; no defaults or tolerances changed)
Probe mixture, head2 package, GPU, one run each:

| Setting | RS58 (60 µV): fit s / info / iterations | SFA03 (100 µV): fit s / info / iterations |
|---|---|---|
| default | 508–580 / 727.6729 / 100 | 507–519 / 134.1972 / 100 |
| `em_validation_runs=1` | 218 / 727.6729 (identical) / 100 | 213 / 134.1972 (identical) / 100 |
| `"squarem"` | 445 / 732.2588 / 34 | 494 / 133.6560 / 34 |
| `"squarem"` + `em_validation_runs=1` | 194 / 732.2588 / 34 | 214 / 133.6560 / 34 |

- With one validation run, results here are identical to the default at about 40% of the fit time. The earlier CHANGELOG finding still applies: on j16 and on SFA03 at 60 µV (fold 4), one run did not reproduce the four-run models (j16 ran 28 iterations where four runs chose 1; Local-state score dropped 138.3 → 127.4).
- SQUAREM stopped after 34 map evaluations. Information moved +4.6 nats/s on RS58 and −0.54 on SFA03.

### The JAX variational mark-mixture port
Validation against the previous NumPy class, in float64 on CPU:
- **Simulated data:** identical iteration and kept-component counts; relative differences up to 2.8e-11.
- **RS58, 11 shanks at 20k spikes:** identical iterations (53–155) and 32 components kept; differences 1.5e-12 (weights), 1.3e-13 (means), 1.3e-12 (precision factors).
- **At 100k and all spikes, RS58 and SFA03:** every shank has the same iteration count; differences up to 4.4e-11.
- **GPU float64** has the same iteration counts as CPU float64 everywhere, with differences up to 3.3e-11.
- A new test checks unit-weight fits against scikit-learn's own `BayesianGaussianMixture`.

Time per session, all shanks, warm:

| Session | Spikes per shank | NumPy, 4 CPU cores | JAX, 4 CPU cores | JAX, GPU float64 | GPU peak memory |
|---|---|---|---|---|---|
| RS58 | 20k | 30.0 s | 15.8 s | 2.5 s | 0.11 GB |
| RS58 | 100k | 130.6 s | 61.5 s | 5.4 s | 0.36 GB |
| RS58 | all | 410.7 s | 155.2 s | 13.1 s | 0.87 GB |
| SFA03 | 20k | 55.1 s | 27.4 s | 3.5 s | 0.11 GB |
| SFA03 | 100k | 185.9 s | 98.4 s | 7.2 s | 0.36 GB |
| SFA03 | all | 641.8 s | 219.0 s | 18.3 s | 1.22 GB |

Host RAM stayed between 0.9 and 4.0 GB.

**Float32 on GPU is above rounding.** Iteration counts match CPU float64 on only 0–4 of 11–14 shanks, and parameters differ by 5–89% relative. It is not adopted and needs your decision if wanted.

### Study: how many spikes the mark density should be fitted on
The rule (`RULE.md`) was written before any fit. Package cc496fea; 60 µV pca16, fold 0; caps of 20k (default), 100k and all spikes, plus a 20k refit with a different seed to measure churn. Results are in `out/RESULTS_DRAFT.md` and `AGENT_REPORT.md`.

**Verdict: no variant passes on both deciding sessions, and none "costs nothing" on both. The result is parked, and 20k stays.**
- **Mark GLM:** a larger cap is worse on RS58 and better on SFA03.
  - RS58, identity while running: 100k −3.26 [−5.80, −1.04], all −2.50 [−4.27, −0.89]. Rate-adjusted full is also below 0.
  - SFA03: +4.31 [+0.73, +8.92] and +3.78 [+1.18, +6.84].
  - The seed refit alone moves RS58 by −1.97.
- **Probe mixture:** no score is significantly worse anywhere, but the content check fails. A larger cap loses more supported non-local events than the seed refit does:
  - RS58: 23 and 27 events lost, against 15 for the seed refit;
  - SFA03: 34 and 25, against 21.
- **SC104 (reported, not deciding):** for the mark GLM, identity while running is worse at 100k (−5.52) and all (−4.89).
- **Cost of a larger cap:**

  | Model | RS58 fit (20k / 100k / all) | SFA03 fit | SC104 fit |
  |---|---|---|---|
  | probe | 587 / 629 / 659 s | 859 / 896 / 925 s | 1146 / 1089 / 1190 s |
  | mark GLM | 15 / 17 / 26 s | 30 / 34 / 42 s | 28 / 33 / 46 s |

  Host RAM stayed at or under 32 GB in every fit.
- **Sanity check:** this package's 20k probe fit is identical in decoding to the stored face fit (identity difference 0.00), so the port does not move decoding.

### Flags for your decision
1. **The Hessian change is not bit-identical.** Float32 rounding now sits closer to float64. RS58 mark GLM information moves −1e-4 nats/s. Through 100 EM iterations the probe's information moves −2e-4 (RS58), +1.6e-3 (SFA03) and +6e-3 (SC104).
2. **Float32 for the variational fit on GPU is above rounding** and is not used.
3. **Fit time:** the GPU turn-taking fix adds about 5 s to the SFA03 mark GLM fit and about 23 s to probe initialization in isolation.
4. **f0317eae touches the probe predict path**, which the other agent is also changing.
5. **Extra cores were used:** 4 for the GPU runner, 4 for the CPU runner, and cores 80–87 for the study.

### Files
- Repo worktree: `/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-a304f383a16f8a8e7` (branch `perf/mixture-speed`, HEAD 0dc3d42a).
- Benchmark on breeze: `/cumulus/edeno/lowocc/benchmark/priors/mixture_speed/`
  - `out/` holds the per-run JSON and logs;
  - `off_table.py`, `sl_table.py` and `vbtable.py` rebuild the tables;
  - `initrepro.py` is the init-only reproduction script;
  - `pkgs/head3` is the final code.
- Study on breeze: `/cumulus/edeno/lowocc/benchmark/priors/mark_fit_spikes/` (`RULE.md`, `out/RESULTS_DRAFT.md`, `out/verdict.json`, `AGENT_REPORT.md`).
