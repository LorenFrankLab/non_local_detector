# burst-attenuation

Agent report recovered from the session transcript (agent `a1c0fef4470ebc0e3`). Working folder: `/cumulus/edeno/lowocc/benchmark/priors/burst_attenuation/`. 2 message(s), 2026-12-03 13:51 to 2026-12-03 13:52 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 2 (2026-12-03 13:51 UTC)**

## Burst-attenuation prior: interim report

This is an interim report, cut short at the handback prompt. Only one cell is fully finished: j16 thr100 amp, probe mixture, fold 0. Two things were still running at handback, both on cores 64–67 at nice 19 / ionice idle IO; stop them with `tmux kill-session -t prior_burst` and by killing the `redecode_burst` process if you don't need them:
- **The rest of the queue:** `queue2.sh` in tmux `prior_burst`, covering RS58, SFA03 and j16 at 60 and 100 µV, amp and pca16, plus folds 2 and 4.
- **One test re-decode:** `logs/redecode_smoke.log`, gain variant still decoding.

There is no REPORT.md (subagents can't write report files) and no figures yet.

The directory is `/cumulus/edeno/lowocc/benchmark/priors/burst_attenuation/`:
- **Scripts:** `burst_core2.py`, `redecode_burst.py`, `burst_tables.py`, `queue2.sh`, `run_env.sh`.
- **Outputs:** `tables/*.json` and `*_held.npz`, `tables_v2a/`, `logs/`.

Run `python3 burst_tables.py` in the directory to regenerate the tables as cells finish.

### What I built
- **`burst_core2.py`** (tests 1–3 on a fitted probe mixture):
  - Each component is rebuilt as a full Gaussian in whitened coordinates. It matches the package's `log_component_density` to a relative 3e-5.
  - The burst state φ_ik is the expected exp(−Δ/τ), where Δ is the time since component k's most recent earlier spike. It comes from an exact causal recursion over the base model's responsibilities computed from marks alone (no position), ignoring spikes less than 1.5 ms before (the superposition agent's range).
  - Test 1 is descriptive: gain along the template against isolated spikes in the same 60 s block, the direction of the shift, and the width.
  - Test 2 fits mark-only burst models with one weighted mean update (M-step) on training spikes, then scores held-out spikes:
    - `gain`: the component mean is scaled toward silence by 1 − a·φ, with one shared `a` per shank;
    - `dir`: a fitted shift d_k per component, scaled by φ.
  - Test 2 has three controls: mean refit with no burst term, φ shuffled across spikes, and φ read 0.5 s earlier.
  - Test 3 is the per-spike position posterior.
- **`redecode_burst.py`** (full re-decode through the checks agent's `decodelib`):
  - It replaces `compute_log_likelihood` on the detector instance with the package's own likelihood plus a per-spike correction, log λ′(x, m) − log λ(x, m), applied to the Local column and to every non-local bin.
  - The frozen flat gets the same correction using its own constant rates.
  - It reports info vs flat, Local score, coverage, map error, and the change in P(non-local) for all rows, still rows, high-activity still rows (top 5% of 20 ms population count) and running rows.
  - A null patch (densities unchanged) reproduced the base decode exactly: info +0.000, change in P(non-local) 0.

### Key numbers: j16 tetrodes, thr100 amp, fold 0 (pilot info 106.7 nats/s)
- **Test 1: the attenuation is in the marks, on tetrodes too.**
  - Gain of clean same-component followers relative to isolated spikes, in the same 60 s block, across 58 unit-like components:

    | Lag | Gain [95% CI] |
    |---|---|
    | 1.5–5 ms | 0.913 [0.878, 0.945] |
    | 5–10 ms | 0.927 |
    | 10–15 ms | 0.935 |
    | 15–30 ms | 0.947 |
    | 30–100 ms | 0.964 |

  - The mean shift points toward silence: cosine with the template −0.83 down to −0.59.
  - Followers are not wider: Mahalanobis² ratio 0.87–0.97.
  - This replicates RS58 (`pr271/diag2/d2_summary.txt`: 0.92 at < 5 ms).
- **Test 1b: scaled copies of a unit.** The share labelled with that unit is 0.57 at 1.5–5 ms against 0.74 at 5–10 ms, so the shortest-lag copies may migrate to other components. No copies go to the background. The copy criterion in 4-D is loose, so this is only indicative.
- **Test 2: held-out change, summed over 15 shanks, nats/s:**

  | Variant | Position information (Local at tracked position) | Mark log-likelihood |
  |---|---|---|
  | `dir` (τ chosen 200 ms) | +1.05 | +16.4 |
  | `gain` (a ≈ 0.06–0.1) | +1.53 | +2.6 |
  | Refit control | +0.02 | not tabulated |
  | Shuffle control | +0.01 | not tabulated |
  | 0.5 s-lag control | −0.05 | +9.0 |

  - About half of `dir`'s mark-likelihood gain is slow state or drift: the lag control gets +9.0 of its +16.4.
  - The position-information gain needs the real timing: both timing controls give about 0.
  - Almost all of it comes from **still** periods (+1.14 for `dir`, +1.61 for `gain`).
  - Fast-burst spikes (φ at τ = 8 ms above 0.3, 5% of spikes) contribute about 0.
  - So the signal is a 50–200 ms "recent same-unit activity" state, not complex-spike bursts proper.
- **Test 3, per spike:** mean responsibility change (total variation) 0.017; change in log p(true bin) +0.003 for burst spikes.
- **j16 pca16 (per-shank logs):**
  - The gain model does nothing; these features carry no amplitudes to scale.
  - On shank 6, `dir` improves mark log-likelihood by +12 but *loses* position information (−0.82), and the lag control does the same (−0.61). The fitted shift is drift-like and hurts position evidence.
- **RS58 thr100 amp shank 0 (an earlier run):** position information `dir` +0.13, `gain` +0.04, lag control +0.05. RS58 and SFA03 are otherwise not finished.

### Verdict: weakly promising at most, probably not worth a model change yet
Burst attenuation is real (an 8–9% amplitude drop within 5 ms, mostly toward silence), but fast bursts move position evidence by about 0. The one positive signal is about +1.5 nats/s (1.4% of 107) on j16 amplitudes. It comes from a slower 100–200 ms state during immobility, which is about one unit of seed noise.

It is not yet shown that this gain doesn't absorb non-local evidence. A Local gain concentrated in still periods could mean sharp-wave-ripple spikes are being pulled toward the animal's position. That is exactly what the re-decode measures (change in P(non-local) on still and high-activity still rows), and its gain run had not finished at handback.

### Full version (sketch)
- **Model:** g_k(m | history) = N(m; b + (1 − a·φ_k(t))(μ_k − b), Σ_k) for amplitudes, or μ_k + φ_k·d_k for waveform features.
- **Burst state:** φ_k comes from the recursion A_j = r_j + (1 − r_j)·A_{j−1}·exp(−Δt/τ) over mark-only responsibilities, with a 1.5 ms dead time. It costs O(nK) per decode, needs no position, and is computed once before decoding.
- **Previous-spike label uncertainty:** the soft recursion handles it exactly for independent labels. Putting the expected φ into the mean is an approximation; the exact version is a mixture over which earlier spike was the most recent.
- **Code changes, in `clusterless_probe_mixture.py`:**
  - `ProbeMarkMixture` gains `burst_tau` and either `burst_gain` or `burst_directions`;
  - `log_component_density(marks, phi)`;
  - the predict kernels take a per-spike (n, K) mean offset;
  - the EM mean update regresses on [1, φ], with φ recomputed each iteration.
- **Parameters:** 2 per shank for the gain model, K·C for the shift model.

### Next decisive test and cost
1. **Finish the queue:** RS58 and SFA03 at 60 and 100 µV, amp and pca16, plus folds 2 and 4. About 4–6 h of CPU on 4 cores.
2. **Re-decode the gain variant on full held-out folds** for j16 and RS58 amp. About 15–30 min of CPU each on a free 4-core slot; it took about 13 min for 100 s while sharing cores with the queue.
   - Promising if: info vs flat improves by at least 1 nats/s on 3 of 3 folds, and P(non-local) on high-activity still rows is unchanged.
   - Drop the idea otherwise.

### Coordination
- **Superposition agent:** agreed split; it owns same-shank pairs under 2 ms, I own same-label followers at 2–100 ms. It will write its neighbour table to `priors/superposition/neighbours_<dataset>_thr<T>.npz`.
- **Checks agent:** I used its `decodelib.decode(ctx, ..., det=, flat=)` unchanged and wrote nothing into its directory.

---

**Message 2 of 2 (2026-12-03 13:52 UTC)**

## Burst attenuation: status of the decisive test

The decisive test is launched but has no results yet, so there is no final verdict. The harness made me hand back before any re-decode finished, and no REPORT.md exists yet. All numbers and the interim verdict are the same as in my previous report.

**What's running.** Both queues share cores 64–67 (4 cores in total, nice 19, idle IO) in tmux `prior_burst`. Host load average was about 58 when I launched.
- **Window 1 `redecode`, `queue3.sh`.** Full held-out-fold re-decodes of the gain variant for j16 thr100 amp and RS58 thr100 amp, folds 0, 2 and 4: six runs, in the order j16 f0, rs58 f0, j16 f2, rs58 f2, j16 f4, rs58 f4.
  - Script: `redecode_burst2.py`, which is `redecode_burst.py` with `--max-held-s 0` meaning the whole fold.
  - Outputs: `redecode/<dataset>__thr100_amp_probe_f<fold>_gain.json`.
  - Logs: `logs/redecode_<dataset>_f<fold>.log` and `logs/queue3.log`.
  - Expected wall time: roughly 15–40 min per run while sharing cores with queue2, so 2–4 h for all six.
- **Window 0, `queue2.sh`.** Tests 1 and 2 for the remaining cells: RS58 and SFA03 thr100 amp/pca16 fold 0, then thr60 fold 0, then thr100 folds 2 and 4. Output in `tables/`; run `python3 burst_tables.py` in the directory to tabulate it. This is several more hours.
- **Stopping them.** Run `tmux kill-session -t prior_burst`. Killing a window kills its job in flight.

**Validation so far.** A null patch (mark densities unchanged) reproduced the base decode exactly on 100 s of j16 fold 0: info +0.000, change in P(non-local) 0 on every row class. On that span the base P(non-local) was 0.64 overall, 0.49 on still rows, 0.90 on high-activity still rows and 0.77 on running rows. The gain variant on that span was stopped before it finished, to make way for the full-fold runs.

**How to read each result json.**
- **Information gain:** `variants.gain.info_vs_flat_per_s − base.info_vs_flat_per_s`.
- **Non-local safety check:** `variants.gain.d_p_nl.still` and `variants.gain.d_p_nl.still_high_activity`. High-activity still rows are still rows in the top 5% of 20 ms population spike count. Also in the file: `d_local_per_s` per row class, `frac_rows_pnl_cross_0_5`, and changes in coverage and map error (gain minus base).
- **Criterion:**
  - Promising: at least +1 nats/s on 3 of 3 folds for a dataset, with no drop in P(non-local) on high-activity still rows.
  - Otherwise: not promising.

**Interim evidence, unchanged.**
- **Attenuation is real.** On j16 tetrodes the amplitude gain is 0.913 at 1.5–5 ms, recovering to 0.964 at 30–100 ms, with the shift mostly toward silence. This replicates the RS58 analysis.
- **The only candidate gain is small.** The amplitude gain model adds +1.53 nats/s of position information on j16 fold 0 (pilot info 106.7). The refit, shuffle and 0.5 s-lag controls give about 0. The gain comes from a 100–200 ms "recent same-unit activity" state during immobility, not from fast bursts.
- **pca16 features:** the gain model does nothing. The per-component shift model gains mark likelihood but loses position information on one shank, as its slow-state (0.5 s-lag) control also does.

**Expected outcome.**
- **Not promising:** the most likely outcome.
- **Weakly promising:** only if the j16 and RS58 re-decodes each give at least +1 nats/s on all three folds without lowering P(non-local) on high-activity still rows. That would mean the prior helps without discounting ripple-time non-local content.

The full-model sketch is in my previous report. The next step is for whoever picks this up to read the six re-decode jsons when `logs/queue3.log` shows six `rc=` lines, apply the criterion above, and write REPORT.md in `/cumulus/edeno/lowocc/benchmark/priors/burst_attenuation/`.
