# Batched probe-mixture EM device calls (2026-12-10)

Sessions: A = RS58, B = SFA03, C = SC104.

## Probe mixture EM: batched device calls

The change is committed locally on `perf/probe-em-batched-shanks`, branched from origin/main at cefc2b51. Nothing is pushed.
Worktree: `/Users/edeno/Documents/GitHub/non_local_detector/.claude/worktrees/agent-a9d6bbd75e790611f`

The middle option is done. No stop condition was hit. It is clearly faster on probe sessions A and C and on the CPU. **On probe session B it is not faster.**

### What changed
All changes are in `src/non_local_detector/likelihoods/clusterless_probe_mixture.py`. The per-shank path is removed.

- **Grouping:** electrodes whose mixtures have the same shape form a batch.
- **Training E-step:** one async compiled call per electrode (`_electrode_e_step`), with static loops.
  - On an accelerator, that call also returns the two-pass mark moments and the float64 cell counts. Responsibilities never leave the device.
  - Each call gets only its own electrode's mixture and log rates. One `_electrode_inputs` call per batch splits them out.
- **Validation E-step:** one call per batch, over all its electrodes.
- **Mark M-step:** one call per batch (`_m_step_batch`). It also does the eigenvalue sort and the float64 orthonormality check on the device.
- **Mixtures on the device:** they come back to the host only when asked for.
- **Readbacks per iteration:** only per-block log likelihoods, unscorable-spike counts, the cell counts the GLM needs, and the orthonormality flags.
- **Unchanged:** GLM Newton orchestration and the validation and stopping logic stay in Python. There is no fused loop.
- **Ragged shanks:** each electrode's call sees only its own spikes. Block counts are rounded up to a few shared sizes (under 25% padding). Peak GPU went down, not up.

I first tried one call with a dynamic loop over all shanks. A GPU micro-benchmark showed dynamic trip counts cost about 15 µs per loop step, so I dropped it.

### Speed and memory
A100, 4 nice-19 cores, pca16, fold 0, probe_l10, 100 EM iterations, alternating runs.

| Session | Fit, new | Fit, base | Peak GPU, new | Peak GPU, base | Peak host, new | Peak host, base |
|---|---|---|---|---|---|---|
| A, 3 runs each | 394–437 s | 514–537 s | 3.40–3.45 GB | 4.30–4.43 GB | 12.7–12.8 GB | 12.9–13.1 GB |
| B, 3 runs each | 562–612 s | 526–620 s | 2.64–2.66 GB | 2.74–2.85 GB | 24.95–25.07 GB | 24.77–24.83 GB |
| C (9.09 M spikes), 1 run each | 986 s | 1,127 s | 7.2 GB | 9.3 GB | not recorded | not recorded |
| A on CPU, 4 cores, 10 iterations, 1 run each | 1,191 s | 1,528 s | – | – | not recorded | not recorded |

Peak host RAM is missing wherever the run was fit-only, because `evaluate.py` only records it at the end of a full run.

**Steady-state iteration time is 27–40% faster everywhere.**
- Full-run iterations: A 0.53–0.57 s vs 0.78–0.81 s, B 0.42–0.46 s vs 0.60 s, C 1.28 s vs 1.79 s.
- Inner validation steps: about 2.2 s vs 3.7 s on A.

**Compilation eats the gain on B.**
- The fused per-electrode call compiles about 1.4 s per shape on CPU, against about 0.3 s for the old E-step.
- The number of shapes grows with spike-count buckets, component counts (57–64 on B) and the two density forms.
- This adds about 140 s per fit on B and about 170 s on C.
- A 3-iteration smoke fit on A took 146 s against 77 s. The 198 s new2 smoke shared cores with a CPU diagnostic, so it is not a clean timing.
- My second commit fixed the worst part. The call used to take the whole batch's stacked parameters, so it recompiled for every batch size and every run's rate-map count: 102 compiles on B, now 70. B's fit dropped from 816 s to 562–612 s.

**Suggested follow-up, not done** (the ~4 GPU-h budget is spent):
- Round block counts up to powers of two and skip padded blocks with a `cond`.
- And/or choose the density form inside one compiled call.

### Numerics
Iteration counts are identical everywhere: 100 in the full run and in all 4 inner runs, on A, B, C and the CPU run. Kept components are identical (all array shapes equal). The one-ulp reference re-runs the baseline with its initial counts scaled by one float32 ulp.

| | Session A | Session B | Session C |
|---|---|---|---|
| Held-out info, new vs base | 727.67297 vs 727.67293 | 134.19613 vs 134.19722 (−0.0011) | fit-only, not measured |
| Held-out info, one-ulp reference | 727.67279 | 134.19624 (−0.0010) | – |
| Log rate maps, median / max | 1.2e-6 / 5.3e-3 | 9.5e-7 / 0.397 | 1.3e-6 / 0.116 |
| One-ulp reference, median / max | 1.1e-6 / 1.3e-3 | 8.3e-7 / 0.389 | – |
| Validation LL per spike, max diff | ≤7.6e-7 | ≤5.2e-6 | ≤1.2e-5 |
| One-ulp reference | ≤3.2e-6 | ≤2.6e-6 | – |

- On A, the 5.3e-3 max compares with 4.5e-3 in the #317 reference.
- On B, the large differences sit on electrodes 5 and 7, in components of weight about 0.003. Those same electrodes move just as much under the one-ulp reference and between #317's own code versions.
- Base runs repeat bit-identically.
- Simulated 3-shank fits on the Mac had identical iteration counts in every variant: host, forced-device, unwhitened and SQUAREM.

### Tests and checks
- `tests/likelihoods/test_clusterless_probe_mixture.py`: 88 passed.
- Probe and mixture tests in 11 other test files (`-k "probe or mixture"`): 101 passed.
- Updated tests:
  - the M-step test;
  - the cell-count test;
  - the forced-device EM test, which now counts per-electrode calls that compute the statistics.
- New test `test_batched_e_step_matches_a_per_electrode_reference`:
  - 3 electrodes with 150, 4,596 and 9,000 spikes; one has non-orthonormal bases;
  - checks the validation batch and each electrode call against `_e_step_block`, plus host float64 counts and moments;
  - it fails when the reference is mutated to use the wrong density form.
- `ruff check`, `ruff format --check` and `mypy` all pass.

### Commits
- 190208fe Batch the probe mixture EM's device calls across shanks
- a2df8d96 Compile the probe EM's electrode E-step once per electrode shape
- fb215b21 Changelog: batched probe mixture EM device calls (neutral labels A/B/C; no session or server names)

### Unrelated finding
The full-rank fast path from #317 is probably used only at iteration 0. In the compile logs, the baseline and the new code both compiled every E-step shape in both density forms. That suggests the device M-step's float32 eigenvector bases fail the 1e-6 orthonormality check afterwards. I have not verified this further, and changing it would mean changing a tolerance, which needs your approval.

### Server
- Everything is in `/cumulus/edeno/lowocc/benchmark/priors/em_batched/`. The current code snapshot is `pkgs/new2`; `pkgs/new` is the superseded first version.
- I stopped one superseded run partway (an old-code RS58 run).
- All my GPU locks are released.
- The tmux server on breeze was no longer running when I checked at the end. All my jobs had finished before that.

