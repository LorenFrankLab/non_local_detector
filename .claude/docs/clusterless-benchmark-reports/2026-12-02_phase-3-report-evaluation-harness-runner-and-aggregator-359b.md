# phase-3-report-evaluation-harness-runner-and-aggregator-359b

Agent report recovered from the session transcript (agent `a359bf44fc8ab488c`). 1 message(s), 2026-12-02 10:47 to 2026-12-02 10:47 UTC. Text is the agent's own; later messages may correct earlier ones.

---

**Message 1 of 1 (2026-12-02 10:47 UTC)**

## Phase 3 report: evaluation harness, runner and aggregator

Phase 3's "Done when" is met. The harness reproduces every parity target exactly (KDE within 0.0014 nats/s), and all 24 smoke fits finished with complete JSONs. Phase 4 was not started.

Everything is on breeze in `/cumulus/edeno/lowocc/benchmark/eval/`; the copies in my scratchpad are identical (checked by md5). Main files: `evaluate.py`, `run_queue.sh`, `aggregate.py`, `README.md` (protocol, usage, the full results tables and the root-cause write-ups), `tests/` and `diag/`. Run outputs are in `parity/`, `smoke/` and `gapcheck/`. No package code, existing harness, git or GitHub was touched. Every launch was on breeze.

### Parity on the old Spyglass amplitude cache (`rs58/rs58_ep6.npz`, old noise file)

| Fit | Fold | Target | Harness | Difference |
|---|---|---|---|---|
| Probe K=64, no prior | 0 | 225.5494682860236 | 225.5494682860236 | 0.0 |
| Probe K=64, no prior | 2 | 265.7232477117857 | 265.7232477117857 | 0.0 |
| Mark GLM eigenmodes, no prior | 0 | 194.98860438561104 | 194.98860438561104 | 0.0 |
| Mark GLM eigenmodes, no prior | 2 | 225.91207141787112 | 225.91207141787112 | 0.0 |
| KDE, refit flat | 0 | 210.62895553 | 210.62754957 | −0.0014 |

- **Probe and mark GLM:** both used the main snapshot. The mark GLM targets were made with the #275 snapshot without the prior, and main gives the same numbers. The Local scores and the old 10 cm/s coverage and MAP error are also identical.
- **KDE:** the target came from the older `pr271/pkg` snapshot (commit `36f6ed02`), which explains the tiny difference.
- **Snapshot commits**, identified by matching every file's git hash against the repository and recorded in each JSON with a content hash:
  - main = `cbbca2c7`
  - #275 = `dad04f30`
  - #272 = `b2ad8c2c`, plus `pr272/extra`.

### Smoke: rs58_06_r3, streams 0–2, fold 0, 6 models × thr100/thr60 × amp/pca16

All 24 finished with rc 0 and no fold was flagged catastrophic. Peak GPU was 2.7–2.8 GB for every run; it seems to be set by decoding the held-out fold, not by the fit (suspected).

Values are info (nats/s) / median error while running (cm) / 95% coverage / EM iterations / fit time (s):

| | kde | markglm | markglm_l10 | probe | probe_l10 | flow |
|---|---|---|---|---|---|---|
| thr100 amp | 56.9 / 11.3 / .907 / – / 9 | 54.6 / 13.4 / .937 / – / 51 | 55.0 / 12.3 / .942 / – / 33 | 61.6 / 12.0 / .927 / 100 / 717 | 63.1 / 11.0 / .932 / 100 / 458 | 59.2 / 12.2 / .941 / 4–16 / 133 |
| thr100 pca16 | 67.4 / 10.0 / .881 / – / 5 | 63.6 / 11.5 / .936 / – / 17 | 63.5 / 10.7 / .939 / – / 16 | 72.7 / 10.6 / .916 / 100 / 395 | 73.9 / 10.4 / .912 / 100 / 365 | 73.2 / 10.8 / .913 / 41–85 / 482 |
| thr60 amp | 119.6 / 9.1 / .820 / – / 5 | 102.3 / 10.8 / .881 / – / 47 | 103.0 / 10.2 / .885 / – / 38 | 139.9 / 8.2 / .850 / **52** / 528 | 145.4 / 8.0 / .851 / 100 / 784 | 131.5 / 8.8 / .860 / 29–99 / 813 |
| thr60 pca16 | 155.4 / 8.1 / .779 / – / 5 | 130.7 / 9.6 / .856 / – / 39 | 130.9 / 9.1 / .865 / – / 18 | 161.7 / 8.1 / .827 / 100 / 649 | 164.0 / 7.6 / .836 / 100 / 648 | 161.0 / 8.0 / .830 / 26–99 / 754 |

- Running and still Local scores and max RSS (4.8–7.1 GB) are in the README.
- Mark GLM and KDE record no EM iterations: the mark GLM has no joint EM and the KDE has no EM at all. This is documented.

### Per-fit cost, full data (RS58, 11 streams, one A100)

| Fit | Spikes | Fit time | Total time | Max RSS |
|---|---|---|---|---|
| Probe, thr100 amp (parity, f0 / f2) | 1.03 M | 2159 s / 3415 s | 2209 s / 3509 s | 11.5 GB |
| Probe, thr100 amp (earlier probe2d run, f0) | 1.01 M | 2051 s | 2107 s | 13.3 GB |
| Probe, thr100 pca16 (earlier probe2d run, f0) | 1.01 M | 4040 s | 4126 s | 13.7 GB |
| Probe, thr60 amp (earlier probe2d run, f0) | 3.37 M | 3284 s | 3385 s | 22.5 GB |
| Probe, thr60 pca16 (earlier probe2d run, f0) | 3.37 M | 5481 s | 5560 s | 17.9 GB |
| Mark GLM (parity) | 1.03 M | 118–144 s | 184–244 s | 5.3 GB |
| KDE plus refit flat (parity) | 1.03 M | 5 s | 74 s | 5.8 GB |

Flow and the ℓ=10 arms have not been run at full size. From the 3-stream fits, flow takes 1.1–1.9× the probe's time and probe_l10 0.6–1.5×.

### RS45 frozen-flat failure ("residual 2.2e-4"): cause confirmed, no package fix needed for the benchmark

- **What happens:** the eigenmode basis's constant column is slightly below 1 at a few positions.
  - `_linear_interpolation_safe_mask` and `_interpolation_corner_indices` in `likelihoods/sorted_spikes_diffusion.py` treat a position as sitting on a bin centre when `np.isclose` says so. Its default relative tolerance of 1e-5 allows up to about 1.2e-3 cm at 120 cm.
  - In that case only one neighbouring bin is checked. But `scipy.interpolate.interpn` in `EigenmodeBasis.design_matrix` still gives the other neighbour a weight of |x − centre| / bin size.
  - When that neighbour is outside the arena it is zero-filled, so the whole design row shrinks by that weight.
- **Evidence:** the RS45 training sample at x = 105.368957 cm is 6.63e-4 cm from a bin centre beside an outside bin. That gives 6.63e-4 / 2.996 = 2.212e-4, exactly the reported residual. All 10 rows that deviate on RS45 and RS58 are cases like this (`diag/eigen_constant_diag.out`).
- **Why RS45 and not RS58:** chance. RS58 has such samples too (5.3e-5 held out, 6.8e-5 in training on fold 2), but they stayed under the old harness's 1e-4 assert on the training trajectory.
- **Size of the problem:** the deviation is at most 1e-5·|x| / bin size. The model and its frozen flat are scaled by the same factor, so the effect on scores is negligible.
- **What the harness does:**
  - It applies the phase file's check: deviation below 1e-3 on both the training trajectory and held-out positions, with both numbers recorded in every JSON.
  - So RS45 now runs; its gap-check fits passed at 2.2e-4.
  - **Decision for you:** this replaces the old harness's stricter 1e-4 training-trajectory assert. Say if you want the stricter limit back.
- **Minimal package fix (not applied):** test "on the centre" exactly, as `interpn` does: `column == axis[clamped]` and `value == axis[upper]`. That would also change the diffusion likelihood's interpolation at those samples.

### Recording-gap masking on RS45 (thr100 amp, streams 0–2, fold 0)

Gap bins are left out of training, passed to prediction as missing, and excluded from every score. Fold 0 contains 86.7 s of the window's 87.3 s of gaps, so 237.8 s held out becomes 151.1 s observed.

| Fit | Masking | Info (nats/s) | Local | Median error > 4 cm/s | Median error > 10 cm/s |
|---|---|---|---|---|---|
| Panel probe (K=64) | masked | 61.50 | 41.75 | 15.2 cm | 12.0 cm |
| Panel probe (K=64) | unmasked | 39.05 | 20.52 | 38.4 cm | 22.3 cm |
| Old smoke settings (K=8, 3 EM, in 2-D) | masked | 43.56 | 28.76 | 33.9 cm | 24.8 cm |
| Old smoke settings (K=8, 3 EM, in 2-D) | unmasked | 27.62 | 12.93 | 42.6 cm | 38.8 cm |

- Without masking, the 24% of running held-out bins that fall in gaps decode about 66 cm off.
- Outside the gaps the error barely changes (12.1 vs 12.0 cm), so the effect comes from scoring the gaps, not from training.
- This supports the suspicion that the 48.8 cm fold-0 error came from the gaps. That earlier smoke was 1-D on the track graph and I did not re-run it in 1-D.

### Runner safety and tests

- `tests/test_run_queue.sh`: 10 of 10 pass. It checks that the runner skips:
  - busy GPUs;
  - GPUs with memory that no visible process accounts for;
  - GPUs running continuum-swr-replay;
  - GPUs with a context younger than 10 min;
  - GPUs we already hold a lock on.
- It also checks that the cap counts our existing locks, is clamped to 8, and holds when another runner launches during the check; and that claimed lines are not re-run.
- Dry runs against the real `nvidia-smi`:
  - **zephyr:** it would take only GPU 2, which holds three days-old idle notebook kernels of another user at 0%, and refuses the other nine.
  - **breeze:** it takes GPUs 0–7 and stops at the cap.
- `tests/test_aggregate.py`: 7 of 7 pass against hand-computed values.
- `tests/check_results.py`: 33 of 33 JSONs complete.
- The saved posterior loads, and `render_movie2d.py` produced a test clip (`diag/movie_check/`).

### Independent review

An Opus reviewer found no bug in `evaluate.py` that could silently produce wrong scores. It confirmed:
- that gap bins carry no evidence;
- index alignment;
- the noise handling;
- equivalence of the frozen flat and the calibration metrics with the old harness;
- the KDE rate calculation.

I fixed these findings:
- **Runner:**
  - a context must be at least 10 min old to count as idle, and the process list is read after the second utilization sample;
  - the lock directory is fixed, so all runners on a host share the cap;
  - a launch is undone if it would push the count over the cap;
  - the output directory is created before claiming, and claim failures are logged;
  - extra arguments are no longer glob-expanded;
  - the awk works on macOS;
  - the stale-lock cleanup step is documented.
- **Aggregator:**
  - runs with non-panel settings get a suffix (stream subset, `--set`, `--package`, unmasked gaps), so they are never ranked as panel arms;
  - ranking is done per threshold over the arms every dataset has, and it prints the folds used, left-out runs and skipped datasets;
  - missing values no longer crash it;
  - thresholds are ordered properly.
- **evaluate.py:**
  - it asserts that a feature file has the requested number of columns;
  - `True`/`False` in `--set` become booleans;
  - the JSON records the number of streams in the cache and whether the package was overridden.

The only item kept is the 1e-3 flat-check limit, for the reason above. The smoke and parity JSONs were written before those three evaluate.py fields existed; their numbers are unaffected and the aggregator handles them.

### Confirmed vs suspected

- **Confirmed:** parity, smoke, the RS45 root cause, the gap effect, the runner tests.
- **Suspected:** that peak GPU reflects decoding rather than fitting; that the 48.8 cm 1-D error is the gaps.

### What phase 4 needs to know

- **60 µV vs 100 µV:** at 60 µV, info rises by about 48–90 nats/s on 3 streams while 95% coverage drops from about 0.91–0.94 to 0.78–0.86. Report calibration next to info, as planned.
- **Still-period Local score:**
  - **Smoke:** the still-period Local score is negative for flow on thr100 amp, thr100 pca16 and thr60 amp, and for markglm on thr100 amp.
  - **Parity (full-data mark GLM and probe):** it is negative on f0 (−4.9 / −9.0) and on mark GLM f2 (−34.1).
  - It is not flagged, because the catastrophic flag uses the total Local score.
- **EM stopping:** the probe on thr60 amp stopped at 52 EM iterations. Flow stops per electrode, anywhere from 4 to 99.
- **Runner hygiene:** keep the runners stopped while editing `run_queue.sh`. After a fit fails, delete its `.claim` before re-running.
