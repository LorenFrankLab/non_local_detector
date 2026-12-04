# Overview — goals, protocol, panel, risks, budget

[← back to PLAN.md](PLAN.md)

## Background (read first)

- `.claude/docs/clusterless-model-findings.md` — everything learned on RS58 so far: what helps (joint EM, measured noise, waveform features + noise +20.8, flow on those features +8.7, #275 prior in sparse 2-D), what doesn't, and the evaluation lessons this protocol encodes (frozen-mark flat, constant-flat check, don't compare absolute likelihoods).
- Hosts: GPU machines `breeze` and `zephyr` (10 × A100 each), shared `/cumulus`. Real-data harnesses and results live under `/cumulus/edeno/lowocc/`.

## Existing pieces this plan builds on

| What | Where | Notes |
|---|---|---|
| RS58 re-extraction at 60/100 µV with clips and feature sets (phase 1 of an earlier task, may still be running) | `/cumulus/edeno/lowocc/extract2/rs58/` (`README.md`) | The template for phase 1 here. |
| RS45 read-only extraction (whole shank + CA1 subset, epochs 6 and 8) | `/cumulus/edeno/lowocc/rs45/` (`README.md`, `extract_shank.py`, `assemble.py`) | Shows extraction from Spyglass recordings without Spyglass writes; also the duplicate-detection fix. |
| RS58 cache format | `/cumulus/edeno/lowocc/rs58/rs58_cache.py`; keys `time, xy, speed, sort_groups, times_{i}, marks_{i}, node_positions, edges, linear_edge_order, linear_edge_spacing` | Every cache in this plan uses these keys (track-graph keys optional in 2-D). |
| RS58 harness | `/cumulus/edeno/lowocc/pr271/detsel_rs58.py` — dataset loading ~lines 62–100, blocked folds lines 178–182 (`fold_of = np.minimum((np.arange(n) * 5) // n, 4)`) | Scoring: frozen-mark flat env `SKIP_OWN_FLAT=1 SKIP_REFIT_FLAT=1 FROZEN_FLAT=1`. |
| Waveform-feature harness (RS58 + j16, 1-D or 2-D, feature arms) | `/cumulus/edeno/lowocc/pr271/wfprobe/wf_probe3.py` — `POSITION_2D` line 110, measured-noise sources line 154, `flow` candidate parsing line 326 | Its copy `pr271/movie2d/wf_movie.py` adds `POSITION_2D` for j16 and a posterior-saving hook. |
| Score printer | `/cumulus/edeno/lowocc/pr271/show_frozen.py` | Prints `info_vs_frozen_flat_per_s` ("frozen") and the Local score. |
| Session surveys | `/cumulus/edeno/lowocc/dbsurvey/2026-12-01/SURVEY.md` (hippocampal probes), `.../pfc/SURVEY_PFC.md` (PFC) | Source of the panel candidates, owners, position quality. |
| Dataset registry | `/cumulus/edeno/clusterless_high_d/configs/datasets.yaml` | Each panel session gets an entry (comments: provenance, cache path, caveats). |

Likelihood code: `clusterless_kde`, `clusterless_mark_glm`, `clusterless_probe_mixture` are on main. `clusterless_flow_mixture` is on PR #272 (`feat/clusterless-flow-mixture`; package snapshot used so far: `/cumulus/edeno/lowocc/pr271/pkgflowfast/src` + `/cumulus/edeno/lowocc/pr272/extra`). The #275 smoothness prior is on `feat/glm-spatial-smoothness` (snapshot `/cumulus/edeno/lowocc/pr271/pkg275/src`).

## Goals

- Know which likelihood × feature combinations work **across** recordings: CA1 probes from several teams, older probe sets re-extracted on whole shanks, tetrodes, and PFC.
- A reusable read-only extraction pipeline and per-session caches, so future experiments don't depend on anyone's Spyglass entries.
- Settle the open questions the panel can answer: does 60 µV detection help everywhere; does the flow's waveform-feature gain hold outside RS58; do Jacob/L14 look poor only because of their 4–6-channel Spyglass features.

- Robustness to artifacts (user, 2026-12-02): models should degrade gracefully when users don't filter artifacts (correlated noise, head bumps, licks). Any robustness mechanism must not absorb non-local spikes: those have marks that are typical somewhere in the environment, while artifacts have marks no component explains anywhere. DIO events are only a weak lick proxy (they align with licks only when head bobbing breaks a port beam). No unfiltered-cache robustness arm: the user declined rebuilding caches for artifact testing (2026-12-02).

## Non-goals

- No package (non_local_detector) code changes; this is evaluation. If a model needs a code fix to run on a dataset, report it and stop for that model/dataset.
- No new likelihood families (template × gain, drift-aware mixtures, etc.) — they come after this benchmark tells us where they're needed.
- No Spyglass writes, no new Spyglass pipelines, no sharing caches outside `/cumulus`.
- No raw-NWB preprocessing for sessions without preprocessed Spyglass recordings (Kyu's L5/L12/L15/L19, Emmett, Seth, linear_army). Separate project.
- No seed ensembles, no hyperparameter sweeps per dataset beyond the fixed panel.

## Fixed constraints (do not change without asking the user)

| Constraint | Why |
|---|---|
| **Read-only Spyglass access; no inserts/populate/deletes.** | The sessions belong to other people (owners listed in the panel table). The user explicitly chose extract-and-cache. |
| **2-D decoding everywhere** (3 cm grid inferred from occupancy, harness `POSITION_2D=1`), no track graphs required. | User decision; makes mazes without graphs (SFA03, PFC tasks) usable and keeps one protocol. |
| **Scoring: position information** = held-out marginal log-likelihood minus the model's own no-position reference, per second. Mixture models (mark GLM, probe, flow) use the **frozen-mark flat**; KDE/diffusion use the **refit flat** (they have no frozen flat). Never rank models by absolute held-out likelihood. | Absolute likelihood is dominated by mark-density quality, which cancels in decoding (the 15,300 nats/s KDE–mark GLM gap). |
| **Check the flat is constant at held-out positions** for every eigenmode-basis fit (`FLAT_DIAG=1`). | The eigenmode least-squares flat drifted once and produced impossible scores. |
| **Blocked folds** as in the harness (5 contiguous blocks). Pilot stage uses folds 0, 2, 4; full stage adds 1, 3 only where a comparison is within 2× seed noise. | Budget; blocked folds avoid temporal leakage. |
| **One seed per fit; seed spread ~1.2 nats/s is the noise floor.** Fits are deterministic at fixed seed. | Measured on RS58. |
| **Free GPUs only**: re-check `nvidia-smi` (no compute process except idle notebook contexts, ~0% utilization) immediately before every launch; never more than 8 concurrent fits per host. | Shared machines; a previous launch landed on GPUs another session had just taken. |
| **Report every number with fold-paired differences**, not single means. | Between-fold variance is large (e.g. 217–275 on RS58). |

## Dataset panel (target ~10 sessions, one run epoch each)

Owners from Spyglass `Session.Experimenter`. "Shanks" are shanks labelled with the region; real cell-layer contacts are not known in Spyglass (RS45's pasted CA1 list did not match its spike peaks), so whole-shank is the default.

| Category | Session (epoch) | Owner(s) | Status at planning time |
|---|---|---|---|
| CA1 probe | RS58 `RS5820251203_.nwb` (06_r3) | Michael Coulter, Riona Swenson | Re-extraction at 60/100 µV under way (`extract2/rs58/`). |
| CA1 probe | RS45 `RS4520250729_.nwb` (06_r3) | Michael Coulter, Riona Swenson | Whole-shank cache done (`rs45/`); CA1 subset untrusted pending owners' contact list. |
| CA1 probe | SFA03 `SFA0320260904_.nwb` (one 50-min run) | Sieun Jung | 16 CA1 shanks, recordings + Trodes position; epoch 2 has off-maze samples to check. |
| CA1 probe | SC104 `SC10420250628_.nwb` (one run) | Donghoon Shin | 16 CA1 shanks, recordings on all 24 sort groups; Spyglass features only on 4. |
| Re-extracted probe | Jacob `Jacob20250618_.nwb` (epoch 2) | Kyu Hyun Lee et al. | Recordings + DLC; DLC has jumps (max ~800 cm/s) → jump filter. |
| Re-extracted probe | L14 `L1420240604_.nwb` (epoch 4) | Kyu Hyun Lee, Philip Adenekan | Recordings + DLC. |
| Tetrodes | j16 `j1620210710_.nwb` (02_r1) | — (existing cache `/cumulus/edeno/lowocc/j16probe/j16_02_r1.npz`) | Usable now; marks from existing cache (no clips) unless recordings exist. |
| Tetrodes | one more tetrode session | TBD in phase 2 | Pick from the lab's tetrode data with recordings + good position. |
| PFC probe | SFA03 0904 PFC shanks (8 × 32, "Cingulate region (CgR)"; same session and epoch as its CA1 shanks) | Sieun Jung | Recordings + amplitude features on all 8 PFC sort groups. |
| PFC probe | SC104 0628 PFC shanks (8 × 32; same session as above) | Donghoon Shin | Recordings on all 8; Spyglass features on 4 only → extract. |
| PFC probe | James `James20260914_.nwb` (8 × 32 mPFC + CA1, DLC fork maze, 5 runs) | Denisse Morales-Rodriguez team | Recordings over raw valid times (restrict to run epochs) → extract. Different team/animal/maze. |

## Model × feature panel (per dataset)

| Model | Package | Settings |
|---|---|---|
| KDE | main | `waveform_std` and `position_std` from a 3-point check per dataset family (probe whitened marks: 3 noise SDs; tetrode raw µV: 16 µV), `position_std` 2 cm |
| Mark GLM | main (+ #275 for the prior arm) | K ≤ 32, eigenmode rate maps; ± prior ℓ = 10 cm |
| Probe mixture | main (+ #275 for the prior arm) | K = 64, full covariance, measured noise where available; ± prior ℓ = 10 cm |
| Flow mixture | #272 snapshot | K = 64, full covariance, 100 EM, same noise model as the probe mixture |

Feature sets: **amplitudes** and the **best waveform feature set** chosen from the RS58 re-extraction (expected: SNR residual directions k ≈ 8 with space-time noise). Detection threshold: the better of 60/100 µV from RS58, plus the other threshold on the pilot datasets only. The #275 prior arms run only where the 2-D occupancy is sparse (open fields / 2-D mazes), and on the pilot for all.

## Metrics ("works on a wider range")

- Per dataset: position information per model × feature (fold-paired), Local score, catastrophic-fold count (any fold with negative Local score or rate maps above 10⁴ Hz in visited bins), fit time.
- Across datasets: mean rank, win count, and the fraction of datasets where a model is within 2× seed noise of the best; separately for CA1-probe, tetrode and PFC categories.
- Feature and threshold effects: paired gain of waveform features over amplitudes, and of 60 over 100 µV, per dataset.
- Calibration, reported next to information for every fit: median decoding error and 95% HPD coverage at the tracked position while running, and EM iterations used.
- Diagnostics saved per fit (added 2026-12-02 at the user's request): per-spike evidence (model vs flat, with shank, amplitude, position, speed, occupancy, wall distance, same-shank neighbour interval, top component), per-bin expected-count terms, the model pickle, identity/multiunit/flat decomposition, per-component information and usage, full EM trace, wandering-offset Local score, non-local content summary, ½·log det Σₑ, full posteriors on fold 0 and compact summaries otherwise.
- Goodness of fit (offline pass on the pickles): IRCM / MDCI transforms with KS, multivariate KS and chi-squared, per shank, on held-out spikes (main adapters for KDE; PR #303 for mark GLM and probe mixture; ground intensity only for flow).
- High-dimensional joint GOF prototypes (added 2026-12-02): norm test ‖Φ⁻¹(u)‖² vs χ²_d, correlation test on Φ⁻¹(u), and random-projection KS, calibrated by simulation, because the package's multivariate KS loses power above ~10 dims (power 0.00 against 1.3× over-wide marks at d = 31). The user wants them added to the package (separate PR) if they calibrate well and are informative on the pilot.
- Package follow-ups for GOF (user, 2026-12-02): branch `perf/clusterless-model-checking-speed` (stacked on #303) makes model checking JAX/GPU, and routes the adapters through the likelihoods' own intensity functions (background included). A second follow-up PR ports the new measures (norm / correlation / projection joint tests, per-component rescaling, per-spike position PIT) once the pilot shows they are useful. pearson_chi_squared_test warns once when n / M < 1.

## Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Region labels don't mark the real cell layer (RS45). | Whole-shank caches by default; record per-spike peak contact so a CA1 subset can be cut later. |
| Position quality varies (DLC jumps, off-maze samples). | Phase 2 gate: position-quality numbers per session (NaN, % moving, p99.9 speed, fraction > 100 cm/s) and a jump filter rule; drop a session rather than decode bad position. |
| Duplicate detections from the thresholder rule. | Own detection keeps one row per (shank, sample). |
| 60 µV multiplies spike counts (fit time, memory). | Phase 1 measures counts; phase 4 budget recomputed from them before launching. |
| PFC position information near zero → noisy rankings. | Report PFC separately; use more folds there if differences are within noise. |
| Flow mixture and #275 prior live on unmerged branches. | Pin package snapshots (paths above); record commits in each result json. |
| Cross-host GPU contention. | Free-GPU check before every launch; queue runner like `wfprobe/sched.sh`. |

## Rollout Strategy

Stage-gated: phase 4 pilot (RS58, SFA03, j16) is reviewed by the user before the remaining datasets run.

## Open Questions

1. Which detection threshold and waveform feature set carry forward? — **Partly decided 2026-12-02** from the RS58 2-D comparison (`/cumulus/edeno/lowocc/extract2/rs58/probe2d/`, probe K = 64, folds 0/2/4). Features: **amplitudes + `pca16`** (pca16 beat snr8 by +9.5 ± 1.4 at 100 µV and +9.1 ± 3.6 at 60 µV, 3/3 folds; width, amploc and loc were at or below amplitudes and are dropped). Threshold: **not settled**. 60 µV scored +400–500 nats/s over 100 µV on every fold, but 95% coverage fell from 0.76–0.79 to 0.57–0.66, Local collapsed on fold 4 during still periods, and an information score that sums per-spike evidence rewards redundant detections. Both thresholds run in the pilot; the pilot reports decoding error and coverage next to information, with and without the #275 prior, before choosing.
   Also open from that run: (a) the probe mixture's inner-validation early stopping chose 0–100 EM iterations and moved one fit by 4.3 nats/s; report iterations per fit. (b) At 100 µV the coincident-filtered set scored 10 nats/s below the unfiltered set on fold 0 (one fold); check folds 2/4 in the pilot before trusting the filter.
2. Which PFC sessions? — decided from `/cumulus/edeno/lowocc/dbsurvey/2026-12-01/pfc/SURVEY_PFC.md`: SFA03 0904 and SC104 0628 PFC shanks (simultaneous with their CA1), James 0914 (different team). Alternates: SC101 0707, SC100 0530, Marcus 0801. Region labels are per probe, not verified to be in cortex.
3. Which second tetrode session? — phase 2 picks one with recordings and good position; ask the user if none is obvious.
4. RS45 CA1 contacts — ask Michael Coulter / Riona Swenson; until then whole shank only.

## Compute budget (estimate; recompute after phase 1)

Per dataset: 4 models × 2 feature sets × 3 folds = 24 fits (+ prior and threshold arms on the pilot). At 20–60 min per fit on one A100: about 10–25 GPU-hours per dataset, 100–250 GPU-hours for 10 datasets. Extraction is CPU: about 7 min per epoch per session at 100 µV for RS45-sized data; 60 µV and larger sessions (SFA03) more — phase 1 measures it.

## Estimated Effort

Scripts only (extraction generalization ~300–500 lines, harness/runner ~200–300, aggregation/report ~150). Most effort is run time and checking.
