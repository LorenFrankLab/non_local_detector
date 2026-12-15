# Benchmark record: design

Date: 2026-12-15. Status: approved by the user 2026-12-15. Nothing is built yet.

Each decision below is marked **(user)** when the user stated it in the design
conversation, or **(proposed)** when it is the author's call and open to change.

## Intent

Keep one consistent record of how fast, how large and how accurate each
likelihood algorithm is on real recordings, measured the same way at chosen
points in the package's history, so that a regression introduced by a fix is
seen and can be traced to the change that caused it. **(user)**

Today the numbers exist but cannot be compared over time:

- `benchmarks/` holds 23 standalone scripts; each writes its own `report.json`
  with its own fields, and no results are kept.
- `docs/performance_artifacts/` on `main` holds well over a hundred JSON and
  text files from one-off studies, each with its own layout.
- Real-data checks are rebuilt per occasion on breeze
  (`/cumulus/edeno/pr_realdata/`, `/cumulus/edeno/nld-pr-review/`), and their
  conclusions live in PR descriptions, the CHANGELOG and prose reports.

## Goals

1. A fixed list of cases, each run the same way every time, producing rows with
   one fixed set of fields.
2. For each case: speed, memory, accuracy, and time per algorithm step
   (likelihood, filter, smoother and so on). **(user)**
3. A comparison that says, for any two recorded points, which numbers moved by
   more than run-to-run variation.
4. When a number is flagged, a cheap way to find which merge moved it.
5. Any Claude session, on the Mac or on breeze, can find the record, read it
   and run a check, without being told where it is. **(user)**

## Non-goals

- Running on every merge to `main`. **(user: too much work per merge)**
- Every combination of algorithm, recording, device and mode. **(user chose a
  spine plus single-axis variations)**
- Replacing the golden regression tests. They keep catching any numeric change
  on small simulated inputs in CI; this record covers what they cannot: slower,
  larger, or worse on real data.
- Rewriting the 23 existing benchmark scripts or migrating
  `docs/performance_artifacts/`. They stay as diagnostic tools and history.
- Ranking algorithms against each other. A case is only ever compared with
  itself at another commit.
- Running in GitHub CI, or any hosted benchmark service.

## Anti-goals

These would make the record a failure even if it runs:

- Comparing rows that are not comparable (different environment, runner or
  case definition) without saying so.
- Blocking merges. A flag is a line in a report for a person to judge.
- Taking a GPU someone else is using, or touching the reserve sessions
  (Toby 0319, IM-1478, SC101 sort groups 8–19, CH89).
- A full run so long that it stops being run.
- Timing claims from simulated data only.

## Constraints

| Constraint | Reason |
| --- | --- |
| Runs on breeze (zephyr as a second host), one GPU, cases in sequence, inside tmux, resumable, nothing depending on the Mac, the ssh session or `/tmp`. | The VPN is up only some of the time; the hosts are shared. |
| GPU taken only under the idle rule already used by `/cumulus/edeno/pr_realdata/scripts/runner.sh` (0% utilization for 60 s, foreign memory under 2 GiB, claim directory), rechecked before every case; a case contaminated by a new foreign process is rerun. The record uses one GPU and counts as one toward the user's cap: before each case it reads `/cumulus/edeno/lowocc/benchmark/eval/MAX_GPUS` and waits while `/cumulus/edeno/lowocc/benchmark/eval/PAUSE` exists (the switch the user already has). The 60 s idle check is what keeps it off a GPU held by one of our own jobs under another lock root. **(proposed)** | Same rule the user has accepted; a previous launch landed on GPUs another person had just taken. |
| BLAS threads capped (`OPENBLAS_NUM_THREADS=4` and the like); exit codes recorded; missing results rerun. | Fits died silently on the 96-core host without the cap. |
| One process = one case, one commit, one repetition. | Memory peaks and first-call times must not be shared between runs. |
| No persistent JAX compile cache. | The package leaves it off by default, so this is what a user's first call costs. |
| The measured package is a `git archive` tree of the commit, imported with `PYTHONPATH=<tree>/src`; each row records the imported package path and commit. | The method used on 2026-12-13; it avoids reinstalling per commit. |
| No new dependency in the package or its test group; Python 3.10 must still be able to import the runner (`--help` smoke test in `tests/test_benchmark_scripts.py`). | Project rules. |
| No scores or timings in docstrings. | Project rule; they go in the record, the CHANGELOG and PRs. |
| Committing, pushing, and anything that changes golden data or tolerances still need the user's say-so. The one exception is pushing the record branch (see "Where it lives"). | `CLAUDE.md`; exception approved by the user 2026-12-15. |

## Approaches considered

1. **A thin layer of our own on what exists (chosen by the user).** One case
   runner, one case list, a breeze queue runner, a compare command. About
   1,000 lines of this already exist on breeze as
   `/cumulus/edeno/pr_realdata/scripts/{bench.py,compare.py,runner.sh,gen_queue.py}`,
   and `benchmarks/profile_em.py` already has a step profiler. Cost: code to
   own and no ready-made web page. Gain: it measures exactly what is wanted
   under rules already accepted.
2. **airspeed velocity (asv).** Free graphs over commits, a results store and a
   bisect command. Built for many small in-process timings with host-only
   memory; one case yielding first-call time, GPU peak, accuracy and step times
   from a single run goes against its grain, as do idle-GPU queueing and the
   same-commit floor rule. Not tried here; judged from knowledge of the tool.
3. **A hosted tracker driven from CI.** Needs a permanent GitHub agent on a
   shared lab server behind the VPN, and tracks speed only. Dropped.

## What one case measures

A case names: an algorithm, a model class, a recording, an environment (1-D
track or 2-D), a device, a prediction mode, and whether EM runs.

Every score comes from a part of the recording the fit never saw, by
five-fold cross-validation over contiguous fifths of the session: each fifth
is decoded by a model fitted on the other four, and the scores pool all five.
(Decided by the user on 2026-12-15, replacing a single split that fitted the
first four fifths and scored the last. On the wilbur recording the animal
spends the last fifth on two arms it visited for 12–16 s earlier, and the
single split gave a detector position error of 37 cm along the track (68.5 cm
by difference in linear position) against 8.0 cm cross-validated.) Timings come from the first fold's fit and its decode of
the whole recording. In EM cases estimation runs over the whole session with
the held-out fifth masked from the encoding fit, so the encoding models have
not seen it but the transition parameters have, and the decode that follows
is not a first call (no first-decode time is recorded for those cases).

### Speed

- **Headline: the first call in a fresh process**, compilation included, for
  fit and for predict (and for `estimate_parameters` in EM cases). **(user:
  first call matters more than repeat)**
- The repeat call in the same process is stored as a secondary number, to show
  whether a first-call change came from compilation or execution. **(proposed)**
- Three separate processes per case and commit.

### Memory

- Host peak RSS and GPU peak bytes in use, per phase (fit, predict).
- GPU peaks are whole-block figures; differences under 128 MB per array are
  not treated as real.

### Accuracy

Three numbers **(proposed)**:

1. Held-out log-likelihood per second.
2. Median position error while the animal is running, on the held-out part.
3. How far the output moved from the previous recorded point: the largest
   change in state probabilities and in sampled posterior rows.

The first two say better or worse. The third says a fix changed real-data
output at all. Absolute held-out likelihood is a fair yardstick here only
because each case is compared with itself.

How the two scores are defined for a non-local detector:

- *Held-out log-likelihood* **(proposed)**: the whole detector's marginal
  log-likelihood on the held-out part, per second. It comes free with the
  decode.
- *Position error* **(user)**: in a non-local detector the Local state
  follows the animal by construction, so the Local state is left out. The
  position posterior is the detector's posterior summed over the
  `Non-Local Continuous` and `Non-Local Fragmented` states, which gives
  something like the posterior of a continuous-fragmented model. No extra
  decoder fit is run.
  - Each time bin's summed posterior is renormalized over position, and the
    most probable position is compared with the animal's position.
    **(proposed)**
  - The number recorded is the median distance over held-out bins where speed
    is above 4 cm/s, the threshold the 2026-12-13 bench script used for
    encoding, pooled over the five folds. On a track the distance is along
    the track graph (`Environment.get_manifold_distances`), because a
    difference in linear position is not a distance across arms; elsewhere
    it is Euclidean.
  - The share of probability in the two non-local states over those bins is
    stored beside it, so a change in the error can be told apart from a
    change in how much weight the non-local states carry. **(proposed)**
  - This is a tracking number for one case against itself. It is not a score
    of model quality: non-local content while running is expected (theta
    sequences).
- Decoder cases (the model-class variation) use the decoder's own posterior
  with the same rule.

Every run also checks and records the invariants: posterior rows sum to 1,
state probabilities in [0, 1], NaN only in off-track columns, no inf.

### Step times

- Steps: for fit, environment and distances, transitions, encoding fit; for
  predict, likelihood, filter, smoother, building the results; for EM,
  likelihood, filter and smoother, encoding update, transition update.
- Measured in **one additional instrumented process** per case and commit,
  because timing a step means waiting for the device at each step boundary,
  which changes the total. Steps therefore sum to slightly more than the
  headline.
- Timed on the first call. Each step reports its seconds and how much of that
  was compilation.
- The profiler is the one in `benchmarks/profile_em.py` (`StageProfiler`,
  `instrumented`), moved to a shared helper that both it and the record runner
  import. No second copy.
- Steps explain; they do not flag. With one instrumented process there is no
  same-commit spread for a step. Every step is still stored at every point.
- **Not yet confirmed:** the existing profiler treats filter and smoother as
  one step. They are separate calls inside `core.py`; whether they can be
  wrapped from outside or need a small package change is for the build to
  find out. Where they cannot be split (including older commits), record one
  combined step and say so in the row.

## The case list

Proposed; the user chose the shape, not the entries.

**Spine, 9 cases:** every registered algorithm, non-local detector, default
parameters, one A100, 1-D track, default prediction mode, no EM.

| Algorithms | Recording |
| --- | --- |
| `sorted_spikes_glm`, `sorted_spikes_kde`, `sorted_spikes_diffusion`, `sorted_spikes_mrf` | j16 sorted: `/cumulus/edeno/pr_realdata/data/j1620210710_02_r1_sorted182.npz` (23.6 min, 182 units) |
| `clusterless_kde`, `clusterless_gmm`, `clusterless_diffusion`, `clusterless_mark_glm` | wilbur tetrodes: `/cumulus/edeno/nld-version-compare/wilbur20210403_10_r5_HPC_inputs.pkl` (18.9 min, 12 tetrodes) |
| `clusterless_probe_mixture` | RS58 probe (needs probe geometry); cache under `/cumulus/edeno/lowocc/` |

**Variations, about 12 cases:** `sorted_spikes_kde` and `clusterless_kde`
(the representative pair), each varied along one axis at a time:

| Axis | Variation |
| --- | --- |
| Device | CPU, 8 pinned cores, a 100,000-row decode slice |
| Environment | 2-D (j16 head position for sorted; clusterless only if its inputs carry 2-D position) |
| Prediction mode | chunked (`n_chunks=32`); checkpointed compact |
| EM | `estimate_parameters`, 3 iterations |
| Model class | decoder instead of detector |

The list lives in one file, one entry per case. Adding a case is one entry.
Each entry carries a **revision number** that is raised whenever its
definition changes in a way that could move its numbers.

## The record

- **A row** is one process: identity fields, then measurements.
- **Identity fields:** case name and revision, commit, commit date, whether the
  commit is on `main` or a branch, repetition, host, device kind, JAX, NumPy
  and Python versions, x64 setting, `XLA_FLAGS`, a hash of the runner, a hash
  of the recording file, the imported package path, the run date, exit status.
- **Comparable rows** share case name, case revision, host, device kind, JAX
  version, x64 setting and the runner's method version. The compare command
  refuses to compare across a change in any of these and says which one
  changed.
  - *Host* is the machine name. Breeze is the measuring host; zephyr rows are
    never compared with breeze rows (zephyr ran 2.8× slower under CPU load on
    2026-12-11).
  - *Method version* is an integer in the runner, raised by hand only when
    what is measured changes. The runner's file hash is stored for audit but
    an ordinary fix to the runner does not restart the baseline.
- **Changing the environment** (for example a JAX upgrade) starts a new
  baseline. To bridge it, the last recorded `main` point is rerun under the new
  environment so both sides of the change have a comparable row.
- **Format:** text, one row per line, so it diffs and merges. **(proposed:
  JSON lines; exact field names left to the builder.)**
- **Raw outputs** (logs, the saved state probabilities and sampled posterior
  rows needed for the "output moved" number) stay on `/cumulus`, keyed by
  commit, case and repetition.

### Where it lives **(proposed)**

- Code: `benchmarks/record/` on `main`, through a normal PR.
- Rows and reports: their own branch of this repository, holding only the
  record (rows, one report per run, and a `LATEST.md` summary). It never
  merges into `main`, so a run adds no commit there.
- The working copy of that branch is a clone on `/cumulus`, which both hosts
  see. The runner commits to it after each run.
- Pushes to GitHub go out from zephyr. Checked 2026-12-15 with dry-run pushes:
  zephyr has GitHub credentials, breeze can read GitHub but cannot push. **(user:
  zephyr can push)** A run on breeze therefore ends by handing the push to
  zephyr, or leaves it for the next run there; if zephyr is unreachable the
  commit waits on `/cumulus` and nothing is lost.
- On the Mac the record arrives with an ordinary `git fetch origin`.
- **The runner may push the record branch without asking each time. (user,
  2026-12-15)** This covers that one branch, pushed from zephyr, and nothing
  else: every other push, and every commit to any other branch, still needs
  the user's say-so.
- **Recordings are named in the record (user, 2026-12-15)**: j16, wilbur and
  RS58 appear under their own names, in a public repository.

## When it runs

- **On demand**, for any commit or branch. Branch rows are marked as such and
  never become a baseline.
- **Before a release.**
- **On a timer, only if `main` has moved** since the last recorded point.
  **(proposed: weekly.)**
- **Narrow follow-up:** when a case is flagged between two recorded points,
  rerun only that case on the merges in between to find the one responsible.

Before the timer is switched on, the first full run is smoke-tested on one
case, then timed in full, and the total GPU-hours are reported to the user.

## What counts as a regression

The rules are those of the 2026-12-13 real-data check
(`/cumulus/edeno/pr_realdata/RESULTS.md`), which the user accepted:

- **Floor:** the spread between repetitions of the same commit.
- **Timing and memory:** a change counts only when the ranges separate: the
  slowest run of one commit is faster than the fastest run of the other.
- **Values (scores and output movement):** on GPU, a change counts when it is
  larger than the floor. On CPU the floor is zero, so any change is flagged.
- **Two baselines** **(proposed)**: each point is compared with the previous
  `main` point and with a fixed reference point, so that several small steps,
  each inside the noise, still show up as drift. The reference is a named
  `main` commit stored in the record. It starts as the first full recorded
  point and is moved forward deliberately, at a release. The latest release
  tag, `v0.6.9` (2024-11-21), is 2,807 commits behind `main` and lacks most of
  the spine algorithms, so it is not the reference and the runner carries no
  compatibility code for it.
- **Accepting an intended change** **(proposed)**: a flag stays open until it
  is acknowledged with one line in a file on the record branch: case,
  measurement, the commit that caused it, a reason, a date. For that case and
  measurement the reference then moves to the acknowledged point, so one
  deliberate change is not reported again at every later point. `LATEST.md`
  lists open flags first and acknowledged ones after.
- Flags are raised on the headline numbers: first-call time, peak memory, the
  two scores, output movement, and any failed invariant. Repeat-call time and
  step times are shown beside a flag but do not raise one.

Each run writes a short report: what was run, what was flagged against each
baseline, the step table for each flagged case, and what could not be compared
and why.

## How Claude finds it

All proposed.

1. A short section in `CLAUDE.md`: what the record is, the one command that
   reads it, and when to use it: before stating that a change made something
   faster, smaller or more accurate; when asked whether something regressed;
   before opening a performance PR.
2. A read command that works from any branch or worktree without a checkout
   (it reads the fetched record branch through git) and prints the current numbers and
   open flags, or the history of one case and one measurement.
3. `LATEST.md` on the record branch: the current numbers for every case and
   every open flag, regenerated by each run.
4. A pointer from `.claude/skills/numerical-validation/SKILL.md` (the skill
   Claude must load for numeric changes) and a section in
   `benchmarks/README.md`.
5. A `README.md` in the record's `/cumulus` folder, so a Claude session on
   breeze finds the raw outputs and the runner.

## Left to the builder

- Exact field names, file names and command-line flags.
- How much of the breeze scripts to bring over as they are and how much to
  rewrite; the old copies on `/cumulus` are not maintained once the new ones
  exist.
- How to time the whole epoch for speed while scoring only the held-out part
  (one predict call or two), within the rule that scores come only from rows
  the fit never saw.
- Whether filter and smoother can be timed separately without a package
  change.
- The environment the record runs in. **(proposed: its own virtual
  environment on `/cumulus`, built once from `main`'s `uv.lock`, not the
  shared one, with every version recorded in each row.)** The lock resolves
  JAX 0.9.0, while CI floats to the newest JAX, so the record does not
  describe CI's environment; a second environment would be a new set of rows,
  not a change to this one.
- The timer mechanism (a tmux loop or cron).
- The recording for the probe-mixture case, among RS58 caches already on
  `/cumulus`.

## Still to agree with the user

- **Which past commits to measure, to seed the record. (user: yes, measure
  past commits; the points are to be agreed together.)** Only commits the
  runner can run unchanged qualify. Bring the user a proposed list, with the
  measured cost of one full run, before launching any of them.
- Whether to switch the weekly timer on, once the cost of one full run is
  known.
