# A versioned, non-pickle save format for fitted detectors

Status: design, awaiting approval (2026-11-03; builder check done, two user
answers folded in). Decisions are attributed:
**user** = decided by Eric; **call** = Claude's call, open to correction.

## Why

`save_model` / `load_model` pickle the whole detector. That ties every stored
file to the package's internal class layout, so ordinary refactors break files
people already have. In one day, keeping old Spyglass artifacts loading took:

- several `__setstate__` backfills;
- a custom `Unpickler` for old JAX pickles;
- an Environment migration.

Pickle also runs arbitrary code on load, and only a compatible
non_local_detector can read the file. Open-field GLM fits could not be pickled
at all until PR #182.

Spyglass stores one fitted detector per decode and reloads it for months. The
user wants a format that every future version of the package can open through
explicit, versioned migrations, and that Spyglass uses by default.

## How saved models are used (user)

- Mostly to **inspect** what was learned: place fields, environments,
  transition and model settings.
- Sometimes, through Spyglass, to **decode new data** with the stored fit
  instead of refitting.
- Reading without non_local_detector installed (DANDI, MATLAB, h5py users) is
  a **nice-to-have**, not a requirement.

## Goals

1. **Every future version of non_local_detector opens a file written by an
   earlier one**, through explicit, versioned migrations that run on the stored
   data, never on Python classes. (user)
2. **A reloaded detector decodes new data.** Differences up to ~1e-6 from
   rebuilding derived structures are acceptable. (user)
3. **Size and load time matter.** Large clusterless files are unavoidable,
   because a KDE stores every encoding spike's position and marks, but nothing
   derivable is stored. (user)
4. **Spyglass writes the new format by default for new decodes.** (user)
5. **Old `.pkl` files keep loading**, through the existing legacy path and its
   backfills, for as long as Spyglass users have them. (user, per the
   stored-artifact requirement)
6. **Loading the new format never executes code from the file.** (call)

## Non-goals

- A general sklearn or JAX persistence library. This covers non_local_detector
  detectors only.
- Saving decode results; `save_results` (netCDF) is unchanged.
- An NWB/HDMF extension or a DANDI-specific schema.
- Reading files written by a *newer* non_local_detector. The reader refuses
  them with a clear error instead (see Versioning).

## Anti-goals (would count as failure even if it "works")

- Files whose loadability still depends on private attribute names or module
  paths, which would just move pickle's problem into JSON.
- Silent drift: a reloaded model decoding differently, beyond the stated
  tolerance, because rebuild code changed and nothing noticed.
- A second, parallel save path kept indefinitely. The new format is the one
  `save_model` writes; pickle stays read-only, for legacy files.

## Evidence this rests on

### Prior-art survey (2026-11-03)

Every library that promises future loading uses the same three parts:

1. configuration as JSON;
2. learned arrays in a container that cannot run code;
3. an explicit format version, with migrations on the stored data.

Examples:

- Hugging Face: `config.json` + `model.safetensors`.
- Keras `.keras`: a zip of config JSON + HDF5 weights.
- XGBoost: a stable JSON "model"; a pickle is only a "memory snapshot", with
  no compatibility promise.
- The PyTorch `state_dict`.

Rejected:

- `skops.io`. Tested: it silently writes JAX arrays with no data, fails on
  networkx tuple nodes, recurses on `Environment`, and still ties files to
  class layout.
- ONNX: it stores an inference graph, not something that can be inspected or
  rebuilt.
- Orbax: overkill.

### Throwaway spike

The spike compared zip+npy+JSON, netCDF4 via xarray DataTree, and safetensors,
against pickle, on simulated detectors (median of 3 runs, file in OS cache).
Code is in scratch: `format_spike/` in the session scratchpad. Every format, in
every case, reloaded with a decode difference of exactly 0. A recursive
comparison of `vars(detector)` also matched. A control that scaled place
fields by 1.05 was detected.

| case | pickle | zip, deflate 1 | netCDF4, shuffle + zlib 4 |
| --- | --- | --- | --- |
| sorted KDE, 1-D track (MB · load ms · inspect ms) | 9.4 · 39 · 40 | 0.8 · 60 · 0.5 | 0.75 · 114 · 17 |
| sorted GLM, 2-D open field | 15.7 · 4 · 3.8 | 0.9 · 43 · 0.8 | 1.3 · 77 · 10 |
| clusterless KDE, 1-D, 304k spikes | 14.7 · 7 · 7.5 | 9.9 · 80 · 0.7 | 8.3 · 72 · 15 |
| clusterless KDE, 2-D, 321k spikes | 43.0 · 13 · 14 | 16.8 · 151 · 0.6 | 14.2 · 234 · 21 |
| clusterless mark GLM / GMM (small) | 0.2 · 1–2 | 0.04–0.05 · 4–7 | 0.08–0.10 · 21–33 |

"Inspect" means reading place fields (or mean rates) plus the bin grid. For
pickle that is a full load.

Findings that shape the design:

- **Derivable data dominates size.** In the 2-D large case, the dense
  continuous transition matrix is 17 of 38 MB raw. Encoding positions are
  stored twice, and all-ones weight arrays are stored. Trimming those cuts raw
  size from about 38.5 to about 12.6 MB, a bigger lever than the choice of
  container.
- **KDE spike payloads barely compress** under deflate (84–94%). netCDF's
  byte-shuffle filter reaches 57–80%, which is why netCDF is about 15% smaller
  on large clusterless files.
- **Load time is mostly rebuilding derived structures**, not reading. In the
  2-D large case, rebuilding the Environment (track-graph distances) takes
  64 ms; reading the arrays from a stored zip takes 12 ms.
- **The state code separates cleanly from the container.**
  `to_state`/`from_state` was 276 lines and shared by all three containers;
  each container was 34–77 lines.
- **netCDF/DataTree constraints:**
  - a dimension name must have one size across a group and its ancestors, so
    each ragged array needed its own group;
  - attributes can't hold bool, None, dicts or lists, so structure still lives
    in JSON strings;
  - bools are stored as int8;
  - it needs netCDF4 or h5netcdf at runtime, which are not core dependencies
    today.
- **A 9-line script using only `zipfile`, `json` and `numpy` reads the place
  fields and grid** from the zip.

## Decided

### Container: one zip file of JSON + `.npy` (call; backed by the spike)

- **Contents:**
  - `manifest.json`: format name, `format_version`, the writing package
    version, detector class, and an index of arrays (path → dtype, shape,
    dims, sha256).
  - `config.json`: the detector's `get_params()` as typed JSON.
  - `state.json`: fitted scalars and the structure of fitted objects, with
    references to arrays.
  - `arrays/…/*.npy`, loaded with `allow_pickle=False`.
- **Compression:** deflate level 1 for arrays over 4 KB; small members are
  stored. Level 1 is within 2% of level 6 and saves faster.
- **Why not netCDF4:** it adds a dependency, its group constraints are
  awkward, and it is slower to load and inspect (15–22 ms just to open). It
  is about 15% smaller only on spike payloads; the schema trimming below wins
  more.
- **Why not safetensors:** no compression, string-only metadata.
- **No new runtime dependency.** This matches `result_store.py`, which already
  writes `.npy` plus `manifest.json` with `format_version`.
- **Inspection without building a detector** (call):
  - `load_model` reads the whole file and closes it, leaving no open file
    handles. That matters for Spyglass on NFS and for copying or pickling a
    loaded detector.
  - A separate public `read_model_summary(path)` reads only the
    configuration, the environment grids and the per-unit summaries (place
    fields or mean rates), returns plain arrays and dicts, and doesn't touch
    KDE samples. The spike's 0.5 ms "inspect" times correspond to this path.

### File identity (call)

- Spyglass switches its model path from `.pkl` to `.nld`. Suggested suffix;
  the builder may pick another if it fits package conventions better.
- `load_model` detects the format from the file's first bytes, not its
  suffix: zip `PK\x03\x04` → new format, pickle → legacy path. Old Spyglass
  rows that point at `.pkl` files keep working.

### State model (call)

- **One explicit `to_state()` / `from_state(state, arrays)` per persisted
  component.** Components: the detector, Environment (with its PlaceGrid), the
  continuous and discrete transition and initial-condition config objects,
  ObservationModel, the 8 encoding models (typed by the TypedDicts from #177),
  `KDEModel`, `GaussianMixtureModel`, `MarkMixture`, `MarkReference`,
  `TrackGraphBasis`, `TensorSplineBasis`.
- **The state describes data, not class internals.** Field names in a file
  are part of the format and change only through a migration.
- **Types are resolved only through an explicit registry** that maps a stable
  name to a class. There is no `importlib` on strings from the file. An
  unknown type name is refused.
- **The registry is public.** (user) Users can define their own transition
  classes (the #176 Protocols), subclass detectors and pass custom
  likelihoods, all of which pickle saves today. Third-party code registers a
  class with a stable name plus `to_state`/`from_state` functions, through a
  small documented API with contract tests.
  - `save_model` refuses an unregistered component with an error naming it
    and saying how to register it.
  - `load_model` refuses a file naming a type that isn't registered in the
    current session, and says which package registers it.
  - A registered type evolves through its own `from_state` reading older
    states. The file-level `format_version` covers the package's schema only.
    (call: one migration system per owner, no second per-class axis inside
    the package)
- **Patsy formulas are checked against an allow-list grammar.** (user)
  Covariate-dependent discrete transitions store a formula string, and patsy
  evaluates it as Python when the design is rebuilt or new covariates are
  decoded; a formula calling `__import__('os')` was shown to run. A formula is
  parsed with `ast` and accepted only if it uses:
  - covariate names and numeric literals;
  - `+ - * / : ** ^` and parentheses;
  - the spline and transform functions the package documents (`bs`, `cr`,
    `cc`, `te`, `quantile_bs`, `cyclic_bs`, `center`, `standardize`, `C`,
    `I`, and a short list of `np.` functions such as `np.log`).

  The check runs at fit, so a non-conforming formula fails early with a clear
  message, and again at load before patsy sees the string. The exact
  allow-list is the builder's, drawn from the formulas the package and its
  tutorials use.
- **Store, don't derive, only what can't be rebuilt.** Rebuilt on load:
  - Environment geometry, from configuration + `edges_` + interior mask;
  - track-graph distances, `track_graphDD`, node DataFrames, the Laplacian
    cache;
  - the GLM spline design;
  - the dense continuous transition matrix, from the transition objects and
    the environment;
  - the covariate discrete-transition design, from the stored covariate
    columns.

  This needs a public way to rebuild an open-field Environment from stored
  edges and mask. The spike had to copy private code, so add one, e.g.
  `Environment.from_fitted_grid(...)` or a `PlaceGrid` constructor.
- **Deduplicate shared arrays by identity**: encoding weights shared with KDE
  models, GMM joint weights. Drop arrays that are all ones by construction
  (store a flag). Store encoding positions once.
- **Ragged data** (per-neuron or per-electrode samples) is stored as
  concatenated arrays plus offsets.
- **Tuple keys** of the encoding models, e.g. `("", 0)`, are stored as tagged
  key/value pairs. Each encoding model's reference to its Environment is
  stored by environment name and resolved to the reloaded object, so object
  sharing is preserved.

### Rebuild checks (call; prevents silent drift)

Every rebuilt structure is checked against a fingerprint saved with the
model. On a mismatch the model refuses to decode, with a "refit with this
version" message; it never decodes silently.

- **Tolerance, not exact hashes.** A rebuild through `exp`/`log` can differ in
  the last bits between the breeze A100 host and an arm64 Mac. The check must
  accept that, or files saved on the cluster would be refused on a laptop.
  Fingerprints are small float64 summaries, such as weighted column sums and
  sums of squares, compared at a tight relative tolerance (e.g. 1e-10). This
  is the pattern of `TensorSplineBasis.design_fingerprint` from #182.
  - Exact comparison remains right for stored inputs (bin edges, interior
    mask, which are stored, not rebuilt) and for each array's sha256 in
    `manifest.json`, which detects corrupted or tampered files.
- **Rebuilt, then fingerprinted:**
  - Environment geometry from stored edges and mask;
  - the GLM basis;
  - continuous transition blocks built from transition parameters
    (per block, so the structured and auto representations, which never
    build the dense matrix, are covered too);
  - the covariate design.
- **Stored, not rebuilt:** blocks that need data the file doesn't otherwise
  keep, for example `EmpiricalMovement`, which needs the training positions.
- **When checks run:** at first use for decoding, not at load. That is how
  #182's GLM check already works. A NumPy or patsy upgrade therefore never
  makes a file unreadable for inspection; it only refuses to decode with a
  basis that no longer matches.

### Versioning and migrations (call)

- **A file-level integer `format_version`**, starting at 1. A registry
  `MIGRATIONS[v]` maps the stored documents and arrays of version v to v+1;
  migrations run before any `from_state`.
- **Bump `format_version` for any change to stored names or meanings.** Adding
  an optional field with a default doesn't need a bump if the reader supplies
  the default; record that rule in CONTRIBUTING.
- **A file newer than the reader** fails with "written by non_local_detector ≥ X;
  upgrade to read it". This matters because Spyglass pins `<0.8`.
- **One golden file per `format_version`** and per detector family goes in
  `tests/compat_data/` (beside the legacy `.pkl` artifacts), and CI loads and
  decodes it.
- **Version 1 freezes at the first release that ships the format,** not
  when it merges to main. (call; the user decided no release for now)
  - Until then, v1's schema may change without migrations.
  - Its golden files are generated when it freezes. The plan includes that
    step, but not cutting the release.

### Legacy pickle path (call)

- `load_model` keeps reading pickles, through `_ModelUnpickler` and the
  existing backfills. Its docstring keeps the trust warning.
- A helper `convert_model(old_path, new_path)` rewrites a trusted `.pkl` in the
  new format. Spyglass can offer it, but doesn't need to: old files load as
  they are.
- **`convert_model` refuses legacy models that can't decode** (call): those
  fitted before rates were in Hz (0.6.x) and those using the removed
  `clusterless_kde_log`. They stay on the pickle path, which can inspect
  them.
  - Why: converting them would need optional legacy fields in v1, and would
    record fingerprints computed today as if they came from the original fit.
  - Converting a decodable model computes its fingerprints at conversion
    time. Its docstring says so.

### API (call)

- `save_model(filename)` writes the new format.
- `load_model(filename)` reads either format.

Neither signature changes. No `format=` switch is added, because a parallel
pickle writer is an anti-goal.

## Constraints

- **Python 3.10 floor.** No new runtime dependency.
- **Implementation order.** The work starts after the open PRs it builds on
  have merged, because they define the state being saved:
  - #177: typed encoding models;
  - #182: `TensorSplineBasis`;
  - #183/#184: `environments_`, PlaceGrid;
  - #185: no stashed detector state;
  - the likelihood package split and execution-settings PRs.
- **Spyglass** calls only `save_model`/`load_model`. Its change is the path
  suffix plus a pin to the non_local_detector release that ships this. That is
  coordinated with the 0.7.0 pin checklist in LorenFrankLab/spyglass#1618.
  The Spyglass change is part of this work, as a commit on #1618 or a
  follow-up PR. Cutting the nld release is not.
- **Stored-artifact compatibility** (`tests/models/test_stored_artifact_compatibility.py`)
  must keep passing for every legacy artifact.

## Left to the builder

- Exact JSON shapes, array paths and dimension names, within the rules above.
- How the `to_state`/`from_state` code is organized: methods on each class,
  or one serialization module with per-type functions. A single module may
  keep format concerns out of the scientific classes.
- Whether the PlaceGrid constructor or a classmethod is the public rebuild
  entry point.
- The deflate threshold and level, if measurements on real data suggest
  something better.
- Whether to memory-map uncompressed members.
- How golden format-v1 files are generated, and how to keep them small.

## Validation the plan must include

- **Round trip for all 8 algorithms × every detector class:** reloaded
  `predict` within 1e-6 of the original (exact equality expected on CPU), plus
  an equality check of the fitted state.
- **Real data:** one clusterless and one sorted real session (breeze GPU host;
  sessions in `/cumulus/edeno/state-space-playground`). Measure size, save,
  load and inspect time against pickle, and check decode agreement.
- **Refusal tests:**
  - an unknown or unregistered type name;
  - a tampered array (sha256);
  - a rebuild fingerprint mismatch at decode, while inspection still works;
  - a newer `format_version`;
  - a formula outside the allow-list, at fit and at load.
- **Registration hook:** a test-only custom transition and a detector
  subclass round-trip through a registration, and fail with the documented
  error without one.
- **Cross-platform:** a file saved on Linux x86_64 (breeze) decodes on
  macOS arm64, and the reverse, both within tolerance.
- **Legacy:** every `tests/compat_data` pickle still loads, and
  `convert_model` output loads and decodes the same.
- **No-nld readability:** the documented short snippet reading place fields
  and the grid runs in a venv without non_local_detector.

## Later, if asked

- An optional `to_datatree()` / netCDF export built from the same state, for
  DANDI and MATLAB users. It is cheap because the state code is
  container-independent.
- safetensors as a container, if memory-mapping very large KDE encodings
  matters.
