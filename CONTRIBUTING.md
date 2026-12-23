# Contributing

Contributions of all kinds are welcome: bug reports, documentation fixes, tests, and code. Please follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Issues

Search [existing issues](https://github.com/LorenFrankLab/non_local_detector/issues) first, then open a new one using the bug report or feature request form. For a bug, include the package, Python and JAX versions, whether you ran on CPU or GPU, and a minimal example, ideally on simulated data (`non_local_detector.simulate`). Please do not attach private recordings.

## Development setup

Fork and clone the repository, then install it with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/<your-username>/non_local_detector.git
cd non_local_detector
uv sync
uv run pre-commit install
```

`uv sync` installs the package in editable mode with the development dependencies pinned in `uv.lock`, so your tools match CI. Run everything through `uv run`. A conda environment is an alternative: create it from `environment.yml` (or `environment_gpu.yml` for a CUDA GPU) and run `pip install -e .`, but the locked versions are what CI checks.

## Running the tests

```bash
uv run pytest tests/test_public_api.py              # one file
uv run pytest tests/core -m "not slow"              # one directory, skipping slow tests
uv run pytest -k "random_walk"                      # by name
```

The full suite takes a long time; during development run the tests for the code you touched, and CI runs the rest.

### Test tiers and shards

The only marker is `slow` (declared in `pyproject.toml`, and `--strict-markers` is on). It takes a test off the pull-request tier, and is for:

- long statistical-recovery tests;
- compile-count and memory/workspace-budget guards;
- checks of the benchmark scripts;
- the multi-device subprocess test.

Everything else, including the golden regression tests and the EM monotonicity and convergence checks, runs on every pull request.

| Run | Configurations | Tests |
| --- | --- | --- |
| Pull request | Python 3.13 (locked), lowest dependencies (Python 3.10), latest dependencies (Python 3.13) | `-m "not slow"` in 4 shards each; coverage from the Python 3.13 locked shards |
| Pull request labelled `full-ci`, or changing numerical code | the same | the shards, plus one `-m slow` job each |
| Push to `main` | the same | the shards and the slow job; coverage from the Python 3.13 locked jobs |
| Weekly, manual dispatch, tags | Python 3.10–3.14 (locked), lowest and latest dependencies, macOS (allowed to fail) | the shards and the slow job |

The latest dependencies run on pull requests because CI resolves the newest releases (JAX above all) while the lock developers test with stays behind; new releases have broken code that passes with the lock.

A pull request runs the slow tier on its own when it changes numerical code: anything under `src/non_local_detector/likelihoods/` or `src/non_local_detector/model_checking/`, or `core.py`, `checkpointed_inference.py`, `transition_operators.py`, `continuous_state_transitions.py`, `discrete_state_transitions.py`, `_transition_estimation.py` or `initial_conditions.py` in `src/non_local_detector/`. The list is in the `tiers` job of `.github/workflows/test_package_build.yml`, which compares the pull request's merge commit with the base branch. For other changes the slow tier covers, such as EM in `models/`, add the `full-ci` label to the pull request (before or after opening it); every push to it then runs the slow tier too.

To run a tier or a CI shard locally:

```bash
uv run pytest -m "not slow"                         # the pull-request tier
uv run pytest -m slow                               # the slow tier
uv run pytest -m "not slow" --shard 2/4             # what the second CI shard runs
```

`--shard I/N` (defined in `tests/conftest.py`) keeps whole test files, in collection order, cut into N runs of about equal time by the per-test seconds in `tests/shard_durations.json`. Tests missing from that file still run, counted at the mean duration. To refresh it, download the durations the weekly run's Python 3.13 jobs upload and merge them (needs the [GitHub CLI](https://cli.github.com/) and [jq](https://jqlang.org/)):

```bash
gh run download <run-id> --pattern 'shard-durations-*' --dir /tmp/shard-durations
jq -S -s 'reduce .[] as $part ({}; . * $part)' /tmp/shard-durations/*/shard-durations.json > tests/shard_durations.json
```

`<run-id>` is a weekly or manually dispatched run of the "Test, Build, and Publish" workflow (`gh run list --workflow test_package_build.yml --event schedule`). By hand, `uv run pytest --store-shard-durations tests/shard_durations.json` writes the file from a full local run, timed on your machine instead of a CI runner.

Every warning is an error in the test suite, unless a test expects it (`pytest.warns`) or marks it incidental with a reason (`pytest.mark.filterwarnings`). Tests should be deterministic (fixed seeds) and use the shared fixtures in `tests/conftest.py`. New tests should say what they verify and fail when the behavior breaks.

### Test tolerances

Every closeness check in the tests is one of four kinds. Use the first that fits.

**(a) Exact invariants.** Where the code promises bit-identical results or an exact value, such as a partition that must reproduce the whole or a rate that must be exactly zero, use `EXACT` or `==`. Never for GPU float32, which differs between processes (GEMM autotuning, the A100's approximate float32 division).

**(b) Ordinary rounding.** Two computations of the same quantity that differ only in floating-point rounding (a reordered reduction, another code path or block size) use a named bound from `tests/conftest.py`. The bound depends on the dtype, not the platform.

| Bound | Value | Use |
| --- | --- | --- |
| `EXACT` | `rtol = atol = 0` | (a) above. |
| `FLOAT64_ROUNDING` | `rtol = 1e-12`, `atol = 1e-14` (about 4500 and 45 float64 eps) | Float64, on CPU and GPU. |
| `FLOAT32_ROUNDING` | `rtol = atol = 1e-6` (about 8 float32 eps) | Float32, on CPU and GPU. |
| `FLOAT64_RELATIVE`, `FLOAT32_RELATIVE` | the rounding bound's `rtol`, `atol = 0` | The default for positive probabilities and densities, and for any quantity of small magnitude: the rounding bounds' `atol` checks nothing at or below it and allows a 10% error at ten times it. Not for values that may be exactly zero. |

`tolerance(is_float64)` returns `FLOAT64_ROUNDING` if the compared values are float64 and `FLOAT32_ROUNDING` if they are float32; pass the values' dtype, such as `tolerance(dtype == np.float64)`, or `x64` in a test parametrized over JAX's 64-bit mode. A second argument replaces the float32 bound and `float64=` the float64 one, so `tolerance(is_float64, FLOAT32_RELATIVE, float64=FLOAT64_RELATIVE)` is relative-only for both. `approx(expected, bound)` is `pytest.approx` with a named bound, `assert_finite_allclose(actual, desired, bound)` also fails on NaN and infinity, and `assert_within(actual, desired, rtol=, atol=)` accepts an `atol` that differs between entries.

**(c) Accumulated rounding.** Rounding that a long sum or recursion accumulates, that cancellation leaves on a small result, or that an ill-conditioned solve amplifies can exceed the bounds above in correct code. Derive the bound from the operation, never from the observed error:

- `scaled(n_terms, dtype, scale, limit=...)` is `n_terms * eps * scale` absolute: `n_terms` operations on values up to `scale`, such as a sum of `n` terms that should cancel to zero, or the off-diagonal entries of `Q.T @ Q`.
- `conditioned(condition_number, dtype, limit=...)` is `condition_number * eps` relative, or absolute with `scale=`: a solve or inverse (`np.linalg.cond(matrix)`), or `exp(x)` (condition number `|x|`).

Pass the real term count, magnitude and condition number, computed in the test from its inputs where it can be. Both require `limit`, the largest bound the check accepts, justified independently of the values compared (such as the check's bound before it was derived), and fail if the derived bound exceeds it: a count, scale or condition number taken from a wrong result, such as a nearly singular matrix, would otherwise widen the bound until it checks nothing. If a check needs a factor much larger than its operation explains, that is a possible bug: report it, do not raise the factor.

**(d) Scientific or statistical accuracy.** A comparison with a reference implementation or oracle, an approximation, an optimizer's stopping point, a recovery from simulated data, or a position error in cm is a scientific choice, not rounding. Name it as a module constant with a one-line comment giving the reason for the value. Rounding that the test cannot derive, because its term counts and magnitudes are inside the code (a log-sum-exp over samples, an EM fit, an eigensolver), is named the same way, with the measured error and its ratio to the bound it misses.

- GPU float32 uses the same bounds as CPU float32; there is no looser GPU bound. A GPU float32 comparison that passes only near 1e-3 is almost always TF32: on Ampere and later GPUs, JAX runs float32 matmuls in TF32 by default. Fix it by passing `precision=jax.lax.Precision.HIGHEST` to the matmul (see [Dtypes](#dtypes)), not by loosening the bound.
- Changing a tolerance's value, like changing a convergence criterion or golden data, needs the maintainer's approval (see [Numerical changes](#numerical-changes)). Never assert a float32 difference measured on one machine as a bound: other CPUs and GPUs round differently.

## Code style

- [ruff](https://docs.astral.sh/ruff/) for linting and formatting, and strict [mypy](https://mypy.readthedocs.io/) on `src/non_local_detector/`. Add type annotations to every function.
- Docstrings are [numpydoc](https://numpydoc.readthedocs.io/en/latest/format.html) style and give array shapes and units, e.g. `(n_time, n_position_dims)` and seconds or Hz.
- Vectorize with NumPy or JAX rather than looping over arrays in Python.

<!-- --8<-- [start:array-annotations] -->
### Array annotations

Follow JAX's guidance (`jax.typing`, JEP 12049): lenient inputs, concrete outputs.

- NumPy-side code: inputs are `numpy.typing.ArrayLike` when the function converts them (`np.asarray`), outputs are `NDArray[<dtype>]` or `np.ndarray`. If a function needs an ndarray (`.shape`, `.ndim`, in-place use), annotate `np.ndarray`.
- JAX-side code: inputs are `jax.typing.ArrayLike`, outputs are `jax.Array`. Never write `jnp.ndarray`, which is only an alias of `jax.Array`. Do not accept lists or tuples in place of arrays in jitted code.
  If the body calls array methods (`.dtype`, `.sum`, indexing), which the scalar members of `jax.typing.ArrayLike` lack, annotate inputs `jax.Array | np.ndarray` instead (as `core.py` does with its `ConcreteArray` alias).
- Dtypes are `DTypeLike` (`numpy.typing` or `jax.typing`, matching the side).
- Keep a list type where the API takes a list of per-neuron or per-electrode arrays. For an input the function converts, write `Sequence[ArrayLike]`: `list` is invariant, so a `list[ArrayLike]` parameter rejects a caller's `list[np.ndarray]`.
- Shapes go in the NumPy-style docstring, e.g. `(n_time, n_position_bins)`, not in the annotation.
<!-- --8<-- [end:array-annotations] -->

Run all of the checks, the same ones CI runs, with:

```bash
uv run pre-commit run --all-files
```

or individually: `uv run ruff check src/ tests/`, `uv run ruff format src/ tests/`, `uv run mypy`.

## Dtypes

- The HMM drivers (`chunked_filter_smoother`, `most_likely_sequence`, their covariate-dependent variants and `checkpointed_forward_backward`), which the detectors use, run inference in float32. They cast their inputs to their `dtype`, float32 by default, so float64 inputs are rounded. The jit-composable passes (`filter`, `smoother`, `viterbi` and their covariate-dependent variants) compute in the dtype of their inputs. A driver given `dtype=np.float64` runs in float64, and raises `ValidationError` when JAX's 64-bit mode is off instead of silently computing in float32.
- Products with a transition or state-aggregation matrix pass `precision=jax.lax.Precision.HIGHEST`. The default CUDA precision (TF32) rounds float32 matmuls to about 1e-3 relative, so CPU and GPU results would disagree.
- Host-side estimation that needs float64, such as the discrete-transition M-step, runs inside `discrete_state_transitions._float64_jax()`, a scoped float64 context, so it does not depend on the global 64-bit mode. Its results are cast to the working dtype when they enter inference.
- Results keep the working dtype whatever the global 64-bit mode. Give constants an explicit dtype: `jax.nn.one_hot`, `jnp.zeros` and `jnp.asarray` of Python or NumPy float64 values default to float64 under 64-bit mode and would promote float32 inputs.
- Long sums whose accuracy matters, the marginal log likelihood and the checkpointed transition counts, are accumulated in float64 on the host.

## Numerical changes

This package produces scientific results, so a change that alters numbers needs more care than one that does not.

- A refactor must leave outputs unchanged (to floating-point noise, about 1e-14). Compare outputs before and after.
- A deliberate algorithm change should stay within about 1e-10 of the old results, or come with a justification for the larger difference.
- After touching the HMM algorithms, likelihoods, transitions or initial conditions, check the invariants: posteriors sum to one, transition matrices are row-stochastic, log-probabilities are finite, covariances are positive semi-definite, and likelihoods are non-negative.
- The golden regression tests (`tests/test_golden_regression.py`, pickled data in `tests/golden_data/`) pin known-good outputs. Do not regenerate their data to make a failing test pass. If a difference is intended, explain in the pull request what changed, by how much, why it is correct, and which invariants still hold, and a maintainer will approve updating the data.
- Do not loosen tolerances or convergence criteria without the same explanation.
- After changing JAX code, check for unexpected recompilation, NaN/Inf in outputs, and unchanged shapes. If you changed GPU-specific paths, run the relevant tests on a CUDA machine.

## Adding a likelihood algorithm

A likelihood algorithm is a fit and a predict function registered in `_SORTED_SPIKES_ALGORITHMS` or `_CLUSTERLESS_ALGORITHMS` of `non_local_detector.likelihoods`; a detector can only select a registered name.

- The fit returns its encoding model as a plain dict. Describe it with a `TypedDict` derived from `SortedSpikesEncodingModel` or `ClusterlessEncodingModel` (`non_local_detector.likelihoods.encoding_model`) and annotate the fit with it, so mypy checks the returned keys and values. Set `algorithm` to the registered name.
- The detector calls `predict(position_time, position, *spike_data, **encoding_model, ...)`. After the data arguments every fit and predict parameter is keyword-only, and predict declares every key of the encoding model (no `**kwargs`), including fit diagnostics it does not use.
- Annotate the data arguments as the protocols `SortedSpikesFit` / `ClusterlessFit` and `SortedSpikesPredict` / `ClusterlessPredict` of `non_local_detector.likelihoods` type them (the records' `fit` and `predict` fields have these types, so mypy checks the detector's calls): `position_time`, `position` and `weights` are `ArrayLike`, and `spike_times` and `spike_waveform_features` `Sequence[ArrayLike]`. The detector passes NumPy arrays; convert at entry with `as_array` and `as_arrays` from `likelihoods.common`, which keep a JAX array as is (a sharded input must not be gathered to the host) and convert any other array-like with `np.asarray`. Predict must accept `position_time=None` and `position=None` when `is_local` is False, because a detector whose states read no position (no Local state, no non-local position penalty) passes None for both; read them on the local path through `require_position`, which raises `ValidationError` for None.
- Predict returns float32 with shape `(n_rows, n_interior_bins)`, or `(n_rows, 1)` when `is_local`; a detector raises `ValidationError` for any other shape, and `DataError` for a NaN or `+inf` once a pass has seen one. No check can tell whether the values mean what they must:
  - The log likelihood is absolute, `Σ n log(λΔt) − λΔt` over the neurons with rates in Hz, not relative to a position-free rate or the row's maximum. No-Spike is compared against that reference, so a row correct only up to a constant moves probability between states. A spike-free row is `−ΣλΔt`: at most 0 and proportional to the bin's duration, which `tests/likelihoods/test_likelihood_cross_model.py` checks for every registered algorithm.
  - Values are finite. `-inf` means the state is impossible; a row of all `-inf` is only logged, and a pass under `jax.jit` cannot raise.
- The fit calls `prepare_encoding_support` (`non_local_detector.encoding_time`), which it passes `weights` and `_encoding_support`. Spike counts use the `weights` it returns and occupancy the `exposure_weights`: weights multiply each sample's exposure in seconds, so a fit that ignores them counts time the detector left out.
- Register a `LikelihoodAlgorithm(fit, predict, EncodingModelType)`, or for clusterless data a `ClusterlessLikelihoodAlgorithm` with its `mark_reference_scale` (a function of the fit parameters whose defaults equal the fit's, which the contract tests check) and, if model checking supports it, the name of its intensity class in `model_checking._clusterless_models` (`electrode_intensity`).
- Name in `execution_settings` the fit parameters that only control how predict runs, such as block sizes, memory budgets and `disable_progress_bar`. The fit records them in the encoding model, and a detector passes predict the value its current algorithm params set, so they can change without refitting.
- `tests/likelihoods/test_algorithm_contract.py` checks every registered algorithm against these rules. Add the new name to its `_CHANGED_FIT_PARAMETER` (a fit parameter that is not an execution setting, which prediction must ignore until the next fit; the test raises `KeyError` without it) and, if it has execution settings beyond `disable_progress_bar`, to `_CHANGED_SETTINGS` and `_INVALID_SETTINGS`.
- The detector-level tests fit every registered algorithm through `tests/models/_helpers.py`'s `_decoder` on small fixtures; add parameters there if the defaults do not fit them (as the sorted GLM's knot spacing and the clusterless GMM's component counts do).
- List each new class that its encoding model holds (a fitted density model, a basis) in `model_format/_builtins.py` with its fields, or `save_model` refuses the fitted detector (see "Saved-model format").
- Add the algorithm to the user-facing lists, the likelihood models in `README.md` ("Architecture") and the likelihood table in `docs/getting-started/core-concepts.md`; the contract tests check that both name every registered algorithm.

## Adding a transition

A continuous transition, a discrete transition or an initial-condition class is any class with the methods of its protocol: `ContinuousTransition` (`non_local_detector.continuous_state_transitions`), `DiscreteTransition` (`non_local_detector.discrete_state_transitions`) or `ContinuousInitialCondition` (`non_local_detector.initial_conditions`). The detectors also rely on these rules, which the protocols cannot express:

- `make_state_transition(environments, context=None)` returns the block between two spatial states (or two one-bin states) over every place bin, interior or not: shape `(n_source_bins, n_destination_bins)`, finite, nonnegative, each row summing to at most 1 (0 for a bin nothing can leave), with the mass of an interior bin's row on interior destination bins: the model holds no exterior bins, so a fit that builds the dense block refuses mass on one (a row's sum below 1 is otherwise taken to be mass leaving the model). The detectors set a block between a one-bin state (No-Spike, or Local without `local_position_std`) and a spatial state without calling it, from the declared destination environment (`environment2_name` when the class has it, else `environment_name`).
- A continuous transition gets a structured operator (`transition_representation="structured"` or `"auto"`) only if its class body defines `structured_block`, `dense_block_shape` and `graph_distance_environment` (`transition_operators.SupportsStructuredBlock`; `_EnvironmentBlock` gives the last two for a transition within one environment). `structured_block` returns one of the package's block classes, equal to `make_state_transition`'s block, or raises `UnsupportedTransitionError` for a configuration that has none. An inherited `structured_block`, or a `make_state_transition` assigned on an instance, is ignored and the transition is planned densely, since the subclass may change the block.
- An instance holds only its configuration: every attribute is an `__init__` argument, so `type(obj)(**vars(obj))` rebuilds it (Spyglass stores parameters this way), and a fit adds no attributes, such as the environment it was built on.
- A discrete transition's `make_state_transition(covariate_data)` returns an `InitialDiscreteTransition` whose shape and coefficients match `is_stationary` and `n_states` and whose rows, at every time, are nonnegative and sum to 1, which a fit checks; an initial-condition class returns one value per place bin of the state's environment (shape `(1,)` for a state without place bins), nonnegative and summing to 1 over the interior bins.
- List each new class in `model_format/_builtins.py` with its fields, or `save_model` refuses a detector that holds it (see "Saved-model format").

`tests/transitions/test_transition_contract.py` finds every class in those three modules and checks it against these rules on a 1-D grid, a 2-D grid with holes and a track graph, so adding a class needs no test edit: the test checks the instance its default constructor builds. A class whose constructor needs arguments is skipped until it has an entry in the test's `CONTINUOUS_CONFIGURATIONS`, `DISCRETE_CONFIGURATIONS` or `INITIAL_CONDITION_CONFIGURATIONS`, which can also add settings worth checking beyond the defaults.

## Saved-model format

`save_model` writes the format of `non_local_detector.model_format`, and every later release must read the files earlier ones wrote. The stored names are the format: the file names of the detector's fitted state (`_STORED` in `model_format/_detector.py`), the fields each saved class stores (`model_format/_builtins.py`) and the fixed `nld.` type names listed there.

- Renaming or removing a stored name, or changing what a stored value means, needs a `FORMAT_VERSION` bump and an entry in `MIGRATIONS` that rewrites the stored documents and arrays of the previous version.
- A new stored field needs a default so that files written before it load: give it in the type's `"defaults"` option in `model_format/_builtins.py`. A field missing without a default raises `DataError`. A new `_STORED` name needs no default: a file without it loads with the attribute unset, so code reading the attribute allows for that. `_REQUIRED_STATE` lists only what rebuilding a model dereferences; adding a name there needs a migration, because older files lack it. An older release ignores the names it does not read, with a `DataQualityWarning`.
- Loading rebuilds environment grids, continuous transitions and covariate designs and requires them to match the saved fingerprints to a relative 1e-6. A change to that rebuilding code larger than 1e-6 relative locks out every saved model: it needs a format migration, or a changelog note that such models must be refit.
- A new class that a detector's parameters or fitted state can hold must be listed in `model_format/_builtins.py` with its fields, or `save_model` refuses it. `tests/model_format` checks the listed fields against each dataclass.
- Every format version has one small file per detector family in `tests/compat_data/format_v<N>/` (written by `tests/compat_data/generate_saved_model_files.py`), which `tests/model_format/test_frozen_files.py` loads and decodes against the decode saved with it. Never regenerate them; a new format version adds its own directory and test cases.

## Changelog

Add an entry under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md) for every user-visible change (new features, behavior changes, fixes, deprecations). Say what changed for users, and mark changes that alter results.

## Pull requests

1. Create a branch from `main`.
2. Make small, self-contained commits, one logical change each.
3. Add or update tests and docstrings, and update documentation and the changelog.
   Preview the documentation site with `uv sync --group docs && uv run mkdocs serve`.
4. Run `uv run pre-commit run --all-files` and the relevant tests.
5. Open a pull request and fill in the template. Link the issue it fixes. CI runs the lint, type, test (several Python versions and dependency ranges) and packaging jobs, and all must pass before merging.
