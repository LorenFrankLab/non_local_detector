# Result layout

`predict` and `estimate_parameters` return an [xarray](https://docs.xarray.dev)
`Dataset`. This page lists its dimensions, coordinates, data variables and
attributes, for single- and multi-state models, for each `return_outputs`
option, and for dense and checkpointed inference
([Checkpointed prediction](performance_prediction.md)). Dense and checkpointed
results have the same layout apart from the differences noted here. The
test suite checks the tables on this page against the results the package
builds.

## Dimensions

| Dimension | Length | Absent when |
| --- | --- | --- |
| `time` | Returned decode bins: every bin of `time_edges`, or the bins `selected_intervals` selects in checkpointed mode | Never |
| `state_bins` | The (state, position bin) pairs the model computes: the bins on the track interior of each state's environment, and one bin for each state without a position | Checkpointed `output_mode="compact"` |
| `states` | Discrete states | The model has one state (decoders) |

A single-state model, such as `SortedSpikesDecoder` or `ClusterlessDecoder`,
has no `states` dimension: its state probabilities are `(time,)` and its
`states`, `environments` and `encoding_groups` coordinates are scalars. Use
`np.atleast_1d(results.coords["states"].values)` to get the state names as an
array for any model.

## Coordinates

| Coordinate | Dimension | Present in | Meaning |
| --- | --- | --- | --- |
| `time` | `time` | All | Bin centers, in seconds |
| `time_bin_start`, `time_bin_end` | `time` | All | Bin edges, in seconds |
| `time_bin_width` | `time` | All | `time_bin_end - time_bin_start`, in seconds |
| `time_bin_end_inclusive` | `time` | All | True only for the final bin of the decode grid, which owns its right edge |
| `is_missing` | `time` | All | Bins decoded without a likelihood: the `is_missing` you passed, plus bins without tracked position for models that need position |
| `source_row` | `time` | Checkpointed | Each row's index in the full decode grid, so selected rows can be placed in the recording |
| `states` | `states` | All | State names |
| `environments` | `states` | All | Each state's environment name |
| `encoding_groups` | `states` | All | Each state's encoding group |
| `state_bins` | `state_bins` | With `state_bins` | A MultiIndex with levels `state` and the position dimensions: `position` in 1-D; `x_position`, `y_position` in 2-D; `z_position`, ... beyond |
| `state_ind` | `state_bins` | With `state_bins` | Each bin's index into `states` (the detector's `state_ind_`) |
| `environment` | `state_bins` | With `state_bins` | Each bin's environment name: `environments` at the bin's `state_ind` |
| `place_bin_ind` | `state_bins` | With `state_bins` | Each bin's row in its environment's full place grid (`place_bin_centers_`, `is_track_interior_.ravel()`), and `-1` for the bin of a state without a position |

"With `state_bins`" means dense results and checkpointed spatial results.

The states, their environments, encoding groups and bins are those the
detector was fitted with (`detector.state_space_`), so changing `state_names`
or `observation_models` with `set_params` after fitting does not relabel
results until the next fit.

Results hold only the state bins the model computes. A place bin off the
track interior (outside a 2-D arena, or in the gap a 1-D track graph leaves
between edges) has no state bin, so the arrays along `state_bins` hold no
padding. The `state_bins_layout` attribute names this layout,
`"track_interior"`, and [Every place bin](#every-place-bin) gives the way
back to an array with a column for every place bin.

States without a position (No-Spike, and Local unless `local_position_std` is
set) have one bin each, with NaN position. Unstacking `state_bins` puts that
bin at the last position; `non_local_detector.analysis.get_spatial_posterior`
leaves those states out, and `get_position_posterior` also sums over the states
that remain. `maximum_a_posteriori_estimate` and `get_map_speed` accept any of
these layouts.

A position means nothing in another environment, so `get_position_posterior`,
everything that reduces to position through it, and
`get_conditional_non_local_posterior` refuse a posterior whose
states with a position are in more than one environment. Select one first:
`results.isel(state_bins=results.environment == "A")` works on results or a
posterior. `get_spatial_posterior` gives each state's `environment` along
`state`, so its per-state grids are refused the same way until you select with
`.sel(state=[...])`. Results saved before `environment` existed cannot be told
apart and are summed, as they were.

`state_ind`, `environment` and `place_bin_ind` are plain (non-index)
coordinates along `state_bins`, so
`results.acausal_posterior.unstack("state_bins")` keeps them as coordinates
over `(state, *position)`, NaN where a state has no bin. Drop them first if
you do not want them:
`results.acausal_posterior.drop_vars(["state_ind", "environment", "place_bin_ind"]).unstack("state_bins")`.
`get_spatial_posterior` drops `state_ind` and `environment`, keeping each
state's `environment` along `state` and each bin's `place_bin_ind` over
`(state, *position)`, `-1` where a state has no bin.

Bins follow the `time_bin_convention` attribute: each bin is closed on the left
and open on the right, except the final bin of the decode grid, which is closed
on both sides. See [Time bins and rates](time_grid_migration.md).

## Data variables

Variables along `state_bins` are float32 and hold a value at every bin: each
row of a posterior sums to 1 over `state_bins`. State probabilities are
float32 with JAX's default precision.

| Variable | Dimensions | Added by `return_outputs` | In compact results | Meaning |
| --- | --- | --- | --- | --- |
| `acausal_posterior` | `(time, state_bins)` | Always | No | Probability of each state and position given all the data (smoother) |
| `acausal_state_probabilities` | `(time, states)` | Always | Yes | Probability of each state given all the data |
| `causal_posterior` | `(time, state_bins)` | `"filter"` | No | Probability given the data up to each bin (filter) |
| `causal_state_probabilities` | `(time, states)` | `"filter"` | Yes | State probability given the data up to each bin |
| `predictive_state_probabilities` | `(time, states)` | `"predictive"` | Yes | State probability given the data before each bin (one-step-ahead prediction) |
| `predictive_posterior` | `(time, state_bins)` | `"predictive_posterior"` | No | One-step-ahead predicted probability of each state and position |
| `log_likelihood` | `(time, state_bins)` | `"log_likelihood"` | No | Log likelihood of each bin's spikes at each state bin |

The column "Added by `return_outputs`" lists the option that adds each
variable, alone or in any collection (list, tuple, set); `return_outputs="all"` adds every one.
Checkpointed compact results accept only `"filter"` and `"predictive"`, and
hold only the variables marked "Yes".
For a single-state model, the `(time, states)` variables are `(time,)`.

Checkpointed spatial results read their `state_bins` variables lazily from the
store at `result_path`; one read larger than `max_read_bytes` raises an error.

## Attributes

| Attribute | Type | Present in | Meaning |
| --- | --- | --- | --- |
| `marginal_log_likelihoods` | float64 array | All | Marginal log likelihoods, one-dimensional: one for `predict`, one per E-step for `estimate_parameters` (the last is the final decode's) |
| `time_bin_convention` | str | All | `"left_closed_right_open_final_closed"` |
| `time_units` | str | All | `"seconds"` |
| `non_local_detector_version` | str | All | Version that made the result |
| `state_bins_layout` | str | All | Which bins `state_bins` lists: `"track_interior"`, the bins the model computes (see [Every place bin](#every-place-bin)) |
| `em_transition_representation` | str | `estimate_parameters` | `"dense"` or `"structured"` EM |
| `em_objectives`, `em_previous_objectives` | float64 array | `estimate_parameters` | The objectives EM's convergence checks compare (see `estimate_parameters`) |
| `em_n_chunks` | int | Dense EM | Chunks of the dense E-step |
| `em_chunk_size`, `em_replay_cache_bytes` | int | Structured EM | Checkpoint chunk rows and replay cache of the E-step |
| `inference_mode`, `output_mode` | str | Checkpointed | `"checkpointed"`; `"compact"` or `"spatial"` |
| `conditioning` | str | Checkpointed | How selected rows are conditioned: `"whole_recording"` |
| `whole_recording_conditioning` | bool | Checkpointed | True: selected rows are conditioned on the whole recording |
| `recording_rows`, `n_recording_bins` | int | Checkpointed | Bins in the full decode grid |
| `transition_representation` | str | Checkpointed | Transition representation the decode used |
| `dtype`, `state_probability_dtype`, `evidence_accumulation`, `evidence_dtype` | str | Checkpointed | Precision of the outputs and of the log-evidence sum |
| `n_degenerate` | int | Checkpointed | Rows whose filter was degenerate, over the full decode grid. Results saved by earlier versions also carry `n_nan` and `nan_row_mask_hex`; a NaN or `+inf` log likelihood now raises `DataError` instead |
| `degenerate_row_mask_hex`, `diagnostic_row_mask_encoding` | str | Checkpointed | Those rows as a bit mask over the full decode grid |
| `diagnostics_are_global` | bool | Checkpointed | True: the diagnostics cover the full decode grid |
| `max_chunk_rows`, `likelihood_evaluations`, `checkpoint_bytes`, `checkpoint_cache_entries`, `replay_cache_bytes`, `replay_cache_device_bytes` | int | Checkpointed | Run diagnostics; the last two are the bytes of rows kept in host and device memory |
| `global_gradients_supported` | bool | Checkpointed | Run diagnostic |
| `_native_metadata` | dict | Checkpointed | Internal labels for reopening the store; `save_results` drops it |

Arrays are NumPy arrays and the other types are Python's.

`estimate_parameters` with a `result_path` returns a checkpointed result, with
both the EM and the checkpointed attributes.

## Every place bin

An environment's grid covers the bounding box of the positions it was fitted
on, and the model computes only the bins on the track interior
(`environment.is_track_interior_`). Results list those bins, in the order of
the grid. `place_bin_ind` gives each bin's row in its environment's full grid,
the order of `place_bin_centers_`, `place_bin_centers_nodes_df_` and
`is_track_interior_.ravel()`:

```python
# A detector with one environment; with several, take each state's bins and
# its own environment (results.environment names it).
environment = detector.environments_[0]
on_track = results.isel(state_bins=results.place_bin_ind >= 0)
centers = environment.place_bin_centers_[on_track.place_bin_ind.values]
```

`non_local_detector.analysis.to_full_grid` pads results, a selection of them
or one variable to every place bin, NaN at the bins off the track. This is the
layout earlier versions returned, with the same coordinates and values:

```python
from non_local_detector.analysis import to_full_grid

padded = to_full_grid(results, detector)  # state_bins: detector.n_state_bins_
posterior = to_full_grid(results.acausal_posterior.sel(time=slice(10.0, 12.0)), detector)
```

It takes the fitted detector, or the fitted environment or environments of
the results' states. The padded results have no `place_bin_ind` (their bins
are the rows of the grid) and a Dataset's `state_bins_layout` is
`"full_grid"`. Variables read lazily from a checkpointed store or a netCDF
file stay lazy, and a padded read is bounded by `max_read_bytes`. Results
already in the padded layout are returned unchanged, so the call is safe on
files of either layout.

Pad before selecting one state with `.sel(state=name)`, which drops the
labels that place the bins, or select with
`results.isel(state_bins=results.state == name)`, which keeps them. Pad only
what you need: the padded array has a column for every bin of the bounding
box, which for a maze in a large arena can be several times the bins on the
track.

The analysis and plotting functions of this package take either layout.
Those given the environment or the detector (`get_trajectory_data`,
`get_conditional_non_local_posterior`, `plot_non_local_model`, the decoding
movie and the FigURL views) place the bins on the environment's grid
themselves. `get_spatial_posterior`, `get_position_posterior` and a raw
`unstack("state_bins")` are not given the environment: on results they
return a grid over the positions that occur among the bins, without a row or
column that is wholly off the track, so pad first when you need the
environment's grid, as `imshow` and `pcolormesh` with
`environment.edges_` do. `get_position_posterior` keeps `place_bin_ind`
along the position dimensions (`-1` where the grid has no bin on the track),
and `get_map_speed`, `sample_posterior` and `get_HPD_spatial_coverage` use
it to match the bins to full-grid arrays (node ids, bin edges, bin widths).

## Saving and loading

`save_results(results, "results.nc")` writes netCDF, which cannot hold a
MultiIndex: it stores the `state_bins` levels as plain coordinates, booleans
in attributes as integers, and drops `_native_metadata`. It records the dtype
of every integer variable and coordinate in the file's
`non_local_detector_integer_dtypes` attribute, because netCDF3 (written when
neither netCDF4 nor h5netcdf is installed) stores int64 as int32, and the
type of every boolean, integer, float and numeric-array attribute in its
`non_local_detector_attribute_types` attribute, because netCDF reads a
boolean back as an integer, an integer or float as a NumPy scalar and a
one-element array as a scalar. An array attribute of strings or bytes comes
back as netCDF4 reads it, a list of strings (netCDF3 cannot store one).
`load_results("results.nc")` rebuilds the `state_bins` MultiIndex, keeping
`state_ind` as an integer coordinate along it, gives the integer variables and
coordinates (`state_ind`, `encoding_groups`, checkpointed `source_row`) their
recorded dtypes, unless a variable was changed to a non-integer dtype after
saving, and gives the attributes their recorded types (the types in the table
above). The MultiIndex's `state` level holds objects, as in the results
saved; other string coordinates come back as xarray reads them (fixed-width
strings from netCDF4). Files saved by earlier versions, which did not record
attribute types, keep the attributes netCDF reads, except that
`marginal_log_likelihoods` is made one-dimensional. The netCDF data are read lazily, and closing the returned dataset
(or leaving a `with` block) closes the file. `load_results(result_path)`
reopens a checkpointed store with lazy arrays.

`save_results` writes the file beside its destination and replaces the
destination once complete, so a failed save leaves an existing file
unchanged. netCDF writes each variable whole, so saving a checkpointed
result whose lazily read variable is larger than its `max_read_bytes` is
refused before anything is written: keep the store directory, which
`load_results` reopens, save a selection, or reopen the store with a larger
`max_read_bytes`.

## Most likely sequence

`most_likely_sequence` returns a pandas `DataFrame` indexed by `time`, with
one row per bin and columns `state`, the position dimensions, `environment`
and `encoding_group_names` for the most likely state bin.

## Code written for padded results

Up to 0.6.9, and on `main` until this layout, `state_bins` listed every place
bin of each state's environment, and variables along it were NaN at the bins
off the track. A result without a `state_bins_layout` attribute is in that
layout: files saved by those versions load as they did.

**Keep the padded layout.** One call after `predict`, `estimate_parameters`
or `load_results` gives what those versions returned, and does nothing to a
result already padded:

```python
from non_local_detector.analysis import to_full_grid

results = to_full_grid(results, detector)
```

**Per-bin arrays of the detector.** `initial_conditions_`,
`state_ind_` and the other arrays of shape `(n_state_bins,)` cover every
place bin. Select the computed bins to label them with the results'
`state_bins`:

```python
# Before
results["initial_conditions"] = xr.DataArray(
    classifier.initial_conditions_,
    dims=("state_bins",),
    coords={"state_bins": results.coords["state_bins"]},
    name="initial_conditions",
)
# After
results["initial_conditions"] = xr.DataArray(
    classifier.initial_conditions_[classifier.is_track_interior_state_bins_],
    dims=("state_bins",),
    coords={"state_bins": results.coords["state_bins"]},
    name="initial_conditions",
)
```

`results["initial_conditions"] = ("state_bins", values)` labels the same
array with the results' `state_bins` and avoids the `DeprecationWarning`
xarray raises, in either layout, when a variable that carries the MultiIndex
is assigned.

**A bin index into full-grid arrays.** An `argmax` over the results' bins
counts the computed bins, not the rows of `place_bin_centers_`,
`place_bin_centers_nodes_df_` (`node_id`, `edge_id`, `linear_position`) or
`is_track_interior_`. Map it through `place_bin_ind`:

```python
from non_local_detector.analysis import get_position_posterior

posterior = get_position_posterior(results.acausal_posterior)
# Before (1-D): the most likely bin's row in the environment's grid
map_bin = posterior.argmax("position").values
# After
map_bin = posterior.place_bin_ind.values[posterior.argmax("position").values]

node_id = environment.place_bin_centers_nodes_df_.node_id.values[map_bin]
map_position = environment.place_bin_centers_[map_bin]

# Before (2-D)
map_bin = posterior.stack(bin=("x_position", "y_position")).argmax("bin").values
# After
bins = posterior.stack(bin=("x_position", "y_position"))
map_bin = bins.place_bin_ind.values[bins.argmax("bin").values]

# Before: the most likely of the detector's state bins
state_bin = results.acausal_posterior.argmax("state_bins").values
# After
computed = np.flatnonzero(detector.is_track_interior_state_bins_)
state_bin = computed[results.acausal_posterior.argmax("state_bins").values]
```

The coordinates need no index: `maximum_a_posteriori_estimate` returns the
most likely position, and `results.state_bins[i]`, `results.state_ind[i]` and
`results.place_bin_ind[i]` describe bin `i` in either layout.

**A mask over every bin.** Results already hold only the bins a full-grid
mask selected, so drop the mask:

```python
# Before
on_track = results.acausal_posterior[:, detector.is_track_interior_state_bins_]
# After
on_track = results.acausal_posterior
```

A mask over one environment's grid, such as
`posterior.where(environment.is_track_interior_)` or
`posterior.values[:, ~environment.is_track_interior_.ravel()] = np.nan`, needs
a posterior over that grid: pad first, as below.

**`imshow` and `pcolormesh`.** A posterior over the bins on the track is not
a regular grid (a 1-D track graph has gaps between edges, an arena has rows
and columns off the track), so pad what you draw to the environment's grid:

```python
from non_local_detector.analysis import get_position_posterior, to_full_grid

padded = to_full_grid(results.acausal_posterior.sel(time=time_slice), detector)
posterior = get_position_posterior(padded)  # (n_time, *environment.centers_shape_)

# 1-D
plt.pcolormesh(posterior.time, environment.place_bin_centers_.squeeze(), posterior.T)
# 2-D, one time bin
x_edges, y_edges = environment.edges_
plt.pcolormesh(x_edges, y_edges, posterior.isel(time=0).T)
```

A raw `unstack("state_bins")` of results still puts the probability of the
states without a position on the last position of the unstacked grid. That
grid now spans only the positions of the bins on the track, so in 2-D the
probability lands at the largest x and y of any track bin, where it used to
land in the padding, off the track. `get_spatial_posterior` and
`get_position_posterior` leave those states out, as before. A most likely
position taken from `unstack("state_bins").sum("state")` therefore reads as a
bin on the track wherever those states hold most of the probability; take it
from `get_position_posterior(results.acausal_posterior)` instead.

**Files of both layouts.** The attribute tells them apart, and `to_full_grid`
brings either to the padded layout:

```python
results = detector.load_results("results.nc")
if results.attrs.get("state_bins_layout") == "track_interior":
    ...  # the bins the model computes, with `place_bin_ind`
else:
    ...  # saved by an earlier version, or padded: every place bin

results = to_full_grid(results, detector)  # every place bin, either way
```

A checkpointed store written by an earlier version also loads padded, as it
did.

**Variables you add.** `to_full_grid` pads every floating-point variable along
`state_bins` with NaN, including ones you stored with the results. A
detector's `initial_conditions_` is 0 at the bins off the track, so its padded
copy is NaN where the detector's array is 0.

**Sums.** The values are the same in both layouts, but a float32 sum over
bins (over `state_bins`, or over a state's positions after unstacking) can
differ in the last place, because the terms are grouped by where they fall
among the NaN a sum skips. Summing over `state` at each position, as
`get_position_posterior` does, gives the same values in both.
