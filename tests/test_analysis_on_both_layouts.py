"""Analysis, plotting and model checking give one answer on both layouts.

Results list the state bins a model computes; results saved by earlier
versions, and those ``to_full_grid`` returns, list every place bin. Each
function here is given the same decode in both layouts.
"""

import matplotlib as mpl
import numpy as np
import pytest
import xarray as xr

from non_local_detector.analysis import (
    get_map_speed,
    get_position_posterior,
    get_spatial_posterior,
    get_trajectory_data,
    maximum_a_posteriori_estimate,
    sample_posterior,
    to_full_grid,
)
from non_local_detector.analysis.posterior import _on_environment_grid
from non_local_detector.model_checking import (
    get_highest_posterior_threshold,
    get_HPD_spatial_coverage,
)
from tests.models._layout_cases import CASES, build_case
from tests.visualization.test_figurl_1D_states import (
    _load_figurl_1d_with_stub_sortingview,
)
from tests.visualization.test_figurl_2D_overflow_guard import (
    _load_figurl_2d_with_stub_sortingview,
)

mpl.use("Agg")
import matplotlib.pyplot as plt

pytestmark = [
    # The two-environment case jumps between environments once.
    pytest.mark.filterwarnings("ignore:Tracking moves up to"),
]


@pytest.fixture(scope="module")
def decodes():
    """``{case: (model, data, results, padded)}``: each decode in both layouts."""
    decoded = {}
    for case in CASES:
        model, fit, predict = build_case(case)
        results = model.fit(**fit).predict(**predict)
        decoded[case] = (model, predict, results, to_full_grid(results, model))
    return decoded


@pytest.fixture(params=["track_graph", "open_field", "decoder"])
def one_environment(request, decodes):
    """A decode in one environment."""
    return decodes[request.param]


def _position_posterior(results):
    """As Spyglass reduces a posterior to position."""
    return results.acausal_posterior.unstack("state_bins").sum("state")


def test_position_posteriors_place_on_the_environments_grid(one_environment):
    """Reduced to position, the computed bins are those of the full grid's
    posterior that are on the track; the rest of the grid holds no mass."""
    model, _, results, padded = one_environment
    environment = model.environments_[0]
    expected = get_position_posterior(padded.acausal_posterior)
    on_track = get_position_posterior(results.acausal_posterior)

    assert on_track.size < expected.size
    assert expected.shape[1:] == environment.is_track_interior_.shape
    xr.testing.assert_identical(_on_environment_grid(on_track, environment), expected)
    assert _on_environment_grid(expected, environment) is expected
    np.testing.assert_array_equal(
        on_track.place_bin_ind.values[on_track.place_bin_ind.values >= 0],
        np.flatnonzero(environment.is_track_interior_.ravel()),
    )


def test_a_posterior_of_another_grid_is_not_placed(decodes):
    model, _, results, _ = decodes["track_graph"]
    posterior = get_position_posterior(results.acausal_posterior)
    shifted = posterior.assign_coords(position=posterior.position + 0.5)

    with pytest.raises(ValueError, match="not place bin centers"):
        _on_environment_grid(shifted, model.environments_[0])
    with pytest.raises(ValueError, match="position dimensions"):
        _on_environment_grid(
            get_position_posterior(decodes["open_field"][2].acausal_posterior),
            model.environments_[0],
        )


def test_spatial_posteriors_name_each_bins_row_per_state(decodes):
    """Per state, since the environments of two states can differ."""
    model, _, results, _ = decodes["two_environments"]

    spatial = get_spatial_posterior(results.acausal_posterior)

    assert spatial.place_bin_ind.dims == ("state", "position")
    assert spatial.place_bin_ind.dtype.kind == "i"
    for state, name in zip(model.state_names, ("env1", "env2"), strict=True):
        environment = model._get_environment_by_name(name)
        rows = spatial.place_bin_ind.sel(state=state)
        has_bin = rows.values >= 0
        np.testing.assert_array_equal(
            rows.values[has_bin], np.flatnonzero(environment.is_track_interior_)
        )
        np.testing.assert_array_equal(
            environment.place_bin_centers_[rows.values[has_bin], 0],
            spatial.position.values[has_bin],
        )
        assert (
            spatial.sel(state=state).isnull().all("time").values.tolist()
            == (~has_bin).tolist()
        )


def test_the_most_likely_position_is_the_same(one_environment):
    _, _, results, padded = one_environment

    np.testing.assert_array_equal(
        maximum_a_posteriori_estimate(results.acausal_posterior),
        maximum_a_posteriori_estimate(padded.acausal_posterior),
    )


def _trajectory_arguments(model, data):
    environment = model.environments_[0]
    n_time = len(data["time_edges"]) - 1
    return (
        environment.track_graph,
        model,
        np.zeros((n_time, 2)),
        np.zeros(n_time, dtype=int),
        np.zeros(n_time),
    )


@pytest.mark.parametrize(
    "reduce",
    [lambda posterior: posterior, get_position_posterior, None],
    ids=["state bins", "position", "unstacked and summed"],
)
def test_the_decoded_track_position_is_the_same(decodes, reduce):
    """The most likely bin is looked up in the environment's full-grid
    arrays, whichever bins the posterior lists and however it was reduced."""
    model, data, results, padded = decodes["track_graph"]
    arguments = _trajectory_arguments(model, data)
    if reduce is None:
        # Unstacking puts the Local state's mass on the last position, on
        # both layouts, so this decodes the track's last bin throughout.
        posteriors = _position_posterior(results), _position_posterior(padded)
        assert posteriors[0].sizes["position"] < posteriors[1].sizes["position"]
    else:
        posteriors = reduce(results.acausal_posterior), reduce(padded.acausal_posterior)

    on_track, full_grid = (
        get_trajectory_data(posterior, *arguments) for posterior in posteriors
    )

    if reduce is not None:
        # Decoded positions on both arms, so beyond the gap bin between them.
        assert len(np.unique(full_grid[4], axis=0)) == 2
    for actual, expected in zip(on_track, full_grid, strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "reduce", [lambda posterior: posterior, get_position_posterior]
)
def test_the_speed_of_the_most_likely_position_is_the_same(decodes, reduce):
    model, _, results, padded = decodes["track_graph"]
    environment = model.environments_[0]
    graph = environment.track_graph_with_bin_centers_edges_
    nodes = np.asarray(environment.place_bin_centers_nodes_df_.node_id)

    on_track = get_map_speed(reduce(results.acausal_posterior), graph, nodes, 50.0)
    full_grid = get_map_speed(reduce(padded.acausal_posterior), graph, nodes, 50.0)

    assert np.nanmax(full_grid) > 0
    np.testing.assert_array_equal(on_track, full_grid)


def test_speed_refuses_bins_it_cannot_match_to_nodes(decodes):
    """An array of the bins on the track, without their rows in the grid,
    would index the nodes of other bins."""
    model, _, results, _ = decodes["track_graph"]
    environment = model.environments_[0]
    graph = environment.track_graph_with_bin_centers_edges_
    nodes = np.asarray(environment.place_bin_centers_nodes_df_.node_id)
    posterior = get_position_posterior(results.acausal_posterior)

    with pytest.raises(ValueError, match="cannot be placed"):
        get_map_speed(posterior.values, graph, nodes, 50.0)
    with pytest.raises(ValueError, match="cannot be placed"):
        get_map_speed(_position_posterior(results), graph, nodes, 50.0)


@pytest.mark.parametrize("case", ["track_graph", "open_field"])
def test_the_posterior_given_non_local_is_on_the_full_grid(decodes, case):
    model, _, results, padded = decodes[case]

    on_track = model.get_conditional_non_local_posterior(results)
    full_grid = model.get_conditional_non_local_posterior(padded)

    assert np.isnan(full_grid.values).any()
    xr.testing.assert_identical(
        on_track.reset_index("state_bins") if case == "open_field" else on_track,
        full_grid.reset_index("state_bins") if case == "open_field" else full_grid,
    )


def test_the_non_local_plot_draws_the_same_posterior(decodes):
    from non_local_detector.visualization.static import plot_non_local_model

    model, data, results, padded = decodes["track_graph"]
    drawn = []
    for layout in (results, padded):
        plot_non_local_model(
            data["position_time"],
            np.zeros_like(data["position_time"]),
            data["spike_times"],
            np.zeros_like(data["position_time"]),
            model,
            layout,
        )
        drawn.append(np.asarray(plt.gcf().axes[2].collections[0].get_array()))
        plt.close("all")

    assert drawn[1].shape[-2] == len(model.environments_[0].place_bin_centers_)
    np.testing.assert_array_equal(drawn[0], drawn[1])


def test_the_movie_draws_the_same_posterior(decodes):
    from non_local_detector.visualization.movie import _spatial_posterior_for_movie

    model, _, results, padded = decodes["open_field"]
    environment = model.environments_[0]

    on_track = _spatial_posterior_for_movie(results, slice(5, 30), environment)
    full_grid = _spatial_posterior_for_movie(padded, slice(5, 30), environment)

    assert full_grid.shape[1:] == environment.centers_shape_
    assert np.isnan(full_grid.values[:, ~environment.is_track_interior_]).all()
    xr.testing.assert_identical(on_track, full_grid)


def test_the_1d_figurl_shows_the_same_posterior(decodes, monkeypatch):
    figurl_1D = _load_figurl_1d_with_stub_sortingview(monkeypatch)
    model, data, results, padded = decodes["track_graph"]
    shown = []
    monkeypatch.setattr(
        figurl_1D,
        "create_1D_decode_view",
        lambda posterior, linear_position: shown.append(posterior),
    )

    for layout in (results, padded):
        figurl_1D.create_interactive_1D_decoding_figurl(
            position=np.zeros(layout.sizes["time"]),
            speed=np.zeros(layout.sizes["time"]),
            spike_times=data["spike_times"],
            results=layout,
            detector=model,
        )

    assert shown[1].sizes["position"] == len(model.environments_[0].place_bin_centers_)
    xr.testing.assert_identical(shown[0], shown[1])


@pytest.mark.parametrize("given", ["results", "posterior"])
def test_the_2d_figurl_encodes_the_same_posterior(decodes, monkeypatch, given):
    figurl_2D = _load_figurl_2d_with_stub_sortingview(monkeypatch)
    model, data, results, padded = decodes["open_field"]
    encoded = []

    def capture_decode_view(**kwargs):
        encoded.append(
            (
                figurl_2D.process_decoded_data(kwargs["posterior"]),
                kwargs["place_bin_size"],
            )
        )
        raise _DecodeViewBuilt

    monkeypatch.setattr(figurl_2D, "create_2D_decode_view", capture_decode_view)
    for layout in (results, padded):
        with pytest.raises(_DecodeViewBuilt):
            figurl_2D.create_interactive_2D_decoding_figurl(
                position_time=data["position_time"],
                position=data["position"],
                env=model.environments_[0],
                results=layout,
                posterior=get_position_posterior(layout.acausal_posterior)
                if given == "posterior"
                else None,
            )

    (on_track, on_track_size), (full_grid, full_grid_size) = encoded
    assert (full_grid["xcount"], full_grid["ycount"]) == (7, 7)
    assert on_track_size == full_grid_size == (2.0, 2.0)
    assert on_track.keys() == full_grid.keys()
    for name, value in full_grid.items():
        np.testing.assert_array_equal(on_track[name], value, err_msg=name)


class _DecodeViewBuilt(Exception):
    """Raised by the stand-in decode view, once it has what it was given."""


def test_the_2d_figurl_finds_the_bin_size_of_a_grid_with_missing_columns(
    decodes, monkeypatch
):
    """A grid of the bins on the track has no column where none is on it."""
    figurl_2D = _load_figurl_2d_with_stub_sortingview(monkeypatch)
    _, _, results, padded = decodes["open_field"]
    on_track = get_position_posterior(results.acausal_posterior)
    full_grid = get_position_posterior(padded.acausal_posterior)

    x_count, x_min, x_width, y_count, y_min, y_width = (
        figurl_2D.get_base_track_information(on_track)
    )

    assert on_track.sizes["y_position"] == 4
    assert (x_width, y_width) == figurl_2D.get_base_track_information(full_grid)[2::3]
    assert (x_count, y_count) == (5, 5)
    assert (x_min, y_min) == (1.0, 1.0)


def test_sampled_positions_are_the_same(decodes):
    model, _, results, padded = decodes["track_graph"]
    edges = model.environments_[0].place_bin_edges_

    on_track = sample_posterior(
        get_position_posterior(results.acausal_posterior), edges, 20, rng=0
    )
    full_grid = sample_posterior(
        get_position_posterior(padded.acausal_posterior), edges, 20, rng=0
    )

    assert np.isfinite(full_grid).any()
    np.testing.assert_array_equal(on_track, full_grid)


def test_hpd_coverage_takes_the_widths_of_every_place_bin(decodes):
    """The exact widths are the environment's, one per place bin of its grid."""
    model, _, results, padded = decodes["track_graph"]
    bin_width = np.diff(model.environments_[0].edges_[0])
    on_track = get_position_posterior(results.acausal_posterior)
    full_grid = get_position_posterior(padded.acausal_posterior)
    assert on_track.sizes["position"] < len(bin_width)

    for options in (
        {"coverage": 0.9},
        {"hpd_threshold": get_highest_posterior_threshold(full_grid, 0.9)},
    ):
        expected = get_HPD_spatial_coverage(full_grid, bin_width=bin_width, **options)
        assert np.nanmax(expected) > 0
        np.testing.assert_array_equal(
            get_HPD_spatial_coverage(on_track, bin_width=bin_width, **options),
            expected,
        )


@pytest.mark.parametrize("case", ["open_field", "decoder"])
def test_hpd_coverage_of_a_grid_with_missing_columns_is_the_same(decodes, case):
    """With the second column off the track, the first two coordinates of
    the bins on the track are two bin widths apart."""
    _, _, results, padded = decodes[case]
    on_track = get_position_posterior(results.acausal_posterior)
    full_grid = get_position_posterior(padded.acausal_posterior)
    assert np.diff(on_track.y_position)[0] == 2 * np.diff(full_grid.y_position)[0]
    threshold = get_highest_posterior_threshold(full_grid, 0.9)

    np.testing.assert_array_equal(
        get_highest_posterior_threshold(on_track, 0.9), threshold
    )
    np.testing.assert_array_equal(
        get_HPD_spatial_coverage(on_track, threshold),
        get_HPD_spatial_coverage(full_grid, threshold),
    )


def _track_posterior(place_bins):
    """One time bin over the given place bins of a track of 1 cm bins."""
    place_bins = np.asarray(place_bins)
    probability = np.array([0.1, 0.4, 0.3, 0.1, 0.05, 0.05])[: len(place_bins)]
    return xr.DataArray(
        probability[np.newaxis],
        dims=("time", "position"),
        coords={
            "time": [0.0],
            "position": place_bins + 0.5,
            "place_bin_ind": ("position", place_bins),
        },
    )


def test_hpd_coverage_does_not_take_a_gap_for_the_bin_width():
    """The first bin on the track is followed by two bins off it, so the
    first two positions are three bin widths apart. Two bins are in the
    region, each 1 cm wide."""
    posterior = _track_posterior([0, 3, 4, 5, 6, 7])

    coverage = get_HPD_spatial_coverage(posterior, np.array([0.25]))

    np.testing.assert_array_equal(coverage, [2.0])


def test_hpd_coverage_without_neighbouring_bins_needs_the_bin_width():
    posterior = _track_posterior([0, 3, 6])

    with pytest.raises(ValueError, match="bin_width"):
        get_HPD_spatial_coverage(posterior, np.array([0.25]))
    np.testing.assert_array_equal(
        get_HPD_spatial_coverage(posterior, np.array([0.25]), bin_width=np.ones(3)),
        [2.0],
    )


def test_state_probabilities_from_the_posterior_are_the_same(decodes):
    from non_local_detector.models.cont_frag_model import (
        _state_probabilities_from_results,
    )

    for _, _, results, padded in decodes.values():
        on_track = _state_probabilities_from_results(results)
        full_grid = _state_probabilities_from_results(padded)
        assert on_track.dims == full_grid.dims
        np.testing.assert_array_equal(on_track.state, full_grid.state)
        # A float32 sum over a state's positions rounds by where its terms
        # are among the NaN it skips, so the two differ in the last place.
        np.testing.assert_allclose(on_track, full_grid, rtol=1e-6, atol=0)
        np.testing.assert_allclose(
            results.acausal_posterior.sum("state_bins"),
            padded.acausal_posterior.sum("state_bins"),
            rtol=1e-6,
            atol=0,
        )
