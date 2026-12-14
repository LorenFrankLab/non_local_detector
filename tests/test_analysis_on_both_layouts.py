"""Analysis, plotting and model checking give one answer on both layouts.

Results list the state bins a model computes; results saved by earlier
versions, and those ``to_full_grid`` returns, list every place bin. Each
function here is given the same decode in both layouts.
"""

import numpy as np
import pytest

from non_local_detector.analysis import (
    get_map_speed,
    get_position_posterior,
    get_spatial_posterior,
    maximum_a_posteriori_estimate,
    sample_posterior,
    to_full_grid,
)
from non_local_detector.model_checking import (
    get_highest_posterior_threshold,
    get_HPD_spatial_coverage,
)
from tests.models._layout_cases import CASES, build_case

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
