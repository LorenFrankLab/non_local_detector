"""Saved models of the configurations whose state is rebuilt differently.

Each case fits a detector, saves and reloads it, and requires the same fitted
state and exactly the same posterior: covariate-dependent discrete
transitions (rebuilt patsy design), a track graph (grid rebuilt from the
graph), a 2-D open field (grid rebuilt from its edges and mask), an
``EmpiricalMovement`` block (stored, as the fit positions are not), the
structured and auto transition representations, and models after EM.
"""

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import non_local_detector as nld
from non_local_detector import (
    Environment,
    continuous_state_transitions,
    time_edges_from_centers,
)
from non_local_detector.models.base import SortedSpikesDetector
from non_local_detector.observation_models import ObservationModel
from tests.conftest import em_stops_at_max_iter
from tests.model_format._compare import assert_same_fitted_state
from tests.model_format.conftest import (
    CLUSTERLESS_RATE,
    N_DECODE,
    SORTED_RATE,
    algorithm_params,
    decode,
    make_detector,
)

pytestmark = pytest.mark.integration


def _speed(time, position):
    return np.abs(np.gradient(position, time, axis=0)).reshape(len(time), -1).sum(1)


def _round_trip(detector, tmp_path):
    path = tmp_path / "model.nld"
    detector.save_model(path)
    return type(detector).load_model(path)


def _assert_round_trip(detector, tmp_path, time, position, spikes, **decode_kwargs):
    loaded = _round_trip(detector, tmp_path)
    assert_same_fitted_state(detector, loaded)
    expected = decode(detector, time, position, spikes, **decode_kwargs)
    actual = decode(loaded, time, position, spikes, **decode_kwargs)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    return loaded


def _sorted_detector(**kwargs):
    return nld.NonLocalSortedSpikesDetector(
        sampling_frequency=SORTED_RATE,
        sorted_spikes_algorithm_params=algorithm_params("sorted_spikes_kde"),
        **kwargs,
    )


@pytest.mark.parametrize("container", [dict, pd.DataFrame])
def test_covariate_dependent_discrete_transitions(
    container, sorted_recording, tmp_path
):
    time, position, spike_times = sorted_recording
    speed = _speed(time, position)
    detector = _sorted_detector(
        discrete_transition_type=nld.DiscreteNonStationaryDiagonal(
            diagonal_values=np.array([0.98, 0.98, 0.98, 0.98])
        )
    )
    detector.fit(
        time,
        position,
        spike_times,
        discrete_transition_covariate_data=container({"speed": speed}),
    )
    covariates = container({"speed": speed[:N_DECODE]})

    loaded = _assert_round_trip(
        detector,
        tmp_path,
        time,
        position,
        {"spike_times": spike_times},
        discrete_transition_covariate_data=covariates,
    )
    assert loaded.discrete_transition_design_matrix_ is not None


@em_stops_at_max_iter  # 1-2 iterations
def test_covariate_transitions_after_em(sorted_recording, tmp_path):
    time, position, spike_times = sorted_recording
    speed = _speed(time, position)
    detector = _sorted_detector(
        discrete_transition_type=nld.DiscreteNonStationaryDiagonal(
            diagonal_values=np.array([0.98, 0.98, 0.98, 0.98])
        )
    )
    detector.estimate_parameters(
        time,
        position,
        spike_times,
        time_edges=time_edges_from_centers(time),
        discrete_transition_covariate_data={"speed": speed},
        max_iter=2,
        store_log_likelihood=True,
    )

    _assert_round_trip(
        detector,
        tmp_path,
        time,
        position,
        {"spike_times": spike_times},
        discrete_transition_covariate_data={"speed": speed[:N_DECODE]},
    )


def _track_graph():
    graph = nx.Graph()
    graph.add_node(0, pos=(0.0, 0.0))
    graph.add_node(1, pos=(15.0, 0.0))
    graph.add_node(2, pos=(15.0, 15.0))
    graph.add_edge(0, 1, distance=15.0, edge_id=0)
    graph.add_edge(1, 2, distance=15.0, edge_id=1)
    return graph


def _on_track(linear):
    """2-D positions along the L-shaped track of ``_track_graph``."""
    return np.column_stack(
        [np.minimum(linear, 15.0), np.clip(linear - 15.0, 0.0, None)]
    )


@pytest.mark.parametrize("representation", ["dense", "auto"])
def test_track_graph_environment(representation, sorted_recording, tmp_path):
    time, linear, spike_times = sorted_recording
    position = _on_track(linear)
    environment = Environment(
        place_bin_size=2.0,
        track_graph=_track_graph(),
        edge_order=[(0, 1), (1, 2)],
        edge_spacing=0.0,
    )
    detector = _sorted_detector(environments=environment)
    detector.fit(time, position, spike_times, transition_representation=representation)

    _assert_round_trip(detector, tmp_path, time, position, {"spike_times": spike_times})


@pytest.mark.parametrize("representation", ["dense", "structured", "auto"])
@pytest.mark.parametrize("algorithm", ["sorted_spikes_kde", "sorted_spikes_glm"])
def test_two_dimensional_open_field(
    representation, algorithm, sorted_recording, tmp_path
):
    time, linear, spike_times = sorted_recording
    position = np.column_stack([linear, 14.0 + 10.0 * np.sin(time)])
    detector = nld.NonLocalSortedSpikesDetector(
        environments=Environment(place_bin_size=4.0),
        sorted_spikes_algorithm=algorithm,
        sorted_spikes_algorithm_params=algorithm_params(algorithm),
        sampling_frequency=SORTED_RATE,
    )
    detector.fit(time, position, spike_times, transition_representation=representation)

    _assert_round_trip(detector, tmp_path, time, position, {"spike_times": spike_times})


def test_track_graph_argument_forms_save_the_same_grid(sorted_recording, tmp_path):
    """Lists, tuples, arrays and NumPy scalars give one saved grid.

    Each form round-trips as given, and the reloaded grids are identical.
    """
    time, linear, spike_times = sorted_recording
    position = _on_track(linear)
    forms = {
        "lists": ([(0, 1), (1, 2)], 5.0),
        "tuples": (((0, 1), (1, 2)), (5.0,)),
        "arrays": (np.array([[0, 1], [1, 2]]), np.array([5.0])),
        "numpy scalar": ([[0, 1], [1, 2]], np.int64(5)),
    }
    grids = {}
    for name, (edge_order, edge_spacing) in forms.items():
        environment = Environment(
            place_bin_size=2.0,
            track_graph=_track_graph(),
            edge_order=edge_order,
            edge_spacing=edge_spacing,
        )
        detector = _sorted_detector(environments=environment)
        detector.fit(time, position, spike_times)

        loaded = _assert_round_trip(
            detector, tmp_path, time, position, {"spike_times": spike_times}
        )
        grids[name] = loaded.environments_[0].place_grid_

    reference = grids.pop("lists")
    for name, grid in grids.items():
        for field in (
            "place_bin_edges",
            "place_bin_centers",
            "is_track_interior",
        ):
            np.testing.assert_array_equal(
                getattr(grid, field), getattr(reference, field), err_msg=name
            )
        np.testing.assert_array_equal(grid.edges[0], reference.edges[0])


@pytest.mark.parametrize("flag", [np.True_, np.False_], ids=["np.True_", "np.False_"])
def test_numpy_bool_infer_track_interior(flag, sorted_recording, tmp_path):
    time, position, spike_times = sorted_recording
    detector = nld.SortedSpikesDecoder(
        infer_track_interior=flag,
        sorted_spikes_algorithm_params=algorithm_params("sorted_spikes_kde"),
        sampling_frequency=SORTED_RATE,
    )
    detector.fit(time, position, spike_times)

    loaded = _assert_round_trip(
        detector, tmp_path, time, position, {"spike_times": spike_times}
    )
    assert loaded.environments_[0].infer_track_interior_ == flag


def test_empirical_movement_block_is_stored(sorted_recording, tmp_path):
    time, position, spike_times = sorted_recording
    detector = nld.SortedSpikesDecoder(
        continuous_transition_types=[[nld.EmpiricalMovement()]],
        sorted_spikes_algorithm_params=algorithm_params("sorted_spikes_kde"),
        sampling_frequency=SORTED_RATE,
    )
    detector.fit(time, position, spike_times)

    loaded = _assert_round_trip(
        detector, tmp_path, time, position, {"spike_times": spike_times}
    )
    assert loaded._rebuild_check_.stored_blocks == ((0, 0),)


@pytest.mark.filterwarnings("ignore:Tracking moves up to:UserWarning")  # the jump
def test_stored_block_with_exterior_mass_loads(sorted_recording, tmp_path):
    """A block saved before fits refused exterior mass stays a loadable model."""
    time, _, spike_times = sorted_recording
    position = np.r_[
        np.linspace(0, 40, time.size // 2),
        np.linspace(80, 120, time.size - time.size // 2),
    ][:, None]
    fit_block = nld.EmpiricalMovement.make_state_transition

    def with_exterior_mass(self, environments, context=None):
        is_exterior = ~environments[0].is_track_interior_flat_
        return (
            0.9 * fit_block(self, environments, context)
            + 0.1 * is_exterior / is_exterior.sum()
        )

    detector = nld.SortedSpikesDecoder(
        continuous_transition_types=[[nld.EmpiricalMovement()]],
        sorted_spikes_algorithm_params=algorithm_params("sorted_spikes_kde"),
        environments=Environment(place_bin_size=5.0),
        sampling_frequency=SORTED_RATE,
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            continuous_state_transitions,
            "_check_interior_destinations",
            lambda *args: None,
        )
        patch.setattr(
            nld.EmpiricalMovement, "make_state_transition", with_exterior_mass
        )
        detector.fit(time, position, spike_times)

    loaded = _assert_round_trip(
        detector, tmp_path, time, position, {"spike_times": spike_times}
    )
    assert loaded._rebuild_check_.stored_blocks == ((0, 0),)


@em_stops_at_max_iter  # 1-2 iterations
def test_em_after_an_auto_fit_rebuilds_the_dense_matrix(
    clusterless_recording, tmp_path
):
    """Dense EM after an "auto" fit converts its operator to a dense matrix
    while the environments keep deferred distances."""
    time, position, spike_times, features = clusterless_recording
    detector = nld.NonLocalClusterlessDetector(
        clusterless_algorithm_params=algorithm_params("clusterless_kde"),
        sampling_frequency=CLUSTERLESS_RATE,
    )
    spikes = {"spike_times": spike_times, "spike_waveform_features": features}
    detector.estimate_parameters(
        time,
        position,
        **spikes,
        time_edges=time_edges_from_centers(time[:2000]),
        max_iter=1,
    )
    assert detector.state_space_.transition_representation == "dense"

    _assert_round_trip(detector, tmp_path, time, position, spikes)


def test_multi_bin_local_state(sorted_recording, tmp_path):
    time, position, spike_times = sorted_recording
    detector = _sorted_detector(local_position_std=3.0)
    detector.fit(time, position, spike_times)

    _assert_round_trip(detector, tmp_path, time, position, {"spike_times": spike_times})


def test_encoding_groups(sorted_recording, tmp_path):
    time, position, spike_times = sorted_recording
    detector = SortedSpikesDetector(
        environments=(Environment(),),
        discrete_transition_concentration=1.1,
        discrete_transition_stickiness=np.zeros(2),
        discrete_transition_regularization=0.1,
        observation_models=[
            ObservationModel(encoding_group="first"),
            ObservationModel(encoding_group="second"),
        ],
        continuous_transition_types=[
            [nld.RandomWalk(), nld.Uniform()],
            [nld.Uniform(), nld.RandomWalk()],
        ],
        discrete_initial_conditions=np.array([0.5, 0.5]),
        continuous_initial_conditions_types=[
            nld.UniformInitialConditions(),
            nld.UniformInitialConditions(),
        ],
        discrete_transition_type=nld.DiscreteStationaryDiagonal(
            diagonal_values=np.array([0.98, 0.98])
        ),
        state_names=["first", "second"],
        sorted_spikes_algorithm_params=algorithm_params("sorted_spikes_kde"),
        sampling_frequency=SORTED_RATE,
    )
    half = len(time) // 2
    labels = np.array(["first"] * half + ["second"] * (len(time) - half))
    detector.fit(time, position, spike_times, encoding_group_labels=labels)

    loaded = _assert_round_trip(
        detector, tmp_path, time, position, {"spike_times": spike_times}
    )
    assert set(loaded.encoding_model_) == {("", "first"), ("", "second")}


def test_zero_dimensional_parameters_keep_their_shape(sorted_recording, tmp_path):
    """A 0-d movement variance (a 2-D random walk reads its shape) and a 0-d
    KDE bandwidth save and reload unchanged."""
    time, linear, spike_times = sorted_recording
    position = np.column_stack([linear, 14.0 + 10.0 * np.sin(time)])
    detector = nld.SortedSpikesDecoder(
        environments=Environment(place_bin_size=4.0),
        continuous_transition_types=[[nld.RandomWalk(movement_var=np.array(6.0))]],
        sampling_frequency=SORTED_RATE,
        sorted_spikes_algorithm_params={
            **algorithm_params("sorted_spikes_kde"),
            "position_std": np.array(4.0),
        },
    )
    detector.fit(time, position, spike_times)

    loaded = _assert_round_trip(
        detector, tmp_path, time, position, {"spike_times": spike_times}
    )
    assert loaded.continuous_transition_types[0][0].movement_var.shape == ()


@pytest.mark.parametrize("transition", [nld.Identity(), nld.Uniform()])
def test_one_bin_environment(transition, sorted_recording, tmp_path):
    """A grid of one bin has no bin-graph edges to fingerprint."""
    time, position, spike_times = sorted_recording
    detector = nld.SortedSpikesDecoder(
        environments=Environment(place_bin_size=100.0, position_range=((0.0, 30.0),)),
        continuous_transition_types=[[transition]],
        sorted_spikes_algorithm_params=algorithm_params("sorted_spikes_kde"),
        sampling_frequency=SORTED_RATE,
    )
    detector.fit(time, position, spike_times)
    assert detector.environments_[0].place_bin_centers_.shape == (1, 1)

    _assert_round_trip(detector, tmp_path, time, position, {"spike_times": spike_times})


def test_detector_with_no_units(sorted_recording, tmp_path):
    time, position, _ = sorted_recording
    detector = nld.SortedSpikesDecoder(
        sampling_frequency=SORTED_RATE,
        sorted_spikes_algorithm_params=algorithm_params("sorted_spikes_kde"),
    ).fit(time, position, [])

    _assert_round_trip(detector, tmp_path, time, position, {"spike_times": []})


@pytest.mark.filterwarnings("ignore:.*no effective encoding spikes:UserWarning")
@pytest.mark.filterwarnings("ignore:.*zero total encoding weight:UserWarning")
@pytest.mark.parametrize(
    "algorithm",
    [
        "clusterless_kde",
        "clusterless_gmm",
        "clusterless_mark_glm",
        "clusterless_probe_mixture",
        "clusterless_diffusion",
    ],
)
def test_electrode_without_spikes(algorithm, clusterless_recording, tmp_path):
    time, position, spike_times, features = clusterless_recording
    spikes = {
        "spike_times": [spike_times[0], np.array([])],
        "spike_waveform_features": [features[0], np.zeros((0, features[0].shape[1]))],
    }
    detector = nld.ClusterlessDecoder(
        clusterless_algorithm=algorithm,
        clusterless_algorithm_params=algorithm_params(algorithm),
        sampling_frequency=CLUSTERLESS_RATE,
    ).fit(time, position, **spikes)

    _assert_round_trip(detector, tmp_path, time, position, spikes)


@pytest.mark.parametrize(
    "algorithm", ["clusterless_mark_glm", "clusterless_probe_mixture"]
)
def test_mixture_model_saved_without_rate_caps(
    algorithm, clusterless_recording, tmp_path
):
    """A mark-mixture model fit before rate caps were stored loads and decodes."""
    time, position, spike_times, features = clusterless_recording
    spikes = {"spike_times": spike_times, "spike_waveform_features": features}
    detector = make_detector(nld.ClusterlessDecoder, algorithm).fit(
        time, position, **spikes
    )
    for model in detector.encoding_model_.values():
        del model["log_rate_caps"]

    loaded = _assert_round_trip(detector, tmp_path, time, position, spikes)
    assert all("log_rate_caps" not in m for m in loaded.encoding_model_.values())


def test_sorted_glm_model_saved_without_rate_caps(sorted_recording, tmp_path):
    """A sorted-spikes GLM model fit before rate caps were stored loads and decodes."""
    time, position, spike_times = sorted_recording
    spikes = {"spike_times": spike_times}
    detector = make_detector(nld.SortedSpikesDecoder, "sorted_spikes_glm").fit(
        time, position, **spikes
    )
    for model in detector.encoding_model_.values():
        del model["log_rate_caps"]

    loaded = _assert_round_trip(detector, tmp_path, time, position, spikes)
    assert all("log_rate_caps" not in m for m in loaded.encoding_model_.values())
