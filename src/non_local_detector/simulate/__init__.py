"""Simulation helpers for sorted-spike and clusterless decoder tests."""

from non_local_detector.simulate._sim_contract import ClusterlessSimOutput
from non_local_detector.simulate.mearec_placefield_simulation import (
    FeatureTransform,
    MearecPlacefieldSimOutput,
    ShankMarkGroundTruth,
    amplitude_decay,
    apply_mark_transform,
    fit_mark_transform,
    load_mearec_shank_template_amplitudes,
    load_mearec_template_amplitudes,
    load_npz_template_amplitudes,
    make_mearec_placefield_run_data,
    make_tetrode_mearec_placefield_run_data,
    route_units_to_shanks_by_peak,
    split_template_amplitudes_by_shank,
)
from non_local_detector.simulate.probe_layouts import (
    ProbeContact,
    ProbeLayout,
    get_probe_layout,
    neuropixels_probe_layout,
    polymer_probe_layout,
    tetrode_probe_layout,
)

__all__ = [
    "ClusterlessSimOutput",
    "FeatureTransform",
    "MearecPlacefieldSimOutput",
    "ProbeContact",
    "ProbeLayout",
    "ShankMarkGroundTruth",
    "amplitude_decay",
    "apply_mark_transform",
    "fit_mark_transform",
    "get_probe_layout",
    "load_mearec_shank_template_amplitudes",
    "load_mearec_template_amplitudes",
    "load_npz_template_amplitudes",
    "make_mearec_placefield_run_data",
    "make_tetrode_mearec_placefield_run_data",
    "neuropixels_probe_layout",
    "route_units_to_shanks_by_peak",
    "polymer_probe_layout",
    "split_template_amplitudes_by_shank",
    "tetrode_probe_layout",
]
