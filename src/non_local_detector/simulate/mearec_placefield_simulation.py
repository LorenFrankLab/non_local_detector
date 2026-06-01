"""MEArec-style shank-mark simulator for clusterless decoder experiments.

This module provides a fast, decoder-ready simulator for the contact
dimensionality study.  It intentionally does not write NWB files or depend on
Spyglass.  Each probe shank is returned as one conditionally independent
clusterless observation stream, and each spike mark is the vector of peak
amplitudes across contacts on that shank.

The default path uses a lightweight extracellular physics approximation to
generate MEArec-like template amplitudes.  Optional helpers can load template
amplitudes from MEArec recordings, but MEArec is imported only when those
helpers are called.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from non_local_detector.environment import Environment
from non_local_detector.simulate._sim_contract import ClusterlessSimOutput
from non_local_detector.simulate.probe_layouts import (
    ProbeLayout,
    get_probe_layout,
    tetrode_probe_layout,
)
from non_local_detector.simulate.simulate import (
    simulate_place_field_firing_rate,
    simulate_poisson_spikes,
    simulate_position,
    simulate_time,
)

AmplitudeMetric = Literal["peak", "peak_to_peak"]
DecayKind = Literal["exp", "monopole"]
FeatureMethod = Literal["raw", "zscore", "pca", "whiten", "physics"]

SAMPLING_FREQUENCY = 1000
TRACK_HEIGHT = 175.0
RUNNING_SPEED = 15.0
PLACE_FIELD_VARIANCE = 12.5
N_RUNS = 15
N_UNITS_PER_SHANK = 8


@dataclass(frozen=True)
class ShankMarkGroundTruth:
    """Ground-truth metadata aligned to shank-mark simulator outputs."""

    unit_shank_ids: np.ndarray
    unit_place_field_centers: np.ndarray
    unit_soma_positions_um: np.ndarray
    unit_base_amplitudes: np.ndarray
    template_amplitudes: list[np.ndarray]
    spike_unit_ids: list[np.ndarray]
    spike_true_position: list[np.ndarray]
    clean_waveform_features: list[np.ndarray]
    contact_indices_by_shank: dict[int, np.ndarray]
    contact_positions_by_shank_um: dict[int, np.ndarray]


@dataclass(frozen=True, eq=False)
class MearecPlacefieldSimOutput(ClusterlessSimOutput):
    """Decoder-ready shank-mark simulation plus ground-truth metadata.

    Frozen to match its base ``ClusterlessSimOutput`` (which validates the
    decoder contract in ``__post_init__``); both are built in a single call.
    """

    probe_layout: ProbeLayout | None = None
    ground_truth: ShankMarkGroundTruth | None = None


@dataclass(frozen=True)
class FeatureTransform:
    """Parameters used to transform shank-level mark features.

    The populated fields must agree with ``method`` so that ``method`` and the
    parameters can never disagree (e.g. a ``"pca"`` transform with no
    ``components``). ``__post_init__`` rejects such inconsistent states, since
    they would otherwise surface only later as an opaque error in
    :func:`apply_mark_transform`.
    """

    method: FeatureMethod
    mean: list[np.ndarray] | None = None
    scale: list[np.ndarray] | None = None
    components: list[np.ndarray] | None = None

    def __post_init__(self) -> None:
        allowed = {"raw", "zscore", "pca", "whiten", "physics"}
        if self.method not in allowed:
            raise ValueError(
                f"Unknown feature transform method {self.method!r}; "
                f"expected one of {sorted(allowed)}"
            )
        needs_stats = {"zscore", "pca", "whiten"}
        needs_components = {"pca", "whiten"}
        if self.method in {"raw", "physics"}:
            if any(
                field is not None for field in (self.mean, self.scale, self.components)
            ):
                raise ValueError(
                    f"method={self.method!r} is parameter-free; mean/scale/components "
                    "must all be None"
                )
            return
        if self.method in needs_stats and (self.mean is None or self.scale is None):
            raise ValueError(f"method={self.method!r} requires mean and scale")
        if self.method in needs_components and self.components is None:
            raise ValueError(f"method={self.method!r} requires components")
        if self.method not in needs_components and self.components is not None:
            raise ValueError(f"method={self.method!r} must not carry components")
        lengths = {
            len(field)
            for field in (self.mean, self.scale, self.components)
            if field is not None
        }
        if len(lengths) > 1:
            raise ValueError(
                "mean/scale/components must have one entry per shank (lengths "
                f"disagree: {sorted(lengths)})"
            )


def amplitude_decay(
    distances_um: np.ndarray,
    *,
    kind: DecayKind = "exp",
    space_constant_um: float = 30.0,
) -> np.ndarray:
    """Monotonic amplitude attenuation versus soma-to-contact distance.

    ``distances_um`` must be non-negative (they are Euclidean distances). The
    returned attenuation lies in ``(0, 1]`` and decreases with distance.
    """
    distances_um = np.asarray(distances_um, dtype=float)
    space_constant_um = float(space_constant_um)
    if space_constant_um <= 0:
        raise ValueError("space_constant_um must be positive")
    if np.any(distances_um < 0):
        raise ValueError("distances_um must be non-negative")
    if kind == "exp":
        return np.exp(-distances_um / space_constant_um)
    if kind == "monopole":
        return space_constant_um / (space_constant_um + distances_um)
    raise ValueError(f"Unknown decay kind {kind!r}")


def load_mearec_template_amplitudes(
    mearec_h5_path: str | Path,
    *,
    amplitude_metric: AmplitudeMetric = "peak",
) -> np.ndarray:
    """Load unit-by-contact template amplitudes from a MEArec recording.

    Parameters
    ----------
    mearec_h5_path : str or pathlib.Path
        MEArec ``.h5`` recording containing templates.
    amplitude_metric : {'peak', 'peak_to_peak'}, optional
        Feature to extract from each template waveform.

    Returns
    -------
    np.ndarray, shape (n_units, n_contacts)
        Per-unit amplitudes across all contacts.
    """
    import MEArec  # type: ignore[import-not-found]

    recgen = MEArec.load_recordings(
        str(mearec_h5_path),
        return_h5_objects=False,
        load=["templates"],
        load_waveforms=True,
        verbose=False,
    )
    templates = np.asarray(recgen.templates, dtype=float)
    if templates.ndim == 5:
        # Drifting recordings: average over drift steps and jitters.
        templates = templates.mean(axis=(1, 2))
    elif templates.ndim == 4:
        # Non-drifting recordings: average over temporal jitters.
        templates = templates.mean(axis=1)
    elif templates.ndim != 3:
        raise ValueError(
            f"Unsupported MEArec templates shape {templates.shape}; expected "
            "(unit, jitter, contact, sample) or (unit, contact, sample)"
        )

    if amplitude_metric == "peak":
        return np.asarray(np.max(np.abs(templates), axis=-1), dtype=float)
    if amplitude_metric == "peak_to_peak":
        return np.asarray(np.ptp(templates, axis=-1), dtype=float)
    raise ValueError(f"Unknown amplitude metric {amplitude_metric!r}")


def load_npz_template_amplitudes(
    npz_path: str | Path, *, key: str = "amplitude"
) -> np.ndarray:
    """Load a unit×contact amplitude matrix from an ``.npz`` file.

    Convenience reader for the matrices written by
    ``research/curse_of_dim/mearec_gen_dense.py``. Pass the returned array as
    ``unit_contact_amplitudes`` to :func:`make_mearec_placefield_run_data`
    (it is column-subsampled to the chosen ``contacts_per_shank`` automatically).

    Parameters
    ----------
    npz_path : str or pathlib.Path
        Path to an ``.npz`` containing a unit×contact amplitude array.
    key : str, optional
        Array name within the archive. Default ``"amplitude"``.

    Returns
    -------
    np.ndarray, shape (n_units, n_contacts)
    """
    with np.load(npz_path, allow_pickle=True) as data:
        return np.asarray(data[key], dtype=float)


def split_template_amplitudes_by_shank(
    unit_contact_amplitudes: np.ndarray,
    layout: ProbeLayout,
    *,
    n_units_per_shank: int,
    unit_indices: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Split unit-by-contact template amplitudes into shank template blocks.

    ``unit_contact_amplitudes`` columns are interpreted in ``layout.contacts``
    order, matching the channel order produced by ``to_probeinterface_probe``.
    """
    amplitudes = np.asarray(unit_contact_amplitudes, dtype=float)
    if n_units_per_shank < 1:
        raise ValueError("n_units_per_shank must be >= 1")
    if amplitudes.ndim != 2:
        raise ValueError("unit_contact_amplitudes must be a 2D array")
    if amplitudes.shape[1] != layout.n_contacts:
        raise ValueError(
            "unit_contact_amplitudes must have one column per layout contact; "
            f"got {amplitudes.shape[1]} columns for {layout.n_contacts} contacts"
        )

    n_units = n_units_per_shank * layout.n_shanks
    if unit_indices is None:
        if amplitudes.shape[0] < n_units:
            raise ValueError(
                f"Need at least {n_units} template units, got {amplitudes.shape[0]}"
            )
        selected_unit_indices = np.arange(n_units, dtype=int)
    else:
        selected_unit_indices = np.asarray(unit_indices, dtype=int).ravel()
        if selected_unit_indices.size != n_units:
            raise ValueError(
                f"unit_indices must contain {n_units} entries, got "
                f"{selected_unit_indices.size}"
            )
        if (
            selected_unit_indices.size
            and selected_unit_indices.max(initial=-1) >= amplitudes.shape[0]
        ):
            raise ValueError("unit_indices contains an out-of-bounds unit index")
        if selected_unit_indices.size and selected_unit_indices.min(initial=0) < 0:
            raise ValueError("unit_indices contains a negative unit index")

    contact_column_by_id = {
        contact.electrode_id: i for i, contact in enumerate(layout.contacts)
    }
    if len(contact_column_by_id) != layout.n_contacts:
        raise ValueError("layout contact electrode_id values must be unique")
    shank_templates: list[np.ndarray] = []
    contacts_by_shank = layout.contacts_by_shank()
    for shank_list_ind, shank_id in enumerate(layout.shank_ids):
        unit_start = shank_list_ind * n_units_per_shank
        unit_stop = unit_start + n_units_per_shank
        shank_unit_indices = selected_unit_indices[unit_start:unit_stop]
        shank_contact_columns = np.asarray(
            [
                contact_column_by_id[contact.electrode_id]
                for contact in contacts_by_shank[shank_id]
            ],
            dtype=int,
        )
        shank_templates.append(
            amplitudes[np.ix_(shank_unit_indices, shank_contact_columns)]
        )
    return shank_templates


def route_units_to_shanks_by_peak(
    unit_contact_amplitudes: np.ndarray,
    layout: ProbeLayout,
    *,
    n_units_per_shank: int,
) -> list[np.ndarray]:
    """Assign each unit to the shank of its PEAK contact, then take the first
    ``n_units_per_shank`` units per shank and slice that shank's columns.

    Use for REAL templates (e.g. MEArec ``.npz``/``.h5``), whose amplitude rows
    carry no shank label: the first-``n``-rows-per-shank assumption of
    :func:`split_template_amplitudes_by_shank` would mis-assign them. Columns are
    interpreted in ``layout.contacts`` order.

    Raises
    ------
    ValueError
        If a shank has fewer than ``n_units_per_shank`` units peaking on it.
    """
    amplitudes = np.asarray(unit_contact_amplitudes, dtype=float)
    if amplitudes.ndim != 2 or amplitudes.shape[1] != layout.n_contacts:
        raise ValueError(
            "unit_contact_amplitudes must be (n_units, layout.n_contacts); got "
            f"{amplitudes.shape} for {layout.n_contacts} contacts"
        )
    rows_per_shank = _assign_units_to_shanks(
        amplitudes,
        layout,
        n_units_per_shank=n_units_per_shank,
        route_by_peak_contact=True,
    )
    column_shank = np.asarray([c.shank_id for c in layout.contacts], dtype=int)
    return [
        amplitudes[np.ix_(rows, np.flatnonzero(column_shank == shank_id))]
        for shank_id, rows in zip(layout.shank_ids, rows_per_shank, strict=True)
    ]


def _assign_units_to_shanks(
    amplitudes: np.ndarray,
    layout: ProbeLayout,
    *,
    n_units_per_shank: int,
    route_by_peak_contact: bool,
) -> list[np.ndarray]:
    """Per-shank row-index blocks into ``amplitudes`` (n_units_per_shank each).

    ``route_by_peak_contact``: assign each unit to the shank of its peak contact
    (columns interpreted in ``layout.contacts`` order). Otherwise assume rows are
    already grouped first-``n``-per-shank. This is computed on the FULL probe so
    the unit->shank assignment is frozen across a contacts-per-shank sweep.
    """
    n_units = n_units_per_shank * layout.n_shanks
    if route_by_peak_contact:
        column_shank = np.asarray([c.shank_id for c in layout.contacts], dtype=int)
        unit_shank = column_shank[np.argmax(amplitudes, axis=1)]
        rows_per_shank: list[np.ndarray] = []
        for shank_id in layout.shank_ids:
            rows = np.flatnonzero(unit_shank == shank_id)
            if rows.size < n_units_per_shank:
                raise ValueError(
                    f"shank {shank_id} has only {rows.size} units peaking on it; "
                    f"need {n_units_per_shank}"
                )
            rows_per_shank.append(rows[:n_units_per_shank])
        return rows_per_shank
    if amplitudes.shape[0] < n_units:
        raise ValueError(
            f"Need at least {n_units} template units, got {amplitudes.shape[0]}"
        )
    return [
        np.arange(i * n_units_per_shank, (i + 1) * n_units_per_shank)
        for i in range(layout.n_shanks)
    ]


def load_mearec_shank_template_amplitudes(
    mearec_h5_path: str | Path,
    layout: ProbeLayout,
    *,
    n_units_per_shank: int,
    amplitude_metric: AmplitudeMetric = "peak",
    unit_indices: np.ndarray | None = None,
) -> list[np.ndarray]:
    """Load MEArec templates and split them into per-shank amplitude blocks."""
    amplitudes = load_mearec_template_amplitudes(
        mearec_h5_path, amplitude_metric=amplitude_metric
    )
    return split_template_amplitudes_by_shank(
        amplitudes,
        layout,
        n_units_per_shank=n_units_per_shank,
        unit_indices=unit_indices,
    )


def _unit_place_centers(
    *,
    place_field_means: np.ndarray | None,
    n_units_per_shank: int,
    n_shanks: int,
    track_height: float,
) -> np.ndarray:
    n_units = n_units_per_shank * n_shanks
    if place_field_means is None:
        base = np.linspace(
            0.05 * track_height,
            0.95 * track_height,
            n_units_per_shank,
        )
        return np.tile(base, n_shanks).astype(float)

    means = np.asarray(place_field_means, dtype=float).ravel()
    if means.size == n_units_per_shank:
        return np.tile(means, n_shanks)
    if means.size == n_units:
        return means
    raise ValueError(
        "place_field_means must have length n_units_per_shank or "
        f"n_units_per_shank * n_shanks ({n_units}); got {means.size}"
    )


def _make_unit_soma_positions(
    layout: ProbeLayout,
    unit_shank_ids: np.ndarray,
    *,
    lateral_offset_um: float,
    lateral_jitter_um: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Place simulated somas near their assigned shank."""
    positions = np.zeros((unit_shank_ids.size, 3), dtype=float)
    contacts_by_shank = layout.contacts_by_shank()
    for shank_id in layout.shank_ids:
        unit_inds = np.flatnonzero(unit_shank_ids == shank_id)
        contacts = contacts_by_shank[shank_id]
        contact_xyz = np.asarray(
            [(c.rel_x, c.rel_y, c.rel_z) for c in contacts], dtype=float
        )
        y_min, y_max = contact_xyz[:, 1].min(), contact_xyz[:, 1].max()
        if unit_inds.size == 1:
            soma_y = np.asarray([(y_min + y_max) / 2.0])
        else:
            soma_y = np.linspace(y_min, y_max, unit_inds.size)
        soma_x = contact_xyz[:, 0].mean() + lateral_offset_um
        soma_x = soma_x + rng.normal(0.0, lateral_jitter_um, size=unit_inds.size)
        soma_z = contact_xyz[:, 2].mean()
        positions[unit_inds] = np.column_stack(
            [soma_x, soma_y, np.full(unit_inds.size, soma_z)]
        )
    return positions


def _make_physics_template_amplitudes(
    layout: ProbeLayout,
    unit_shank_ids: np.ndarray,
    soma_positions_um: np.ndarray,
    base_amplitudes: np.ndarray,
    *,
    decay_kind: DecayKind,
    space_constant_um: float,
    amplitude_metric: AmplitudeMetric,
) -> list[np.ndarray]:
    """Generate per-shank unit templates with a point-source approximation."""
    templates: list[np.ndarray] = []
    contacts_by_shank = layout.contacts_by_shank()
    for shank_id in layout.shank_ids:
        contacts = contacts_by_shank[shank_id]
        contact_xyz = np.asarray(
            [(c.rel_x, c.rel_y, c.rel_z) for c in contacts], dtype=float
        )
        unit_inds = np.flatnonzero(unit_shank_ids == shank_id)
        shank_templates = np.zeros((unit_inds.size, len(contacts)), dtype=float)
        for local_ind, unit_ind in enumerate(unit_inds):
            distances = np.linalg.norm(
                contact_xyz - soma_positions_um[unit_ind][None, :], axis=1
            )
            attenuation = amplitude_decay(
                distances, kind=decay_kind, space_constant_um=space_constant_um
            )
            peak = base_amplitudes[unit_ind] * attenuation
            shank_templates[local_ind] = (
                2.0 * peak if amplitude_metric == "peak_to_peak" else peak
            )
        templates.append(shank_templates)
    return templates


def _strictly_increasing_times(
    spike_times: np.ndarray, sampling_frequency: float
) -> np.ndarray:
    """Nudge ties within a sample interval so each shank stream is sorted."""
    if spike_times.size <= 1:
        return spike_times.astype(np.float64, copy=False)
    adjusted = spike_times.astype(np.float64, copy=True)
    epsilon = 1e-9 / float(sampling_frequency)
    for i in range(1, adjusted.size):
        if adjusted[i] <= adjusted[i - 1]:
            adjusted[i] = adjusted[i - 1] + epsilon
    return adjusted


def _sparsify_template_rows(
    template_amplitudes: np.ndarray, max_visible_contacts: int
) -> np.ndarray:
    """Keep only each unit's strongest ``max_visible_contacts`` contacts.

    Mimics real polymer recordings where a spike is visible on only a few
    contacts; all other contacts are zeroed in the clean template (they then
    carry only additive contact noise downstream). Operates per row (unit).
    """
    amplitudes = np.asarray(template_amplitudes, dtype=float)
    n_contacts = amplitudes.shape[1]
    if max_visible_contacts >= n_contacts:
        return amplitudes
    sparse = np.zeros_like(amplitudes)
    keep = np.argsort(np.abs(amplitudes), axis=1)[:, -max_visible_contacts:]
    rows = np.arange(amplitudes.shape[0])[:, None]
    sparse[rows, keep] = amplitudes[rows, keep]
    return sparse


def make_mearec_placefield_run_data(
    *,
    probe_layout: ProbeLayout | None = None,
    probe_name: str = "tetrode",
    contacts_per_shank: int | None = None,
    n_units_per_shank: int = N_UNITS_PER_SHANK,
    sampling_frequency: int = SAMPLING_FREQUENCY,
    track_height: float = TRACK_HEIGHT,
    running_speed: float = RUNNING_SPEED,
    n_runs: int = N_RUNS,
    place_field_variance: float = PLACE_FIELD_VARIANCE,
    place_field_means: np.ndarray | None = None,
    max_rate: float = 15.0,
    base_amplitude_range: tuple[float, float] = (100.0, 300.0),
    lateral_offset_um: float = 20.0,
    lateral_jitter_um: float = 15.0,
    decay_kind: DecayKind = "exp",
    space_constant_um: float = 30.0,
    amplitude_metric: AmplitudeMetric = "peak",
    size_jitter_std: float = 0.1,
    contact_noise_std: float = 5.0,
    detection_threshold: float = 0.0,
    place_soma_coupling: Literal["ordered", "shuffled"] = "ordered",
    max_visible_contacts: int | None = None,
    common_mode_noise_std: float = 0.0,
    amplitude_nuisance_log_std: float = 0.0,
    template_jitter_std: float = 0.0,
    unit_overlap: float = 0.0,
    hash_rate: float = 0.0,
    hash_amplitude: float = 40.0,
    mearec_h5_path: str | Path | None = None,
    template_amplitudes: list[np.ndarray] | None = None,
    unit_contact_amplitudes: np.ndarray | None = None,
    route_by_peak_contact: bool = True,
    seed: int | None = 0,
) -> MearecPlacefieldSimOutput:
    """Make decoder-ready shank-mark data for a 1D place-field run.

    Returns one entry in ``spike_times`` and ``spike_waveform_features`` per
    shank.  Within each shank, feature dimensionality equals the number of
    contacts on that shank.

    Note: ``spike_waveform_features`` can contain negative values. Marks are
    template peak amplitudes plus additive zero-mean Gaussian contact noise
    (``contact_noise_std``), so a near-silent contact can read slightly
    negative; this is expected and the decoder handles it.

    Realism knobs (off by default; together they reproduce real clusterless
    mark structure — a low-amplitude position-untuned blob, a diagonal
    cross-contact ridge, and overlapping unit clusters):

    - ``amplitude_nuisance_log_std``: shared per-spike multiplicative gain
      (log-normal) across all of a spike's contacts → the diagonal ridge.
    - ``unit_overlap`` in [0, 1]: blends each unit's template toward its shank
      mean so unit mark clusters smear into one another (1 = indistinguishable).
    - ``hash_rate`` (spikes/s) / ``hash_amplitude``: a high-rate, position-
      untuned, low-amplitude multiunit population (ground-truth unit id -1) that
      forms the dominant near-threshold blob carrying little position info.
    """
    if n_units_per_shank < 1:
        raise ValueError("n_units_per_shank must be >= 1")
    if sampling_frequency <= 0:
        raise ValueError("sampling_frequency must be positive")
    if n_runs < 1:
        raise ValueError("n_runs must be >= 1")
    if track_height <= 0:
        raise ValueError("track_height must be positive")
    if running_speed <= 0:
        raise ValueError("running_speed must be positive")
    if place_field_variance <= 0:
        raise ValueError("place_field_variance must be positive")
    if max_rate < 0:
        raise ValueError("max_rate must be non-negative")
    if space_constant_um <= 0:
        raise ValueError("space_constant_um must be positive")
    low, high = base_amplitude_range
    if not (0 <= low <= high):
        raise ValueError("base_amplitude_range must satisfy 0 <= low <= high")
    if contact_noise_std < 0:
        raise ValueError("contact_noise_std must be non-negative")
    if size_jitter_std < 0:
        raise ValueError("size_jitter_std must be non-negative")
    if place_soma_coupling not in ("ordered", "shuffled"):
        raise ValueError("place_soma_coupling must be 'ordered' or 'shuffled'")
    if max_visible_contacts is not None and max_visible_contacts < 1:
        raise ValueError("max_visible_contacts must be >= 1 when set")
    if common_mode_noise_std < 0:
        raise ValueError("common_mode_noise_std must be non-negative")
    if amplitude_nuisance_log_std < 0:
        raise ValueError("amplitude_nuisance_log_std must be non-negative")
    if template_jitter_std < 0:
        raise ValueError("template_jitter_std must be non-negative")
    if not (0.0 <= unit_overlap <= 1.0):
        raise ValueError("unit_overlap must be in [0, 1]")
    if hash_rate < 0:
        raise ValueError("hash_rate must be non-negative")
    if hash_amplitude < 0:
        raise ValueError("hash_amplitude must be non-negative")
    n_sources = sum(
        x is not None
        for x in (mearec_h5_path, template_amplitudes, unit_contact_amplitudes)
    )
    if n_sources > 1:
        raise ValueError(
            "Provide at most one of mearec_h5_path / template_amplitudes / "
            "unit_contact_amplitudes"
        )

    seed_sequence = np.random.SeedSequence(seed)
    setup_seed, spike_seed, size_seed, noise_seed, hash_seed = seed_sequence.spawn(5)
    setup_rng = np.random.default_rng(setup_seed)
    spike_rng = np.random.default_rng(spike_seed)
    size_rng = np.random.default_rng(size_seed)
    noise_rng = np.random.default_rng(noise_seed)
    hash_rng = np.random.default_rng(hash_seed)
    full_layout = (
        probe_layout if probe_layout is not None else get_probe_layout(probe_name)
    )
    layout = full_layout
    subsample_columns: np.ndarray | None = None
    if contacts_per_shank is not None:
        # Column indices kept by the subsample, so a FULL unit×contact amplitude
        # matrix (MEArec / npz / array) can be reused across a contacts sweep.
        subsample_columns = full_layout.subsample_column_indices(contacts_per_shank)
        layout = full_layout.subsample_contacts_per_shank(contacts_per_shank)

    shank_ids = layout.shank_ids
    n_shanks = len(shank_ids)
    unit_shank_ids = np.repeat(np.asarray(shank_ids, dtype=int), n_units_per_shank)
    n_units = unit_shank_ids.size
    unit_place_centers = _unit_place_centers(
        place_field_means=place_field_means,
        n_units_per_shank=n_units_per_shank,
        n_shanks=n_shanks,
        track_height=track_height,
    )
    if place_soma_coupling == "shuffled":
        # Break the monotonic place-field <-> soma-depth coupling WITHIN each
        # shank: permute place centers among that shank's units only. This
        # destroys the depth<->position ordering (the intended confound) while
        # keeping each shank's place-field coverage identical to "ordered", so a
        # global permutation does not perturb per-shank coverage by chance.
        for sid in shank_ids:
            in_shank = np.flatnonzero(unit_shank_ids == sid)
            unit_place_centers[in_shank] = setup_rng.permutation(
                unit_place_centers[in_shank]
            )
    unit_soma_positions = _make_unit_soma_positions(
        layout,
        unit_shank_ids,
        lateral_offset_um=lateral_offset_um,
        lateral_jitter_um=lateral_jitter_um,
        rng=setup_rng,
    )
    unit_base_amplitudes = setup_rng.uniform(*base_amplitude_range, size=n_units)

    if mearec_h5_path is not None or unit_contact_amplitudes is not None:
        # Full unit×(full-probe) amplitude matrix. Assign units to shanks on the
        # FULL probe FIRST (frozen across the contacts sweep), THEN slice the
        # subsampled columns for each shank. Routing must precede subsampling so a
        # peak contact dropped at low contacts_per_shank cannot reassign a unit's
        # shank (which would break the fixed-population control).
        if mearec_h5_path is not None:
            full_amplitudes = load_mearec_template_amplitudes(
                mearec_h5_path, amplitude_metric=amplitude_metric
            )
        else:
            full_amplitudes = np.asarray(unit_contact_amplitudes, dtype=float)
        if (
            full_amplitudes.ndim != 2
            or full_amplitudes.shape[1] != full_layout.n_contacts
        ):
            raise ValueError(
                f"template amplitudes must be (n_units, {full_layout.n_contacts}); "
                f"got {full_amplitudes.shape}"
            )
        rows_per_shank = _assign_units_to_shanks(
            full_amplitudes,
            full_layout,
            n_units_per_shank=n_units_per_shank,
            route_by_peak_contact=route_by_peak_contact,
        )
        full_column_shank = np.asarray(
            [c.shank_id for c in full_layout.contacts], dtype=int
        )
        shank_template_amplitudes = []
        for shank_id, rows in zip(layout.shank_ids, rows_per_shank, strict=True):
            if subsample_columns is not None:
                cols = np.asarray(
                    [
                        int(subsample_columns[i])
                        for i, contact in enumerate(layout.contacts)
                        if contact.shank_id == shank_id
                    ],
                    dtype=int,
                )
            else:
                cols = np.flatnonzero(full_column_shank == shank_id)
            shank_template_amplitudes.append(full_amplitudes[np.ix_(rows, cols)])
        unit_base_amplitudes = np.concatenate(
            [templates.max(axis=1) for templates in shank_template_amplitudes]
        )
    elif template_amplitudes is None:
        shank_template_amplitudes = _make_physics_template_amplitudes(
            layout,
            unit_shank_ids,
            unit_soma_positions,
            unit_base_amplitudes,
            decay_kind=decay_kind,
            space_constant_um=space_constant_um,
            amplitude_metric=amplitude_metric,
        )
    else:
        # Reached only when template_amplitudes was supplied (mearec_h5_path is
        # None here, and the both-None case took the first branch).
        assert template_amplitudes is not None
        shank_template_amplitudes = [
            np.asarray(shank_templates, dtype=float)
            for shank_templates in template_amplitudes
        ]
        if len(shank_template_amplitudes) != n_shanks:
            raise ValueError(
                "template_amplitudes must have one array per shank; got "
                f"{len(shank_template_amplitudes)} for {n_shanks} shanks"
            )
        for shank_list_ind, shank_id in enumerate(shank_ids):
            n_contacts = len(layout.contacts_by_shank()[shank_id])
            expected_shape = (n_units_per_shank, n_contacts)
            if shank_template_amplitudes[shank_list_ind].shape != expected_shape:
                raise ValueError(
                    "template_amplitudes arrays must have shape "
                    "(n_units_per_shank, n_contacts_for_shank); shank "
                    f"{shank_id} expected {expected_shape}, got "
                    f"{shank_template_amplitudes[shank_list_ind].shape}"
                )
        unit_base_amplitudes = np.concatenate(
            [templates.max(axis=1) for templates in shank_template_amplitudes]
        )

    if max_visible_contacts is not None:
        shank_template_amplitudes = [
            _sparsify_template_rows(templates, max_visible_contacts)
            for templates in shank_template_amplitudes
        ]

    if unit_overlap > 0.0:
        # Blend each unit's template toward its shank's mean template so unit
        # mark clusters smear into each other (real units are not cleanly
        # separable). overlap=0 keeps distinct units; overlap=1 makes every unit
        # on a shank share the mean template (mark-indistinguishable).
        shank_template_amplitudes = [
            (1.0 - unit_overlap) * templates
            + unit_overlap * templates.mean(axis=0, keepdims=True)
            for templates in shank_template_amplitudes
        ]

    n_samples = int(n_runs * sampling_frequency * 2 * track_height / running_speed)
    position_time = simulate_time(n_samples, sampling_frequency)
    position_1d = simulate_position(position_time, track_height, running_speed)
    position = position_1d[:, None]

    per_shank_times: list[list[np.ndarray]] = [[] for _ in shank_ids]
    per_shank_features: list[list[np.ndarray]] = [[] for _ in shank_ids]
    per_shank_clean: list[list[np.ndarray]] = [[] for _ in shank_ids]
    per_shank_unit_ids: list[list[np.ndarray]] = [[] for _ in shank_ids]
    per_shank_true_position: list[list[np.ndarray]] = [[] for _ in shank_ids]

    shank_to_list_ind = {shank_id: i for i, shank_id in enumerate(shank_ids)}
    for unit_ind in range(n_units):
        rate = simulate_place_field_firing_rate(
            np.atleast_1d(unit_place_centers[unit_ind]),
            position_1d,
            max_rate=max_rate,
            variance=place_field_variance,
        )
        spike_indicator = (
            simulate_poisson_spikes(rate, sampling_frequency, rng=spike_rng) > 0
        )
        spike_sample_ind = np.flatnonzero(spike_indicator)
        if spike_sample_ind.size == 0:
            continue

        shank_id = int(unit_shank_ids[unit_ind])
        shank_list_ind = shank_to_list_ind[shank_id]
        local_unit_ind = int(np.sum(unit_shank_ids[:unit_ind] == shank_id))
        template = shank_template_amplitudes[shank_list_ind][local_unit_ind]
        n_spk = spike_sample_ind.size
        scale = 1.0 + size_rng.normal(0.0, size_jitter_std, size=n_spk)
        if amplitude_nuisance_log_std > 0.0:
            # Large per-spike multiplicative gain nuisance (bursting attenuation,
            # gain drift): a dominant variance direction unrelated to position.
            scale = scale * np.exp(
                size_rng.normal(0.0, amplitude_nuisance_log_std, size=n_spk)
            )
        scale = np.clip(scale, 0.0, None)
        pattern = np.broadcast_to(template, (n_spk, template.size)).copy()
        if template_jitter_std > 0.0:
            # Within-unit pattern variability: each spike deviates from the unit
            # template, blurring the per-unit mark cluster. Clip to non-negative
            # so multiplicative jitter cannot flip a peak amplitude negative
            # (unphysical for peak-amplitude marks).
            pattern = np.clip(
                pattern
                * (1.0 + size_rng.normal(0.0, template_jitter_std, size=pattern.shape)),
                0.0,
                None,
            )
        clean = scale[:, None] * pattern
        if detection_threshold > 0.0:
            keep = clean.max(axis=1) >= detection_threshold
            spike_sample_ind = spike_sample_ind[keep]
            clean = clean[keep]
            if spike_sample_ind.size == 0:
                continue
        noise = noise_rng.normal(0.0, contact_noise_std, size=clean.shape)
        if common_mode_noise_std > 0.0:
            # Correlated noise shared across all contacts of a spike.
            noise = noise + noise_rng.normal(
                0.0, common_mode_noise_std, size=(clean.shape[0], 1)
            )
        features = clean + noise

        per_shank_times[shank_list_ind].append(position_time[spike_sample_ind])
        per_shank_features[shank_list_ind].append(features)
        per_shank_clean[shank_list_ind].append(clean)
        per_shank_unit_ids[shank_list_ind].append(
            np.full(spike_sample_ind.size, unit_ind, dtype=int)
        )
        per_shank_true_position[shank_list_ind].append(position_1d[spike_sample_ind])

    if hash_rate > 0.0:
        # Near-threshold multiunit "hash": a high-rate, position-UNTUNED, low
        # amplitude population (labeled unit id -1). Spike times are sampled
        # uniformly so the mark distribution does not depend on position; each
        # spike gets a small amplitude on every contact, scaled by the same
        # per-spike shared gain as the units, so the hash forms the dominant
        # low-amplitude blob (slightly stretched along the diagonal) that
        # dominates real clusterless mark distributions.
        duration = float(position_time[-1])
        n_hash = int(round(hash_rate * duration))
        for shank_list_ind, shank_id in enumerate(shank_ids):
            if n_hash == 0:
                continue
            n_contacts = len(layout.contacts_by_shank()[shank_id])
            sample_ind = hash_rng.integers(0, n_samples, size=n_hash)
            base = hash_amplitude * hash_rng.uniform(
                0.2, 1.0, size=(n_hash, n_contacts)
            )
            gain = np.ones(n_hash)
            if amplitude_nuisance_log_std > 0.0:
                gain = np.exp(
                    hash_rng.normal(0.0, amplitude_nuisance_log_std, size=n_hash)
                )
            clean = gain[:, None] * base
            noise = hash_rng.normal(0.0, contact_noise_std, size=clean.shape)
            if common_mode_noise_std > 0.0:
                noise = noise + hash_rng.normal(
                    0.0, common_mode_noise_std, size=(n_hash, 1)
                )
            per_shank_times[shank_list_ind].append(position_time[sample_ind])
            per_shank_features[shank_list_ind].append(clean + noise)
            per_shank_clean[shank_list_ind].append(clean)
            per_shank_unit_ids[shank_list_ind].append(np.full(n_hash, -1, dtype=int))
            per_shank_true_position[shank_list_ind].append(position_1d[sample_ind])

    spike_times: list[np.ndarray] = []
    spike_waveform_features: list[np.ndarray] = []
    clean_waveform_features: list[np.ndarray] = []
    spike_unit_ids: list[np.ndarray] = []
    spike_true_position: list[np.ndarray] = []

    for shank_list_ind, shank_id in enumerate(shank_ids):
        n_features = len(layout.contacts_by_shank()[shank_id])
        if per_shank_times[shank_list_ind]:
            times = np.concatenate(per_shank_times[shank_list_ind])
            features = np.concatenate(per_shank_features[shank_list_ind], axis=0)
            clean = np.concatenate(per_shank_clean[shank_list_ind], axis=0)
            unit_ids = np.concatenate(per_shank_unit_ids[shank_list_ind])
            true_pos = np.concatenate(per_shank_true_position[shank_list_ind])
            order = np.argsort(times, kind="stable")
            times = _strictly_increasing_times(times[order], sampling_frequency)
            spike_times.append(times)
            spike_waveform_features.append(features[order].astype(np.float64))
            clean_waveform_features.append(clean[order].astype(np.float64))
            spike_unit_ids.append(unit_ids[order])
            spike_true_position.append(true_pos[order].astype(np.float64))
        else:
            spike_times.append(np.zeros((0,), dtype=np.float64))
            spike_waveform_features.append(np.zeros((0, n_features), dtype=np.float64))
            clean_waveform_features.append(np.zeros((0, n_features), dtype=np.float64))
            spike_unit_ids.append(np.zeros((0,), dtype=int))
            spike_true_position.append(np.zeros((0,), dtype=np.float64))

    dt = 1.0 / float(sampling_frequency)
    edges = np.arange(0.0, position_time[-1] + dt + 1e-12, dt)
    environment = Environment(place_bin_size=1.0)
    environment.fit_place_grid(position)
    contacts_by_shank = layout.contacts_by_shank()
    contact_positions_by_shank = {
        shank_id: np.asarray(
            [(c.rel_x, c.rel_y, c.rel_z) for c in contacts], dtype=float
        )
        for shank_id, contacts in contacts_by_shank.items()
    }

    return MearecPlacefieldSimOutput(
        position_time=position_time.astype(np.float64),
        position=position.astype(np.float64),
        edges=edges.astype(np.float64),
        spike_times=spike_times,
        spike_waveform_features=spike_waveform_features,
        environment=environment,
        bin_widths=np.diff(edges).astype(np.float64),
        probe_layout=layout,
        ground_truth=ShankMarkGroundTruth(
            unit_shank_ids=unit_shank_ids,
            unit_place_field_centers=unit_place_centers,
            unit_soma_positions_um=unit_soma_positions,
            unit_base_amplitudes=unit_base_amplitudes,
            template_amplitudes=shank_template_amplitudes,
            spike_unit_ids=spike_unit_ids,
            spike_true_position=spike_true_position,
            clean_waveform_features=clean_waveform_features,
            contact_indices_by_shank=layout.contact_indices_by_shank(),
            contact_positions_by_shank_um=contact_positions_by_shank,
        ),
    )


def fit_mark_transform(
    spike_waveform_features: list[np.ndarray],
    *,
    method: FeatureMethod = "raw",
    n_components: int | None = None,
    is_training: list[np.ndarray] | None = None,
    whitening_eps: float = 1e-6,
) -> FeatureTransform:
    """Fit a simple per-shank mark transform for experiments."""
    if method == "raw" or method == "physics":
        return FeatureTransform(method=method)
    if is_training is not None and len(is_training) != len(spike_waveform_features):
        raise ValueError("is_training must have one mask per shank")
    if whitening_eps <= 0.0:
        raise ValueError("whitening_eps must be positive")

    means: list[np.ndarray] = []
    scales: list[np.ndarray] = []
    components: list[np.ndarray] = []
    for i, features in enumerate(spike_waveform_features):
        features = np.asarray(features, dtype=float)
        n_features = features.shape[1]
        if is_training is None:
            fit_features = features
        else:
            mask = np.asarray(is_training[i], dtype=bool)
            if mask.shape != (features.shape[0],):
                raise ValueError(
                    "Each is_training mask must match the corresponding "
                    f"feature row count; shank {i} got mask shape {mask.shape} "
                    f"for {features.shape[0]} rows"
                )
            fit_features = features[mask]

        if fit_features.size == 0:
            means.append(np.zeros(n_features))
            scales.append(np.ones(n_features))
            # Only pca/whiten consume `components`; zscore discards it (see the
            # return), so don't append a placeholder for it.
            if method == "pca":
                if n_components is None:
                    raise ValueError("n_components is required for method='pca'")
                components.append(np.zeros((n_features, n_components)))
            elif method == "whiten":
                components.append(np.eye(n_features))
            continue

        if method == "zscore" or method == "pca":
            mean = fit_features.mean(axis=0)
            scale = fit_features.std(axis=0)
            scale = np.where(scale > 0.0, scale, 1.0)
            centered = (fit_features - mean) / scale
            means.append(mean)
            scales.append(scale)
        elif method == "whiten":
            mean = fit_features.mean(axis=0)
            centered = fit_features - mean
            means.append(mean)
            scales.append(np.ones(n_features))
        else:
            raise ValueError(f"Unknown feature transform {method!r}")

        if method == "pca":
            if n_components is None:
                raise ValueError("n_components is required for method='pca'")
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            k = min(n_components, vt.shape[0])
            component_matrix = np.zeros((features.shape[1], n_components))
            component_matrix[:, :k] = vt[:k].T
            components.append(component_matrix)
        elif method == "whiten":
            if fit_features.shape[0] <= 1:
                components.append(np.eye(n_features))
            else:
                cov = np.atleast_2d(np.cov(centered, rowvar=False))
                vals, vecs = np.linalg.eigh(cov)
                inv_sqrt = 1.0 / np.sqrt(np.maximum(vals, whitening_eps))
                components.append(vecs @ np.diag(inv_sqrt) @ vecs.T)
    return FeatureTransform(
        method=method,
        mean=means,
        scale=scales,
        components=components if method in {"pca", "whiten"} else None,
    )


def apply_mark_transform(
    spike_waveform_features: list[np.ndarray],
    transform: FeatureTransform,
    *,
    contact_positions_by_shank_um: dict[int, np.ndarray] | None = None,
    shank_ids: tuple[int, ...] | None = None,
) -> list[np.ndarray]:
    """Apply a fitted per-shank mark transform."""
    if transform.method == "raw":
        return [
            np.asarray(features, dtype=float) for features in spike_waveform_features
        ]

    if transform.method in {"zscore", "pca", "whiten"}:
        if transform.mean is None or transform.scale is None:
            raise ValueError("zscore/pca/whiten transforms require mean and scale")
        out: list[np.ndarray] = []
        for i, features in enumerate(spike_waveform_features):
            centered = (features - transform.mean[i]) / transform.scale[i]
            if transform.method in {"pca", "whiten"}:
                if transform.components is None:
                    raise ValueError("pca/whiten transform requires components")
                centered = centered @ transform.components[i]
            out.append(centered.astype(np.float64))
        return out

    if transform.method == "physics":
        if contact_positions_by_shank_um is None or shank_ids is None:
            raise ValueError(
                "physics transform requires contact_positions_by_shank_um and shank_ids"
            )
        return [
            _physics_summary_features(
                features, contact_positions_by_shank_um[int(shank_id)]
            )
            for features, shank_id in zip(
                spike_waveform_features, shank_ids, strict=True
            )
        ]

    raise ValueError(f"Unknown feature transform {transform.method!r}")


def _physics_summary_features(
    features: np.ndarray, contact_positions_um: np.ndarray
) -> np.ndarray:
    """Summarize amplitude pattern using simple contact-geometry features."""
    if features.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    weights = np.clip(np.asarray(features, dtype=float), 0.0, None)
    total = weights.sum(axis=1)
    safe_total = np.where(total > 0.0, total, 1.0)
    y = np.asarray(contact_positions_um, dtype=float)[:, 1]
    center_y = (weights @ y) / safe_total
    spread_y = np.sqrt(
        np.sum(weights * ((y[None, :] - center_y[:, None]) ** 2), axis=1) / safe_total
    )
    max_y = y[np.argmax(weights, axis=1)]
    return np.column_stack([total, center_y, spread_y, max_y]).astype(np.float64)


def make_tetrode_mearec_placefield_run_data(
    **kwargs,
) -> MearecPlacefieldSimOutput:
    """Convenience wrapper for the 1-shank x 4-contact tetrode baseline."""
    return make_mearec_placefield_run_data(
        probe_layout=tetrode_probe_layout(),
        **kwargs,
    )
