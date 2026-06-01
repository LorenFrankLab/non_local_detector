"""Physics-based ground-truth clusterless simulator for the curse-of-dimensionality study.

Why this exists
---------------
The in-repo simulator (`simulate_multiunit_with_place_fields`) fabricates marks
as isotropic Gaussian blobs that are *linearly separated* in feature space, with
no relationship to electrode geometry. The scientific question here is what
happens to the clusterless KDE likelihood as the number of recording **contacts**
grows, where the per-spike feature ("mark") is the **peak waveform amplitude on
each contact**. That requires the real physics: a spike's amplitude on a contact
falls off with the soma->contact distance, so the amplitude *pattern across
contacts* is a deterministic function of a few latent variables (soma position +
spike size), regardless of how many contacts there are.

Model (point-source extracellular approximation)
------------------------------------------------
- 1-D linear track; animal runs back and forth (reuses `simulate_position`).
- `n_neurons` place cells. Each neuron has TWO independent properties:
    * `place_center`  : where on the track it fires   (behavioral tuning)
    * `soma_xy`       : physical location near the probe (sets the across-contact
                        amplitude pattern)
    * `base_amplitude`: intrinsic spike size (uV-ish)
- Spikes: inhomogeneous Poisson with a Gaussian place field
  (`simulate_place_field_firing_rate` + `simulate_poisson_spikes`).
- Mark: for a spike from neuron n at contacts {c}, the amplitude on contact c is

      a_c = base_amplitude * (1 + size_jitter) * decay(||soma_n - pos_c||)
            + N(0, contact_noise_std)

  where `decay` is a monotonically decreasing function of distance (default an
  exponential space constant; a 1/r monopole option is provided).

Crucially: the *clean* mark vector lives on a manifold of intrinsic dimension
~= dim(soma) + 1 (spike size) -- e.g. 3 for a 2-D probe -- embedded in an
`n_contacts`-dimensional ambient space. That gap is the curse-of-dimensionality
substrate, and it is the structure a physics-aware likelihood could exploit.

All amplitudes are in arbitrary "uV-like" units; all times in seconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from non_local_detector.simulate.simulate import (
    simulate_place_field_firing_rate,
    simulate_poisson_spikes,
    simulate_position,
    simulate_time,
)

DecayKind = Literal["exp", "monopole"]


@dataclass(frozen=True)
class ProbeGeometry:
    """Contact positions of a probe, in micrometers.

    Attributes
    ----------
    positions : np.ndarray, shape (n_contacts, n_space_dims)
        Contact coordinates in micrometers.
    name : str
        Human-readable label.
    """

    positions: np.ndarray
    name: str = "probe"

    @property
    def n_contacts(self) -> int:
        return int(self.positions.shape[0])

    @property
    def span_um(self) -> float:
        """Extent of the probe along its longest axis (um)."""
        return float(
            np.max(self.positions, axis=0).max() - np.min(self.positions, axis=0).min()
        )


def linear_probe(
    n_contacts: int,
    *,
    span_um: float | None = None,
    pitch_um: float | None = None,
    lateral_offset_um: float = 0.0,
) -> ProbeGeometry:
    """A single-shank line of contacts in a 2-D plane.

    Provide EITHER `span_um` (fixed physical extent -> 'denser sampling' arm)
    OR `pitch_um` (fixed spacing -> 'wider coverage' arm). The shank lies along
    y at x = `lateral_offset_um`.

    Parameters
    ----------
    n_contacts : int
        Number of contacts.
    span_um : float, optional
        Total contact span (first..last). Mutually exclusive with `pitch_um`.
    pitch_um : float, optional
        Spacing between adjacent contacts. Mutually exclusive with `span_um`.
    lateral_offset_um : float, optional
        x-position of the shank (so somas off the shank have nonzero distance).

    Returns
    -------
    ProbeGeometry
    """
    if (span_um is None) == (pitch_um is None):
        raise ValueError("Pass exactly one of span_um or pitch_um.")
    if n_contacts < 1:
        raise ValueError("n_contacts must be >= 1.")
    if span_um is not None:
        span = float(span_um)
        ys = np.linspace(0.0, span, n_contacts) if n_contacts > 1 else np.array([0.0])
        tag = f"linear-span{span:g}-n{n_contacts}"
    else:
        pitch = float(pitch_um)  # type: ignore[arg-type]
        ys = np.arange(n_contacts) * pitch
        tag = f"linear-pitch{pitch:g}-n{n_contacts}"
    positions = np.column_stack([np.full(n_contacts, lateral_offset_um), ys])
    return ProbeGeometry(positions=positions, name=tag)


@dataclass(frozen=True)
class NeuronPopulation:
    """Ground-truth neuron parameters.

    Attributes
    ----------
    place_centers : np.ndarray, shape (n_neurons,)
        Place-field centers on the 1-D track.
    soma_xy : np.ndarray, shape (n_neurons, n_space_dims)
        Soma positions in probe space (um).
    base_amplitude : np.ndarray, shape (n_neurons,)
        Intrinsic spike amplitude per neuron.
    place_variance : float
        Gaussian place-field variance (track units^2).
    max_rate : float
        Peak firing rate (Hz).
    """

    place_centers: np.ndarray
    soma_xy: np.ndarray
    base_amplitude: np.ndarray
    place_variance: float = 12.5
    max_rate: float = 15.0

    @property
    def n_neurons(self) -> int:
        return int(self.place_centers.shape[0])


def make_neuron_population(
    n_neurons: int,
    *,
    track_height: float,
    probe_span_um: float,
    lateral_offset_um: float = 20.0,
    lateral_jitter_um: float = 15.0,
    amplitude_range: tuple[float, float] = (100.0, 300.0),
    place_variance: float = 12.5,
    max_rate: float = 15.0,
    rng: np.random.Generator,
) -> NeuronPopulation:
    """Create a population whose somas straddle the probe along its long axis.

    Place-field centers tile the track. Soma y-positions are spread across the
    probe span so different neurons are 'closest' to different contacts; soma
    x-positions sit near the shank with jitter.
    """
    place_centers = np.linspace(
        0.05 * track_height, 0.95 * track_height, n_neurons
    )
    soma_y = np.linspace(0.0, probe_span_um, n_neurons)
    soma_x = lateral_offset_um + rng.normal(0.0, lateral_jitter_um, size=n_neurons)
    soma_xy = np.column_stack([soma_x, soma_y])
    base_amplitude = rng.uniform(*amplitude_range, size=n_neurons)
    return NeuronPopulation(
        place_centers=place_centers,
        soma_xy=soma_xy,
        base_amplitude=base_amplitude,
        place_variance=place_variance,
        max_rate=max_rate,
    )


def amplitude_decay(
    distances_um: np.ndarray,
    *,
    kind: DecayKind = "exp",
    space_constant_um: float = 30.0,
) -> np.ndarray:
    """Monotonic amplitude attenuation vs soma->contact distance.

    Parameters
    ----------
    distances_um : np.ndarray
        Euclidean distances (um).
    kind : {'exp', 'monopole'}
        'exp'      : exp(-r / lambda)  (default; lambda = space_constant_um)
        'monopole' : lambda / (lambda + r)  (1/r-like point source)
    space_constant_um : float
        Decay length scale.

    Returns
    -------
    np.ndarray
        Attenuation in [0, 1], same shape as `distances_um`.
    """
    r = np.asarray(distances_um, dtype=float)
    lam = float(space_constant_um)
    if kind == "exp":
        return np.exp(-r / lam)
    if kind == "monopole":
        return lam / (lam + r)
    raise ValueError(f"Unknown decay kind {kind!r}.")


@dataclass
class PhysicsSimOutput:
    """Decoder-ready outputs plus per-spike ground truth.

    Decoder inputs (single electrode = whole probe; mark dim == n_contacts):
        position_time, position, spike_times[list], spike_waveform_features[list]
    Ground truth (for diagnostics, NOT given to the decoder):
        spike_neuron_id, spike_true_position, clean_features (noise-free marks)
    """

    position_time: np.ndarray
    position: np.ndarray  # (n_time, 1)
    spike_times: list[np.ndarray]
    spike_waveform_features: list[np.ndarray]
    sampling_frequency: float
    probe: ProbeGeometry
    neurons: NeuronPopulation
    spike_neuron_id: np.ndarray
    spike_true_position: np.ndarray
    clean_features: np.ndarray
    meta: dict = field(default_factory=dict)


def simulate_clusterless_from_amplitude_profile(
    *,
    amplitude_profile: np.ndarray,
    place_centers: np.ndarray,
    contact_positions: np.ndarray,
    track_height: float = 175.0,
    running_speed: float = 15.0,
    n_runs: int = 8,
    sampling_frequency: float = 1000.0,
    max_rate: float = 15.0,
    place_variance: float = 12.5,
    size_jitter_std: float = 0.1,
    contact_noise_std: float = 5.0,
    seed: int | None = 0,
) -> "PhysicsSimOutput":
    """Like `simulate_physics_clusterless` but with an EXPLICIT per-unit,
    per-contact amplitude profile (e.g. from MEArec biophysical templates)
    instead of an analytic distance decay.

    Parameters
    ----------
    amplitude_profile : np.ndarray, shape (n_units, n_contacts)
        Peak amplitude of each unit on each contact (the biophysics).
    place_centers : np.ndarray, shape (n_units,)
        Place-field center on the track for each unit (behavior).
    contact_positions : np.ndarray, shape (n_contacts, n_space_dims)
        Contact coordinates (um); carried through for the localization transform.

    Returns
    -------
    PhysicsSimOutput
        One electrode spanning all contacts; mark dim == n_contacts.
    """
    rng = np.random.default_rng(seed)
    n_units, n_contacts = amplitude_profile.shape
    if place_centers.shape[0] != n_units:
        raise ValueError("place_centers must have one entry per unit.")

    n_samples = int(n_runs * sampling_frequency * 2 * track_height / running_speed)
    position_time = simulate_time(n_samples, sampling_frequency)
    position_1d = simulate_position(position_time, track_height, running_speed)
    position = position_1d[:, np.newaxis]

    all_idx, all_clean, all_nid = [], [], []
    for nid in range(n_units):
        rate = simulate_place_field_firing_rate(
            np.atleast_1d(place_centers[nid]),
            position_1d,
            max_rate=max_rate,
            variance=place_variance,
        )
        spikes = simulate_poisson_spikes(rate, int(round(sampling_frequency)), rng=rng)
        spike_idx = np.flatnonzero(spikes > 0)
        if spike_idx.size == 0:
            continue
        size = np.clip(1.0 + rng.normal(0.0, size_jitter_std, spike_idx.size), 0.0, None)
        clean = size[:, None] * amplitude_profile[nid][None, :]
        all_idx.append(spike_idx)
        all_clean.append(clean)
        all_nid.append(np.full(spike_idx.size, nid))

    if not all_idx:
        raise RuntimeError("No spikes generated; check firing-rate parameters.")

    time_idx = np.concatenate(all_idx)
    clean = np.concatenate(all_clean, axis=0)
    neuron_id = np.concatenate(all_nid)
    order = np.argsort(time_idx, kind="stable")
    time_idx, clean, neuron_id = time_idx[order], clean[order], neuron_id[order]

    spike_times = position_time[time_idx].astype(np.float64)
    if spike_times.size > 1:
        dt = 1.0 / sampling_frequency
        dup = np.flatnonzero(np.diff(spike_times) <= 0)
        while dup.size:
            spike_times[dup + 1] = spike_times[dup] + 1e-9 * dt
            dup = np.flatnonzero(np.diff(spike_times) <= 0)

    features = clean + rng.normal(0.0, contact_noise_std, size=clean.shape)
    probe = ProbeGeometry(positions=np.asarray(contact_positions)[:, :2], name="mearec")
    return PhysicsSimOutput(
        position_time=position_time.astype(np.float64),
        position=position.astype(np.float64),
        spike_times=[spike_times],
        spike_waveform_features=[features.astype(np.float64)],
        sampling_frequency=float(sampling_frequency),
        probe=probe,
        neurons=NeuronPopulation(
            place_centers=place_centers,
            soma_xy=np.zeros((n_units, 2)),
            base_amplitude=amplitude_profile.max(axis=1),
            place_variance=place_variance,
            max_rate=max_rate,
        ),
        spike_neuron_id=neuron_id,
        spike_true_position=position_1d[time_idx].astype(np.float64),
        clean_features=clean.astype(np.float64),
        meta={"n_contacts": n_contacts, "source": "mearec_amplitude_profile"},
    )


def simulate_physics_clusterless(
    *,
    probe: ProbeGeometry,
    neurons: NeuronPopulation,
    track_height: float = 175.0,
    running_speed: float = 15.0,
    n_runs: int = 15,
    sampling_frequency: float = 1000.0,
    decay_kind: DecayKind = "exp",
    space_constant_um: float = 30.0,
    size_jitter_std: float = 0.1,
    contact_noise_std: float = 5.0,
    detection_threshold: float = 0.0,
    seed: int | None = 0,
) -> PhysicsSimOutput:
    """Simulate clusterless spikes whose marks are amplitude-per-contact.

    One electrode is returned spanning the whole probe, so the mark
    dimensionality equals ``probe.n_contacts``. All neurons near the probe
    contribute spikes to that single (unsorted) electrode stream.

    Parameters
    ----------
    probe : ProbeGeometry
        Contact positions (um).
    neurons : NeuronPopulation
        Ground-truth neurons.
    track_height, running_speed, n_runs, sampling_frequency
        Trajectory parameters (reuses `simulate_position`).
    decay_kind, space_constant_um
        Amplitude attenuation model.
    size_jitter_std : float
        Std of multiplicative per-spike amplitude jitter (spike-size variability).
    contact_noise_std : float
        Std of additive per-contact Gaussian noise on the mark.
    detection_threshold : float
        A spike is kept only if its max across-contact clean amplitude exceeds
        this (mimics a detection threshold; 0 keeps all spikes).
    seed : int | None
        RNG seed.

    Returns
    -------
    PhysicsSimOutput
    """
    rng = np.random.default_rng(seed)

    n_samples = int(n_runs * sampling_frequency * 2 * track_height / running_speed)
    position_time = simulate_time(n_samples, sampling_frequency)
    position_1d = simulate_position(position_time, track_height, running_speed)
    position = position_1d[:, np.newaxis]

    contact_pos = probe.positions  # (n_contacts, n_space_dims)
    n_contacts = probe.n_contacts

    all_idx: list[np.ndarray] = []
    all_clean: list[np.ndarray] = []
    all_nid: list[np.ndarray] = []

    for nid in range(neurons.n_neurons):
        rate = simulate_place_field_firing_rate(
            np.atleast_1d(neurons.place_centers[nid]),
            position_1d,
            max_rate=neurons.max_rate,
            variance=neurons.place_variance,
        )
        spikes = simulate_poisson_spikes(rate, int(round(sampling_frequency)), rng=rng)
        spike_idx = np.flatnonzero(spikes > 0)
        if spike_idx.size == 0:
            continue

        soma = neurons.soma_xy[nid]  # (n_space_dims,)
        dist = np.linalg.norm(contact_pos - soma[None, :], axis=1)  # (n_contacts,)
        atten = amplitude_decay(
            dist, kind=decay_kind, space_constant_um=space_constant_um
        )  # (n_contacts,)
        size = 1.0 + rng.normal(0.0, size_jitter_std, size=spike_idx.size)
        size = np.clip(size, 0.0, None)
        clean = (
            neurons.base_amplitude[nid]
            * size[:, None]
            * atten[None, :]
        )  # (n_spikes, n_contacts)

        all_idx.append(spike_idx)
        all_clean.append(clean)
        all_nid.append(np.full(spike_idx.size, nid))

    if not all_idx:
        raise RuntimeError("No spikes generated; check firing-rate parameters.")

    time_idx = np.concatenate(all_idx)
    clean = np.concatenate(all_clean, axis=0)
    neuron_id = np.concatenate(all_nid)

    # Sort by time so the electrode stream is strictly increasing.
    order = np.argsort(time_idx, kind="stable")
    time_idx, clean, neuron_id = time_idx[order], clean[order], neuron_id[order]

    # Resolve simultaneous spikes (same time bin) by nudging within the bin so
    # times stay strictly increasing without changing bin assignment.
    spike_times = position_time[time_idx].astype(np.float64)
    if spike_times.size > 1:
        dt = 1.0 / sampling_frequency
        dup = np.flatnonzero(np.diff(spike_times) <= 0)
        while dup.size:
            spike_times[dup + 1] = spike_times[dup] + 1e-9 * dt
            dup = np.flatnonzero(np.diff(spike_times) <= 0)

    features = clean + rng.normal(0.0, contact_noise_std, size=clean.shape)

    if detection_threshold > 0.0:
        keep = clean.max(axis=1) > detection_threshold
        spike_times = spike_times[keep]
        features = features[keep]
        clean = clean[keep]
        neuron_id = neuron_id[keep]
        time_idx = time_idx[keep]

    return PhysicsSimOutput(
        position_time=position_time.astype(np.float64),
        position=position.astype(np.float64),
        spike_times=[spike_times],
        spike_waveform_features=[features.astype(np.float64)],
        sampling_frequency=float(sampling_frequency),
        probe=probe,
        neurons=neurons,
        spike_neuron_id=neuron_id,
        spike_true_position=position_1d[time_idx].astype(np.float64),
        clean_features=clean.astype(np.float64),
        meta={
            "n_contacts": n_contacts,
            "decay_kind": decay_kind,
            "space_constant_um": space_constant_um,
            "contact_noise_std": contact_noise_std,
            "size_jitter_std": size_jitter_std,
            "track_height": track_height,
        },
    )
