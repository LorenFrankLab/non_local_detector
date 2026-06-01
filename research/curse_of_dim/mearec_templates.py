"""Biophysical per-contact amplitude profiles from MEArec, for clusterless marks.

Design (why this shape)
-----------------------
MEArec simulates extracellular *voltage templates* — for each cell instance at a
soma location, the spike waveform on every probe contact, via NEURON+LFPy on the
bundled BBP L5 morphologies. MEArec spike trains, however, are position-agnostic
(no linear track). So we split responsibilities:

  * MEArec  -> the *biophysics of the mark*: each unit's per-contact peak
               amplitude profile (and soma location), on a real probe geometry.
  * repo sim -> the *behavior*: a back-and-forth linear-track trajectory and
               place-field-modulated Poisson spike trains (see physics_sim).

The clusterless mark for a spike from unit u is then

    mark = amplitude_profile[u, selected_contacts] * (1 + size_jitter) + noise

The n_contacts SWEEP is done WITHOUT re-running NEURON: we generate templates
ONCE on a dense probe, take each unit's per-contact peak amplitude over the dense
grid, and a probe with fewer contacts is a SUBSELECTION of dense contacts. This
holds the biophysics fixed while varying spatial sampling — the clean "denser
sampling" arm. (A 'wider coverage' arm extends the dense probe instead.)

Caching: NEURON template generation is the expensive step, so the dense template
set + extracted amplitude profiles are cached to an .npz. Delete it to regen.

NOTE: exact MEArec/MEAutility call sites are marked `# VERIFY` — confirm against
the installed version (`mr.gen_templates`, `TemplateGenerator` attrs) before
trusting outputs. Validated once NEURON+LFPy are importable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CACHE_DIR = Path(__file__).parent / "_cache"
DEFAULT_DENSE_TEMPLATE_CACHE = CACHE_DIR / "dense_templates.npz"


@dataclass
class BiophysicalProfiles:
    """Per-unit biophysical amplitude profiles on a dense probe.

    Attributes
    ----------
    amplitude : np.ndarray, shape (n_units, n_dense_contacts)
        Per-contact peak (negative-going) amplitude magnitude for each unit.
    contact_positions : np.ndarray, shape (n_dense_contacts, n_space_dims)
        Dense contact coordinates (um).
    soma_locations : np.ndarray, shape (n_units, 3)
        Soma (x, y, z) for each unit (um).
    cell_types : list[str]
        MEArec cell type per unit ('E'/'I' or model name).
    sampling_frequency : float
        Template sampling rate (Hz).
    """

    amplitude: np.ndarray
    contact_positions: np.ndarray
    soma_locations: np.ndarray
    cell_types: list[str]
    sampling_frequency: float

    @property
    def n_units(self) -> int:
        return int(self.amplitude.shape[0])

    @property
    def n_dense_contacts(self) -> int:
        return int(self.amplitude.shape[1])


def dense_linear_probe_yaml(
    n_contacts: int = 128,
    pitch_um: float = 20.0,
    shank_x_um: float = 0.0,
) -> dict:
    """A dense single-shank linear probe as a MEAutility probe dict.

    MEAutility consumes a dict with 'pos' (list of [x, y, z] in um),
    'center', 'description', 'plane'. The probe lies in the xy-plane (z=0)
    so MEAutility computes contact normals (a z!=0 probe trips MEAutility).
    """
    pos = [[shank_x_um, i * pitch_um, 0.0] for i in range(n_contacts)]
    return {
        "pos": pos,
        "center": False,
        "description": f"dense linear {n_contacts}@{pitch_um}um",
        "plane": "xy",
        "type": "mea",
    }


def register_probe(name: str, probe_dict: dict) -> None:
    """Register a custom probe with MEAutility under `name`.

    MEAutility reads user probes from its config dir; `add_mea` installs a YAML.
    """
    import tempfile

    import MEAutility as mu  # noqa
    import yaml

    with tempfile.NamedTemporaryFile(
        "w", suffix=f"_{name}.yaml", delete=False
    ) as fh:
        yaml.safe_dump(probe_dict, fh)
        path = fh.name
    mu.add_mea(path)  # VERIFY: registers probe under filename stem


def generate_dense_profiles(
    *,
    probe_name: str = "dense_linear_128",
    n_dense_contacts: int = 128,
    pitch_um: float = 20.0,
    n_per_cell: int = 20,
    xlim: tuple[float, float] = (10.0, 60.0),
    seed: int = 0,
    n_jobs: int = 1,
    cache_path: Path = DEFAULT_DENSE_TEMPLATE_CACHE,
    recompute: bool = False,
) -> BiophysicalProfiles:
    """Generate (or load cached) biophysical amplitude profiles.

    Runs MEArec `gen_templates` ONCE on a dense linear probe using the bundled
    BBP cell models, then reduces each template to its per-contact peak
    amplitude. Requires NEURON + LFPy at first run; cached thereafter.

    Parameters
    ----------
    probe_name : str
        Name to register the dense probe under in MEAutility.
    n_dense_contacts, pitch_um : int, float
        Dense probe geometry.
    n_per_cell : int
        Templates per bundled cell model (distinct soma jitters) -> units.
    xlim : (float, float)
        Lateral soma-distance bounds from the shank (um).
    seed, n_jobs : int
        MEArec RNG seed and parallelism.
    cache_path : Path
        .npz cache location.
    recompute : bool
        Force regeneration even if cache exists.

    Returns
    -------
    BiophysicalProfiles
    """
    if cache_path.exists() and not recompute:
        data = np.load(cache_path, allow_pickle=True)
        return BiophysicalProfiles(
            amplitude=data["amplitude"],
            contact_positions=data["contact_positions"],
            soma_locations=data["soma_locations"],
            cell_types=list(data["cell_types"]),
            sampling_frequency=float(data["sampling_frequency"]),
        )

    import MEArec as mr  # noqa

    cell_models_folder = str(Path(mr.__file__).parent / "cell_models" / "bbp")
    register_probe(
        probe_name, dense_linear_probe_yaml(n_dense_contacts, pitch_um)
    )

    params = mr.get_default_templates_params()  # VERIFY name
    params["probe"] = probe_name
    params["n"] = int(n_per_cell)
    params["xlim"] = list(xlim)
    params["seed"] = int(seed)

    tempgen = mr.gen_templates(
        cell_models_folder=cell_models_folder,
        params=params,
        n_jobs=n_jobs,
        verbose=True,
    )  # VERIFY signature

    # templates: (n_units, n_contacts, n_timepoints) ; locations: (n_units, 3)
    templates = np.asarray(tempgen.templates)
    locations = np.asarray(tempgen.locations)
    fs = float(tempgen.info["params"]["fs"])  # VERIFY key path
    cell_types = [str(c) for c in getattr(tempgen, "celltypes", [""] * len(templates))]

    if templates.ndim == 4:  # drifting: (n_units, n_drift, n_contacts, n_t)
        templates = templates[:, 0]
    # Per-contact peak amplitude magnitude (spikes are negative-going).
    amplitude = np.abs(templates).max(axis=-1)  # (n_units, n_contacts)

    contact_positions = np.array(
        [[0.0, i * pitch_um, 0.0] for i in range(n_dense_contacts)]
    )[:, :2]

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        amplitude=amplitude,
        contact_positions=contact_positions,
        soma_locations=locations,
        cell_types=np.array(cell_types, dtype=object),
        sampling_frequency=fs,
    )
    return BiophysicalProfiles(
        amplitude=amplitude,
        contact_positions=contact_positions,
        soma_locations=locations,
        cell_types=cell_types,
        sampling_frequency=fs,
    )


def subselect_contacts(
    profiles: BiophysicalProfiles, n_contacts: int, *, mode: str = "dense"
) -> np.ndarray:
    """Indices of dense contacts to use for an `n_contacts` probe.

    mode='dense' : evenly spaced across the FULL span (denser sampling of the
                   same field as n_contacts grows -> redundancy arm).
    mode='wide'  : the first `n_contacts` contiguous contacts (coverage grows
                   with n_contacts -> information-growing arm).
    """
    n_dense = profiles.n_dense_contacts
    if n_contacts > n_dense:
        raise ValueError(f"n_contacts={n_contacts} exceeds dense={n_dense}.")
    if mode == "dense":
        return np.linspace(0, n_dense - 1, n_contacts).round().astype(int)
    if mode == "wide":
        return np.arange(n_contacts)
    raise ValueError(f"Unknown mode {mode!r}.")
