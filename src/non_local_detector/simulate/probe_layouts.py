"""Probe layouts for shank-mark clusterless simulations.

The layouts here mirror the Frank-lab-style geometries used by the MEArec
fixture code, but intentionally avoid any Spyglass/NWB dependency.  They provide
just enough structure to generate decoder-ready shank-level marks: contacts are
grouped by shank, and each shank becomes one conditionally independent
clusterless observation stream.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

POLYMER_PROBE_TYPE = "128c-4s6mm6cm-15um-26um-sl"
_POLYMER_DESCRIPTION = "128 channel polyimide probe"
_POLYMER_CONTACT_SIZE_UM = 15.0
_POLYMER_N_SHANKS = 4
_POLYMER_CONTACTS_PER_SHANK = 32
_POLYMER_PITCH_UM = 26.0
_POLYMER_SHANK_X_UM = (0.0, 350.0, 774.0, 1124.0)

NEUROPIXELS_PROBE_TYPE = "neuropixels-128-sim"
_NP_DESCRIPTION = "128 channel simulated Neuropixels-style probe"
_NP_CONTACT_SIZE_UM = 12.0
_NP_N_CONTACTS = 128
_NP_COLUMN_X_UM = (0.0, 32.0)
_NP_ROW_PITCH_UM = 20.0

TETRODE_PROBE_TYPE = "tetrode_12.5"
_TETRODE_DESCRIPTION = "four wire electrode"
_TETRODE_CONTACT_SIZE_UM = 12.5
_TETRODE_HALF_PITCH_UM = 6.25

SubsampleMode = Literal["first", "even", "center", "dense", "wide"]


def _within_shank_indices(
    n_available: int, n_keep: int, mode: SubsampleMode
) -> np.ndarray:
    """Indices (into one shank's contacts) that a subsample keeps, in order.

    Shared by both :meth:`ProbeLayout.subsample_column_indices` and
    :meth:`ProbeLayout.subsample_contacts_per_shank` so they cannot drift. The
    ``"even"`` (linspace) path can in principle collapse two samples onto the
    same contact; we reject that explicitly rather than silently return a probe
    with a duplicated contact.
    """
    if n_keep < 1:
        raise ValueError("n_contacts_per_shank must be >= 1")
    if n_keep > n_available:
        raise ValueError(
            f"Requested {n_keep} contacts per shank, but shank only has {n_available}"
        )
    # Normalize sweep-arm aliases while preserving the Literal type.
    if mode == "dense":
        mode = "even"
    elif mode == "wide":
        mode = "first"
    if mode == "first":
        inds = np.arange(n_keep)
    elif mode == "even":
        inds = np.linspace(0, n_available - 1, n_keep, dtype=int)
    elif mode == "center":
        start = (n_available - n_keep) // 2
        inds = np.arange(start, start + n_keep)
    else:
        raise ValueError(f"Unknown subsample mode {mode!r}")
    if np.unique(inds).size != inds.size:
        raise ValueError(
            f"Subsample mode {mode!r} selected duplicate contacts "
            f"({n_keep} of {n_available}); this would collapse feature columns"
        )
    return inds


@dataclass(frozen=True)
class ProbeContact:
    """One recording contact on a simulated probe."""

    electrode_id: int
    shank_id: int
    rel_x: float
    rel_y: float
    rel_z: float = 0.0


@dataclass(frozen=True)
class ProbeLayout:
    """Geometry shared by simulation and optional probeinterface export."""

    probe_type: str
    description: str
    contact_size_um: float
    contact_side_numbering: bool
    contacts: tuple[ProbeContact, ...]

    def __post_init__(self) -> None:
        """Reject malformed geometries up front.

        Duplicate ``electrode_id`` values would silently collapse amplitude
        columns (``col_by_eid`` in :meth:`subsample_column_indices` is keyed by
        electrode id), so a duplicate id must fail loudly here rather than
        produce a quietly wrong template/feature alignment downstream.
        """
        if not self.contacts:
            raise ValueError("ProbeLayout must have at least one contact")
        electrode_ids = [c.electrode_id for c in self.contacts]
        if len(set(electrode_ids)) != len(electrode_ids):
            raise ValueError(
                "ProbeLayout contacts must have unique electrode_id values"
            )

    @property
    def n_contacts(self) -> int:
        """Number of contacts in the layout."""
        return len(self.contacts)

    @property
    def n_shanks(self) -> int:
        """Number of distinct shanks in the layout."""
        return len(self.contacts_by_shank())

    @property
    def shank_ids(self) -> tuple[int, ...]:
        """Sorted shank IDs."""
        return tuple(sorted(self.contacts_by_shank()))

    def positions_um(self, *, dims: int = 2) -> np.ndarray:
        """Return contact positions in micrometers, in contact order.

        Parameters
        ----------
        dims : {2, 3}, optional
            Return ``(rel_x, rel_y)`` or ``(rel_x, rel_y, rel_z)``.
        """
        if dims == 2:
            return np.asarray([(c.rel_x, c.rel_y) for c in self.contacts], dtype=float)
        if dims == 3:
            return np.asarray(
                [(c.rel_x, c.rel_y, c.rel_z) for c in self.contacts], dtype=float
            )
        raise ValueError("dims must be 2 or 3")

    def contacts_by_shank(self) -> dict[int, tuple[ProbeContact, ...]]:
        """Return contacts grouped by shank ID, preserving contact order."""
        grouped: dict[int, list[ProbeContact]] = {}
        for contact in self.contacts:
            grouped.setdefault(contact.shank_id, []).append(contact)
        return {
            shank_id: tuple(contacts) for shank_id, contacts in sorted(grouped.items())
        }

    def contact_indices_by_shank(self) -> dict[int, np.ndarray]:
        """Return global contact-column indices for each shank."""
        grouped: dict[int, list[int]] = {}
        for contact_ind, contact in enumerate(self.contacts):
            grouped.setdefault(contact.shank_id, []).append(contact_ind)
        return {
            shank_id: np.asarray(indices, dtype=int)
            for shank_id, indices in sorted(grouped.items())
        }

    def subsample_column_indices(
        self,
        n_contacts_per_shank: int,
        *,
        mode: SubsampleMode = "even",
    ) -> np.ndarray:
        """Global contact-column indices that ``subsample_contacts_per_shank`` keeps.

        Returns indices into ``self.contacts`` (i.e. amplitude-matrix columns), in
        the same order as the subsampled layout's contacts. Use this to
        column-subselect a full unit×contact amplitude matrix (e.g. one MEArec
        template file) so it aligns with a subsampled layout across a
        contacts-per-shank sweep.
        """
        col_by_eid = {c.electrode_id: i for i, c in enumerate(self.contacts)}
        cols: list[int] = []
        for contacts in self.contacts_by_shank().values():
            inds = _within_shank_indices(len(contacts), n_contacts_per_shank, mode)
            cols.extend(col_by_eid[contacts[int(i)].electrode_id] for i in inds)
        return np.asarray(cols, dtype=int)

    def subsample_contacts_per_shank(
        self,
        n_contacts_per_shank: int,
        *,
        mode: SubsampleMode = "even",
    ) -> ProbeLayout:
        """Return a new layout with at most ``n`` contacts on each shank.

        The returned contacts are renumbered from zero so their order matches
        the feature-column order used by the simulator.
        """
        selected: list[ProbeContact] = []
        for contacts in self.contacts_by_shank().values():
            inds = _within_shank_indices(len(contacts), n_contacts_per_shank, mode)
            selected.extend(contacts[int(i)] for i in inds)

        renumbered = tuple(
            ProbeContact(
                electrode_id=i,
                shank_id=contact.shank_id,
                rel_x=contact.rel_x,
                rel_y=contact.rel_y,
                rel_z=contact.rel_z,
            )
            for i, contact in enumerate(selected)
        )
        return ProbeLayout(
            probe_type=f"{self.probe_type}-{n_contacts_per_shank}cps-{mode}",
            description=(
                f"{self.description}; {n_contacts_per_shank} contacts per shank "
                f"({mode} subsample)"
            ),
            contact_size_um=self.contact_size_um,
            contact_side_numbering=self.contact_side_numbering,
            contacts=renumbered,
        )

    def to_probeinterface_probe(self):
        """Convert to a :mod:`probeinterface` ``Probe``.

        This import is intentionally lazy so normal simulator tests do not need
        optional simulation dependencies installed.
        """
        from probeinterface import Probe  # type: ignore[import-not-found]

        probe = Probe(ndim=2, si_units="um")
        probe.set_contacts(
            positions=self.positions_um(dims=2),
            shapes="circle",
            shape_params={"radius": self.contact_size_um / 2.0},
        )
        probe.set_device_channel_indices(np.arange(self.n_contacts))
        if hasattr(probe, "set_contact_ids"):
            probe.set_contact_ids([str(c.electrode_id) for c in self.contacts])
        probe.annotate(
            name=self.probe_type,
            probe_type=self.probe_type,
            description=self.description,
            contact_side_numbering=self.contact_side_numbering,
        )
        if hasattr(probe, "annotate_contacts"):
            probe.annotate_contacts(
                shank_ids=np.asarray([c.shank_id for c in self.contacts], dtype=int)
            )
        return probe

    def to_meautility_probe_dict(self, *, plane: str = "xy") -> dict:
        """Return a MEAutility-compatible probe dictionary.

        MEArec's template-generation path accepts MEAutility probe definitions.
        Keeping this as a plain dictionary avoids importing optional MEArec stack
        dependencies during normal tests.
        """
        if plane != "xy":
            raise ValueError(
                f"Only xy-plane probe export is currently supported, got "
                f"{plane!r}; MEArec/MEAutility expect contacts in the xy-plane."
            )
        return {
            "pos": self.positions_um(dims=3).tolist(),
            "center": False,
            "description": self.description,
            "plane": plane,
            "type": "mea",
        }


def polymer_probe_layout() -> ProbeLayout:
    """Return the 128-channel Frank-lab polymer probe layout."""
    contacts: list[ProbeContact] = []
    for shank_id in range(_POLYMER_N_SHANKS):
        for within in range(_POLYMER_CONTACTS_PER_SHANK):
            contacts.append(
                ProbeContact(
                    electrode_id=shank_id * _POLYMER_CONTACTS_PER_SHANK + within,
                    shank_id=shank_id,
                    rel_x=_POLYMER_SHANK_X_UM[shank_id],
                    rel_y=-_POLYMER_PITCH_UM * within,
                    rel_z=0.0,
                )
            )
    return ProbeLayout(
        probe_type=POLYMER_PROBE_TYPE,
        description=_POLYMER_DESCRIPTION,
        contact_size_um=_POLYMER_CONTACT_SIZE_UM,
        contact_side_numbering=True,
        contacts=tuple(contacts),
    )


def neuropixels_probe_layout() -> ProbeLayout:
    """Return a 128-channel simulated Neuropixels-style probe layout."""
    contacts: list[ProbeContact] = []
    for electrode_id in range(_NP_N_CONTACTS):
        column = electrode_id % 2
        row = electrode_id // 2
        contacts.append(
            ProbeContact(
                electrode_id=electrode_id,
                shank_id=0,
                rel_x=_NP_COLUMN_X_UM[column],
                rel_y=-_NP_ROW_PITCH_UM * row,
                rel_z=0.0,
            )
        )
    return ProbeLayout(
        probe_type=NEUROPIXELS_PROBE_TYPE,
        description=_NP_DESCRIPTION,
        contact_size_um=_NP_CONTACT_SIZE_UM,
        contact_side_numbering=True,
        contacts=tuple(contacts),
    )


def tetrode_probe_layout() -> ProbeLayout:
    """Return the Frank-lab ``tetrode_12.5`` probe layout."""
    half = _TETRODE_HALF_PITCH_UM
    positions = [
        (+half, +half, 0.0),
        (-half, +half, 0.0),
        (-half, -half, 0.0),
        (+half, -half, 0.0),
    ]
    contacts = tuple(
        ProbeContact(
            electrode_id=eid,
            shank_id=0,
            rel_x=rel_x,
            rel_y=rel_y,
            rel_z=rel_z,
        )
        for eid, (rel_x, rel_y, rel_z) in enumerate(positions)
    )
    return ProbeLayout(
        probe_type=TETRODE_PROBE_TYPE,
        description=_TETRODE_DESCRIPTION,
        contact_size_um=_TETRODE_CONTACT_SIZE_UM,
        contact_side_numbering=True,
        contacts=contacts,
    )


def get_probe_layout(name: str) -> ProbeLayout:
    """Return a built-in probe layout by name."""
    normalized = name.strip().lower().replace("_", "-")
    polymer_type = POLYMER_PROBE_TYPE.lower().replace("_", "-")
    neuropixels_type = NEUROPIXELS_PROBE_TYPE.lower().replace("_", "-")
    tetrode_type = TETRODE_PROBE_TYPE.lower().replace("_", "-")
    if normalized in {"polymer", "128c", polymer_type}:
        return polymer_probe_layout()
    if normalized in {"neuropixels", "neuropixels-128", neuropixels_type}:
        return neuropixels_probe_layout()
    if normalized in {"tetrode", "tetrode-12.5", tetrode_type}:
        return tetrode_probe_layout()
    raise ValueError(
        f"Unknown probe layout {name!r}; expected 'polymer', 'neuropixels', "
        "or 'tetrode'"
    )
