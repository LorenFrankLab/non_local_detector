"""Tests for probe layouts used by shank-mark simulations."""

from __future__ import annotations

import os

import numpy as np
import pytest

from non_local_detector.simulate.probe_layouts import (
    ProbeContact,
    ProbeLayout,
    neuropixels_probe_layout,
    polymer_probe_layout,
    tetrode_probe_layout,
)


def test_builtin_probe_layout_shapes() -> None:
    """Built-in layouts expose the expected contact and shank counts."""
    tetrode = tetrode_probe_layout()
    polymer = polymer_probe_layout()
    neuropixels = neuropixels_probe_layout()

    assert tetrode.n_contacts == 4
    assert tetrode.n_shanks == 1
    assert polymer.n_contacts == 128
    assert polymer.n_shanks == 4
    assert neuropixels.n_contacts == 128
    assert neuropixels.n_shanks == 1
    assert polymer.positions_um(dims=3).shape == (128, 3)


@pytest.mark.parametrize("mode", ["even", "dense"])
@pytest.mark.parametrize("n_contacts", [4, 8, 16, 32])
def test_polymer_contact_subsampling_per_shank(n_contacts: int, mode: str) -> None:
    """Subsampling keeps one feature block per shank and renumbers contacts."""
    layout = polymer_probe_layout().subsample_contacts_per_shank(n_contacts, mode=mode)

    assert layout.n_shanks == 4
    assert layout.n_contacts == 4 * n_contacts
    np.testing.assert_array_equal(
        [contact.electrode_id for contact in layout.contacts],
        np.arange(layout.n_contacts),
    )
    for indices in layout.contact_indices_by_shank().values():
        assert indices.size == n_contacts


def test_contact_indices_by_shank_are_column_indices_not_electrode_ids() -> None:
    """Arbitrary electrode IDs must not be mistaken for feature-column indices."""
    layout = ProbeLayout(
        probe_type="custom",
        description="non-contiguous ids",
        contact_size_um=10.0,
        contact_side_numbering=False,
        contacts=(
            ProbeContact(electrode_id=101, shank_id=2, rel_x=0.0, rel_y=0.0),
            ProbeContact(electrode_id=42, shank_id=1, rel_x=0.0, rel_y=1.0),
            ProbeContact(electrode_id=77, shank_id=2, rel_x=0.0, rel_y=2.0),
        ),
    )

    indices = layout.contact_indices_by_shank()

    np.testing.assert_array_equal(indices[1], np.array([1]))
    np.testing.assert_array_equal(indices[2], np.array([0, 2]))


def test_subsampling_wide_alias_matches_first_contacts() -> None:
    """The research 'wide' arm aliases first-contact growing coverage."""
    first = polymer_probe_layout().subsample_contacts_per_shank(8, mode="first")
    wide = polymer_probe_layout().subsample_contacts_per_shank(8, mode="wide")

    np.testing.assert_array_equal(first.positions_um(dims=3), wide.positions_um(dims=3))


def test_subsampling_rejects_too_many_contacts() -> None:
    """Invalid contact sweeps fail at layout construction time."""
    with pytest.raises(ValueError, match="only has 32"):
        polymer_probe_layout().subsample_contacts_per_shank(33)


def test_meautility_export_dict() -> None:
    """MEArec/MEAutility geometry export stays dependency-light."""
    layout = tetrode_probe_layout()
    probe_dict = layout.to_meautility_probe_dict()

    assert probe_dict["type"] == "mea"
    assert probe_dict["plane"] == "xy"
    assert probe_dict["center"] is False
    assert np.asarray(probe_dict["pos"]).shape == (layout.n_contacts, 3)


def test_probeinterface_export_when_available() -> None:
    """The optional probeinterface export preserves channel count."""
    pytest.importorskip("probeinterface")

    layout = tetrode_probe_layout()
    probe = layout.to_probeinterface_probe()

    assert probe.get_contact_count() == layout.n_contacts


@pytest.mark.slow
def test_optional_mearec_install_smoke() -> None:
    """Opt-in smoke test for optional MEArec/probeinterface dependencies."""
    if os.environ.get("RUN_MEAREC_SMOKE") != "1":
        pytest.skip("Set RUN_MEAREC_SMOKE=1 to import optional MEArec stack")

    pytest.importorskip("MEArec")
    pytest.importorskip("probeinterface")
