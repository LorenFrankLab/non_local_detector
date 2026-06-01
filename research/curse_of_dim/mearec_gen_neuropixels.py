"""Generate a geometry-consistent Neuropixels-128 MEArec template set (py3.11 env).

The harness ``neuropixels_probe_layout()`` is a 2-column staggered 128-contact
probe (x in {0, 32} um, 20 um row pitch, 64 rows). MEArec's built-in
"Neuropixels-128" is a SINGLE-column linear probe whose geometry does NOT match,
so the earlier templates were position-inconsistent and the harness geometry
guard correctly skipped them. This generator registers the HARNESS geometry as a
custom MEAutility probe and generates biophysical templates on it, so the
resulting .npz is geometry-consistent and the guard accepts it.

    uv run --no-project --python 3.11 --with "NEURON<9" --with MEArec \
        --with LFPy --with MEAutility --with pyyaml --with numpy \
        python research/curse_of_dim/mearec_gen_neuropixels.py 10

Exits non-zero if generation fails, so a CLI/CI caller is not misled by a stale
.npz from a previous run.
"""

import json
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np

# Harness neuropixels geometry (must match neuropixels_probe_layout(): contacts
# ordered by electrode_id, column = eid % 2, row = eid // 2).
N_CONTACTS = 128
COLUMN_X_UM = (0.0, 32.0)
ROW_PITCH_UM = 20.0
OUT_NPZ = Path(__file__).parent / "_cache" / "templates_neuropixels_harness.npz"
SUMMARY = Path("/tmp/mearec_gen_neuropixels.json")


def _positions() -> np.ndarray:
    """(128, 3) harness Neuropixels contact positions, electrode-id order."""
    pos = []
    for eid in range(N_CONTACTS):
        pos.append((COLUMN_X_UM[eid % 2], -ROW_PITCH_UM * (eid // 2), 0.0))
    return np.asarray(pos, dtype=float)


def _register_probe(name: str) -> Path:
    """Register the harness Neuropixels geometry as a temporary MEAutility probe.

    Writes the yaml into MEAutility's (ephemeral py3.11 env) package ``electrodes``
    dir, where ``return_mea(name)`` reads it; never touches user config. The caller
    removes the file when done.
    """
    import MEAutility as mu
    import yaml

    electrodes_dir = Path(mu.__file__).parent / "electrodes"
    if not electrodes_dir.is_dir():
        raise RuntimeError(
            f"MEAutility electrodes dir not found at {electrodes_dir}; cannot "
            "register a temporary probe without modifying user config."
        )
    probe = {
        "electrode_name": name,
        "description": "harness neuropixels-128 (2-col staggered, 20um pitch)",
        "pos": _positions().tolist(),
        "center": False,
        "plane": "xy",
        "type": "mea",
    }
    yaml_path = electrodes_dir / f"{name}.yaml"
    yaml_path.write_text(yaml.safe_dump(probe))
    return yaml_path


def main(n_per_cell: int) -> None:
    info: dict = {"n_per_cell": n_per_cell}
    probe_yaml = None
    try:
        import MEArec as mr
        import neuron

        # Unique per-process name so concurrent runs cannot collide on the shared
        # MEAutility electrodes dir; the finally block removes only this file.
        probe_name = f"np_harness_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        probe_yaml = _register_probe(probe_name)
        info["registered_probe"] = probe_name

        cell_root = Path(mr.__file__).parent / "cell_models" / "bbp"
        models = sorted(p.name for p in cell_root.iterdir() if p.is_dir())

        params = mr.get_default_templates_params()
        params["probe"] = probe_name
        params["n"] = int(n_per_cell)
        params["seed"] = 0
        # Span the ~1280 um probe so units distribute along its full length
        # instead of clustering near a default soma box.
        params["ylim"] = [-1300.0, 60.0]

        with tempfile.TemporaryDirectory(prefix="np_cells_") as work_str:
            work = Path(work_str)
            for m in models:
                shutil.copytree(cell_root / m, work / m)
            tempgen = mr.gen_templates(
                cell_models_folder=str(work),
                params=params,
                n_jobs=1,
                recompile=True,
                verbose=False,
            )
        templates = np.asarray(tempgen.templates)
        if templates.ndim == 4:
            templates = templates[:, 0]
        amplitude = np.abs(templates).max(axis=-1)  # (n_units, 128)

        OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            OUT_NPZ,
            amplitude=amplitude,
            contact_positions=_positions(),
            probe="neuropixels-128-harness",
            meta=json.dumps(
                {
                    "gen_seed": 0,
                    "mearec_version": getattr(mr, "__version__", "?"),
                    "neuron_version": getattr(neuron, "__version__", "?"),
                    "cell_models": models,
                    "n_per_cell": n_per_cell,
                    "geometry": "harness neuropixels_probe_layout (2-col, 20um)",
                },
                default=str,
            ),
        )
        # Coverage diagnostic: how many distinct contacts are some unit's peak
        # (a probe-spanning soma distribution should light up many of the 128).
        peak_contacts = np.unique(amplitude.argmax(axis=1))
        info.update(
            status="OK",
            out=str(OUT_NPZ),
            amplitude_shape=list(amplitude.shape),
            n_distinct_peak_contacts=int(peak_contacts.size),
            amp_min_max=[float(amplitude.min()), float(amplitude.max())],
        )
    except Exception as e:  # noqa: BLE001
        import traceback

        info.update(status="FAIL", error=repr(e), traceback=traceback.format_exc())
    finally:
        if probe_yaml is not None:
            try:
                probe_yaml.unlink(missing_ok=True)
            except OSError as cleanup_err:
                info["cleanup_warning"] = repr(cleanup_err)
                print(f"WARNING: {info['cleanup_warning']}", file=sys.stderr)
    SUMMARY.write_text(json.dumps(info, indent=2, default=str))
    print(info.get("status"), info.get("error", ""))
    if info.get("status") != "OK":
        sys.exit(1)


if __name__ == "__main__":
    n_per = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    main(n_per)
