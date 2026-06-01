"""Generate a polymer 4-shank MEArec template set (run in a Python 3.11 env).

Frank-lab polymer probe: 128c / 4 shanks x 32 contacts, 26 um within-shank
pitch, shank x-offsets (0, 350, 774, 1124) um. The shanks are >=350 um apart, so
a unit near one shank is biophysically invisible to the others (extracellular
amplitude decays over ~tens of um). We therefore:

  1. generate REAL MEArec biophysical templates on ONE 32-contact polymer shank
     (a simple linear geometry MEArec can place somas against), then
  2. assemble four physically-independent shanks into the full 128-contact
     polymer layout: each unit's 32-contact template goes into its shank's
     columns; all other (far-shank) columns are ~0.

Saves an .npz (amplitude (n_units, 128), contact_positions (128,3), probe) that
`shank_mark_sweep.py --template-npz` consumes (it routes units to shanks by peak
contact and column-subsamples per shank).

    uv run --no-project --python 3.11 --with "NEURON<9" --with MEArec \
        --with LFPy --with MEAutility --with pyyaml --with numpy \
        python research/curse_of_dim/mearec_gen_polymer.py 6 4

Exits non-zero if template generation fails, so a CLI/CI caller is not misled by
a stale .npz from a previous run.
"""

import json
import math
import os
import shutil
import sys
import tempfile
import uuid
from pathlib import Path

import numpy as np

# Polymer geometry (from trodes_to_nwb 128c-4s6mm6cm-15um-26um-sl reference).
N_SHANKS = 4
CONTACTS_PER_SHANK = 32
PITCH_UM = 26.0
SHANK_X_UM = (0.0, 350.0, 774.0, 1124.0)
OUT_NPZ = Path(__file__).parent / "_cache" / "templates_polymer_4s.npz"
SUMMARY = Path("/tmp/mearec_gen_polymer.json")


def _polymer_positions() -> np.ndarray:
    """(128, 3) polymer contact positions, contact order = shank-major."""
    pos = []
    for shank in range(N_SHANKS):
        for within in range(CONTACTS_PER_SHANK):
            pos.append((SHANK_X_UM[shank], -PITCH_UM * within, 0.0))
    return np.asarray(pos, dtype=float)


def _single_shank_positions() -> list[list[float]]:
    """One 32-contact polymer shank in the xy-plane (MEArec convention)."""
    return [[0.0, -PITCH_UM * i, 0.0] for i in range(CONTACTS_PER_SHANK)]


def _register_shank_probe(name: str) -> Path:
    """Register a temporary probe by writing its yaml into MEAutility's (ephemeral
    py3.11 env) package ``electrodes`` dir, where ``return_mea(name)`` reads it.

    Deliberately does NOT call ``mu.add_mea`` (which scans/validates ALL probe
    yamls and would crash on any pre-existing malformed one) and NEVER touches the
    user's ``~/.config/mea`` directory. The caller removes the file when done.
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
        "description": "polymer single shank (32c, 26um pitch)",
        "pos": _single_shank_positions(),
        "center": False,
        "plane": "xy",
        "type": "mea",
    }
    yaml_path = electrodes_dir / f"{name}.yaml"
    yaml_path.write_text(yaml.safe_dump(probe))
    return yaml_path


def main(n_per_cell: int, n_units_per_shank: int) -> None:
    info: dict = {"n_per_cell": n_per_cell, "n_units_per_shank": n_units_per_shank}
    probe_yaml = None
    try:
        import MEArec as mr
        import neuron

        # Unique per-process probe name so two concurrent runs writing into the
        # shared MEAutility electrodes dir cannot collide on (or clobber) each
        # other's yaml; the finally block removes only this run's file.
        probe_name = f"polymer_shank_32_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        probe_yaml = _register_shank_probe(probe_name)
        info["registered_probe"] = probe_name

        cell_root = Path(mr.__file__).parent / "cell_models" / "bbp"
        all_models = sorted(p.name for p in cell_root.iterdir() if p.is_dir())
        # Copy only as many BBP cell models as needed to source `need` units
        # (each model yields n_per_cell templates), plus a one-model margin for
        # diversity. Avoids copying the full ~13-model set (hundreds of MB).
        need = N_SHANKS * n_units_per_shank
        n_models = min(
            len(all_models), max(2, math.ceil(need / max(1, n_per_cell)) + 1)
        )
        models = all_models[:n_models]
        info["cell_models_copied"] = n_models

        params = mr.get_default_templates_params()
        params["probe"] = probe_name
        params["n"] = int(n_per_cell)
        params["seed"] = 0

        # TemporaryDirectory (not mkdtemp): the copied cell models are removed
        # even if generation raises, so repeated runs do not leak /tmp.
        with tempfile.TemporaryDirectory(prefix="polymer_cells_") as work_str:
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
        shank_amp = np.abs(templates).max(axis=-1)  # (n_units, 32)
        info["per_shank_template_shape"] = list(shank_amp.shape)

        # Assemble 4 physically-independent shanks into the 128-contact layout.
        if shank_amp.shape[0] < need:
            raise ValueError(f"need {need} units, MEArec produced {shank_amp.shape[0]}")
        rng = np.random.default_rng(0)
        chosen = rng.permutation(shank_amp.shape[0])[:need]
        amplitude = np.zeros((need, N_SHANKS * CONTACTS_PER_SHANK), dtype=float)
        unit = 0
        for shank in range(N_SHANKS):
            cols = slice(shank * CONTACTS_PER_SHANK, (shank + 1) * CONTACTS_PER_SHANK)
            for _ in range(n_units_per_shank):
                amplitude[unit, cols] = shank_amp[chosen[unit]]
                unit += 1

        OUT_NPZ.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            OUT_NPZ,
            amplitude=amplitude,
            contact_positions=_polymer_positions(),
            probe="polymer-128c-4s",
            chosen_source_units=chosen,
            meta=json.dumps(
                {
                    "gen_seed": 0,
                    "select_seed": 0,
                    "mearec_version": getattr(mr, "__version__", "?"),
                    "neuron_version": getattr(neuron, "__version__", "?"),
                    "cell_models": models,
                    "n_per_cell": n_per_cell,
                    "n_units_per_shank": n_units_per_shank,
                    "per_shank_template_shape": list(shank_amp.shape),
                    "templates_params": {
                        k: params.get(k)
                        for k in (
                            "probe",
                            "n",
                            "seed",
                            "sim_time",
                            "dt",
                            "cut_out",
                            "xlim",
                            "ylim",
                            "zlim",
                        )
                    },
                },
                default=str,
            ),
        )
        info.update(
            status="OK",
            out=str(OUT_NPZ),
            amplitude_shape=list(amplitude.shape),
            amp_min_max=[float(amplitude.min()), float(amplitude.max())],
        )
    except Exception as e:  # noqa: BLE001
        import traceback

        info.update(status="FAIL", error=repr(e), traceback=traceback.format_exc())
    finally:
        # Remove only our own temporary probe yaml; never touch user files.
        # WARN (don't swallow) on failure: a left-behind yaml in the shared
        # MEAutility electrodes dir would otherwise silently pollute later runs.
        if probe_yaml is not None:
            try:
                probe_yaml.unlink(missing_ok=True)
            except OSError as cleanup_err:
                info["cleanup_warning"] = (
                    f"could not remove temporary probe yaml {probe_yaml}: "
                    f"{cleanup_err!r}"
                )
                print(f"WARNING: {info['cleanup_warning']}", file=sys.stderr)
    SUMMARY.write_text(json.dumps(info, indent=2, default=str))
    print(info.get("status"), info.get("error", ""))
    # Non-zero exit on failure so a shell/CI caller does not proceed against a
    # stale .npz left from a previous successful run.
    if info.get("status") != "OK":
        sys.exit(1)


if __name__ == "__main__":
    n_per = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    n_units = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    main(n_per, n_units)
