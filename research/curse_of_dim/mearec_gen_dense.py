"""Generate biophysical per-contact amplitude profiles with MEArec.

Run in a Python 3.11 env where NEURON < 9 has wheels (NEURON 9.0 fails to
compile the BBP mods on py3.13). Example:

    uv run --no-project --python 3.11 \
        --with "NEURON<9" --with MEArec --with LFPy --with MEAutility --with numpy \
        python research/curse_of_dim/mearec_gen_dense.py tetrode 2 2

Writes an .npz (amplitude profile per unit x contact, soma locations, contact
positions) consumed by the main (py3.13) env without importing NEURON.

Exits non-zero if template generation fails, so a CLI/CI caller is not misled by
a stale .npz from a previous run.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

CACHE = Path(__file__).parent / "_cache"
SUMMARY = Path("/tmp/mearec_gen_dense.json")


def main(probe: str, n_cells: int, n_per: int) -> None:
    info: dict = {"probe": probe, "n_cells": n_cells, "n_per": n_per}
    try:
        import MEArec as mr

        cell_root = Path(mr.__file__).parent / "cell_models" / "bbp"
        models = sorted(p.name for p in cell_root.iterdir() if p.is_dir())[:n_cells]

        params = mr.get_default_templates_params()
        params["probe"] = probe
        params["n"] = int(n_per)
        params["seed"] = 0

        # TemporaryDirectory (not mkdtemp): the copied BBP cell models are
        # cleaned up even if generation raises, so repeated runs do not leak
        # hundreds of MB of /tmp.
        with tempfile.TemporaryDirectory(prefix="gen_dense_") as work_str:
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
        locations = np.asarray(tempgen.locations)
        if templates.ndim == 4:
            templates = templates[:, 0]
        amplitude = np.abs(templates).max(axis=-1)  # (n_units, n_contacts)

        import MEAutility as mu

        mea = mu.return_mea(probe)
        contact_positions = np.asarray(mea.positions)

        CACHE.mkdir(parents=True, exist_ok=True)
        out = CACHE / f"templates_{probe}_{n_cells}x{n_per}.npz"
        np.savez(
            out,
            amplitude=amplitude,
            contact_positions=contact_positions,
            soma_locations=locations,
            probe=probe,
        )
        # PCA spectrum of the biophysical amplitude profiles.
        A = amplitude - amplitude.mean(0)
        cum = None
        if A.shape[0] > 2 and A.shape[1] > 2:
            s = np.linalg.svd(A, compute_uv=False)
            ev = s**2
            ev = ev / ev.sum()
            cumarr = np.cumsum(ev)
            cum = {
                f"k={k}": round(float(cumarr[min(k, len(cumarr)) - 1]) * 100, 2)
                for k in (1, 2, 3, 4, 5)
            }
        info.update(
            status="OK",
            out=str(out),
            amplitude_shape=list(amplitude.shape),
            contact_shape=list(contact_positions.shape),
            amp_min_max=[float(amplitude.min()), float(amplitude.max())],
            amp_var_explained=cum,
        )
    except Exception as e:  # noqa: BLE001
        import traceback

        info.update(status="FAIL", error=repr(e), traceback=traceback.format_exc())
    SUMMARY.write_text(json.dumps(info, indent=2, default=str))
    print(info.get("status"), info.get("error", ""))
    # Non-zero exit on failure so a shell/CI caller does not proceed against a
    # stale .npz left from a previous successful run.
    if info.get("status") != "OK":
        sys.exit(1)


if __name__ == "__main__":
    probe = sys.argv[1] if len(sys.argv) > 1 else "tetrode"
    n_cells = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    n_per = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    main(probe, n_cells, n_per)
