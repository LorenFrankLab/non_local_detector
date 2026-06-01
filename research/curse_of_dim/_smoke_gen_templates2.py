"""MEArec template-gen smoke v2 — uses a BUILT-IN probe (no custom add_mea).

v1 crashed in MEAutility.add_mea (KeyError 'electrode_name'). Built-in probes
(tetrode / Neuropixels-128 / Neuronexus-32) avoid registration entirely. This
confirms the NEURON+LFPy biophysical template path runs end to end.
"""

import json
import sys
import tempfile
import time
from pathlib import Path

import MEArec as mr
import numpy as np

OUT = Path("/tmp/mearec_smoke2.json")


def main(probe_name: str, n_cells: int, n_per_cell: int) -> None:
    info: dict = {"probe": probe_name, "n_cells": n_cells, "n_per_cell": n_per_cell}
    try:
        cell_root = Path(mr.__file__).parent / "cell_models" / "bbp"
        all_models = sorted(p.name for p in cell_root.iterdir() if p.is_dir())
        use = all_models[:n_cells]

        tmp_models = Path(tempfile.mkdtemp(prefix="cells_"))
        for m in use:
            (tmp_models / m).symlink_to(cell_root / m)

        params = mr.get_default_templates_params()
        params["probe"] = probe_name
        params["n"] = int(n_per_cell)
        params["seed"] = 0

        t0 = time.perf_counter()
        tempgen = mr.gen_templates(
            cell_models_folder=str(tmp_models),
            params=params,
            n_jobs=1,
            recompile=False,
            verbose=False,
        )
        info["gen_seconds"] = round(time.perf_counter() - t0, 1)

        templates = np.asarray(tempgen.templates)
        locations = np.asarray(tempgen.locations)
        if templates.ndim == 4:
            templates = templates[:, 0]
        amp = np.abs(templates).max(axis=-1)  # (n_units, n_contacts)
        info["templates_shape"] = list(templates.shape)
        info["locations_shape"] = list(locations.shape)
        info["amplitude_shape"] = list(amp.shape)
        info["amp_min_max"] = [float(amp.min()), float(amp.max())]
        # PCA spectrum of biophysical per-contact amplitude profiles
        A = amp - amp.mean(0)
        if A.shape[0] > 1 and A.shape[1] > 1:
            s = np.linalg.svd(A, compute_uv=False)
            ev = s**2
            ev = ev / ev.sum()
            cum = np.cumsum(ev)
            info["amp_var_explained"] = {
                f"k={k}": round(float(cum[min(k, len(cum)) - 1]) * 100, 2)
                for k in [1, 2, 3, 4, 5]
            }
        info["status"] = "OK"
    except Exception as e:  # noqa: BLE001
        import traceback

        info["status"] = "FAIL"
        info["error"] = repr(e)
        info["traceback"] = traceback.format_exc()
    OUT.write_text(json.dumps(info, indent=2, default=str))
    print(info.get("status"), info.get("templates_shape"), info.get("error"))


if __name__ == "__main__":
    probe = sys.argv[1] if len(sys.argv) > 1 else "tetrode"
    n_cells = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    n_per = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    main(probe, n_cells, n_per)
