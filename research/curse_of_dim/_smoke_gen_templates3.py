"""MEArec template-gen smoke v3 — compile mechanisms, then generate.

v2 reached NEURON and failed at `hoc_Load_file biophysics.hoc` (uncompiled .mod
mechanisms). v3 copies ONE cell-model dir into a clean folder, compiles its
mechanisms, then runs gen_templates with recompile=True on a built-in probe.
"""

import json
import shutil
import tempfile
import time
import traceback
from pathlib import Path

import MEArec as mr
import numpy as np

OUT = Path("/tmp/mearec_smoke3.json")


def main() -> None:
    info: dict = {}
    try:
        cell_root = Path(mr.__file__).parent / "cell_models" / "bbp"
        models = sorted(p.name for p in cell_root.iterdir() if p.is_dir())
        one = models[0]
        info["cell_model"] = one

        work = Path(tempfile.mkdtemp(prefix="mearec_v3_"))
        dst = work / one
        shutil.copytree(cell_root / one, dst)  # real dir, not symlink
        info["copied_to"] = str(work)

        # Try MEArec's mechanism compiler explicitly (best-effort).
        try:
            from MEArec.simulate_cells import compile_all_mechanisms

            compile_all_mechanisms(str(work))
            info["compiled"] = True
        except Exception as ce:  # noqa: BLE001
            info["compile_warn"] = repr(ce)

        params = mr.get_default_templates_params()
        params["probe"] = "tetrode"
        params["n"] = 2
        params["seed"] = 0

        t0 = time.perf_counter()
        tempgen = mr.gen_templates(
            cell_models_folder=str(work),
            params=params,
            n_jobs=1,
            recompile=True,
            verbose=True,
        )
        info["gen_seconds"] = round(time.perf_counter() - t0, 1)
        templates = np.asarray(tempgen.templates)
        if templates.ndim == 4:
            templates = templates[:, 0]
        amp = np.abs(templates).max(axis=-1)
        info["templates_shape"] = list(templates.shape)
        info["amplitude_shape"] = list(amp.shape)
        info["amp_min_max"] = [float(amp.min()), float(amp.max())]
        info["status"] = "OK"
    except Exception as e:  # noqa: BLE001
        info["status"] = "FAIL"
        info["error"] = repr(e)
        info["traceback"] = traceback.format_exc()
    OUT.write_text(json.dumps(info, indent=2, default=str))
    print(info.get("status"), info.get("error", ""))


if __name__ == "__main__":
    main()
