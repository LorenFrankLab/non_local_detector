"""MEArec template-gen smoke v4 — exclude the 2 stochastic-synapse mods.

NEURON 9.0.1 (no 8.x wheel for py3.13) fails to compile ProbAMPANMDA_EMS /
ProbGABAAB_EMS (scop_random C++ migration). Those are synapse mechanisms not
needed for extracellular AP templates (BBP templates with templateargs=0 disable
synapses). Drop them so nrnivmodl compiles the ion channels, then gen_templates.
"""

import json
import shutil
import tempfile
import time
import traceback
from pathlib import Path

import MEArec as mr
import numpy as np

OUT = Path("/tmp/mearec_smoke4.json")
DROP = {"ProbAMPANMDA_EMS.mod", "ProbGABAAB_EMS.mod"}


def main() -> None:
    info: dict = {"dropped_mods": sorted(DROP)}
    try:
        cell_root = Path(mr.__file__).parent / "cell_models" / "bbp"
        one = sorted(p.name for p in cell_root.iterdir() if p.is_dir())[0]
        work = Path(tempfile.mkdtemp(prefix="mearec_v4_"))
        dst = work / one
        shutil.copytree(cell_root / one, dst)
        removed = []
        for m in DROP:
            p = dst / "mechanisms" / m
            if p.exists():
                p.unlink()
                removed.append(m)
        info["removed"] = removed
        info["cell"] = one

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
