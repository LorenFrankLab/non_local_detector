"""Isolate the NEURON 'biophysics.hoc' failure: compile + load one BBP cell.

Reproduces MEArec's per-cell load steps in the open so we can see exactly where
it breaks: nrnivmodl compile output, mechanism load, and each hoc load.
"""

import json
import os
import shutil
import subprocess
import tempfile
import traceback
from pathlib import Path

OUT = Path("/tmp/diag_neuron.json")


def main() -> None:
    info: dict = {"steps": []}

    def step(name, ok, **extra):
        info["steps"].append({"step": name, "ok": ok, **extra})

    try:
        import MEArec as mr

        cell_root = Path(mr.__file__).parent / "cell_models" / "bbp"
        one = sorted(p.name for p in cell_root.iterdir() if p.is_dir())[0]
        work = Path(tempfile.mkdtemp(prefix="diag_"))
        dst = work / one
        shutil.copytree(cell_root / one, dst)
        info["cell"] = one
        info["dst"] = str(dst)
        info["mechanisms_dir_exists"] = (dst / "mechanisms").is_dir()
        info["mod_files"] = sorted(p.name for p in (dst / "mechanisms").glob("*.mod"))[:5]

        # 1) Compile mechanisms with nrnivmodl directly, capture output.
        nrnivmodl = shutil.which("nrnivmodl")
        info["nrnivmodl_path"] = nrnivmodl
        if nrnivmodl:
            proc = subprocess.run(
                [nrnivmodl, "mechanisms"],
                cwd=str(dst),
                capture_output=True,
                text=True,
                timeout=600,
            )
            step(
                "nrnivmodl",
                proc.returncode == 0,
                returncode=proc.returncode,
                stdout_tail=proc.stdout[-800:],
                stderr_tail=proc.stderr[-800:],
            )
        # what arch dirs got produced?
        arch_dirs = [
            p.name for p in dst.iterdir() if p.is_dir() and p.name in ("arm64", "x86_64")
        ]
        info["arch_dirs"] = arch_dirs

        # 2) import neuron, load mechanisms from the compiled dir.
        import neuron

        info["neuron_version"] = neuron.__version__
        loaded = False
        for arch in arch_dirs:
            try:
                neuron.load_mechanisms(str(dst))
                loaded = True
                step("load_mechanisms", True, path=str(dst))
                break
            except Exception as e:  # noqa: BLE001
                step("load_mechanisms", False, error=repr(e))
        info["mechanisms_loaded"] = loaded

        # 3) chdir into the cell dir and load the hoc files (MEArec's order).
        cwd0 = os.getcwd()
        os.chdir(str(dst))
        try:
            h = neuron.h
            h.load_file("stdrun.hoc")
            step("load stdrun.hoc", True)
            for f in ["morphology.hoc", "biophysics.hoc", "template.hoc"]:
                try:
                    h.load_file(1, f)
                    step(f"load {f}", True)
                except Exception as e:  # noqa: BLE001
                    step(f"load {f}", False, error=repr(e))
                    raise
        finally:
            os.chdir(cwd0)

        info["status"] = "OK"
    except Exception as e:  # noqa: BLE001
        info["status"] = "FAIL"
        info["error"] = repr(e)
        info["traceback"] = traceback.format_exc()
    OUT.write_text(json.dumps(info, indent=2, default=str))
    print(info.get("status"))


if __name__ == "__main__":
    main()
