"""Minimal MEArec template-generation smoke test (validates the biophysical path).

Generates a tiny template set on a dense linear probe using a SINGLE bundled BBP
cell model, writes a summary to JSON. Run standalone; NEURON compiles mechanisms
on first run (can take a few minutes).
"""

import json
import tempfile
from pathlib import Path

import MEArec as mr
import MEAutility as mu
import numpy as np
import yaml

OUT = Path("/tmp/mearec_smoke.json")


def main() -> None:
    summary: dict = {}
    try:
        cell_root = Path(mr.__file__).parent / "cell_models" / "bbp"
        all_models = sorted(p.name for p in cell_root.iterdir() if p.is_dir())
        summary["n_bundled_cell_models"] = len(all_models)
        summary["example_models"] = all_models[:5]

        # Register a small dense linear probe (16 contacts, 20 um pitch, xy-plane).
        n_contacts, pitch = 16, 20.0
        probe = {
            "pos": [[0.0, i * pitch, 0.0] for i in range(n_contacts)],
            "center": False,
            "plane": "xy",
            "type": "mea",
            "description": "smoke dense linear 16",
        }
        with tempfile.NamedTemporaryFile(
            "w", suffix="_smoke_linear_16.yaml", delete=False
        ) as fh:
            yaml.safe_dump(probe, fh)
            probe_yaml = fh.name
        mu.add_mea(probe_yaml)
        summary["registered_probe"] = "smoke_linear_16"

        params = mr.get_default_templates_params()
        params["probe"] = "smoke_linear_16"
        params["n"] = 3  # templates (soma jitters) for this single cell model
        params["seed"] = 0
        params["xlim"] = [10.0, 60.0]

        # Use ONE cell model dir to keep it fast: point cell_models_folder at a
        # temp dir containing a symlink to a single model.
        one = all_models[0]
        tmp_models = Path(tempfile.mkdtemp(prefix="one_cell_"))
        (tmp_models / one).symlink_to(cell_root / one)

        tempgen = mr.gen_templates(
            cell_models_folder=str(tmp_models),
            params=params,
            n_jobs=1,
            recompile=True,
            verbose=True,
        )
        templates = np.asarray(tempgen.templates)
        locations = np.asarray(tempgen.locations)
        summary["templates_shape"] = list(templates.shape)
        summary["locations_shape"] = list(locations.shape)
        amp = np.abs(templates).max(axis=-1)
        summary["amplitude_shape"] = list(amp.shape)
        summary["amplitude_min_max"] = [float(amp.min()), float(amp.max())]
        summary["status"] = "OK"
    except Exception as e:  # noqa: BLE001 - smoke test surfaces any failure
        import traceback

        summary["status"] = "FAIL"
        summary["error"] = repr(e)
        summary["traceback"] = traceback.format_exc()
    OUT.write_text(json.dumps(summary, indent=2, default=str))
    print(summary.get("status"))


if __name__ == "__main__":
    main()
