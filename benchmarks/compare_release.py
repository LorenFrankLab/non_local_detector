"""Compare an old release with the current code on the benchmark recordings.

The benchmark record (``record/``) cannot measure v0.6.9: that release decodes
at ``time`` points instead of ``time_edges`` bins. This script runs both
versions, each in fresh processes on its own source tree, through the same
recordings, cross-validation folds and scores. Three arms:

- ``release``: the release with its own defaults,
- ``new``: the new code with its own defaults,
- ``new_release_settings``: the new code with the release's default settings.

``release`` against ``new`` is what a user upgrading sees; ``release`` against
``new_release_settings`` leaves out the deliberate changes of defaults.

Cases: ``sorted_spikes_kde`` and ``clusterless_kde`` with the non-local
detectors. The release's third algorithm, ``sorted_spikes_glm``, cannot be
fitted through its detectors (they leave out four required arguments).

What differs in how the release is called:

- ``time`` gets the bin edges. The release counts the spikes of
  ``[time[i], time[i + 1])`` in row ``i``, so its rows are the new code's bins
  plus a last one without spikes. That row is dropped from the scores; its
  (no-spike) term stays in the release's log-likelihood, one bin per fold. The
  release reads the animal's position at a bin's start, not its center.
- ``sorted_spikes_kde`` runs in smaller blocks (``RELEASE_BLOCK_SIZE``): at its
  default the release runs out of GPU memory on the whole recording. Its speed
  and memory are those of the smaller blocks.
- A track distance is not available on the release's track graphs, so every
  process saves its decoded positions and ``report`` scores all arms with the
  new code.

Both arms must run in one environment, or JAX's version would be compared too.
v0.6.9 needs pandas < 3 (pandas 3 returns read-only arrays) and seaborn::

    uv venv --python 3.13 compare-env
    uv pip install --python compare-env/bin/python "jax[cuda13]==0.9.0" \
        numpy scipy "pandas<3" xarray networkx scikit-learn patsy tqdm \
        track_linearization matplotlib seaborn psutil

Run on one idle GPU, then read the table (``run`` skips finished processes, so
it can be restarted)::

    CUDA_VISIBLE_DEVICES=3 compare-env/bin/python benchmarks/compare_release.py \
        run --output /path/to/output
    compare-env/bin/python benchmarks/compare_release.py report \
        --output /path/to/output

``--simulated`` checks the script in a few minutes on a CPU.
"""

import argparse
import datetime as dt
import gc
import io
import json
import os
import statistics
import subprocess
import sys
import tarfile
import traceback
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY = Path(__file__).resolve().parents[1]
ARMS = ("release", "new", "new_release_settings")
CASES = ("spine/sorted_spikes_kde", "spine/clusterless_kde")
SIMULATED_CASES = ("simulated/sorted_spikes_kde", "simulated/clusterless_kde")

# v0.6.9's defaults where the new code's differ; ``_check_release_settings``
# compares them with the release's own model.
RELEASE_TRANSITIONS = np.array(
    [
        [0.9, 1e-5, (0.1 - 1e-5) / 2, (0.1 - 1e-5) / 2],
        [0.01 / 3, 0.99, 0.01 / 3, 0.01 / 3],
        [(0.1 - 1e-5) / 2, 1e-5, 0.9, (0.1 - 1e-5) / 2],
        [(0.02 - 1e-5) / 2, 1e-5, (0.02 - 1e-5) / 2, 0.98],
    ]
)
RELEASE_INITIAL_CONDITIONS = np.array([1.0, 0.0, 0.0, 0.0])
RELEASE_ALGORITHM_PARAMS: dict[str, dict[str, Any]] = {
    "sorted_spikes_kde": {"position_std": 6.0, "block_size": 10_000},
    "clusterless_kde": {
        "position_std": 6.0,
        "waveform_std": 24.0,
        "block_size": 10_000,
    },
}

# Smaller than the release's default: with that, its first decode of the whole
# j16 recording (709,321 position samples) ran out of memory on an 80 GB A100,
# one array of a block by every sample being 26.4 GiB. The block size changes
# speed and memory, not results.
RELEASE_BLOCK_SIZE = {"sorted_spikes_kde": 5_000}

# (field, heading, divisor, decimals); lower is better except the likelihood.
MEASUREMENTS = (
    ("fit_first_s", "fit (s)", 1, 1),
    ("predict_first_s", "first predict (s)", 1, 1),
    ("predict_repeat_s", "repeat predict (s)", 1, 1),
    ("fit_host_peak_bytes", "fit host peak (GiB)", 2**30, 2),
    ("predict_host_peak_bytes", "predict host peak (GiB)", 2**30, 2),
    ("fit_device_peak_bytes", "fit GPU peak (GiB)", 2**30, 2),
    ("predict_device_peak_bytes", "predict GPU peak (GiB)", 2**30, 2),
)


def _family(algorithm: str) -> str:
    return "sorted_spikes" if algorithm.startswith("sorted") else "clusterless"


def _build_model(arm: str, case: Any, recording: Any, adjusted: bool = True) -> Any:
    """Return the arm's unfitted detector.

    ``adjusted`` gives the release its ``RELEASE_BLOCK_SIZE``; False leaves
    its defaults.
    """
    from record import recordings

    import non_local_detector as nld

    family = _family(case.algorithm)
    settings: dict[str, Any] = {f"{family}_algorithm": case.algorithm}
    if arm == "new_release_settings":
        settings[f"{family}_algorithm_params"] = dict(
            RELEASE_ALGORITHM_PARAMS[case.algorithm]
        )
        settings["discrete_transition_type"] = nld.DiscreteStationaryCustom(
            values=RELEASE_TRANSITIONS.copy()
        )
        settings["discrete_initial_conditions"] = RELEASE_INITIAL_CONDITIONS.copy()
    if arm == "release" and adjusted and case.algorithm in RELEASE_BLOCK_SIZE:
        settings[f"{family}_algorithm_params"] = {
            **RELEASE_ALGORITHM_PARAMS[case.algorithm],
            "block_size": RELEASE_BLOCK_SIZE[case.algorithm],
        }
    environment = nld.Environment(
        **recordings.environment_kwargs(
            recording, case.environment, case.place_bin_size
        )
    )
    return getattr(nld, case.model_class)(environments=environment, **settings)


def _check_release_settings(model: Any, algorithm: str) -> None:
    """Raise if the release's defaults are not the ones ``new_release_settings`` uses."""
    params = getattr(model, f"{_family(algorithm)}_algorithm_params")
    same = (
        params == RELEASE_ALGORITHM_PARAMS[algorithm]
        and np.allclose(
            model.discrete_transition_type.values, RELEASE_TRANSITIONS, atol=1e-12
        )
        and np.array_equal(
            model.discrete_initial_conditions, RELEASE_INITIAL_CONDITIONS
        )
        and model.no_spike_rate == 1e-10
    )
    if not same:
        msg = "the release's defaults differ from the constants in this script"
        raise RuntimeError(msg)


def _decoded(result: Any, n_bins: int) -> dict[str, Any]:
    """Reduce one decode to what the scores need, for its first ``n_bins`` rows."""
    from record import run_case, scores

    arrays = run_case._decode_arrays(result)
    summed, positions = scores.position_posterior(
        arrays["posterior"][:n_bins],
        arrays["bin_states"],
        arrays["bin_positions"],
        scores.NON_LOCAL_STATES,
    )
    return {
        "log_likelihood": arrays["marginal_log_likelihood"],
        "state_names": np.array(arrays["state_names"]),
        "state_probabilities": arrays["state_probabilities"][:n_bins].astype(
            np.float32
        ),
        "most_probable": positions[
            np.argmax(np.where(np.isnan(summed), -np.inf, summed), axis=1)
        ],
        "mass": np.nansum(summed, axis=1),
    }


def measure(arm: str, case: Any, score: bool, saved: Path, row: dict[str, Any]) -> None:
    """Time one arm on fold 0 and, if ``score``, save every fold's held-out decode.

    Parameters
    ----------
    arm : str
        One of ``ARMS``; the package on ``PYTHONPATH`` must be its tree's.
    case : cases.Case
        The record case to run.
    score : bool
        Fit and decode all folds for the scores, not only the timed one.
    saved : Path
        The ``.npz`` file for the held-out decodes.
    row : dict
        Updated in place, so a failure keeps what was measured.
    """
    import jax
    from record import recordings, run_case, stages

    if case.device == "gpu" and jax.default_backend() != "gpu":
        msg = f"the case needs a GPU; JAX's backend is {jax.default_backend()}"
        raise RuntimeError(msg)
    recording = recordings.load(case.recording, case.recording_path)
    edges = recordings.time_edges(recording.position_time)
    n_bins = len(edges) - 1

    def fitted(fold: int) -> tuple[Any, Any]:
        model = _build_model(arm, case, recording)
        inputs = recordings.fit_inputs(
            recording, edges, recordings.heldout_rows(n_bins, fold)
        )
        return model, lambda: model.fit(**inputs)

    def predict(model: Any, rows: slice) -> Any:
        inputs = recordings.decode_inputs(recording, edges, rows)
        if arm == "release":
            inputs["time"] = inputs.pop("time_edges")
        return model.predict(**inputs)

    device = None if jax.default_backend() == "cpu" else stages.DevicePeak(jax)
    host_peak = stages.HostPeak()
    try:
        model, fit = fitted(0)
        if arm == "release":
            _check_release_settings(
                _build_model(arm, case, recording, adjusted=False), case.algorithm
            )
            row["block_size"] = getattr(
                model, f"{_family(case.algorithm)}_algorithm_params"
            )["block_size"]
        _, seconds, host, peak = run_case._timed(fit, host_peak, device)
        row.update(
            fit_first_s=seconds, fit_host_peak_bytes=host, fit_device_peak_bytes=peak
        )
        for phase in ("first", "repeat"):
            result, seconds, host, peak = run_case._timed(
                lambda: predict(model, slice(0, n_bins)), host_peak, device
            )
            row[f"predict_{phase}_s"] = seconds
            if phase == "first":
                row.update(predict_host_peak_bytes=host, predict_device_peak_bytes=peak)
            del result
        if not score:
            return
        folds = []
        for fold in range(recordings.N_FOLDS):
            if fold:
                del model, fit
                gc.collect()
                model, fit = fitted(fold)
                fit()
            rows = recordings.heldout_rows(n_bins, fold)
            folds.append(_decoded(predict(model, rows), rows.stop - rows.start))
        np.savez(
            saved,
            log_likelihood=[part["log_likelihood"] for part in folds],
            state_names=folds[0]["state_names"],
            **{
                name: np.concatenate([part[name] for part in folds])
                for name in ("state_probabilities", "most_probable", "mass")
            },
        )
    finally:
        host_peak.stop()


def _child(args: argparse.Namespace) -> int:
    """Run one process: measure, and write its row whatever happens."""
    sys.path.insert(0, str(args.output / "trees" / "new" / "benchmarks"))
    from record import cases, run_case

    case = cases.find(args.case)
    refusal = run_case.configure_process(case)
    if refusal is not None:
        raise SystemExit(refusal)
    row: dict[str, Any] = {
        "arm": args.arm,
        "case": args.case,
        "repetition": args.repetition,
        "started": dt.datetime.now(dt.timezone.utc).isoformat(),
        "load_average": os.getloadavg(),
        "error": None,
    }
    try:
        import jax
        import pandas as pd

        import non_local_detector

        package = Path(non_local_detector.__file__).resolve()
        tree = (args.output / "trees" / args.tree).resolve()
        if not package.is_relative_to(tree):
            msg = f"measuring {package}, not the tree {tree}"
            raise RuntimeError(msg)
        row.update(
            host=os.uname().nodename,
            jax=jax.__version__,
            pandas=pd.__version__,
            commit=(tree / "COMMIT").read_text().strip(),
        )
        saved = args.result.with_suffix(".npz")
        measure(args.arm, case, args.repetition == 0, saved, row)
    except Exception as error:
        traceback.print_exc()
        row["error"] = f"{type(error).__name__}: {error}".splitlines()[0]
    args.result.write_text(json.dumps(row) + "\n")
    return int(row["error"] is not None)


def _extract(ref: str, tree: Path) -> str:
    """Write the files of ``ref`` to ``tree``; return the commit.

    An existing tree is kept, and must be of the same commit: rows measured on
    it would otherwise be mixed with another commit's.
    """

    def git(*arguments: str) -> bytes:
        command = ["git", "-C", str(REPOSITORY), *arguments]
        return subprocess.run(command, check=True, capture_output=True).stdout

    commit = git("rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()
    marker = tree / "COMMIT"
    if tree.exists():
        existing = marker.read_text().strip() if marker.exists() else "unfinished"
        if existing != commit:
            msg = f"{tree} holds {existing}, not {ref} ({commit}): use a new --output"
            raise SystemExit(msg)
        return commit
    tree.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(git("archive", commit))) as archive:
        archive.extractall(tree, filter="data")
    marker.write_text(commit + "\n")
    return commit


def _environment(tree: Path) -> dict[str, str]:
    """Return the environment of a process that imports the package in ``tree``."""
    return {
        **os.environ,
        "PYTHONPATH": str(tree / "src"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "TQDM_DISABLE": "1",
    }


def run(args: argparse.Namespace) -> int:
    """Measure every arm of every case, one process at a time."""
    import pandas as pd

    if int(pd.__version__.split(".")[0]) >= 3:
        msg = "v0.6.9 needs pandas < 3; see this script's docstring"
        raise SystemExit(msg)
    if not args.simulated and not os.environ.get("CUDA_VISIBLE_DEVICES"):
        msg = "set CUDA_VISIBLE_DEVICES to one idle GPU"
        raise SystemExit(msg)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, ref in (("release", args.release), ("new", args.new)):
        print(f"{name}: {ref} = {_extract(ref, args.output / 'trees' / name)}")
    failed = 0
    # Repetitions outermost, so a change in the machine's load reaches all arms.
    for repetition in range(args.repetitions):
        for case in SIMULATED_CASES if args.simulated else CASES:
            for arm in ARMS:
                stem = f"{case.replace('/', '__')}-{arm}-r{repetition}"
                result = args.output / f"{stem}.json"
                if result.exists() and json.loads(result.read_text())["error"] is None:
                    print(f"{stem}: already done")
                    continue
                result.unlink(missing_ok=True)
                tree = "release" if arm == "release" else "new"
                command = [
                    *(sys.executable, str(Path(__file__).resolve()), "_measure"),
                    *("--output", str(args.output), "--result", str(result)),
                    *("--arm", arm, "--tree", tree, "--case", case),
                    *("--repetition", str(repetition)),
                ]
                print(f"{dt.datetime.now():%H:%M:%S} {stem}", flush=True)
                with (args.output / f"{stem}.log").open("w") as log:
                    status = subprocess.run(
                        command,
                        env=_environment(args.output / "trees" / tree),
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    ).returncode
                if status:
                    failed += 1
                    print(f"  failed (exit {status}); see {stem}.log", flush=True)
    return int(failed > 0)


def _score(
    decode: Any, recording: Any, edges: np.ndarray, environment: Any, folds: list[int]
) -> dict[str, Any]:
    """Score one arm's held-out decodes of ``folds`` with the new code's environment."""
    from record import recordings, scores

    animal, speed = recordings.animal_at_bins(recording, edges)
    tracked = np.isfinite(animal).all(axis=1)
    moving = speed > recordings.SPEED_THRESHOLD
    mass = decode["mass"]
    used = np.zeros(len(mass), dtype=bool)
    for fold in folds:
        used[recordings.heldout_rows(len(mass), fold)] = True
    running = used & moving & tracked
    scored = running & np.isfinite(mass) & (mass > 0)
    distance = environment.get_manifold_distances(
        decode["most_probable"][scored],
        np.asarray(environment.decoding_position(animal[scored])),
    )
    columns = np.isin(decode["state_names"], scores.NON_LOCAL_STATES)
    non_local = decode["state_probabilities"][:, columns].sum(axis=1)
    return {
        "log_likelihood_per_s": decode["log_likelihood"][folds].sum()
        / (used.sum() / recordings.SAMPLING_FREQUENCY),
        "position_error_cm": float(np.median(distance)),
        "non_local_share_running": float(non_local[running].mean()),
        "non_local_share_still": float(non_local[used & ~running].mean()),
        "non_local": non_local[used],
    }


def _scores(output: Path, case_name: str) -> dict[str, dict[str, Any]]:
    """Score the arms of one case that have a saved decode."""
    from record import cases, recordings

    import non_local_detector as nld

    case = cases.find(case_name)
    recording = recordings.load(case.recording, case.recording_path)
    edges = recordings.time_edges(recording.position_time)
    environment = nld.Environment(
        **recordings.environment_kwargs(
            recording, case.environment, case.place_bin_size
        )
    ).fit_place_grid(recording.position)
    decodes = {}
    for arm in ARMS:
        path = output / f"{case_name.replace('/', '__')}-{arm}-r0.npz"
        if path.exists():
            with np.load(path) as decode:
                decodes[arm] = dict(decode)
    # One set of folds for every arm, or an arm's failed folds would be left
    # out of its own scores only.
    folds = list(range(recordings.N_FOLDS))
    for arm, decode in decodes.items():
        failed = np.flatnonzero(~np.isfinite(decode["log_likelihood"])).tolist()
        if failed:
            print(f"{arm}: NaN decode in fold(s) {failed}, left out for every arm.\n")
            folds = [fold for fold in folds if fold not in failed]
    return {
        arm: _score(decode, recording, edges, environment, folds)
        for arm, decode in decodes.items()
    }


def _table(output: Path) -> int:
    """Print the comparison, running on the new tree."""
    sys.path.insert(0, str(output / "trees" / "new" / "benchmarks"))
    rows = [json.loads(path.read_text()) for path in sorted(output.glob("*-r*.json"))]
    if not rows:
        msg = f"no results in {output}; use `run` first"
        raise SystemExit(msg)
    for name in ("host", "jax", "pandas"):
        seen = {row[name] for row in rows if name in row}
        if len(seen) > 1:
            print(f"WARNING: rows differ in {name}: {sorted(seen)}")
    for case in dict.fromkeys(row["case"] for row in rows):
        print(f"\n## {case}\n")
        scored = _scores(output, case)
        print(f"| | {' | '.join(ARMS)} | release / new |")
        print("| --- " * (len(ARMS) + 2) + "|")
        good = [row for row in rows if row["case"] == case and row["error"] is None]
        for field, heading, divisor, decimals in MEASUREMENTS:
            cells, medians = [], {}
            for arm in ARMS:
                values = [
                    row[field] / divisor
                    for row in good
                    if row["arm"] == arm and row.get(field) is not None
                ]
                if not values:
                    cells.append("-")
                    continue
                medians[arm] = statistics.median(values)
                cells.append(
                    f"{medians[arm]:.{decimals}f} "
                    f"({min(values):.{decimals}f}-{max(values):.{decimals}f})"
                )
            ratio = (
                f"{medians['release'] / medians['new']:.2f}x"
                if {"release", "new"} <= set(medians)
                else "-"
            )
            print(f"| {heading} | {' | '.join(cells)} | {ratio} |")
        for field, heading, decimals in (
            ("position_error_cm", "held-out position error (cm)", 2),
            ("log_likelihood_per_s", "held-out log-likelihood (nats/s)", 2),
            ("non_local_share_running", "non-local probability, running", 3),
            ("non_local_share_still", "non-local probability, not running", 3),
        ):
            cells = [
                f"{scored[arm][field]:.{decimals}f}" if arm in scored else "-"
                for arm in ARMS
            ]
            print(f"| {heading} | {' | '.join(cells)} | |")
        for arm in ARMS[1:]:
            if {"release", arm} <= set(scored):
                change = np.abs(
                    scored[arm]["non_local"] - scored["release"]["non_local"]
                )
                print(
                    f"\nNon-local probability, {arm} against release: mean absolute "
                    f"change {change.mean():.4f}, 99th percentile "
                    f"{np.percentile(change, 99):.4f}."
                )
        for row in rows:
            if row["case"] == case and row["error"] is not None:
                print(f"\nFAILED {row['arm']} r{row['repetition']}: {row['error']}")
    return 0


def report(args: argparse.Namespace) -> int:
    """Print the table from a process that imports the new tree."""
    command = [sys.executable, str(Path(__file__).resolve()), "_table"]
    tree = args.output / "trees" / "new"
    environment = {**_environment(tree), "JAX_PLATFORMS": "cpu"}
    return subprocess.run(
        [*command, "--output", str(args.output)], env=environment, check=False
    ).returncode


def main(argv: list[str] | None = None) -> int:
    """Run the command line."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(
        dest="command", required=True, metavar="{run,report}"
    )
    runner = commands.add_parser("run", help="measure every arm")
    runner.add_argument("--release", default="v0.6.9", help="git ref of the release")
    runner.add_argument("--new", default="origin/main", help="git ref of the new code")
    runner.add_argument("--repetitions", type=int, default=3)
    runner.add_argument(
        "--simulated", action="store_true", help="small simulated sessions, on the CPU"
    )
    child = commands.add_parser("_measure")
    child.add_argument("--result", type=Path, required=True)
    child.add_argument("--arm", choices=ARMS, required=True)
    child.add_argument("--tree", required=True)
    child.add_argument("--case", required=True)
    child.add_argument("--repetition", type=int, required=True)
    table = commands.add_parser("_table")
    reporter = commands.add_parser("report", help="print the comparison")
    for command in (runner, child, table, reporter):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output = args.output.resolve()
    if args.command == "_table":
        return _table(args.output)
    return {"run": run, "_measure": _child, "report": report}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
