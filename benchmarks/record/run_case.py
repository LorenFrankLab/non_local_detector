r"""Measure one case at the imported package: one process, one repetition, one row.

Measures whichever ``non_local_detector`` is first on the import path (put a
source tree's ``src`` first on ``PYTHONPATH`` to measure another commit) and
writes ``<output>/<process kind>-r<repetition>.json``, one JSON row, plus, for
a plain process, ``<output>/plain-r<repetition>.npz`` with the decode's state
probabilities and posterior rows. Run every repetition in its own process:
first-call times and memory peaks must not be shared.

The scores are cross-validated over ``recordings.N_FOLDS`` folds, each
holding out one contiguous fifth of the decode grid
(``recordings.heldout_rows``). Fold 0's fit is the timed one: a plain
process times, through the public API only, the first ``fit`` of fold 0 (or,
for an EM case, its first ``estimate_parameters`` instead, which fits the
detector itself), then that model's first ``predict`` over the case's decode
window (the whole recording, or its first ``decode_rows`` bins) and the same
``predict`` again, with compilation in the first calls. EM runs with the
held-out bins missing, so it too learns from the other folds only. In an EM case,
``estimate_parameters`` has already decoded the same bins, so the decode
after it reuses EM's compiled programs: it is recorded as the repeat
(``predict_repeat_s``), ``predict_first_s`` is null and no second decode
runs; its peaks are those of a decode EM already compiled. It records peak
host RSS and device bytes of those phases, checks the timed decode's invariants
and saves its arrays. Then each fold's model decodes the part of its
held-out fifth inside the window on its own, so every scored bin is scored
once, by a model whose encoding never saw it: marginal log-likelihood per
second over all held-out decodes, the median position error while running
over their pooled bins (along the track on a track graph) and the non-local
share. A fold whose fifth has no bin in the window is neither fitted nor
scored. Each fold's model is released before the next is fitted.

An instrumented process (``--instrumented``) makes fold 0's first calls with
each internal step timed (``stages.py``), waiting for the device at every
step boundary; its row holds the steps and no headline numbers or scores.
In an EM case its decode steps are those of a decode whose programs EM
already compiled.

A failing case still writes a row, with ``exit_status`` "error", and exits
non-zero. The row is first written before measuring, as an error saying the
process did not finish, so a process killed by the system (out of memory)
leaves that row. A persistent JAX compile cache (``JAX_COMPILATION_CACHE_DIR``) is
refused: the first call must compile.

Example::

    uv run python benchmarks/record/run_case.py --list
    uv run python benchmarks/record/run_case.py \
        --case simulated/sorted_spikes_kde --repetition 0 --output /tmp/case
"""

import os
import sys

if __name__ == "__main__":
    # BLAS libraries read their thread count when NumPy loads them.
    for _variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(_variable, "4")
    os.environ.setdefault("TQDM_DISABLE", "1")

import argparse
import datetime as dt
import gc
import hashlib
import json
import platform
import shutil
import socket
import subprocess
import time
import traceback
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from record import cases, recordings, scores, stages

# Raised by hand only when what a row measures changes.
METHOD_VERSION = 1
PROCESS_KINDS = ("plain", "instrumented")
# The error of the row written before measuring, left by a killed process.
UNFINISHED = "the process ended before the case finished (killed or crashed)"
# Fields a row always has; measurements stay None unless measured.
_MEASUREMENTS = (
    "fit_first_s",
    "predict_first_s",
    "predict_repeat_s",
    "em_first_s",
    "fit_host_peak_bytes",
    "em_host_peak_bytes",
    "predict_host_peak_bytes",
    "fit_device_peak_bytes",
    "em_device_peak_bytes",
    "predict_device_peak_bytes",
    "heldout_log_likelihood_per_s",
    "position_error_cm",
    "position_error_excluded_bins",
    "nonlocal_probability_share",
    "invariants",
    "invariants_ok",
    "saved_output",
    "steps",
)
_IDENTITY = (
    "commit",
    "commit_date",
    "ref_kind",
    "ref_name",
    "host",
    "device_kind",
    "jax",
    "numpy",
    "python",
    "x64",
    "xla_flags",
    "runner_sha256",
    "recording_sha256",
    "package_path",
)


def _git(directory: Path, *arguments: str) -> str:
    """Output of ``git -C directory ...``, stripped."""
    return subprocess.run(
        ["git", "-C", str(directory), *arguments],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _runner_sha256() -> str:
    """SHA-256 over the runner's own modules (``record.*``), by file name."""
    files = sorted(
        {
            Path(file).resolve()
            for name, module in list(sys.modules.items())
            if (name == "record" or name.startswith("record."))
            and (file := getattr(module, "__file__", None))
        }
        | {Path(__file__).resolve()}
    )
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _ref_kind(ref_kind: str | None, ref_name: str | None) -> str | None:
    """Return the caller's ref kind, or "main" for the name "main", else "branch"."""
    if ref_kind is not None or ref_name is None:
        return ref_kind
    return "main" if ref_name == "main" else "branch"


def known_identity(
    commit: str | None,
    commit_date: str | None,
    ref_kind: str | None,
    ref_name: str | None,
) -> dict[str, Any]:
    """Identity fields known without importing anything: the caller's and the host.

    Stored first, so a row whose package or JAX fails to import still says
    which commit it was for and where it ran.

    Parameters
    ----------
    commit, commit_date, ref_kind, ref_name : str or None
        As in ``identity``; a None is left out.

    Returns
    -------
    fields : dict
    """
    fields = {
        "commit": commit,
        "commit_date": commit_date,
        "ref_kind": _ref_kind(ref_kind, ref_name),
        "ref_name": ref_name,
        "host": socket.gethostname(),
    }
    return {key: value for key, value in fields.items() if value is not None}


def environment_identity() -> dict[str, Any]:
    """Identity fields of the environment: JAX, its device and the runner.

    Returns
    -------
    fields : dict
    """
    import jax

    backend = jax.default_backend()
    return {
        "device_kind": "cpu"
        if backend == "cpu"
        else jax.local_devices()[0].device_kind,
        "jax": jax.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "x64": jax.dtypes.canonicalize_dtype(np.float64) == np.float64,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "runner_sha256": _runner_sha256(),
    }


def identity(
    commit: str | None,
    commit_date: str | None,
    ref_kind: str | None,
    ref_name: str | None,
) -> dict[str, Any]:
    """Identity fields of the measured package.

    Parameters
    ----------
    commit, commit_date, ref_kind, ref_name : str or None
        As the caller knows them; None asks git about the imported package's
        checkout (a ``git archive`` tree has none, so its caller passes all
        four). ``commit_date`` is the committer time with its offset, as
        ``git log -1 --format=%cI`` prints it. A derived ``ref_name`` is the
        checkout's branch, marked when the package has uncommitted changes;
        a derived ``ref_kind`` is "main" for the name "main", else "branch".

    Returns
    -------
    fields : dict
    """
    import non_local_detector

    package = Path(non_local_detector.__file__).resolve().parent
    if commit is None:
        commit = _git(package, "rev-parse", "HEAD")
    if commit_date is None:
        commit_date = _git(package, "log", "-1", "--format=%cI", commit)
    if ref_name is None:
        ref_name = _git(package, "rev-parse", "--abbrev-ref", "HEAD")
        if _git(package, "status", "--porcelain", "--", "."):
            ref_name += " (uncommitted changes)"
    return {
        "commit": commit,
        "commit_date": commit_date,
        "ref_kind": _ref_kind(ref_kind, ref_name),
        "ref_name": ref_name,
        "package_path": str(package),
    }


def configure_process(case: cases.Case) -> str | None:
    """Set the JAX environment for ``case`` before JAX starts.

    Parameters
    ----------
    case : cases.Case
        The case to run.

    Returns
    -------
    refusal : str or None
        Why the process must not measure, or None.
    """
    if os.environ.get("JAX_COMPILATION_CACHE_DIR"):
        return (
            "JAX_COMPILATION_CACHE_DIR is set: a persistent compile cache would "
            "hide the first call's compilation"
        )
    if case.device == "cpu" and os.environ.setdefault("JAX_PLATFORMS", "cpu") != "cpu":
        return f"case runs on cpu but JAX_PLATFORMS={os.environ['JAX_PLATFORMS']}"
    # The GPUs are shared: by default JAX would reserve most of a card.
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    # The case, not the caller's environment, sets the precision.
    os.environ["JAX_ENABLE_X64"] = "1" if case.x64 else "0"
    if case.cpu_cores is not None and hasattr(os, "sched_getaffinity"):
        n_cores = len(os.sched_getaffinity(0))
        if n_cores != case.cpu_cores:
            return f"case needs {case.cpu_cores} pinned cores; process has {n_cores}"
    return None


def _timed(
    call: Callable[[], Any], host_peak: stages.HostPeak, device: Any
) -> tuple[Any, float, int, int | None]:
    """Run ``call`` to completion on the device; seconds and peaks.

    The device peak is the process's ``peak_bytes_in_use`` after the call:
    JAX cannot reset it, so it is the largest of this phase's and earlier
    phases' peaks. None on CPU.
    """
    gc.collect()
    host_peak.reset()
    start = time.perf_counter()
    result = call()
    stages.sync(result if not hasattr(result, "__dict__") else vars(result))
    seconds = time.perf_counter() - start
    return (
        result,
        seconds,
        host_peak.peak,
        None if device is None else device.stats()[1],
    )


def _decode_arrays(result: Any) -> dict[str, Any]:
    """State probabilities, posterior and its bins from a ``predict`` result."""
    state_probabilities = np.asarray(result["acausal_state_probabilities"].values)
    arrays: dict[str, Any] = {
        "state_names": [str(s) for s in np.atleast_1d(result.coords["states"].values)],
        "state_probabilities": state_probabilities.reshape(
            len(state_probabilities), -1
        ),
        "marginal_log_likelihood": float(
            np.atleast_1d(result.attrs["marginal_log_likelihoods"])[-1]
        ),
        "posterior": None,
    }
    if "acausal_posterior" in result:
        index = result.indexes["state_bins"]
        arrays["posterior"] = np.asarray(result["acausal_posterior"].values)
        arrays["bin_states"] = np.asarray(index.get_level_values("state")).astype(str)
        arrays["bin_positions"] = np.column_stack(
            [
                np.asarray(index.get_level_values(level), dtype=np.float64)
                for level in index.names
                if level != "state"
            ]
        )
    return arrays


def position_distance(
    environment: Any,
) -> Callable[[np.ndarray, np.ndarray], Any]:
    """Return the distance the position error is measured in.

    Along the track for an environment with a track graph: on several arms
    the difference in linear position is not a distance.
    ``Environment.get_manifold_distances`` assigns both points to their
    position bins and measures between those bins' centres. Euclidean in the
    grid's coordinates otherwise.

    Parameters
    ----------
    environment : non_local_detector.Environment
        The fitted environment of the decode.

    Returns
    -------
    distance : callable
        ``distance(position1, position2)`` for paired positions of shape
        (n_points, n_position_dims), returning shape (n_points,).
    """
    if environment.track_graph is None:
        return scores.euclidean_distance
    return environment.get_manifold_distances


def _window_scores(
    arrays: dict[str, Any],
    model: Any,
    recording: recordings.Recording,
    window_edges: np.ndarray,
) -> dict[str, Any]:
    """Score one held-out decode, to be pooled by ``_combine_scores``.

    Parameters
    ----------
    arrays : dict
        From ``_decode_arrays`` of the decode.
    model
        The fitted detector or decoder that made it.
    recording : recordings.Recording
        The recording.
    window_edges : NDArray, shape (n_bins + 1,)
        Edges of the decoded bins.

    Returns
    -------
    part : dict
        ``marginal_log_likelihood`` and ``n_bins``; ``error`` (a
        ``scores.PositionError``, None without a posterior) and ``states``,
        the states it sums; ``share`` (None without non-local states) over
        ``share_bins`` running bins with a tracked position; and
        ``untracked_running_bins``.
    """
    n_bins = len(window_edges) - 1
    animal, speed = recordings.animal_at_bins(recording, window_edges)
    known = np.all(np.isfinite(animal), axis=1)
    environment = model.environments_[0]
    position = np.full(
        (n_bins, environment.decoding_position(animal[:1]).shape[1]), np.nan
    )
    position[known] = environment.decoding_position(animal[known])
    running = speed > recordings.SPEED_THRESHOLD
    non_local = set(scores.NON_LOCAL_STATES) <= set(arrays["state_names"])
    part: dict[str, Any] = {
        "marginal_log_likelihood": arrays["marginal_log_likelihood"],
        "n_bins": n_bins,
        "error": None,
        "states": (),
        "share": None,
        "share_bins": int(np.count_nonzero(running & known)),
        "untracked_running_bins": int(np.count_nonzero(running & ~known)),
    }
    if arrays["posterior"] is not None:
        if non_local:
            states: tuple[str, ...] = scores.NON_LOCAL_STATES
        else:  # a decoder: every state with a position
            spatial = np.all(np.isfinite(arrays["bin_positions"]), axis=1)
            states = tuple(dict.fromkeys(arrays["bin_states"][spatial]))
        summed, positions = scores.position_posterior(
            arrays["posterior"], arrays["bin_states"], arrays["bin_positions"], states
        )
        part["states"] = states
        part["error"] = scores.position_error(
            summed,
            positions,
            position,
            speed,
            recordings.SPEED_THRESHOLD,
            position_distance(environment),
        )
    if non_local:
        part["share"] = scores.probability_share(
            arrays["state_probabilities"],
            arrays["state_names"],
            scores.NON_LOCAL_STATES,
            running & known,
        )
    return part


def _combine_scores(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool held-out log-likelihood per second, position error and non-local share.

    Pooled over the held-out decodes of every fold: the log-likelihoods
    summed over the seconds decoded, the median error over every scored bin,
    the share averaged over every running bin with a tracked position.

    A score the case's output cannot give is None: position error without a
    posterior (compact output), the non-local share without non-local states
    (a decoder). A score computed but undefined, because no bin could be
    scored, is NaN.

    Parameters
    ----------
    parts : list of dict
        From ``_window_scores``, one per held-out decode.

    Returns
    -------
    fields : dict
        The row's score fields.
    """
    fields: dict[str, Any] = {
        "heldout_log_likelihood_per_s": scores.log_likelihood_per_second(
            sum(part["marginal_log_likelihood"] for part in parts),
            sum(part["n_bins"] for part in parts),
            1 / recordings.SAMPLING_FREQUENCY,
        ),
        "position_error_cm": None,
        "position_error_excluded_bins": None,
        "nonlocal_probability_share": None,
    }
    if parts[0]["error"] is not None:
        error = scores.pooled_position_error([part["error"] for part in parts])
        fields["position_error_cm"] = error.median_cm
        fields["position_error_excluded_bins"] = error.n_excluded
        print(
            f"position error over {len(error.distances)} running held-out "
            f"bins of {len(parts)} decodes; {error.n_excluded} excluded (no "
            f"probability in {', '.join(parts[0]['states'])}); "
            f"{sum(part['untracked_running_bins'] for part in parts)} without a "
            "tracked position",
            flush=True,
        )
    if parts[0]["share"] is not None:
        counted = [part for part in parts if part["share_bins"]]
        total = sum(part["share_bins"] for part in counted)
        fields["nonlocal_probability_share"] = (
            sum(part["share"] * part["share_bins"] for part in counted) / total
            if total
            else float("nan")
        )
    return fields


def build_model(case: cases.Case, recording: recordings.Recording) -> Any:
    """Build the case's unfitted detector or decoder, package defaults otherwise.

    Parameters
    ----------
    case : cases.Case
        The case.
    recording : recordings.Recording
        Its recording.

    Returns
    -------
    model
        An instance of ``case.model_class``.
    """
    import non_local_detector

    family = (
        "sorted_spikes_algorithm"
        if recording.spike_waveform_features is None
        else "clusterless_algorithm"
    )
    return getattr(non_local_detector, case.model_class)(
        environments=non_local_detector.Environment(
            **recordings.environment_kwargs(
                recording, case.environment, case.place_bin_size
            )
        ),
        **{family: case.algorithm},
    )


def measure(
    case: cases.Case, output: Path, stem: str, instrumented: bool, row: dict[str, Any]
) -> None:
    """Fit, decode and score ``case``, filling ``row``.

    Parameters
    ----------
    case : cases.Case
        The case to measure.
    output : Path
        Directory for the saved arrays (and transient checkpoints).
    stem : str
        File stem of this process's outputs.
    instrumented : bool
        Time each internal step instead of the headline numbers.
    row : dict
        Updated in place, so a failure keeps what was measured.
    """
    import jax

    if case.device == "gpu" and jax.default_backend() != "gpu":
        msg = f"case runs on a GPU but JAX's default backend is {jax.default_backend()}"
        raise RuntimeError(msg)
    recording = recordings.load(case.recording, case.recording_path)
    row["recording_sha256"] = recording.sha256
    edges = recordings.time_edges(recording.position_time)
    n_bins = len(edges) - 1
    decode_rows = slice(
        0, n_bins if case.decode_rows is None else min(case.decode_rows, n_bins)
    )
    predict_options: dict[str, Any] = {"n_chunks": case.n_chunks}
    checkpoints = output / f"{stem}-checkpoints"
    if case.inference == "checkpointed_compact":
        predict_options.update(
            inference_mode="checkpointed",
            output_mode="compact",
            checkpoint_dir=checkpoints,
        )

    def fit(model: Any, fold: int) -> Callable[[], Any]:
        """Return the call that fits ``model`` without the fold's held-out bins."""
        heldout = recordings.heldout_rows(n_bins, fold)
        kwargs = recordings.fit_inputs(recording, edges, heldout)
        if case.em_iterations is not None:
            # EM needs one uniform time grid, which the training bins around a
            # middle fold are not, so the held-out bins stay in as missing:
            # they have no observations, and EM learns only from the others.
            is_missing = np.zeros(n_bins, dtype=bool)
            is_missing[heldout] = True
            # estimate_parameters fits the detector itself; a fit before it
            # would compile that fit and EM would no longer be a first call.
            return lambda: model.estimate_parameters(
                **kwargs,
                time_edges=edges,
                is_missing=is_missing,
                max_iter=case.em_iterations,
            )
        if case.inference == "checkpointed_compact":
            kwargs["transition_representation"] = "auto"
        return lambda: model.fit(**kwargs)

    def predict(model: Any, rows: slice) -> Any:
        return model.predict(
            **recordings.decode_inputs(recording, edges, rows), **predict_options
        )

    def scored_rows(fold: int) -> slice:
        """Return the fold's held-out bins inside the decode window, maybe none."""
        heldout = recordings.heldout_rows(n_bins, fold)
        return slice(
            heldout.start, max(min(heldout.stop, decode_rows.stop), heldout.start)
        )

    def score(model: Any, rows: slice) -> dict[str, Any]:
        """Decode ``rows`` on their own with ``model`` and score them."""
        arrays = _decode_arrays(predict(model, rows))
        return _window_scores(
            arrays, model, recording, edges[rows.start : rows.stop + 1]
        )

    model = build_model(case, recording)
    model_class = type(model)
    device = None if jax.default_backend() == "cpu" else stages.DevicePeak(jax)
    host_peak = stages.HostPeak()
    with ExitStack() as stack:
        stack.callback(host_peak.stop)
        stack.callback(shutil.rmtree, checkpoints, ignore_errors=True)
        if instrumented:
            profiler = stages.StageProfiler(jax, True, host_peak)
            stack.enter_context(jax.log_compiles(True))
            stack.enter_context(stages.attributing_compiles(profiler))
            stack.enter_context(stages.instrumented(profiler, model_class))

        # Fold 0 is timed; the other folds only score.
        fitted, seconds, host, peak = _timed(fit(model, 0), host_peak, device)
        # Released so an EM result does not count in the predict peak.
        del fitted
        if not instrumented:
            phase = "fit" if case.em_iterations is None else "em"
            row.update(
                {
                    f"{phase}_first_s": seconds,
                    f"{phase}_host_peak_bytes": host,
                    f"{phase}_device_peak_bytes": peak,
                }
            )
        result, seconds, host, peak = _timed(
            lambda: predict(model, decode_rows), host_peak, device
        )
        if instrumented:
            stack.close()
            row["steps"] = stages.step_totals(
                stages.relabel_m_step_fits(profiler.records)
            )
            # Steps with no target on this checkout: their time is in the
            # step that encloses them (filter and smoother in filter_smoother).
            row["steps_combined"] = list(profiler.missing_steps)
            return
        # EM decoded the same bins, so this decode reuses its compiled
        # programs: there is no first call to time, and this is the repeat.
        em = case.em_iterations is not None
        row.update(
            {
                "predict_repeat_s" if em else "predict_first_s": seconds,
                "predict_host_peak_bytes": host,
                "predict_device_peak_bytes": peak,
            }
        )

        arrays = _decode_arrays(result)
        del result
        posterior = arrays["posterior"]
        interior = None
        if posterior is not None:
            interior = np.asarray(model.is_track_interior_state_bins_)
            if interior.shape != (posterior.shape[1],):
                msg = "the posterior's state bins do not match the model's"
                raise RuntimeError(msg)
        row["invariants"], row["invariants_ok"] = scores.invariants(
            arrays["state_probabilities"], posterior, interior
        )
        saved = output / f"{stem}.npz"
        sampled = (
            np.zeros(0, dtype=np.intp)
            if posterior is None
            else scores.sampled_rows(*posterior.shape)
        )
        np.savez(
            output / f"{stem}.tmp.npz",
            state_probabilities=arrays["state_probabilities"],
            posterior_rows=(
                np.zeros((0, 0), dtype=np.float32)
                if posterior is None
                else posterior[sampled]
            ),
            posterior_row_index=sampled,
        )
        (output / f"{stem}.tmp.npz").replace(saved)
        row["saved_output"] = str(saved.resolve())
        del arrays, posterior

        if not em:
            _, row["predict_repeat_s"], _, _ = _timed(
                lambda: predict(model, decode_rows), host_peak, device
            )
        parts = []
        for fold in range(recordings.N_FOLDS):
            rows = scored_rows(fold)
            # A fold with no held-out bin in the window is neither fitted
            # nor scored.
            if rows.start == rows.stop:
                continue
            if fold > 0:
                del model
                gc.collect()
                model = build_model(case, recording)
                fitted = fit(model, fold)()
                del fitted
            parts.append(score(model, rows))
        row.update(_combine_scores(parts))


def _write_row(path: Path, row: dict[str, Any]) -> None:
    """Replace the row file at ``path`` in one step."""
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(row) + "\n")
    temporary.replace(path)


def run(
    case: cases.Case,
    repetition: int,
    output: Path,
    process_kind: str,
    *,
    commit: str | None = None,
    commit_date: str | None = None,
    ref_kind: str | None = None,
    ref_name: str | None = None,
    refusal: str | None = None,
) -> int:
    """Measure ``case`` once and write its row.

    Parameters
    ----------
    case : cases.Case
        The case to measure.
    repetition : int
        Repetition number, 0, 1, 2, ...
    output : Path
        Directory for the row and the saved arrays.
    process_kind : {"plain", "instrumented"}
        Headline numbers, or step times.
    commit, commit_date, ref_kind, ref_name : str or None, optional
        Identity of the measured package; see ``identity``. What the caller
        gives is stored before anything is imported, so it is in the row even
        when the package fails to import.
    refusal : str or None, optional
        Write an error row with this reason instead of measuring.

    Returns
    -------
    status : int
        0 when the case ran, 1 when it failed (its row says why).
    """
    row: dict[str, Any] = {
        "kind": "run",
        "case": case.name,
        "case_key": cases.case_key(case),
        "method_version": METHOD_VERSION,
        **dict.fromkeys(_IDENTITY),
        "run_started": dt.datetime.now(dt.timezone.utc).isoformat(),
        "repetition": repetition,
        "process_kind": process_kind,
        "exit_status": "error",
        # Replaced when the process ends normally; a killed process leaves it.
        "error": UNFINISHED,
        **dict.fromkeys(_MEASUREMENTS),
        "steps_combined": [],
    }
    row.update(known_identity(commit, commit_date, ref_kind, ref_name))
    output.mkdir(parents=True, exist_ok=True)
    stem = f"{process_kind}-r{repetition}"
    _write_row(output / f"{stem}.json", row)
    try:
        row.update(environment_identity())
        row.update(identity(commit, commit_date, ref_kind, ref_name))
        _write_row(output / f"{stem}.json", row)
        if refusal is not None:
            raise RuntimeError(refusal)
        measure(case, output, stem, process_kind == "instrumented", row)
        row.update(exit_status="ok", error=None)
    except Exception as error:  # the row records the failure
        traceback.print_exc()
        # The traceback's last line, first line only: messages can span lines.
        message = (str(error).splitlines() or [""])[0]
        row["error"] = f"{type(error).__name__}: {message}"
    finally:
        _write_row(output / f"{stem}.json", row)
        print(json.dumps({k: v for k, v in row.items() if k != "steps"}), flush=True)
    return 0 if row["exit_status"] == "ok" else 1


def _commit_date(text: str) -> str:
    """Return ``text`` if it is an ISO time with an offset, else refuse it.

    Readers order points by this time, so a value they cannot parse would
    break every comparison later. Newer git prints a UTC time with "Z",
    which ``fromisoformat`` reads only from Python 3.11.
    """
    try:
        offset = dt.datetime.fromisoformat(text.replace("Z", "+00:00")).utcoffset()
    except ValueError:
        offset = None
    if offset is None:
        msg = f"{text!r} is not a time with an offset, as git log -1 --format=%cI prints it"
        raise argparse.ArgumentTypeError(msg)
    return text


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run one case, or list the cases.

    Parameters
    ----------
    argv : list of str, optional
        Arguments; by default ``sys.argv[1:]``.

    Returns
    -------
    status : int
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--list", action="store_true", help="print the cases and exit")
    parser.add_argument("--case", help="case name (see --list)")
    parser.add_argument("--repetition", type=int, help="0, 1, 2, ...")
    parser.add_argument("--output", type=Path, help="directory for the row and arrays")
    parser.add_argument(
        "--instrumented",
        action="store_true",
        help="time each internal step instead of the headline numbers",
    )
    parser.add_argument(
        "--commit", help="full SHA of the measured package (default: ask git)"
    )
    parser.add_argument(
        "--commit-date",
        type=_commit_date,
        help="its committer time, as git log -1 --format=%%cI prints it "
        "(default: ask git)",
    )
    parser.add_argument(
        "--ref-kind",
        choices=("main", "branch"),
        help='"main" or "branch" (default: "main" when the ref name is main)',
    )
    parser.add_argument(
        "--ref-name",
        help='"main" or the branch name (default: the checkout\'s branch)',
    )
    args = parser.parse_args(argv)
    if args.list:
        for case in cases.CASES:
            note = "" if case.in_record else "  (not in the record)"
            print(f"{cases.case_key(case)}  {case.name}{note}")
        return 0
    if args.case is None or args.repetition is None or args.output is None:
        parser.error("--case, --repetition and --output are required")
    try:
        case = cases.find(args.case)
    except KeyError as error:
        parser.error(error.args[0])
    return run(
        case,
        args.repetition,
        args.output,
        "instrumented" if args.instrumented else "plain",
        commit=args.commit,
        commit_date=args.commit_date,
        ref_kind=args.ref_kind,
        ref_name=args.ref_name,
        refusal=configure_process(case),
    )


if __name__ == "__main__":
    raise SystemExit(main())
