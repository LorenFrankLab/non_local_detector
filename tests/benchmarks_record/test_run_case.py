import dataclasses
import gc
import json
import os
import re
import subprocess
import sys
import time
import types
import weakref
from pathlib import Path

import jax
import numpy as np
import pytest
from record import cases, recordings, rules, run_case, scores, stages

import non_local_detector
from tests.conftest import FLOAT64_ROUNDING, approx

RUN_CASE = Path(run_case.__file__)
SIMULATED = [case.name for case in cases.CASES if not case.in_record]
# git log --format=%cI: an offset, or "Z" for UTC in newer git.
COMMIT_DATE = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(Z|[+-]\d\d:\d\d)"
# Compile times are parsed from JAX's log, which prints them to 9 decimals.
COMPILE_LOG_RESOLUTION_SECONDS = 1e-9
# np.allclose's defaults: EM moves the transitions by about 5e-3, far past this.
EM_EFFECT_FLOOR = {"rtol": 1e-5, "atol": 1e-8}
# Transitions fitted by float32 EM with and without a fold's spikes: 3.9e-7
# relative on CI's x86 runner, ratio 0.39 under FLOAT32_RELATIVE.
HELD_OUT_FOLD_RTOL = {"rtol": 1e-5, "atol": 0.0}
# The branched track separates graph and straight-line distances by more than this.
TRACK_GEOMETRY_GAP_CM = 10.0

IDENTITY = {
    "kind": str,
    "case": str,
    "case_key": str,
    "method_version": int,
    "commit": str,
    "commit_date": str,
    "ref_kind": str,
    "ref_name": str,
    "host": str,
    "device_kind": str,
    "jax": str,
    "numpy": str,
    "python": str,
    "x64": bool,
    "xla_flags": str,
    "run_started": str,
}
NONE = type(None)
RUN = {
    "repetition": int,
    "process_kind": str,
    "exit_status": str,
    "error": (str, NONE),
    "runner_sha256": str,
    "recording_sha256": str,
    "package_path": str,
    "fit_first_s": float,
    "predict_first_s": float,
    "predict_repeat_s": float,
    "em_first_s": (float, NONE),
    "fit_host_peak_bytes": int,
    "em_host_peak_bytes": (int, NONE),
    "predict_host_peak_bytes": int,
    "fit_device_peak_bytes": (int, NONE),
    "em_device_peak_bytes": (int, NONE),
    "predict_device_peak_bytes": (int, NONE),
    "heldout_log_likelihood_per_s": float,
    "position_error_cm": float,
    "position_error_excluded_bins": int,
    "nonlocal_probability_share": (float, NONE),
    "invariants": dict,
    "invariants_ok": bool,
    "saved_output": str,
    "steps": (list, NONE),
    "steps_combined": list,
}
# Null in an instrumented row: its purpose is the steps.
MEASURED = {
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
}


def _environment(**extra):
    environment = {
        key: value
        for key, value in os.environ.items()
        if key != "JAX_COMPILATION_CACHE_DIR"
    }
    environment.update(JAX_PLATFORMS="cpu", **extra)
    return environment


def _run(case, output, *options, environment=None):
    return subprocess.run(
        [
            sys.executable,
            str(RUN_CASE),
            "--case",
            case,
            "--repetition",
            "0",
            "--output",
            str(output),
            *options,
        ],
        capture_output=True,
        text=True,
        timeout=600,
        env=environment or _environment(),
        check=False,
    )


def _row(output, process_kind):
    lines = (output / f"{process_kind}-r0.json").read_text().splitlines()
    assert len(lines) == 1
    return json.loads(lines[0])


@pytest.fixture(scope="module", params=SIMULATED)
def simulated_rows(request, tmp_path_factory):
    """Plain and instrumented rows of one simulated case, each its own process."""
    output = tmp_path_factory.mktemp(request.param.replace("/", "-"))
    explicit = [
        "--commit",
        "0" * 40,
        "--commit-date",
        "2026-12-14T16:02:11-08:00",
        "--ref-kind",
        "main",
        "--ref-name",
        "main",
    ]
    plain = _run(request.param, output, *explicit)
    instrumented = _run(request.param, output, "--instrumented")
    for process in (plain, instrumented):
        assert process.returncode == 0, process.stdout[-3000:] + process.stderr[-3000:]
    return request.param, _row(output, "plain"), _row(output, "instrumented")


def _check_types(row, expected):
    for field, kind in expected.items():
        assert field in row, field
        assert isinstance(row[field], kind), (field, row[field])
        assert not (kind in (int, float) and isinstance(row[field], bool)), field


def test_plain_row_has_every_field(simulated_rows):
    name, plain, _ = simulated_rows
    _check_types(plain, {**IDENTITY, **RUN})
    assert plain["case"] == name
    assert plain["case_key"] == cases.case_key(cases.find(name))
    assert plain["kind"] == "run"
    assert plain["process_kind"] == "plain"
    assert plain["exit_status"] == "ok"
    assert plain["error"] is None
    assert plain["device_kind"] == "cpu"
    assert plain["fit_device_peak_bytes"] is None
    assert plain["em_first_s"] is None
    assert plain["em_host_peak_bytes"] is None
    assert plain["em_device_peak_bytes"] is None
    assert plain["steps"] is None
    assert plain["steps_combined"] == []
    assert plain["invariants_ok"] is True
    assert set(plain["invariants"]) == {
        "rows_sum_to_one_max_deviation",
        "state_probabilities_in_range",
        "nan_outside_off_track",
        "inf_count",
    }
    assert np.isfinite(plain["position_error_cm"])
    assert plain["position_error_excluded_bins"] == 0
    assert 0.0 <= plain["nonlocal_probability_share"] <= 1.0
    assert plain["predict_first_s"] > 0
    assert plain["fit_host_peak_bytes"] > 0


def test_caller_supplied_identity_is_used(simulated_rows):
    _, plain, instrumented = simulated_rows
    assert plain["commit"] == "0" * 40
    assert plain["commit_date"] == "2026-12-14T16:02:11-08:00"
    assert (plain["ref_kind"], plain["ref_name"]) == ("main", "main")
    # Without them the runner asks git about the imported package.
    assert re.fullmatch(r"[0-9a-f]{40}", instrumented["commit"])
    assert re.fullmatch(COMMIT_DATE, instrumented["commit_date"])
    assert instrumented["ref_kind"] in {"main", "branch"}


def test_saved_arrays(simulated_rows):
    _, plain, _ = simulated_rows
    with np.load(plain["saved_output"]) as saved:
        assert set(saved.files) == {
            "state_probabilities",
            "posterior_rows",
            "posterior_row_index",
        }
        n_time, n_states = saved["state_probabilities"].shape
        assert n_states == 4
        np.testing.assert_array_equal(saved["posterior_row_index"], np.arange(n_time))
        assert saved["posterior_rows"].shape[0] == n_time


def test_instrumented_row_has_steps_and_no_measurements(simulated_rows):
    _, plain, instrumented = simulated_rows
    _check_types(
        instrumented,
        {**IDENTITY, **{k: v for k, v in RUN.items() if k not in MEASURED}},
    )
    assert instrumented["process_kind"] == "instrumented"
    assert instrumented["exit_status"] == "ok"
    assert all(instrumented[field] is None for field in MEASURED)
    assert instrumented["steps_combined"] == []
    steps = {step["name"]: step for step in instrumented["steps"]}
    for step in instrumented["steps"]:
        assert set(step) == {"name", "seconds", "compile_seconds", "compile_count"}
        assert (
            0.0
            <= step["compile_seconds"]
            <= step["seconds"] + COMPILE_LOG_RESOLUTION_SECONDS
        )
    assert {
        "fit",
        "fit/encoding_fit",
        "predict",
        "predict/decode/filter_smoother/likelihood",
        "predict/decode/filter_smoother/filter",
        "predict/decode/filter_smoother/smoother",
    } <= set(steps)
    # The first calls compile.
    assert steps["predict"]["compile_count"] > 0
    assert plain["recording_sha256"] == instrumented["recording_sha256"]


def test_a_failing_case_still_writes_a_row(tmp_path):
    case = cases.Case(
        name="simulated/failing",
        model_class="NonLocalSortedSpikesDetector",
        algorithm="no_such_algorithm",
        recording="simulated_sorted",
        recording_path=None,
        device="cpu",
        in_record=False,
    )
    status = run_case.run(case, 0, tmp_path, "plain")
    assert status != 0
    row = _row(tmp_path, "plain")
    assert row["exit_status"] == "error"
    assert "no_such_algorithm" in row["error"]
    assert "\n" not in row["error"]
    assert row["case_key"] == cases.case_key(case)
    assert row["fit_first_s"] is None
    assert row["steps_combined"] == []
    _check_types(row, IDENTITY)


def test_a_killed_process_leaves_an_error_row(tmp_path):
    process = subprocess.Popen(
        [
            sys.executable,
            str(RUN_CASE),
            "--case",
            SIMULATED[0],
            "--repetition",
            "0",
            "--output",
            str(tmp_path),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=_environment(),
    )
    row_path = tmp_path / "plain-r0.json"
    deadline = time.monotonic() + 120
    while not row_path.exists() and process.poll() is None:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    process.kill()
    process.wait()
    row = _row(tmp_path, "plain")
    assert row["exit_status"] == "error"
    assert row["error"] == run_case.UNFINISHED
    assert row["case"] == SIMULATED[0]
    assert row["fit_first_s"] is None


@pytest.mark.parametrize("x64", [True, False])
def test_the_case_sets_the_precision_whatever_the_caller_set(x64):
    # A fresh interpreter: JAX reads the setting once, when it starts.
    script = (
        "import dataclasses, sys\n"
        f"sys.path.insert(0, {str(RUN_CASE.parents[1])!r})\n"
        "import numpy as np\n"
        "from record import cases, run_case\n"
        "case = dataclasses.replace(cases.find('simulated/sorted_spikes_kde'),"
        f" x64={x64})\n"
        "assert run_case.configure_process(case) is None\n"
        "import jax\n"
        "print(jax.dtypes.canonicalize_dtype(np.float64))\n"
    )
    env = {**os.environ, "JAX_ENABLE_X64": "0" if x64 else "1", "JAX_PLATFORMS": "cpu"}
    env.pop("JAX_COMPILATION_CACHE_DIR", None)
    out = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert out == ("float64" if x64 else "float32")


def test_a_persistent_compile_cache_is_refused(tmp_path):
    process = _run(
        SIMULATED[0],
        tmp_path,
        environment=_environment(JAX_COMPILATION_CACHE_DIR=str(tmp_path / "cache")),
    )
    assert process.returncode != 0
    row = _row(tmp_path, "plain")
    assert row["exit_status"] == "error"
    assert "JAX_COMPILATION_CACHE_DIR" in row["error"]
    assert row["fit_first_s"] is None


def test_a_package_that_fails_to_import_keeps_the_callers_identity(tmp_path):
    broken = tmp_path / "tree"
    (broken / "non_local_detector").mkdir(parents=True)
    (broken / "non_local_detector" / "__init__.py").write_text(
        "raise ImportError('broken tree')\n"
    )
    pythonpath = os.pathsep.join(
        filter(None, [str(broken), os.environ.get("PYTHONPATH")])
    )
    process = _run(
        SIMULATED[0],
        tmp_path / "out",
        "--commit",
        "1" * 40,
        "--commit-date",
        "2026-12-14T16:02:11-08:00",
        "--ref-kind",
        "main",
        "--ref-name",
        "main",
        environment=_environment(PYTHONPATH=pythonpath),
    )
    assert process.returncode != 0
    row = _row(tmp_path / "out", "plain")
    assert row["error"] == "ImportError: broken tree"
    assert (row["commit"], row["commit_date"]) == (
        "1" * 40,
        "2026-12-14T16:02:11-08:00",
    )
    assert (row["ref_kind"], row["ref_name"]) == ("main", "main")
    # The environment needs only JAX, so it is known too.
    assert row["host"]
    assert row["jax"]
    assert row["device_kind"] == "cpu"
    assert row["package_path"] is None


@pytest.mark.parametrize("date", ["2026-12-14", "yesterday", "2026-12-14T16:02:11"])
def test_a_commit_date_without_time_and_offset_is_refused(tmp_path, capsys, date):
    with pytest.raises(SystemExit) as stopped:
        run_case.main(
            [
                "--case",
                SIMULATED[0],
                "--repetition",
                "0",
                "--output",
                str(tmp_path),
                "--commit-date",
                date,
            ]
        )
    assert stopped.value.code == 2
    assert "--format=%cI" in capsys.readouterr().err
    assert not any(tmp_path.iterdir())


def _utc_commit_date(repository):
    """The committer date git prints for a commit made in UTC."""
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    utc = {"GIT_COMMITTER_DATE": "2026-12-15T19:50:56+0000", "TZ": "UTC"}
    subprocess.run(
        [
            "git",
            "-C",
            str(repository),
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.com",
            "commit",
            "-q",
            "--allow-empty",
            "-m",
            "utc",
        ],
        env={**os.environ, **utc, "GIT_AUTHOR_DATE": utc["GIT_COMMITTER_DATE"]},
        check=True,
    )
    return subprocess.run(
        ["git", "-C", str(repository), "log", "-1", "--format=%cI"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_the_date_git_prints_for_a_utc_commit_is_accepted_and_ordered(tmp_path):
    date = _utc_commit_date(tmp_path / "repository")
    assert re.fullmatch(COMMIT_DATE, date)
    assert run_case._commit_date(date) == date
    # 19:50:56 UTC is after 14:00 at -05:00 (19:00 UTC), before 15:00 at -05:00.
    points = rules.build_points(
        [
            {**row, "ref_kind": "main", "ref_name": "main", "run_started": "x"}
            for row in (
                {"commit": "b", "commit_date": date},
                {"commit": "a", "commit_date": "2026-12-15T14:00:00-05:00"},
                {"commit": "c", "commit_date": "2026-12-15T15:00:00-05:00"},
            )
        ]
    )
    assert [point.commit for point in points] == ["a", "b", "c"]


@pytest.mark.parametrize(
    "date",
    ["2026-12-15T19:50:56Z", "2026-12-15T19:50:56+00:00", "2026-12-14T16:02:11-08:00"],
)
def test_a_commit_date_with_an_offset_or_z_is_accepted(date):
    assert run_case._commit_date(date) == date


def test_list_prints_every_case_with_its_key(capsys):
    assert run_case.main(["--list"]) == 0
    out = capsys.readouterr().out
    for case in cases.CASES:
        assert re.search(
            rf"^{cases.case_key(case)}\s+{re.escape(case.name)}\b", out, re.MULTILINE
        )


@pytest.mark.slow
# The runner measures the package as a user runs it; warnings are the
# package's to report (EM convergence, missing noise covariances, ...).
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "case", [case for case in cases.CASES if case.in_record], ids=lambda c: c.name
)
def test_every_record_case_runs_on_simulated_data(case, tmp_path):
    simulated = dataclasses.replace(
        case,
        recording=(
            "simulated_sorted"
            if "Sorted" in case.model_class
            else "simulated_clusterless"
        ),
        recording_path=None,
        device="cpu",
        cpu_cores=None,
    )
    for process_kind in run_case.PROCESS_KINDS:
        status = run_case.run(simulated, 0, tmp_path, process_kind)
        row = _row(tmp_path, process_kind)
        assert status == 0, row["error"]
        assert row["steps_combined"] == []
        if process_kind == "plain":
            assert row["invariants_ok"] is True
            assert row["heldout_log_likelihood_per_s"] is not None
            # Null: the output has no posterior to score, by design.
            no_posterior = case.inference == "checkpointed_compact"
            assert (row["position_error_cm"] is None) == no_posterior
            assert (row["position_error_excluded_bins"] is None) == no_posterior
            em = case.em_iterations is not None
            # An EM case's first call is estimate_parameters: no fit before it.
            for phase in ("first_s", "host_peak_bytes"):
                assert (row[f"fit_{phase}"] is None) == em, phase
                assert (row[f"em_{phase}"] is None) == (not em), phase
            # EM compiled the decode's programs: its one decode is the repeat.
            assert (row["predict_first_s"] is None) == em
            assert row["predict_repeat_s"] > 0
            # The case runs on JAX's default backend, in this process, and the
            # runner reads its peaks as below: null on CPU and on an
            # accelerator whose allocator keeps no statistics (e.g.
            # XLA_PYTHON_CLIENT_ALLOCATOR=platform); otherwise the process's
            # peak bytes so far, so the decode's is at least the fit's or EM's.
            timed, untimed = ("em", "fit") if em else ("fit", "em")
            assert row[f"{untimed}_device_peak_bytes"] is None
            peaks = [
                row[f"{timed}_device_peak_bytes"],
                row["predict_device_peak_bytes"],
            ]
            reports_peaks = (
                jax.default_backend() != "cpu"
                and stages.DevicePeak(jax).stats()[1] is not None
            )
            if not reports_peaks:
                assert peaks == [None, None]
            else:
                assert all(isinstance(peak, int) and peak > 0 for peak in peaks), peaks
                assert peaks[1] >= peaks[0]
        elif case.em_iterations is not None:
            names = {step["name"] for step in row["steps"]}
            assert "estimate_parameters/fit" in names
            assert "fit" not in names
            # EM at its defaults does not refit the encoding model.
            assert not any("encoding_m_step" in name for name in names)


@pytest.mark.filterwarnings("ignore")
def test_the_em_result_is_released_before_predict(tmp_path, monkeypatch):
    """Otherwise it would count in ``predict_host_peak_bytes``."""
    case = dataclasses.replace(
        cases.find("em/sorted_spikes_kde"),
        recording="simulated_sorted",
        recording_path=None,
        device="cpu",
        cpu_cores=None,
    )
    results = []
    timed = run_case._timed

    def keep_a_reference(call, host_peak, device):
        out = timed(call, host_peak, device)
        results.append(weakref.ref(out[0]))
        return out

    alive_at_predict = []
    predict = non_local_detector.NonLocalSortedSpikesDetector.predict

    def checked_predict(self, *args, **kwargs):
        gc.collect()
        alive_at_predict.append(results[0]() is not None)
        return predict(self, *args, **kwargs)

    monkeypatch.setattr(run_case, "_timed", keep_a_reference)
    monkeypatch.setattr(
        non_local_detector.NonLocalSortedSpikesDetector, "predict", checked_predict
    )
    run_case.measure(case, tmp_path, "plain-r0", False, {})
    assert alive_at_predict
    assert not any(alive_at_predict)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "name", ["simulated/sorted_spikes_kde", "em/sorted_spikes_kde"]
)
def test_an_em_case_has_no_first_decode_and_times_one_repeat(
    name, tmp_path, monkeypatch
):
    """EM decodes the same bins first, so the decode after it is a repeat."""
    case = dataclasses.replace(
        cases.find(name),
        recording="simulated_sorted",
        recording_path=None,
        device="cpu",
        cpu_cores=None,
    )
    em = case.em_iterations is not None
    timed_calls = []
    timed = run_case._timed

    def counted(call, host_peak, device):
        timed_calls.append(call)
        return timed(call, host_peak, device)

    monkeypatch.setattr(run_case, "_timed", counted)
    row = {}
    run_case.measure(case, tmp_path, "plain-r0", False, row)
    assert (row.get("predict_first_s") is None) == em
    assert row["predict_repeat_s"] > 0
    assert row["predict_host_peak_bytes"] > 0
    # Fit (or EM), the first decode, and a repeat only where the first is timed.
    assert len(timed_calls) == (2 if em else 3)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", ["em/sorted_spikes_kde", "em/clusterless_kde"])
def test_em_learns_nothing_from_the_held_out_fold(name, tmp_path, monkeypatch):
    """Each fold's EM gives the same model whatever its held-out spikes are."""
    sorted_spikes = "sorted" in name
    case = dataclasses.replace(
        cases.find(name),
        recording="simulated_sorted" if sorted_spikes else "simulated_clusterless",
        recording_path=None,
        device="cpu",
        cpu_cores=None,
    )
    detector = getattr(non_local_detector, case.model_class)
    estimate = detector.estimate_parameters
    fitted = []

    def recorded_estimate(self, *args, **kwargs):
        result = estimate(self, *args, **kwargs)
        fitted.append((kwargs, np.asarray(self.discrete_state_transitions_)))
        return result

    monkeypatch.setattr(detector, "estimate_parameters", recorded_estimate)
    run_case.measure(case, tmp_path, "plain-r0", False, {})
    monkeypatch.undo()

    recording = recordings.load(case.recording, None)
    edges = recordings.time_edges(recording.position_time)
    assert len(fitted) == recordings.N_FOLDS
    for fold in (0, 2):
        kwargs, transitions = fitted[fold]
        rows = recordings.heldout_rows(len(edges) - 1, fold)
        kept = [
            (times < edges[rows.start]) | (times >= edges[rows.stop])
            for times in kwargs["spike_times"]
        ]
        assert not all(keep.all() for keep in kept)
        without = {
            **kwargs,
            **{
                key: [v[keep] for v, keep in zip(kwargs[key], kept, strict=True)]
                for key in ("spike_times", "spike_waveform_features")
                if key in kwargs
            },
        }
        model = run_case.build_model(case, recording)
        model.estimate_parameters(**without)
        # Fewer spikes round float32 sums differently (about 3e-7 relative); EM
        # that saw the fold's spikes moves the transitions by about 5e-3.
        np.testing.assert_allclose(
            model.discrete_state_transitions_, transitions, **HELD_OUT_FOLD_RTOL
        )
        # EM did learn: the transitions are not the ones a plain fit leaves.
        plain = run_case.build_model(case, recording)
        plain.fit(**recordings.fit_inputs(recording, edges, rows))
        assert not np.allclose(
            plain.discrete_state_transitions_, transitions, **EM_EFFECT_FLOOR
        )


def _measure_recording_calls(monkeypatch, tmp_path, decode_rows=None):
    """Run ``measure`` on a simulated case, recording each fit's mask and decode.

    Returns the decode grid, the training masks in fit order, and for every
    decode the mask of the model that made it and the decoded time edges.
    """
    case = dataclasses.replace(
        cases.find("simulated/sorted_spikes_kde"), decode_rows=decode_rows
    )
    detector = non_local_detector.NonLocalSortedSpikesDetector
    fit, predict = detector.fit, detector.predict
    masks, decodes = [], []

    def recorded_fit(self, *args, **kwargs):
        self.recorded_mask = np.asarray(kwargs["is_training"])
        masks.append(self.recorded_mask)
        return fit(self, *args, **kwargs)

    def recorded_predict(self, *args, **kwargs):
        decodes.append((self.recorded_mask, np.asarray(kwargs["time_edges"])))
        return predict(self, *args, **kwargs)

    monkeypatch.setattr(detector, "fit", recorded_fit)
    monkeypatch.setattr(detector, "predict", recorded_predict)
    run_case.measure(case, tmp_path, "plain-r0", False, {})
    recording = recordings.load(case.recording, None)
    return recording, recordings.time_edges(recording.position_time), masks, decodes


def _scoring_decodes(edges, decodes, window):
    """The decodes after the two timed ones, as (fold mask, rows)."""
    out = []
    for mask, decoded in decodes[2:]:
        start = int(np.flatnonzero(edges == decoded[0])[0])
        out.append((mask, slice(start, start + len(decoded) - 1)))
    # The two timed decodes cover the case's window.
    for _, decoded in decodes[:2]:
        np.testing.assert_array_equal(decoded, edges[window.start : window.stop + 1])
    return out


@pytest.mark.filterwarnings("ignore")
def test_each_fold_is_scored_by_the_model_fitted_without_it(tmp_path, monkeypatch):
    recording, edges, masks, decodes = _measure_recording_calls(monkeypatch, tmp_path)
    n_bins = len(edges) - 1
    scored = _scoring_decodes(edges, decodes, slice(0, n_bins))
    assert len(masks) == recordings.N_FOLDS
    assert [rows for _, rows in scored] == [
        recordings.heldout_rows(n_bins, fold) for fold in range(recordings.N_FOLDS)
    ]
    for fold, (mask, rows) in enumerate(scored):
        # The model that decodes a fifth is the one fitted for that fold.
        assert mask is masks[fold]
        expected = recordings.fit_inputs(recording, edges, rows)["is_training"]
        np.testing.assert_array_equal(mask, expected)


@pytest.mark.filterwarnings("ignore")
def test_a_shorter_window_scores_only_its_held_out_bins(tmp_path, monkeypatch):
    simulated = recordings.load("simulated_sorted", None)
    n_bins = len(recordings.time_edges(simulated.position_time)) - 1
    window = slice(0, int(0.3 * n_bins))
    _, edges, masks, decodes = _measure_recording_calls(
        monkeypatch, tmp_path, decode_rows=window.stop
    )
    scored = _scoring_decodes(edges, decodes, window)
    # Folds 0 and 1 reach into the window; the others are neither fitted
    # nor scored.
    assert len(masks) == 2
    second = recordings.heldout_rows(n_bins, 1)
    assert [rows for _, rows in scored] == [
        recordings.heldout_rows(n_bins, 0),
        slice(second.start, window.stop),
    ]
    held_out = np.zeros(n_bins, dtype=int)
    for _, rows in scored:
        held_out[rows] += 1
    np.testing.assert_array_equal(held_out[window], 1)
    assert not held_out[window.stop :].any()


def test_undefined_scores_are_nan_and_excluded_bins_counted():
    """A posterior with no non-local probability: computed but undefined."""
    recording = recordings.load("simulated_sorted", None)
    environment = non_local_detector.Environment(
        **recordings.environment_kwargs(recording, "track", None)
    ).fit_place_grid()
    edges = recordings.time_edges(recording.position_time)
    heldout = recordings.heldout_rows(len(edges) - 1, 0)
    window_edges = edges[heldout.start : heldout.stop + 1]
    n_bins, grid = len(window_edges) - 1, environment.place_bin_centers_
    n_grid = len(grid)
    posterior = np.zeros((n_bins, 1 + 2 * n_grid))
    posterior[:, 0] = 1.0  # every bin's probability in the Local state
    state_probabilities = np.zeros((n_bins, 4))
    state_probabilities[:, 0] = 1.0
    arrays = {
        "state_names": ["Local", "No-Spike", *scores.NON_LOCAL_STATES],
        "state_probabilities": state_probabilities,
        "marginal_log_likelihood": -1.0,
        "posterior": posterior,
        "bin_states": np.array(
            [
                "Local",
                *[scores.NON_LOCAL_STATES[0]] * n_grid,
                *[scores.NON_LOCAL_STATES[1]] * n_grid,
            ]
        ),
        "bin_positions": np.concatenate(
            [np.full((1, grid.shape[1]), np.nan), grid, grid]
        ),
    }
    model = types.SimpleNamespace(environments_=[environment])
    fields = run_case._combine_scores(
        [run_case._window_scores(arrays, model, recording, window_edges)]
    )
    _, speed = recordings.animal_at_bins(recording, window_edges)
    assert np.isnan(fields["position_error_cm"])
    assert fields["position_error_excluded_bins"] == int(
        np.count_nonzero(speed > recordings.SPEED_THRESHOLD)
    )
    assert fields["nonlocal_probability_share"] == 0.0
    # Written as JSON NaN, read back as a float NaN.
    assert np.isnan(json.loads(json.dumps(fields))["position_error_cm"])


def test_position_error_on_a_branched_track_is_along_the_track():
    """On a side arm, linear difference and track distance disagree."""
    recording = recordings.load("simulated_sorted", None)
    length = float(np.nanmax(recording.position[:, 0]))
    graph = recordings._track_graph(
        np.array([[0.0, 0.0], [length / 2, 0.0], [length, 0.0], [length / 2, 100.0]]),
        np.array([[0, 1], [1, 2], [1, 3]]),
    )
    environment = non_local_detector.Environment(
        track_graph=graph,
        edge_order=[(0, 1), (1, 2), (1, 3)],
        edge_spacing=0.0,
        place_bin_size=2.0,
    ).fit_place_grid()
    edges = recordings.time_edges(recording.position_time)
    heldout = recordings.heldout_rows(len(edges) - 1, 0)
    window_edges = edges[heldout.start : heldout.stop + 1]
    n_bins, grid = len(window_edges) - 1, environment.place_bin_centers_
    n_grid = len(grid)
    far = int(np.argmax(grid[:, 0]))  # the end of the side arm
    posterior = np.zeros((n_bins, 1 + 2 * n_grid))
    posterior[:, 1 + far] = 1.0  # every bin's peak there, in Non-Local Continuous
    arrays = {
        "state_names": ["Local", *scores.NON_LOCAL_STATES],
        "state_probabilities": np.tile([0.0, 1.0, 0.0], (n_bins, 1)),
        "marginal_log_likelihood": -1.0,
        "posterior": posterior,
        "bin_states": np.array(
            [
                "Local",
                *[scores.NON_LOCAL_STATES[0]] * n_grid,
                *[scores.NON_LOCAL_STATES[1]] * n_grid,
            ]
        ),
        "bin_positions": np.concatenate([np.full((1, 1), np.nan), grid, grid]),
    }
    model = types.SimpleNamespace(environments_=[environment])
    fields = run_case._combine_scores(
        [run_case._window_scores(arrays, model, recording, window_edges)]
    )

    animal, speed = recordings.animal_at_bins(recording, window_edges)
    scored = (speed > recordings.SPEED_THRESHOLD) & np.all(np.isfinite(animal), axis=1)
    linear = environment.decoding_position(animal[scored])
    peak = np.repeat(grid[far][None], len(linear), axis=0)
    along = np.median(environment.get_manifold_distances(peak, linear))
    linear_difference = np.median(np.abs(peak - linear))
    assert fields["position_error_cm"] == approx(along, FLOAT64_ROUNDING)
    assert abs(along - linear_difference) > TRACK_GEOMETRY_GAP_CM


def test_position_error_off_a_track_is_euclidean():
    environment = non_local_detector.Environment(place_bin_size=2.0)
    assert run_case.position_distance(environment) is scores.euclidean_distance


def test_caller_supplied_identity_needs_no_git(monkeypatch):
    """A ``git archive`` tree has no git metadata: the caller's values are used."""

    def no_git(*arguments):
        msg = f"git called: {arguments}"
        raise AssertionError(msg)

    monkeypatch.setattr(run_case, "_git", no_git)
    fields = run_case.identity(
        "0" * 40, "2026-12-14T16:02:11-08:00", "branch", "feature/x"
    )
    assert (fields["commit"], fields["commit_date"]) == (
        "0" * 40,
        "2026-12-14T16:02:11-08:00",
    )
    assert (fields["ref_kind"], fields["ref_name"]) == ("branch", "feature/x")
    # The caller's kind wins over the one a name would suggest.
    assert run_case.identity("0" * 40, "x", "branch", "main")["ref_kind"] == "branch"


@pytest.mark.parametrize("place_bin_size", [None, 5.0])
def test_the_model_uses_the_cases_place_bin_size(place_bin_size):
    recording = recordings.load("simulated_sorted", None)
    case = dataclasses.replace(
        cases.find("simulated/sorted_spikes_kde"), place_bin_size=place_bin_size
    )
    model = run_case.build_model(case, recording)
    expected = recording.place_bin_size if place_bin_size is None else 5.0
    assert model.environments[0].place_bin_size == expected
