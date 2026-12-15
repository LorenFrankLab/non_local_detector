"""Hand-written rows built from the row contract."""

from __future__ import annotations

from typing import Any

MIB = 2**20

DEFAULTS: dict[str, Any] = {
    "kind": "run",
    "case": "spine/clusterless_kde",
    "case_key": "aaaaaaaaaaaa",
    "method_version": 1,
    "commit_date": "2026-01-01T00:00:00+00:00",
    "ref_kind": "main",
    "ref_name": "main",
    "host": "breeze",
    "device_kind": "NVIDIA A100",
    "jax": "0.9.0",
    "numpy": "2.4.1",
    "python": "3.12.1",
    "x64": False,
    "xla_flags": "",
    "repetition": 0,
    "process_kind": "plain",
    "exit_status": "ok",
    "error": None,
    "fit_first_s": 10.0,
    "predict_first_s": 20.0,
    "predict_repeat_s": 5.0,
    "em_first_s": None,
    "fit_host_peak_bytes": 2000 * MIB,
    "predict_host_peak_bytes": 3000 * MIB,
    "em_host_peak_bytes": None,
    "em_device_peak_bytes": None,
    "fit_device_peak_bytes": 4000 * MIB,
    "predict_device_peak_bytes": 6000 * MIB,
    "heldout_log_likelihood_per_s": -50.0,
    "position_error_cm": 12.0,
    "nonlocal_probability_share": 0.1,
    "invariants_ok": True,
    "steps": None,
    "steps_combined": [],
}


def make_row(
    commit: str, run_started: str = "2026-01-01T00:00:00", **fields: Any
) -> dict[str, Any]:
    """One run row with plausible defaults; ``fields`` override them."""
    row = dict(DEFAULTS)
    row["commit"] = commit
    row["run_started"] = run_started
    row.update(fields)
    return row


def make_reps(
    commit: str, values: dict[str, list[float]], **fields: Any
) -> list[dict[str, Any]]:
    """Plain repetitions; ``values`` maps a measurement to one value per repetition."""
    n = max(len(v) for v in values.values())
    rows = []
    for i in range(n):
        per_rep = {k: v[i] for k, v in values.items()}
        rows.append(
            make_row(
                commit,
                run_started=f"2026-01-01T00:0{i}:00",
                repetition=i,
                **{**fields, **per_rep},
            )
        )
    return rows


def make_steps(
    commit: str, steps: list[tuple[str, float, float]], **fields: Any
) -> dict[str, Any]:
    """An instrumented row with ``(name, seconds, compile_seconds)`` steps."""
    return make_row(
        commit,
        process_kind="instrumented",
        repetition=3,
        fit_first_s=None,
        predict_first_s=None,
        predict_repeat_s=None,
        fit_host_peak_bytes=None,
        em_host_peak_bytes=None,
        em_device_peak_bytes=None,
        predict_host_peak_bytes=None,
        fit_device_peak_bytes=None,
        predict_device_peak_bytes=None,
        heldout_log_likelihood_per_s=None,
        position_error_cm=None,
        nonlocal_probability_share=None,
        invariants_ok=None,
        steps=[
            {"name": n, "seconds": s, "compile_seconds": c, "compile_count": 1}
            for n, s, c in steps
        ],
        **fields,
    )


def make_movement(
    commit: str,
    against_commit: str,
    against_role: str,
    state: float,
    posterior: float,
    floor_state: float = 0.0,
    floor_posterior: float = 0.0,
    **fields: Any,
) -> dict[str, Any]:
    """A movement row."""
    row = make_row(commit, kind="movement", **fields)
    for key in list(row):
        if key in {
            "repetition",
            "process_kind",
            "exit_status",
            "error",
            "fit_first_s",
            "predict_first_s",
            "predict_repeat_s",
            "em_first_s",
            "fit_host_peak_bytes",
            "predict_host_peak_bytes",
            "fit_device_peak_bytes",
            "predict_device_peak_bytes",
            "heldout_log_likelihood_per_s",
            "position_error_cm",
            "nonlocal_probability_share",
            "invariants_ok",
            "steps",
            "steps_combined",
        }:
            del row[key]
    row.update(
        against_commit=against_commit,
        against_role=against_role,
        state_probability_max_abs=state,
        posterior_max_abs=posterior,
        floor_state_probability_max_abs=floor_state,
        floor_posterior_max_abs=floor_posterior,
    )
    return row
