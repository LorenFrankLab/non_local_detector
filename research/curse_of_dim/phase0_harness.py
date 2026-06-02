"""Phase-0 diagnostics harness for the clusterless-curse mechanism plan.

See ``docs/research/clusterless_curse_mechanism_plan.md`` (Phase 0). This module
holds the diagnostics and honest-model-selection machinery the later phases reuse.
Most leading indicators (ESS, mark-NN distance, posterior entropy, degenerate-bin
fraction) already exist in ``shank_mark_sweep.py`` and are reused from there; this
module adds the one the plan defines precisely and the existing code lacks: the
bin-width-invariant true-position log-DENSITY proper score.
"""

from __future__ import annotations

import numpy as np

# Floor for the interpolated density before taking a log, so a degenerate
# (all-zero) posterior row yields a large finite penalty instead of -inf/nan.
_DENSITY_FLOOR = 1e-300


def true_position_log_density(
    bins: np.ndarray,
    posterior: np.ndarray,
    true_position: np.ndarray,
    *,
    eps: float = _DENSITY_FLOOR,
) -> float:
    """Mean per-time-bin log posterior *density* at the true position.

    Unlike the raw posterior mass at the nearest bin (which is bin-width
    dependent and not comparable across discretizations), this converts the
    per-bin probability mass to a density (mass / bin width) and evaluates it at
    the true position by linear interpolation between bin centers, so the score
    is comparable across bin widths and across estimators (KDE/GMM). This is the
    proper-score leading indicator specified in the mechanism plan's Phase 0.

    Parameters
    ----------
    bins : np.ndarray, shape (n_bins,)
        Sorted place-bin centers with (approximately) uniform spacing.
    posterior : np.ndarray, shape (n_time, n_bins)
        Posterior probability mass per bin (each row a normalized acausal
        posterior; rows that summed to zero are treated as degenerate and
        floored, not special-cased).
    true_position : np.ndarray, shape (n_time,)
        True position at each decode time bin.
    eps : float, optional
        Density floor before the log (default ``1e-300``).

    Returns
    -------
    float
        Mean over time bins of ``log(density_at_true_position)``.
    """
    bins = np.asarray(bins, dtype=float)
    posterior = np.asarray(posterior, dtype=float)
    true_position = np.asarray(true_position, dtype=float)

    # density = mass / bin_width is only well-defined with a single bin width, so
    # the bin-width-invariance claim requires (approximately) uniform place bins.
    # The track_linearization grids used here are uniform; guard against a caller
    # passing a non-uniform grid, which would silently corrupt the score.
    spacing = np.diff(bins)
    bin_width = float(np.median(spacing))
    if bin_width <= 0 or np.ptp(spacing) / bin_width > 0.05:
        raise ValueError(
            "true_position_log_density requires approximately-uniform bins; got "
            f"spacing range {float(np.ptp(spacing)):.4g} vs median width {bin_width:.4g}"
        )
    density = posterior / bin_width  # (n_time, n_bins)

    # Interpolate each row's density at its own true position. np.interp clamps
    # to the end bins outside the track, which is the intended behavior.
    interp_density = np.array(
        [np.interp(pos, bins, density[t]) for t, pos in enumerate(true_position)]
    )
    return float(np.mean(np.log(np.clip(interp_density, eps, None))))


def chronological_windows(
    position_time: np.ndarray,
    *,
    train_frac: float,
    val_frac: float,
    decode_stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Contiguous, in-order (train | validation | test) decode windows.

    The split is **chronological, never random** — train is the first
    ``train_frac`` of the session, validation the next ``val_frac``, and test the
    remainder. A time-contiguous split makes a later drift target a genuine
    generalize-across-time test rather than leakage (mechanism plan, Phase 0). The
    encoder is fit on the first ``train_frac`` (by ``decode_and_score_shank_marks``);
    these are the held-out *decode* windows for selection (validation) and the final
    report (test).

    Returns ``(validation_time, test_time)``, each strided by ``decode_stride``.
    Raises ``ValueError`` if either window is empty (e.g. ``train_frac + val_frac
    >= 1.0``), so a misconfigured split fails loudly instead of silently decoding
    over an empty time array and reporting bogus metrics.
    """
    t = np.asarray(position_time, dtype=float)
    n = t.size
    val_lo = int(train_frac * n)
    val_hi = int((train_frac + val_frac) * n)
    val_time = t[val_lo:val_hi][::decode_stride]
    test_time = t[val_hi:][::decode_stride]
    if val_time.size == 0 or test_time.size == 0:
        raise ValueError(
            f"empty decode window (train_frac={train_frac}, val_frac={val_frac}, "
            f"n={n}, stride={decode_stride}): validation has {val_time.size} bins, "
            f"test has {test_time.size} bins"
        )
    return val_time, test_time


def select_best_by_validation(records: list[dict], *, score_key: str) -> dict | None:
    """Pick the record with the highest finite ``score_key`` (a proper score:
    higher log-density is better). Non-finite scores — degenerate/failed configs —
    are excluded. Returns ``None`` if no config produced a finite score."""
    finite = [r for r in records if np.isfinite(r.get(score_key, np.nan))]
    if not finite:
        return None
    return max(finite, key=lambda r: r[score_key])


def select_and_report(
    sim,
    condition,
    specs: list,
    *,
    algorithm: str,
    train_frac: float = 0.5,
    val_frac: float = 0.1,
    decode_stride: int,
    position_std: float,
    block_size: int,
    sampling_frequency: float,
    diagnostic_seed: int = 0,
    seed: int | None = None,
    score_field: str = "true_position_log_density_mean",
) -> dict:
    """Validation-selected decode (the honest replacement for best-over-test).

    For each transform/bandwidth ``spec``: fit the encoder on the first
    ``train_frac`` and score it on the **validation** window only. Select the spec
    with the best validation proper score (``score_field``, default the
    bin-width-invariant log-density), then decode that single winner on the
    **test** window and report its full diagnostics. The returned dict is
    self-describing and JSON-serializable: every config's validation score, the
    winner, and the winner's test metrics — so the selection is auditable and no
    test-set tuning leaks into the reported number.
    """
    from dataclasses import asdict, fields

    # Lazy import breaks the cycle: shank_mark_sweep imports this module's
    # true_position_log_density, so it cannot be imported at module load here.
    from shank_mark_sweep import SweepResult, decode_and_score_shank_marks

    # Validate score_field up front so a typo surfaces as a clear error rather than
    # being swallowed by the per-config try/except below (which would mislabel every
    # config as a numerical FAIL and return winner=None for a programming mistake).
    valid_fields = {f.name for f in fields(SweepResult)}
    if score_field not in valid_fields:
        raise ValueError(
            f"score_field {score_field!r} is not a SweepResult field; "
            f"valid options include 'true_position_log_density_mean', 'rmse_map'"
        )

    val_time, test_time = chronological_windows(
        sim.position_time,
        train_frac=train_frac,
        val_frac=val_frac,
        decode_stride=decode_stride,
    )

    # decode_stride is inert for these calls (the val/test windows are already
    # strided by chronological_windows and passed explicitly as decode_time); it is
    # only required because decode_and_score_shank_marks takes it as a keyword.
    common = {
        "algorithm": algorithm,
        "train_frac": train_frac,
        "decode_stride": decode_stride,
        "position_std": position_std,
        "block_size": block_size,
        "sampling_frequency": sampling_frequency,
        "diagnostic_seed": diagnostic_seed,
        "seed": seed,
    }

    per_config: list[dict] = []
    for index, spec in enumerate(specs):
        try:
            result = decode_and_score_shank_marks(
                sim, condition, spec, decode_time=val_time, **common
            )
            per_config.append(
                {
                    "index": index,
                    "transform": result.transform,
                    "transform_method": result.transform_method,
                    "waveform_std": result.waveform_std,
                    "n_components": result.n_components,
                    "val_score": getattr(result, score_field),
                    "val_rmse_map": result.rmse_map,
                    "val_degenerate_bin_frac": result.degenerate_bin_frac,
                    "status": "OK",
                }
            )
        except Exception as e:  # noqa: BLE001 - record config failures AS DATA
            # Keep the same identifying keys as the OK branch so the audit JSON has a
            # consistent schema (failed rows are still identifiable by transform).
            per_config.append(
                {
                    "index": index,
                    "transform": getattr(spec, "name", str(index)),
                    "transform_method": getattr(spec, "method", None),
                    "waveform_std": getattr(spec, "waveform_std", None),
                    "n_components": getattr(spec, "n_components", None),
                    "val_score": float("nan"),
                    "status": "FAIL",
                    "error_type": type(e).__name__,
                }
            )

    winner = select_best_by_validation(per_config, score_key="val_score")
    test_metrics = None
    if winner is not None:
        winner_spec = specs[winner["index"]]
        test_result = decode_and_score_shank_marks(
            sim, condition, winner_spec, decode_time=test_time, **common
        )
        test_metrics = asdict(test_result)

    return {
        "condition": condition.name,
        "algorithm": algorithm,
        "score_field": score_field,
        "split": {"train_frac": train_frac, "val_frac": val_frac},
        "n_val_bins": int(val_time.size),
        "n_test_bins": int(test_time.size),
        "winner": winner,
        "per_config_validation": per_config,
        "test": test_metrics,
    }
