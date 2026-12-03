"""SQUAREM acceleration of a monotone fixed-point (EM) map.

One cycle of the squared extrapolation method of Varadhan and Roland (2008,
Scand. J. Stat. 35:335-353) with their S3 steplength and the monotonicity
safeguard of the R ``SQUAREM`` package's ``squarem1`` (default control:
``step.min0 = 1``, ``step.max0 = 1``, ``mstep = 4``, ``objfn.inc = 1``). The
objective here is maximized (a log likelihood), so the safeguard rejects an
extrapolated point whose objective falls more than ``objective_tolerance``
below the current one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass
class SquaremSteplength:
    """Adaptive steplength bounds carried between SQUAREM cycles.

    Attributes
    ----------
    step_min : float
        Lower bound on the steplength (1 keeps every extrapolation at least
        as long as two plain map evaluations).
    step_max : float
        Current upper bound; multiplied by ``mstep`` after a cycle that used
        it, and divided by ``mstep`` (not below ``step_max0``) after a cycle
        that used it and fell back to the plain map.
    step_max0 : float
        Initial and smallest upper bound.
    mstep : float
        Growth factor of ``step_max``.
    """

    step_min: float = 1.0
    step_max: float = 1.0
    step_max0: float = 1.0
    mstep: float = 4.0


@dataclass(frozen=True)
class SquaremCycle:
    """Outcome of one SQUAREM cycle.

    Attributes
    ----------
    parameters : np.ndarray, shape (n_parameters,)
        The new parameter vector.
    objective : float
        Objective at ``parameters``.
    steplength : float
        The steplength used (1.0 after a fallback).
    extrapolated : bool
        False when the cycle fell back to two plain map evaluations.
    n_map_evaluations : int
        Map evaluations in this cycle (2 or 3).
    n_objective_evaluations : int
        Objective evaluations in this cycle (1 or 2).
    converged : bool
        True when a map evaluation moved the parameters by less than ``tol``
        (Euclidean norm); ``parameters`` is then that map's output.
    """

    parameters: np.ndarray
    objective: float
    steplength: float
    extrapolated: bool
    n_map_evaluations: int
    n_objective_evaluations: int
    converged: bool


def squarem_cycle(
    parameters: np.ndarray,
    objective: float,
    fixed_point_map: Callable[[np.ndarray], np.ndarray],
    objective_function: Callable[[np.ndarray], float],
    steplength: SquaremSteplength,
    *,
    objective_tolerance: float = 1.0,
    tol: float = 1e-7,
) -> SquaremCycle:
    """Run one S3 SQUAREM cycle from ``parameters``.

    Parameters
    ----------
    parameters : np.ndarray, shape (n_parameters,)
        Current parameter vector ``p``.
    objective : float
        Objective (to maximize) at ``parameters``.
    fixed_point_map : callable
        The EM map ``F``; returns a new array.
    objective_function : callable
        The objective (to maximize).
    steplength : SquaremSteplength
        Steplength bounds, updated in place.
    objective_tolerance : float, optional
        Largest accepted objective decrease of an extrapolated point, by
        default 1 (``objfn.inc`` of the R package).
    tol : float, optional
        Convergence tolerance on the norm of a map's update, by default 1e-7.

    Returns
    -------
    SquaremCycle
    """
    p1 = fixed_point_map(parameters)
    q1 = p1 - parameters
    sr2 = float(q1 @ q1)
    if np.sqrt(sr2) < tol:
        return SquaremCycle(
            p1,
            objective_function(p1),
            1.0,
            extrapolated=False,
            n_map_evaluations=1,
            n_objective_evaluations=1,
            converged=True,
        )
    p2 = fixed_point_map(p1)
    q2 = p2 - p1
    if np.sqrt(float(q2 @ q2)) < tol:
        return SquaremCycle(
            p2,
            objective_function(p2),
            1.0,
            extrapolated=False,
            n_map_evaluations=2,
            n_objective_evaluations=1,
            converged=True,
        )
    v = q2 - q1
    sv2 = float(v @ v)
    # sv2 = 0 (q2 = q1: the map moves along a line) takes the longest step.
    alpha = np.sqrt(sr2 / sv2) if sv2 > 0.0 else np.inf
    alpha = max(steplength.step_min, min(steplength.step_max, alpha))
    n_maps, n_objectives = 2, 0
    if alpha == 1.0:
        # p + 2 q1 + v is p2 (up to rounding): reuse it, so a caller that
        # caches its last map output does not recompute anything for it.
        p_new = p2
    else:
        p_new = parameters + 2.0 * alpha * q1 + alpha**2 * v
        if abs(alpha - 1.0) > 0.01 and np.all(np.isfinite(p_new)):
            # Stabilization: one map evaluation from the extrapolated point.
            p_new = fixed_point_map(p_new)
            n_maps += 1
    extrapolated = True
    if np.all(np.isfinite(p_new)):
        new_objective = objective_function(p_new)
        n_objectives += 1
    else:
        new_objective = np.nan
    if not (
        np.isfinite(new_objective) and new_objective >= objective - objective_tolerance
    ):
        p_new = p2
        new_objective = objective_function(p2)
        n_objectives += 1
        if alpha == steplength.step_max:
            steplength.step_max = max(
                steplength.step_max0, steplength.step_max / steplength.mstep
            )
        alpha = 1.0
        extrapolated = False
    if alpha == steplength.step_max:
        steplength.step_max *= steplength.mstep
    if steplength.step_min < 0 and alpha == steplength.step_min:
        steplength.step_min *= steplength.mstep
    return SquaremCycle(
        p_new,
        float(new_objective),
        float(alpha),
        extrapolated=extrapolated,
        n_map_evaluations=n_maps,
        n_objective_evaluations=n_objectives,
        converged=False,
    )
