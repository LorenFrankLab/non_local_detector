"""SQUAREM acceleration of a monotone fixed-point (EM) map.

One cycle of the squared extrapolation method of Varadhan and Roland (2008,
Scand. J. Stat. 35:335-353) with their S3 steplength and the monotonicity
safeguard of the R ``SQUAREM`` package's ``squarem1`` (default control:
``step.min0 = 1``, ``step.max0 = 1``, ``mstep = 4``, ``objfn.inc = 1``). The
objective here is maximized (a log likelihood), so the safeguard rejects an
extrapolated point whose objective falls more than ``objective_tolerance``
below the current one.

The parameters can be split into blocks on which both the map and the
objective separate: each block's map output depends only on that block's
input, and the objective is a sum of one term per block, each depending
only on its block. Each block then takes its own steplength, safeguard
and fallback, and carries its own steplength bounds, as it would in a
cycle of its own, while every map evaluation and objective evaluation
serves all blocks at once. With one block this is the R package's cycle.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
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
        The new parameter vector; the vector of the cycle's last objective
        evaluation.
    objective : np.ndarray, shape (n_blocks,)
        Each block's objective at ``parameters``.
    steplength : np.ndarray, shape (n_blocks,)
        The steplength each block used (1.0 after its fallback).
    extrapolated : np.ndarray, shape (n_blocks,)
        bool, False for a block that fell back to two plain map evaluations.
    n_map_evaluations : int
        Map evaluations in this cycle (2 or 3).
    n_objective_evaluations : int
        Objective evaluations in this cycle (1 or 2).
    converged : bool
        True when a map evaluation moved the whole parameter vector by less
        than ``tol`` (Euclidean norm); ``parameters`` is then that map's
        output.
    """

    parameters: np.ndarray
    objective: np.ndarray
    steplength: np.ndarray
    extrapolated: np.ndarray
    n_map_evaluations: int
    n_objective_evaluations: int
    converged: bool


def squarem_cycle(
    parameters: np.ndarray,
    objective: np.ndarray,
    fixed_point_map: Callable[[np.ndarray], np.ndarray],
    objective_function: Callable[[np.ndarray], np.ndarray],
    steplengths: Sequence[SquaremSteplength],
    *,
    blocks: Sequence[np.ndarray] | None = None,
    objective_tolerance: float = 1.0,
    tol: float = 1e-7,
) -> SquaremCycle:
    """Run one S3 SQUAREM cycle from ``parameters``, block by block.

    Parameters
    ----------
    parameters : np.ndarray, shape (n_parameters,)
        Current parameter vector ``p``.
    objective : np.ndarray, shape (n_blocks,)
        Each block's objective (to maximize) at ``parameters``.
    fixed_point_map : callable
        The EM map ``F``; returns a new array. Each block of its output
        depends only on the same block of its input.
    objective_function : callable
        Returns each block's objective (to maximize), shape (n_blocks,);
        each depends only on its own block.
    steplengths : sequence of SquaremSteplength, length n_blocks
        Each block's steplength bounds, updated in place.
    blocks : sequence of np.ndarray, optional
        Indices of each block's parameters, a partition of
        ``range(n_parameters)``; by default one block of all of them.
    objective_tolerance : float, optional
        Largest accepted decrease of a block's objective at its
        extrapolated point, by default 1 (``objfn.inc`` of the R package).
    tol : float, optional
        Convergence tolerance on the norm of a map's update of the whole
        vector, by default 1e-7.

    Returns
    -------
    SquaremCycle

    Notes
    -----
    A block's steplength is clipped to its ``[step_min, step_max]``. A block
    at steplength 1 takes the second map output ``F(F(p))``. A block whose
    steplength differs from 1 by more than 0.01 and whose extrapolated
    point is finite is stabilized by one more map evaluation, made once for
    all such blocks (the other blocks' input to it is their own new point,
    or ``F(F(p))`` where that point is not finite, and its output for them
    is not used). One objective evaluation then scores every block. A block
    whose extrapolated point is not finite, or whose objective fell by more
    than ``objective_tolerance``, falls back to ``F(F(p))``, and a second
    objective evaluation scores the vector after the fallbacks.
    """
    if blocks is None:
        blocks = [np.arange(len(parameters))]
    p1 = fixed_point_map(parameters)
    q1 = p1 - parameters
    if np.sqrt(float(q1 @ q1)) < tol:
        return _converged(p1, objective_function(p1), len(blocks), 1)
    p2 = fixed_point_map(p1)
    q2 = p2 - p1
    if np.sqrt(float(q2 @ q2)) < tol:
        return _converged(p2, objective_function(p2), len(blocks), 2)
    v = q2 - q1
    alphas = np.empty(len(blocks))
    for b, (index, steplength) in enumerate(zip(blocks, steplengths, strict=True)):
        q1_b, v_b = q1[index], v[index]
        sr2, sv2 = float(q1_b @ q1_b), float(v_b @ v_b)
        # sv2 = 0 (q2 = q1: the map moves along a line) takes the longest step.
        alpha = np.sqrt(sr2 / sv2) if sv2 > 0.0 else np.inf
        alphas[b] = max(steplength.step_min, min(steplength.step_max, alpha))
    n_maps, n_objectives = 2, 0
    finite = np.ones(len(blocks), dtype=bool)
    # p_new is p2 or a map output, which the caller may keep, until it is
    # copied to be changed block by block.
    mapped: np.ndarray | None = None
    if np.all(alphas == 1.0):
        # p + 2 q1 + v is p2 (up to rounding): reuse it, so a caller that
        # caches its last map output does not recompute anything for it.
        p_new = p2
    else:
        p_new = p2.copy()
        stabilized = np.zeros(len(blocks), dtype=bool)
        for b, (index, alpha) in enumerate(zip(blocks, alphas, strict=True)):
            if alpha == 1.0:
                continue
            extrapolated_b = parameters[index] + 2.0 * alpha * q1[index]
            extrapolated_b += alpha**2 * v[index]
            finite[b] = bool(np.all(np.isfinite(extrapolated_b)))
            if finite[b]:
                p_new[index] = extrapolated_b
                stabilized[b] = abs(alpha - 1.0) > 0.01
        to_stabilize = [b for b in range(len(blocks)) if stabilized[b]]
        if to_stabilize:
            # Stabilization: one map evaluation from the extrapolated point.
            mapped = fixed_point_map(p_new)
            n_maps += 1
            if len(to_stabilize) == len(blocks):
                p_new = mapped
            else:
                for b in to_stabilize:
                    p_new[blocks[b]] = mapped[blocks[b]]
            # A map output of a finite input can still be non-finite.
            unfinished = [
                b for b in to_stabilize if not np.all(np.isfinite(p_new[blocks[b]]))
            ]
            if unfinished:
                p_new = p_new.copy() if p_new is mapped else p_new
                for b in unfinished:
                    finite[b] = False
                    p_new[blocks[b]] = p2[blocks[b]]
    if np.all(~finite):
        # Nothing to score but F(F(p)): the fallback's evaluation below.
        new_objective = np.full(len(blocks), np.nan)
    else:
        new_objective = np.asarray(objective_function(p_new), dtype=float)
        n_objectives += 1
    decreased = finite & ~(
        np.isfinite(new_objective) & (new_objective >= objective - objective_tolerance)
    )
    fallback = ~finite | decreased
    if np.any(decreased) or np.all(~finite):
        if np.all(fallback) or p_new is p2:
            p_new = p2
        else:
            p_new = p_new.copy() if p_new is mapped else p_new
            for b in range(len(blocks)):
                if decreased[b]:
                    p_new[blocks[b]] = p2[blocks[b]]
        new_objective = np.asarray(objective_function(p_new), dtype=float)
        n_objectives += 1
    for b, steplength in enumerate(steplengths):
        if fallback[b]:
            if alphas[b] == steplength.step_max:
                steplength.step_max = max(
                    steplength.step_max0, steplength.step_max / steplength.mstep
                )
            alphas[b] = 1.0
        if alphas[b] == steplength.step_max:
            steplength.step_max *= steplength.mstep
        if steplength.step_min < 0 and alphas[b] == steplength.step_min:
            steplength.step_min *= steplength.mstep
    return SquaremCycle(
        p_new,
        new_objective,
        alphas,
        extrapolated=~fallback,
        n_map_evaluations=n_maps,
        n_objective_evaluations=n_objectives,
        converged=False,
    )


def _converged(
    parameters: np.ndarray, objective: np.ndarray, n_blocks: int, n_maps: int
) -> SquaremCycle:
    """Return the cycle that stopped at a map output that moved less than ``tol``."""
    return SquaremCycle(
        parameters,
        np.asarray(objective, dtype=float),
        np.ones(n_blocks),
        extrapolated=np.zeros(n_blocks, dtype=bool),
        n_map_evaluations=n_maps,
        n_objective_evaluations=1,
        converged=True,
    )
