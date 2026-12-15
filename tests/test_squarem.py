"""Tests for the SQUAREM cycle against the R ``SQUAREM`` package."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.special import gammaln

from non_local_detector._squarem import SquaremSteplength, squarem_cycle

# Hasselblad (1969) death-notice counts, the Poisson-mixture example of
# Varadhan & Roland (2008) and of the R SQUAREM package's documentation.
_DEATHS = np.array([162, 267, 271, 185, 111, 61, 27, 8, 3, 1], dtype=float)


def _poisson_mixture_em(p: np.ndarray) -> np.ndarray:
    i = np.arange(len(_DEATHS))
    first = p[0] * np.exp(-p[1]) * p[1] ** i
    z = first / (first + (1 - p[0]) * np.exp(-p[2]) * p[2] ** i)
    y = _DEATHS
    return np.array(
        [
            np.sum(y * z) / np.sum(y),
            np.sum(y * i * z) / np.sum(y * z),
            np.sum(y * i * (1 - z)) / np.sum(y * (1 - z)),
        ]
    )


def _poisson_mixture_log_likelihood(p: np.ndarray) -> np.ndarray:
    """The log likelihood, as the objective of one block."""
    i = np.arange(len(_DEATHS))
    log_factorial = gammaln(i + 1)
    density = p[0] * np.exp(-p[1] + i * np.log(p[1]) - log_factorial) + (
        1 - p[0]
    ) * np.exp(-p[2] + i * np.log(p[2]) - log_factorial)
    return np.array([np.sum(_DEATHS * np.log(density))])


def test_squarem_matches_r_package_on_poisson_mixture():
    """Same fixed point, map evaluations and cycles as R SQUAREM::squarem.

    R 4.5.3, SQUAREM 2026.1: ``squarem(c(0.3, 1, 5), poissmix.em,
    poissmix.loglik, y, control = list(tol = 1e-8))`` gives 54 map
    evaluations, 19 cycles and the parameters below; plain EM (``fpiter``)
    needs 2696 map evaluations.
    """
    n_maps = 0

    def em_map(p: np.ndarray) -> np.ndarray:
        nonlocal n_maps
        n_maps += 1
        return _poisson_mixture_em(p)

    p = np.array([0.3, 1.0, 5.0])
    objective = _poisson_mixture_log_likelihood(p)
    steplength = SquaremSteplength()
    n_cycles = 0
    while True:
        cycle = squarem_cycle(
            p,
            objective,
            em_map,
            _poisson_mixture_log_likelihood,
            [steplength],
            tol=1e-8,
        )
        n_cycles += 1
        p, objective = cycle.parameters, cycle.objective
        if cycle.converged:
            break
    assert n_maps == 54
    assert n_cycles == 19
    np.testing.assert_allclose(
        p, [0.35988593925508133, 1.25609602659528363, 2.66340502856553973], rtol=1e-10
    )
    assert objective[0] == pytest.approx(-1989.94585988297, rel=1e-13)


def test_rejected_extrapolation_falls_back_to_two_em_steps():
    """An extrapolation that lowers the objective is replaced by F(F(p))."""

    def em_map(p: np.ndarray) -> np.ndarray:
        return 0.5 * p

    def objective_function(p: np.ndarray) -> np.ndarray:
        # Rewards EM's own steps but penalizes any point beyond them.
        return np.array([0.0 if np.all(p >= 0.25) else -10.0])

    steplength = SquaremSteplength(step_max=4.0)
    cycle = squarem_cycle(
        np.ones(2), np.zeros(1), em_map, objective_function, [steplength]
    )
    assert not cycle.extrapolated[0]
    np.testing.assert_array_equal(cycle.parameters, [0.25, 0.25])
    assert cycle.steplength[0] == 1.0


def _contraction(rate: float | np.ndarray):
    """The map ``x -> rate * x``; with one rate its S3 steplength is ``1 / (1 - rate)``."""

    def em_map(x: np.ndarray) -> np.ndarray:
        return rate * x

    return em_map


def _negative_half_square(x: np.ndarray) -> float:
    """Objective maximized at the contraction's fixed point 0."""
    return -0.5 * float(x @ x)


@pytest.fixture
def separable_problem():
    """The Poisson mixture and two contractions of different rates, as blocks.

    Returns the blocks' maps, objectives and starting points. The
    contractions' rates differ across coordinates, so no extrapolation
    lands on their fixed point, and their S3 steplengths are near 2 and 7.
    """
    maps = [
        _poisson_mixture_em,
        _contraction(np.array([0.5, 0.6])),
        _contraction(np.array([0.9, 0.85, 0.8])),
    ]
    objectives = [
        lambda p: float(_poisson_mixture_log_likelihood(p)[0]),
        _negative_half_square,
        _negative_half_square,
    ]
    starts = [np.array([0.3, 1.0, 5.0]), np.ones(2), np.array([1.0, -2.0, 0.5])]
    return maps, objectives, starts


def _stacked(maps, objectives, starts):
    """One map and per-block objective over the blocks' concatenated vectors."""
    bounds = np.cumsum([0, *(len(s) for s in starts)])
    blocks = [np.arange(a, b) for a, b in itertools.pairwise(bounds)]

    def em_map(p: np.ndarray) -> np.ndarray:
        return np.concatenate(
            [f(p[index]) for f, index in zip(maps, blocks, strict=True)]
        )

    def objective_function(p: np.ndarray) -> np.ndarray:
        return np.array(
            [f(p[index]) for f, index in zip(objectives, blocks, strict=True)]
        )

    return em_map, objective_function, blocks


def test_blocks_take_the_cycles_each_would_take_alone(separable_problem):
    """Blocks of a separable problem, cycled together, follow their own
    cycles exactly: steplengths, parameters, objectives and the steplength
    bounds, which grow by their own extrapolations."""
    maps, objectives, starts = separable_problem
    em_map, objective_function, blocks = _stacked(maps, objectives, starts)
    p = np.concatenate(starts)
    objective = objective_function(p)
    steplengths = [SquaremSteplength() for _ in blocks]
    alone = [
        (
            start,
            np.array([f(start)]),
            SquaremSteplength(),
        )
        for f, start in zip(objectives, starts, strict=True)
    ]
    used = []
    for _ in range(4):
        cycle = squarem_cycle(
            p,
            objective,
            em_map,
            objective_function,
            steplengths,
            blocks=blocks,
            tol=0.0,
        )
        p, objective = cycle.parameters, cycle.objective
        used.append(cycle.steplength)
        for b, (f_map, f_objective) in enumerate(zip(maps, objectives, strict=True)):
            start, start_objective, steplength = alone[b]
            own = squarem_cycle(
                start,
                start_objective,
                f_map,
                lambda x, f=f_objective: np.array([f(x)]),
                [steplength],
                tol=0.0,
            )
            alone[b] = (own.parameters, own.objective, steplength)
            np.testing.assert_array_equal(p[blocks[b]], own.parameters)
            assert objective[b] == own.objective[0]
            assert cycle.steplength[b] == own.steplength[0]
            assert cycle.extrapolated[b] == own.extrapolated[0]
            assert steplengths[b] == steplength
    used = np.array(used)
    # The first cycle runs at steplength 1 (step_max0); then the blocks'
    # steplengths and bounds part ways.
    np.testing.assert_array_equal(used[0], [1.0, 1.0, 1.0])
    assert all(len(set(row)) == 3 for row in used[1:])
    assert len({s.step_max for s in steplengths}) > 1


def test_a_falling_back_block_leaves_the_others_extrapolated():
    """One block's extrapolation lowers its objective and falls back to
    F(F(p)), shrinking its steplength bound, while the other block keeps its
    stabilized extrapolation and its bound grows."""
    em_map, objective_function, blocks = _stacked(
        [_contraction(0.9), _contraction(0.9)],
        [
            # Rewards EM's own steps but penalizes any point beyond them.
            lambda x: 0.0 if np.all(x >= 0.81) else -10.0,
            _negative_half_square,
        ],
        [np.ones(2), np.ones(2)],
    )
    # Both blocks' S3 steplength (10) is clipped to their bounds, 8 and 4.
    steplengths = [SquaremSteplength(step_max=8.0), SquaremSteplength(step_max=4.0)]
    p = np.ones(4)
    cycle = squarem_cycle(
        p, objective_function(p), em_map, objective_function, steplengths, blocks=blocks
    )
    np.testing.assert_array_equal(cycle.extrapolated, [False, True])
    np.testing.assert_array_equal(cycle.steplength, [1.0, 4.0])
    # Block 0: F(F(p)); block 1: F(p + 2 alpha q1 + alpha^2 v) at alpha = 4.
    np.testing.assert_allclose(cycle.parameters, [0.81, 0.81, 0.324, 0.324])
    np.testing.assert_array_equal(cycle.objective, objective_function(cycle.parameters))
    assert cycle.n_map_evaluations == 3
    assert cycle.n_objective_evaluations == 2
    # The bound block 0 used shrinks by mstep; block 1's grows by it.
    assert [s.step_max for s in steplengths] == [2.0, 16.0]


def test_a_block_whose_stabilized_point_is_not_finite_falls_back():
    """A block whose stabilizing map output is not finite takes F(F(p)) in
    the objective evaluation that scores the other blocks; no map sees a
    non-finite input."""
    inputs = []

    def em_map(p: np.ndarray) -> np.ndarray:
        assert np.all(np.isfinite(p))
        inputs.append(p.copy())
        # Block 0's map is undefined below 0.1.
        first = np.where(p[:2] < 0.1, np.nan, 0.5 * p[:2])
        return np.concatenate([first, 0.9 * p[2:]])

    def objective_function(p: np.ndarray) -> np.ndarray:
        return np.array([-float(p[:2] @ p[:2]), -float(p[2:] @ p[2:])])

    steplengths = [SquaremSteplength(step_max=4.0), SquaremSteplength(step_max=4.0)]
    p = np.ones(4)
    cycle = squarem_cycle(
        p,
        objective_function(p),
        em_map,
        objective_function,
        steplengths,
        blocks=[np.arange(2), np.arange(2, 4)],
    )
    np.testing.assert_array_equal(cycle.extrapolated, [False, True])
    np.testing.assert_allclose(cycle.parameters, [0.25, 0.25, 0.324, 0.324])
    assert cycle.n_map_evaluations == 3
    assert cycle.n_objective_evaluations == 1
    assert len(inputs) == 3
