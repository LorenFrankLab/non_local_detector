"""Core HMM forward-backward algorithms in JAX.

This module implements filtering (the forward pass), smoothing (the backward
pass) and Viterbi decoding for hidden Markov models whose states are discrete
states crossed with spatial bins, in log-space for numerical stability. It
includes chunked drivers that bound memory on long recordings, variants with
covariate-dependent discrete transitions, and the EM convergence check.
Adapted from dynamax (https://github.com/probml/dynamax) with modifications.
"""

import functools
import logging
from collections.abc import Callable, Collection
from typing import (
    Any,
    Literal,
    NamedTuple,
    Protocol,
    TypeAlias,
    cast,
    runtime_checkable,
)

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax.typing import DTypeLike

from non_local_detector._jax_typing import finfo, optimization_barrier
from non_local_detector._validation import PROBABILITY_SUM_TOLERANCE
from non_local_detector.exceptions import DataError, ValidationError

# Internal module; only the decorator custom likelihoods use is public
# (docs/time_grid_migration.md).
__all__ = ["row_slice_aware"]


logger = logging.getLogger(__name__)

# Concrete array inputs: the functions below call array methods (``.sum``,
# ``.dtype``, indexing), which the scalar members of ``jax.typing.ArrayLike``
# do not provide.
ConcreteArray: TypeAlias = jax.Array | np.ndarray


## NOTE: adapted from dynamax: https://github.com/probml/dynamax/ with modifications ##
def _normalize(u: ConcreteArray, axis: int = 0) -> tuple[jax.Array, jax.Array]:
    """Normalize the values within the axis in a way that they sum up to 1.

    Divides by the exact sum so any positive total mass — down to the smallest
    normal value of the dtype — normalizes to one. A slice whose sum is exactly
    zero is returned unchanged (all zeros stay all zeros) rather than producing
    NaN; a NaN sum propagates.

    Parameters
    ----------
    u : jax.Array
        Array to normalize
    axis : int, optional
        Axis to normalize, by default 0

    Returns
    -------
    normalized_u : jax.Array
        Normalized array
    c : jax.Array
        Normalization constant (squeezed along normalized axis)
    """
    c = u.sum(axis=axis, keepdims=True)
    u = u / jnp.where(c == 0.0, 1.0, c)
    return cast(jax.Array, u), cast(jax.Array, c.squeeze(axis))


# Helper functions for the two key filtering steps
def _condition_on_primal(
    probs: ConcreteArray, ll: ConcreteArray
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
    """Stable Bayes update plus the shifts its derivative rule reuses.

    This is the forward pass of :func:`_condition_on`. Do not differentiate it
    directly: its ``probs > 0`` masks make plain autodiff wrong at zero prior
    mass. ``_condition_on_jvp`` supplies the derivatives and calls this only
    for the auxiliary values, which share the forward calculation so ordinary
    filtering never evaluates the derivative rule.

    Parameters
    ----------
    probs : jax.Array, shape (n_states,)
        Predicted state probabilities (sum to 1).
    ll : jax.Array, shape (n_states,)
        Log-likelihood at this time step.

    Returns
    -------
    result : tuple[jax.Array, jax.Array]
        ``(new_probs, log_norm)`` exactly as :func:`_condition_on` returns them.
    auxiliaries : tuple[jax.Array, jax.Array, jax.Array]
        ``(ll_shift, centered_log_norm, is_zero_norm)``: the reachable-state
        log-likelihood shift, ``log_norm - ll_shift`` (kept separate so the
        derivative rule can form ``ll - log Z`` without cancellation at large
        likelihood offsets), and the scalar zero-normalizer flag.
    """
    reachable = probs > 0
    ll_max = jnp.where(reachable, ll, -jnp.inf).max()
    ll_shift = jnp.where(jnp.isfinite(ll_max), ll_max, 0.0)
    ll_shifted = ll - ll_shift
    log_joint_max = jnp.where(reachable, _safe_log(probs) + ll_shifted, -jnp.inf).max()
    joint_shift = jnp.where(jnp.isfinite(log_joint_max), log_joint_max, 0.0)
    # Floor the second shift so exp(-joint_shift) <= 1 / tiny cannot overflow
    # when the dominant prior mass is itself subnormal. (XLA CPU flushes
    # subnormals to zero, so there they are simply unreachable; the floor
    # matters on backends that preserve them.)
    joint_shift = jnp.maximum(
        joint_shift,
        jnp.log(finfo(probs.dtype).tiny),
    )

    # The first shift excludes unreachable maxima; the second rescales tiny
    # prior mass before exponentiation. Multiply the prior in probability
    # space to retain accuracy when its logarithm would lose significant bits.
    # Finite unreachable likelihoods cannot affect the forward result. Mask
    # them before exp, testing the ORIGINAL likelihood so subtraction overflow
    # is not mistaken for invalid input. Actual NaN/+inf inputs stay visible.
    exponent = jnp.where(reachable | ~jnp.isfinite(ll), ll_shifted - joint_shift, 0.0)
    posterior, norm = _normalize(probs * jnp.exp(exponent))
    centered_log_norm = jnp.log(norm) + joint_shift
    is_zero_norm = norm == 0.0
    new_probs = jnp.where(is_zero_norm, probs, posterior)
    log_norm = jnp.where(is_zero_norm, -jnp.inf, centered_log_norm + ll_shift)
    return (new_probs, log_norm), (ll_shift, centered_log_norm, is_zero_norm)


@jax.custom_jvp
def _condition_on(
    probs: ConcreteArray, ll: ConcreteArray
) -> tuple[jax.Array, jax.Array]:
    """Condition on new emissions without numerical underflow.

    The emissions are given as log likelihoods for each discrete state.

    Parameters
    ----------
    probs : jax.Array
        Predicted state probabilities (sum to 1).
    ll : jax.Array
        Log-likelihood at this time step. Same shape as ``probs``.

    Returns
    -------
    new_probs : jax.Array
        Updated state probabilities. When the Bayes normalizer is exactly zero
        — either every entry of ``ll`` is ``-inf`` (all states impossible) or
        the predicted ``probs`` place zero mass on every state with finite
        likelihood (a prediction/likelihood support mismatch) — the predicted
        probabilities are returned unchanged and ``log_norm`` is set to
        ``-inf`` to mark the step in the marginal likelihood, rather than
        propagating an all-zero (invalid) posterior forward. A ``NaN`` in
        ``ll`` (a likelihood-computation bug, not impossible data) is NOT
        masked: it makes the normalizer ``NaN`` (not zero), so it propagates
        into ``new_probs`` and stays visible to the caller. A ``+inf`` in
        ``ll`` (also invalid) likewise yields non-finite output.
    log_norm : float
        Log normalization constant, or ``-inf`` when the normalizer is zero.

    Notes
    -----
    Derivatives come from the explicit rule in ``_condition_on_jvp`` (this is
    a :func:`jax.custom_jvp`), so they are exact at zero prior mass, at exactly
    tied likelihoods, and under large common likelihood offsets; the plain
    autodiff of the forward pass is not.

    A subnormal predicted probability counts as zero on backends that flush
    subnormals (XLA CPU does), so the same inputs can differ across devices at
    the smallest-normal boundary.
    """
    return _condition_on_primal(probs, ll)[0]


@_condition_on.defjvp
def _condition_on_jvp(
    primals: tuple[jax.Array, jax.Array],
    tangents: tuple[jax.Array, jax.Array],
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
    """Define the derivative rule for :func:`_condition_on`.

    With ``r = exp(ll) / Z`` and posterior ``q``, the tangent of the normalized
    weight ``w / Z`` (``Z`` held fixed) is ``r * d(probs) + q * d(ll)``. Its
    sum is ``d(log Z)``; subtracting ``q * d(log Z)`` gives ``d(q)``. This
    holds at zero prior mass and at exactly tied likelihoods, where the plain
    autodiff of the masked forward pass does not.

    Parameters
    ----------
    primals : tuple[jax.Array, jax.Array]
        ``(probs, ll)``, each of shape ``(n_states,)``.
    tangents : tuple[jax.Array, jax.Array]
        ``(d(probs), d(ll))``; ``d(ll)`` may be a ``float0`` zero for integer
        likelihoods.

    Returns
    -------
    primal_out : tuple[jax.Array, jax.Array]
        ``(new_probs, log_norm)``.
    tangent_out : tuple[jax.Array, jax.Array]
        ``(d(new_probs), d(log_norm))``. At the zero-normalizer fallback the
        forward output is ``(probs, -inf)``, so the tangent is ``(d(probs),
        0)``; as with any selected branch, a NaN in the unselected ``d(ll)``
        is dropped there. A derivative ``r_i`` too large for the dtype is
        saturated at the dtype maximum per state, so a zero tangent stays zero
        instead of ``0 * inf``; a nonzero tangent along such a state is then
        finite but understated, and two saturated states in one tangent
        direction can still sum past the dtype's range.
    """
    probs, ll = primals
    probs_dot, ll_dot = tangents
    if ll_dot.dtype == jax.dtypes.float0:
        ll_dot = jnp.zeros_like(ll, dtype=probs.dtype)
    # Call the decorated function, not ``_condition_on_primal``: under
    # higher-order differentiation this recursion is what routes d(log Z)
    # through the rule again, so second derivatives at zero prior mass stay
    # correct. Reusing the primal's result here silently corrupts them.
    posterior, log_norm = _condition_on(probs, ll)
    _, (ll_shift, centered_value, is_zero_norm) = _condition_on_primal(probs, ll)

    # Keep the centered value to avoid cancellation in ll - log Z at large
    # likelihood offsets. The zero-valued term carries the derivative of the
    # decorated evidence output, so higher derivatives also include zero-prior
    # states. Numerical shifts are constants for differentiation.
    finite_log_norm = jnp.where(jnp.isfinite(log_norm), log_norm, 0.0)
    centered_log_norm = jax.lax.stop_gradient(centered_value) + (
        finite_log_norm - jax.lax.stop_gradient(finite_log_norm)
    )
    exponent = (ll - jax.lax.stop_gradient(ll_shift)) - centered_log_norm
    # At a genuine zero normalizer, -inf - (-inf) can be NaN. Make the unused
    # exponential finite before selecting the fallback tangent, including in
    # reverse mode, where a zero cotangent times NaN would still be NaN.
    exponent = jnp.where(is_zero_norm, 0.0, exponent)
    # Saturate a normalized derivative that cannot fit the dtype so zero
    # tangents stay finite (see the docstring for what this costs nonzero
    # ones). An invalid +inf/NaN input already made ``exponent`` NaN above and
    # is never repaired here. A strict ``where`` rather than ``jnp.minimum``:
    # at an exact tie ``minimum`` splits its derivative between operands and
    # would halve second derivatives of a derivative that sits on the bound.
    limits = finfo(probs.dtype)
    max_exponent = jnp.nextafter(jnp.log(limits.max), jnp.asarray(0.0, probs.dtype))
    exponent = jnp.where(exponent > max_exponent, max_exponent, exponent)
    weight_dot = jnp.exp(exponent) * probs_dot + posterior * ll_dot
    log_norm_dot = weight_dot.sum()
    posterior_dot = weight_dot - posterior * log_norm_dot

    # The selected operational fallback returns the prior and constant -inf.
    return (posterior, log_norm), (
        jnp.where(is_zero_norm, probs_dot, posterior_dot),
        jnp.where(is_zero_norm, 0.0, log_norm_dot),
    )


def _degenerate_and_nan_masks(
    log_likelihoods: ConcreteArray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-timestep boolean masks for degenerate and NaN log-likelihoods.

    Computes both masks here (a ``max(axis=-1)`` reduction and an ``isnan``
    reduction) and pulls them to the host in one place, so callers derive
    counts *and* indices from a single host sync point per call instead of the
    previous three separate helper calls (each with its own reduction and
    transfer).

    Parameters
    ----------
    log_likelihoods : array-like
        Log-likelihood array. The last axis is the state axis; all leading
        axes are treated as time-step axes.

    Returns
    -------
    degenerate_mask : np.ndarray of bool
        True where every state is ``-inf`` (impossible data). Uses
        ``max(axis=-1) == -inf`` rather than ``~isfinite`` so NaN steps are
        excluded (NaN propagates to the max, and ``NaN == -inf`` is False).
    nan_mask : np.ndarray of bool
        True where any state is ``NaN`` or ``+inf`` — a likelihood-computation
        bug, distinct from impossible data. ``_condition_on`` lets the NaN reach
        the posterior so it stays visible; a ``+inf`` becomes one there
        (``inf - inf`` when the step is normalized by its maximum).
    """
    degenerate_mask, nan_mask = jax.device_get(
        _degenerate_and_nan_masks_device(jnp.asarray(log_likelihoods))
    )
    return degenerate_mask, nan_mask


@jax.jit
def _degenerate_and_nan_masks_device(
    log_likelihoods: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Device-side masks of ``_degenerate_and_nan_masks`` in one fused pass."""
    return (
        log_likelihoods.max(axis=-1) == -jnp.inf,
        jnp.any(jnp.isnan(log_likelihoods) | (log_likelihoods == jnp.inf), axis=-1),
    )


def _neutralize_missing(
    log_likelihoods: jax.Array, is_missing: np.ndarray | None
) -> jax.Array:
    """Zero the rows of bins marked missing, whatever a callback returned.

    Parameters
    ----------
    log_likelihoods : jax.Array, shape (n_rows, n_state_bins)
        Log likelihoods of the rows.
    is_missing : np.ndarray of bool, shape (n_rows,), or None
        Bins without observations.

    Returns
    -------
    log_likelihoods : jax.Array, shape (n_rows, n_state_bins)
    """
    if is_missing is None or not np.any(is_missing):
        return log_likelihoods
    return jnp.where(
        jnp.asarray(is_missing)[:, None],
        jnp.zeros((), log_likelihoods.dtype),
        log_likelihoods,
    )


def _accumulate_chunk_degeneracy(
    log_likelihood_chunk: ConcreteArray,
    time_inds: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Find a chunk's degenerate and NaN steps at one host sync point.

    Returns the *global* indices of the chunk's all-``-inf`` steps
    (``time_inds`` maps chunk positions to global time indices) and the
    chunk's number of NaN steps (any state ``NaN`` or ``+inf``).
    """
    degenerate_mask, nan_mask = _degenerate_and_nan_masks(log_likelihood_chunk)
    return np.asarray(time_inds)[degenerate_mask], int(nan_mask.sum())


# Algorithm names for the degeneracy and NaN diagnostics. Only the filters log
# all-``-inf`` steps here; Viterbi counts the rows it treats as uninformative in
# its scan and reports them with ``_report_viterbi_uninformative_rows``.
_ALGO_LABEL = {"filter": "filtering", "viterbi": "Viterbi decoding"}
_DEGENERATE_CONSEQUENCE = {
    "filter": "the posterior at those steps fell back to the predicted distribution",
}


def _report_viterbi_uninformative_rows(counts: jax.Array, n_total: int) -> None:
    """Log the rows a Viterbi scan treated as uninformative.

    Skipped when ``counts`` is a tracer (the pass runs under a JAX
    transformation), as the other diagnostics are.

    Parameters
    ----------
    counts : jax.Array, shape (4,)
        The second output of :func:`_viterbi_scan`: rows treated as
        uninformative, how many of them were all ``-inf``, and the steps at
        which the transition (at the first step, the initial distribution)
        was ignored (the fourth is not used).
    n_total : int
        Total steps.
    """
    if _is_traced(counts):
        return
    n_rows, n_all_impossible, n_transition_ignored = (int(c) for c in counts[:3])
    parts: list[str] = []
    arguments: list[int] = []
    if n_rows > 0:
        parts.append(
            "treated %d/%d time step(s) as uninformative (log likelihood 0 in "
            "every state) because no path of nonzero probability satisfies "
            "their log-likelihoods together with the steps after them or, at "
            "the first step, with the initial distribution (%d of them "
            "all-impossible (-inf))"
        )
        arguments += [n_rows, n_total, n_all_impossible]
    if n_transition_ignored > 0:
        parts.append(
            "ignored the transition into %d/%d time step(s) (at the first step, "
            "the initial distribution) because even so no state there could be "
            "reached with nonzero probability: the path may move through a "
            "zero-probability transition there"
        )
        arguments += [n_transition_ignored, n_total]
    if parts:
        message = f"HMM Viterbi decoding {'; it '.join(parts)}."
        logger.warning(message, *arguments)


def _check_viterbi_rows(log_likelihoods: ConcreteArray) -> int | None:
    """Count all-``-inf`` Viterbi input rows; raise on a NaN or ``+inf`` one.

    Parameters
    ----------
    log_likelihoods : array-like, shape (n_time, n_state_bins)
        Log likelihood of each time bin in each state bin.

    Returns
    -------
    n_all_impossible : int or None
        None when ``log_likelihoods`` is a JAX tracer, and nothing is checked.

    Raises
    ------
    DataError
        If a row has a NaN or ``+inf``.
    """
    ll_array = jnp.asarray(log_likelihoods)
    if _is_traced(ll_array):
        return None
    degenerate_mask, nan_mask = _degenerate_and_nan_masks(ll_array)
    _report_degenerate_and_nan_timesteps(
        0, int(nan_mask.sum()), ll_array.shape[0], context="viterbi"
    )
    return int(degenerate_mask.sum())


def _report_degenerate_and_nan_timesteps(
    n_degenerate: int,
    n_nan: int,
    n_total: int,
    *,
    marginal_log_likelihood: float | None = None,
    context: Literal["filter", "viterbi"] = "filter",
) -> None:
    """Log degenerate time steps and raise on NaN ones, on the host.

    An all-``-inf`` step is impossible data, which a decode can carry on past;
    a NaN or ``+inf`` step leaves the results undefined, so it raises, once
    the pass has counted its steps.

    The degenerate diagnostics use ``logger.warning`` (not ``warnings.warn``)
    because they are per-invocation decoding diagnostics — they should fire on
    every affected call rather than be deduplicated by the warnings filter.
    The fit-time convergence diagnostics use
    ``warnings.warn(NumericalWarning)`` instead (see ``models.base`` / the
    likelihood models).

    Parameters
    ----------
    n_degenerate, n_nan, n_total : int
        Counts of all-``-inf`` steps, NaN steps (any state ``NaN`` or
        ``+inf``), and total steps.
    marginal_log_likelihood : float, optional
        The marginal log-likelihood, for filtering paths only. When it is
        ``-inf`` yet no step was all-``-inf`` (``n_degenerate == 0``), a zero
        Bayes normalizer arose from a prediction/likelihood *support mismatch*
        or underflow (finite log-likelihoods, but the predicted state
        distribution placed ~no mass on the supported states). ``_condition_on``
        marks such steps ``-inf`` in the marginal but they are not all-``-inf``,
        so this is the only place they are surfaced. Viterbi has no marginal and
        passes ``None``.
    context : {"filter", "viterbi"}, optional
        Names the algorithm in the messages. Viterbi passes
        ``n_degenerate=0``: its scan counts and reports the rows it treats as
        uninformative itself.

    Raises
    ------
    DataError
        If ``n_nan > 0``.
    """
    label = _ALGO_LABEL[context]
    if n_degenerate > 0:
        logger.warning(
            "HMM %s encountered %d/%d time step(s) with all-impossible (-inf) "
            "log-likelihoods; %s.",
            label,
            n_degenerate,
            n_total,
            _DEGENERATE_CONSEQUENCE[context],
        )
    if n_nan > 0:
        msg = (
            f"HMM {label} encountered {n_nan}/{n_total} time step(s) with NaN or "
            "+inf log-likelihoods"
        )
        raise DataError(
            msg,
            data_name="log_likelihoods",
            expected="finite values, or -inf where a state is impossible",
            hint="This indicates a bug in the likelihood computation (e.g. a "
            "non-converged or degenerate encoding model, or a custom algorithm), "
            "not impossible data. Check the log-likelihood inputs.",
        )
    if (
        marginal_log_likelihood is not None
        and n_degenerate == 0
        and np.isneginf(marginal_log_likelihood)
    ):
        logger.warning(
            "HMM %s produced a -inf marginal log-likelihood with no all-(-inf) "
            "time step: a zero Bayes normalizer arose from a prediction/likelihood "
            "support mismatch or underflow (finite log-likelihoods, but the "
            "predicted state distribution placed ~no mass on the supported "
            "states). The affected step(s) are marked -inf in the marginal "
            "likelihood.",
            label,
        )


def _is_traced(*values: object) -> bool:
    """Whether any value is a JAX tracer (inside ``jit``, ``vmap`` or ``grad``).

    Host-side checks and diagnostics need concrete values, so they skip
    traced inputs, keeping the public passes JAX-transformable.
    """
    return any(isinstance(value, jax.core.Tracer) for value in values)


def _report_degenerate_timesteps(
    log_likelihoods: ConcreteArray,
    *,
    marginal_log_likelihood: ConcreteArray | None = None,
) -> None:
    """Log all-``-inf`` filter time steps and raise on a NaN or ``+inf`` one.

    Parameters
    ----------
    log_likelihoods : array-like
        Log-likelihood array. The last axis is the state axis.
    marginal_log_likelihood : array-like, optional
        Marginal log-likelihood; forwarded to
        ``_report_degenerate_and_nan_timesteps`` to surface support-mismatch /
        underflow steps.

    Raises
    ------
    DataError
        If any time step has a NaN or ``+inf`` log likelihood.

    Notes
    -----
    Skipped when ``log_likelihoods`` is a JAX tracer (i.e. the wrappers are
    being run inside ``jit``/``vmap``/``scan``). The diagnostics need concrete
    values (``int(jnp.sum(...))``) and warnings cannot be emitted during
    tracing, so skipping keeps the public wrappers JAX-transformable; the pure
    computation still runs.
    """
    ll_array = jnp.asarray(log_likelihoods)
    if _is_traced(ll_array):
        return
    n_total = int(np.prod(ll_array.shape[:-1])) if ll_array.ndim > 1 else 1
    degenerate_mask, nan_mask = _degenerate_and_nan_masks(ll_array)
    marginal = (
        None if marginal_log_likelihood is None else float(marginal_log_likelihood)
    )
    _report_degenerate_and_nan_timesteps(
        int(degenerate_mask.sum()),
        int(nan_mask.sum()),
        n_total,
        marginal_log_likelihood=marginal,
    )


def _safe_log(p: ConcreteArray) -> jax.Array:
    """Compute log of probabilities safely, handling zeros.

    Returns -inf for zero probabilities (valid in log space) instead of NaN.

    Parameters
    ----------
    p : jax.Array
        Probability array (may contain zeros)

    Returns
    -------
    log_p : jax.Array
        Log probabilities with -inf for zeros
    """
    # Double-where: substitute safe value into operand first
    safe_p = jnp.where(p > 0, p, 1.0)
    return jnp.where(p > 0, jnp.log(safe_p), -jnp.inf)


def _divide_safe(
    numerator: ConcreteArray, denominator: ConcreteArray, *, rounded: bool = False
) -> jax.Array:
    """Divide two arrays, setting the result to 0.0 where the denominator is 0.0.

    Parameters
    ----------
    numerator : jax.Array
        Numerator array.
    denominator : jax.Array
        Denominator array.
    rounded : bool, optional
        Divide with :func:`_divide_rounded`, correctly rounded in float32 on
        every platform. By default False, the platform's division.

    Returns
    -------
    result : jax.Array
        Element-wise division result with safe handling of zero denominators.
    """
    # Double-where: substitute safe denominator first, then select result.
    # This avoids NaN in both forward pass and gradients.
    safe_denominator = jnp.where(denominator != 0.0, denominator, 1.0)
    quotient = (
        _divide_rounded(jnp.asarray(numerator), safe_denominator)
        if rounded
        else numerator / safe_denominator
    )
    return jnp.where(denominator != 0.0, quotient, 0.0)


def _split_float32(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Split float32 ``x`` into ``hi + lo``, each with at most 12 significant bits.

    ``hi`` is ``x`` with the low 12 bits of its significand cleared, and
    ``lo = x - hi`` is exact. Taken on the bits, not by Veltkamp's
    ``c - (c - x)`` with ``c = 4097 * x``, which an FMA contraction of
    ``c - x`` would break. A product of two halves has at most 24 bits, so it
    is exact in float32 (barring underflow).
    """
    bits = jax.lax.bitcast_convert_type(x, jnp.uint32) & np.uint32(0xFFFFF000)
    hi = jax.lax.bitcast_convert_type(bits, jnp.float32)
    return hi, x - hi


def _two_sum(x: jax.Array, y: jax.Array) -> tuple[jax.Array, jax.Array]:
    """``x + y`` rounded and its rounding error, exactly (Knuth's TwoSum)."""
    total = x + y
    y_part = total - x
    return total, (x - (total - y_part)) + (y - y_part)


_FLOAT32_SIGN = np.uint32(0x80000000)
_FLOAT32_EXPONENT = np.uint32(0x7F800000)
_FLOAT32_FRACTION = np.uint32(0x007FFFFF)
_FLOAT32_ONE = np.uint32(0x3F800000)


def _float32_significand_and_exponent(
    x: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """``|x| = significand * 2**exponent``, ``significand`` in ``[1, 2)``, exactly.

    For finite nonzero float32 ``x``, subnormal included. Taken on the bits,
    so it holds where a CPU treats subnormal inputs to float arithmetic as
    zero.

    Returns
    -------
    significand : jax.Array
        float32, in ``[1, 2)`` (meaningless for zero, infinities and NaN).
    exponent : jax.Array
        int32, in ``[-149, 127]``; -150 for zero, 128 for infinities and NaN.
    """
    bits = jax.lax.bitcast_convert_type(x, jnp.uint32)
    biased = ((bits & _FLOAT32_EXPONENT) >> 23).astype(jnp.int32)
    fraction = bits & _FLOAT32_FRACTION
    # A subnormal's fraction shifted until its leading one is the implicit bit.
    shift = jax.lax.clz(fraction) - np.uint32(8)
    subnormal = biased == 0
    fraction = jnp.where(subnormal, (fraction << shift) & _FLOAT32_FRACTION, fraction)
    exponent = jnp.where(subnormal, -126 - shift.astype(jnp.int32), biased - 127)
    significand = jax.lax.bitcast_convert_type(fraction | _FLOAT32_ONE, jnp.float32)
    return significand, exponent


def _refine_float32_quotient(
    numerator: jax.Array, denominator: jax.Array, approximate: jax.Array
) -> jax.Array:
    """Round ``numerator / denominator`` to the nearest float32, from an approximation.

    For ``numerator`` and ``denominator`` in ``[1, 2)`` and ``approximate``
    within a relative ``2**-7`` of their quotient (so at least ``2**16``
    units in the last place; a GPU's division is within 2). One Newton step
    from ``approximate`` leaves the correctly rounded quotient or a
    neighbour of it; then one unit toward the true quotient if that passes
    the midpoint between them, decided by the exact sign of the residual
    there (a quotient of two floats is never a midpoint).

    Error bounds, with the quotient ``q`` in ``(1/2, 2)``; the gap between
    float32 values on either side of ``q`` is at least ``2**-25 q``:

    - Residuals ``numerator - x * denominator`` are summed from the products
      of 12-bit halves (:func:`_split_float32`), each exact. Every term is a
      multiple of ``2**-49`` and below 4 in magnitude, so nothing is
      subnormal (flushed to zero on CPU) and nothing overflows.
    - Newton step: each partial sum of the residual of ``approximate`` is
      below the residual plus ``2**-8``, so summed plainly it is off by at
      most ``2**-22`` of the residual plus ``2**-30``. Divided by the
      denominator (a GPU's division is within ``2**-22`` relative) and added,
      the step lands within ``2**-20.4 |approximate - q| + 2**-30`` of ``q``
      before rounding: for the largest tolerated error, ``2**-7 q``, within
      ``2**-27 q``, under half the gap on either side. So the rounded step is
      within one gap of ``q``.
    - The direction toward ``q`` is the sign of the plainly summed residual
      there. It can be wrong only where ``q`` is within about ``2**-30`` of
      the step, which is then the correctly rounded quotient, and the
      midpoint test, on the wrong side, keeps it.
    - The midpoint's residual is ``numerator`` minus the four products minus
      half the gap times the denominator (a power of two times it, exact).
      ``numerator`` minus the leading product is exact (Sterbenz: they are
      within a factor of two). The rest are added with TwoSum
      (:func:`_two_sum`), which is exact; its rounding errors are multiples
      of ``2**-49`` below ``2**-32``, so their plain sum is exact too, and
      the final sum's sign is the exact residual's.

    No product is inexact, so the result is the same where XLA contracts a
    multiply and an add into an FMA (it does on CPU).

    Parameters
    ----------
    numerator, denominator : jax.Array
        float32, in ``[1, 2)``, of the same shape.
    approximate : jax.Array
        float32, positive, approximately ``numerator / denominator``.

    Returns
    -------
    quotient : jax.Array
        float32, in ``[1/2, 2]``.
    """
    d_hi, d_lo = _split_float32(denominator)

    def products(quotient: jax.Array) -> tuple[jax.Array, ...]:
        q_hi, q_lo = _split_float32(quotient)
        return q_hi * d_hi, q_hi * d_lo, q_lo * d_hi, q_lo * d_lo

    def residual(quotient: jax.Array) -> jax.Array:
        leading, *rest = products(quotient)
        total = numerator - leading
        for term in rest:
            total = total - term
        return total

    quotient = approximate + residual(approximate) / denominator
    # The neighbour toward the true quotient, on the bits.
    above = residual(quotient) > 0
    bits = jax.lax.bitcast_convert_type(quotient, jnp.uint32)
    neighbour = jax.lax.bitcast_convert_type(
        jnp.where(above, bits + np.uint32(1), bits - np.uint32(1)), jnp.float32
    )
    half_gap = (neighbour - quotient) * np.float32(0.5)
    leading, *rest = products(quotient)
    total = numerator - leading
    error = jnp.zeros_like(total)
    for term in (*rest, half_gap * denominator):
        total, term_error = _two_sum(total, -term)
        error = error + term_error
    at_midpoint = total + error
    # Past the midpoint, the true quotient is still on the neighbour's side.
    past_midpoint = jnp.where(above, at_midpoint > 0, at_midpoint < 0)
    return jnp.where(past_midpoint, neighbour, quotient)


@jax.custom_jvp
def _divide_correctly_rounded_float32(
    numerator: jax.Array, denominator: jax.Array
) -> jax.Array:
    """``numerator / denominator`` rounded to nearest, in float32, on any platform.

    XLA compiles a float32 division for NVIDIA GPUs to ``div.full.f32``,
    which is not correctly rounded: about 30% of quotients are off by up to 2
    units in the last place, and ``x / x`` is not 1 for about 16% of ``x``
    (``0.499 / 0.499`` gives ``1 - 2**-24``). This scales each operand by a
    power of two into ``[1, 2)`` (on the bits, exactly, subnormals included),
    divides those, corrects the quotient (:func:`_refine_float32_quotient`),
    and puts the exponents back on the bits. A power of two commutes with
    rounding wherever the result is a normal number, so that is the float32
    nearest ``numerator / denominator``; where the rounded quotient is past
    the largest float32 it is an infinity, as the true quotient rounds to.

    The plain quotient is returned only where an operand is zero, infinite
    or NaN, or where the correctly rounded quotient is below the smallest
    normal float32 (subnormal or zero, which a CPU flushes). That test is on
    the correctly rounded quotient, not on an approximate one. The
    derivative is that of the plain quotient.

    Parameters
    ----------
    numerator, denominator : jax.Array
        float32 arrays of the same shape.

    Returns
    -------
    quotient : jax.Array
    """
    plain = numerator / denominator
    numerator_bits = jax.lax.bitcast_convert_type(numerator, jnp.uint32)
    denominator_bits = jax.lax.bitcast_convert_type(denominator, jnp.uint32)
    numerator_significand, numerator_exponent = _float32_significand_and_exponent(
        numerator
    )
    denominator_significand, denominator_exponent = _float32_significand_and_exponent(
        denominator
    )
    scaled = _refine_float32_quotient(
        numerator_significand,
        denominator_significand,
        numerator_significand / denominator_significand,
    )
    scaled_bits = jax.lax.bitcast_convert_type(scaled, jnp.uint32)
    exponent = (
        ((scaled_bits >> 23).astype(jnp.int32) - 127)
        + numerator_exponent
        - denominator_exponent
    )
    magnitude = jnp.where(
        exponent > 127,
        _FLOAT32_EXPONENT,
        ((exponent + 127).astype(jnp.uint32) << 23) | (scaled_bits & _FLOAT32_FRACTION),
    )
    sign = (numerator_bits ^ denominator_bits) & _FLOAT32_SIGN
    quotient = jax.lax.bitcast_convert_type(sign | magnitude, jnp.float32)
    # Zero, infinities and NaN told apart by the exponents, not by testing
    # the bits against zero, which XLA on CPU compiles to a float comparison
    # that takes a subnormal for zero.
    corrected = (
        (numerator_exponent > -150)
        & (numerator_exponent < 128)
        & (denominator_exponent > -150)
        & (denominator_exponent < 128)
        & (exponent >= -126)
    )
    return jnp.where(corrected, quotient, plain)


@_divide_correctly_rounded_float32.defjvp
def _divide_correctly_rounded_float32_jvp(
    primals: tuple[jax.Array, jax.Array], tangents: tuple[jax.Array, jax.Array]
) -> tuple[jax.Array, jax.Array]:
    numerator, denominator = primals
    d_numerator, d_denominator = tangents
    quotient = _divide_correctly_rounded_float32(numerator, denominator)
    return quotient, (d_numerator - quotient * d_denominator) / denominator


def _divide_rounded(numerator: jax.Array, denominator: jax.Array) -> jax.Array:
    """``numerator / denominator``, correctly rounded in float32 on every platform.

    A CPU's float32 division is already correctly rounded, so there it is the
    plain quotient. Elsewhere float32 takes
    :func:`_divide_correctly_rounded_float32`; other dtypes divide plainly.
    """
    if jnp.result_type(numerator, denominator) != jnp.float32:
        return numerator / denominator
    numerator = jnp.asarray(numerator, jnp.float32)
    denominator = jnp.asarray(denominator, jnp.float32)
    return cast(
        jax.Array,
        jax.lax.platform_dependent(
            numerator,
            denominator,
            cpu=lambda a, b: a / b,
            default=_divide_correctly_rounded_float32,
        ),
    )


def _log2_max_ratio(
    numerator: jax.Array, denominator: jax.Array, axis: int | None = None
) -> jax.Array:
    """Largest ``log2(numerator / denominator)`` over ``axis``, without dividing.

    Taken over the entries where both are positive, and ``-inf`` where there
    are none. A smoothed probability over a subnormal prediction can exceed
    the floating-point range (``0.02 / 6e-41`` is ``3e38``), so the scale
    that keeps such ratios in range has to come from the logarithms.

    Parameters
    ----------
    numerator, denominator : jax.Array
        Nonnegative arrays of the same shape.
    axis : int, optional
        Axis to reduce; by default all of them.

    Returns
    -------
    log2_max : jax.Array
    """
    positive = (numerator > 0) & (denominator > 0)
    log2_ratio = jnp.log2(jnp.where(positive, numerator, 1.0)) - jnp.log2(
        jnp.where(positive, denominator, 1.0)
    )
    return jnp.max(jnp.where(positive, log2_ratio, -jnp.inf), axis=axis)


def _ratio_exponent(numerator: jax.Array, denominator: jax.Array) -> jax.Array:
    """Power of two that keeps ``numerator / denominator / 2**e`` in range.

    The smallest ``e >= 0`` that brings the largest ratio to at most
    ``2**(maxexp - 8)``, leaving 256x for the transition products that sum
    the ratios. It is 0, so nothing changes, unless a ratio would come within
    that margin of overflowing; it is at most ``maxexp - 2`` so that ``2**e``
    and ``2**-e`` are both normal numbers.

    Parameters
    ----------
    numerator, denominator : jax.Array, shape (n_state_bins,)
        Nonnegative.

    Returns
    -------
    exponent : jax.Array of int32, shape ()
    """
    info = finfo(numerator.dtype)
    exponent = jnp.ceil(_log2_max_ratio(numerator, denominator) - (info.maxexp - 8))
    return jnp.clip(exponent, 0, info.maxexp - 2).astype(jnp.int32)


# Time steps per scan iteration in the dense filter and smoother. On GPU each
# step is a few small kernels, so the per-iteration loop overhead dominates
# small state spaces: unrolling 8 steps made 514-bin scans 1.7x faster on an
# A100 (21.7 -> 12.6 us per filter step) with no change on CPU. Larger unrolls
# compile more slowly without further gain.
_HMM_SCAN_UNROLL = 8

# Rows per block of the filter scan. One row the shifted step cannot condition
# makes its whole block run again, and the scan's temporaries are a few blocks
# of rows: smaller blocks cost less of both, larger ones run fewer outer trips.
_FILTER_BLOCK_ROWS = 256


def _scan_length(xs: Any) -> int:
    """Shared leading length of the scanned inputs, refused if they disagree.

    As ``lax.scan`` refuses them: the row helpers slice their inputs with
    ``dynamic_slice``, which clamps a slice past the end of a shorter input
    and would silently reuse its last rows.

    Parameters
    ----------
    xs : pytree of arrays, each with a leading (n_rows,) axis
        Per-row inputs; ``None`` leaves are ignored.

    Returns
    -------
    n_rows : int
        The leading length of every leaf.

    Raises
    ------
    ValueError
        If the leaves' leading lengths differ.
    """
    lengths = {x.shape[0] for x in jax.tree.leaves(xs)}
    if len(lengths) != 1:
        msg = f"scan got values with different leading axis sizes: {sorted(lengths)}"
        raise ValueError(msg)
    (n_rows,) = lengths
    return int(n_rows)


def _settled_carry(
    step: Callable[[Any, Any], tuple[Any, Any]], init: Any, xs: Any
) -> Any:
    """``init`` cast to the carry types ``step`` returns when given them.

    A carry leaf can take its dtype from another leaf of the incoming carry
    (the filter's evidence follows its predicted row), so one cast can
    change what the step returns. Each pass promotes a leaf or ends; a
    leaf's dtype only widens, so a few passes per leaf settle it. A leaf
    already of its type, weak or not, is kept as given, as ``lax.scan``
    keeps it (a weakly typed carry leaf promotes differently); one that is
    promoted is cast from ``init``, so it is rounded only to its final dtype.

    Parameters
    ----------
    step : callable
        ``step(carry, row) -> (carry, output)``, as for ``lax.scan``.
    init : pytree
        Initial carry.
    xs : pytree of arrays, each with a leading (n_rows,) axis
        Per-row inputs; only their trailing shapes and dtypes are read, so
        there may be no rows.

    Returns
    -------
    carry : pytree
        ``init``, with each leaf of the type ``step`` returns for it.
    """

    def kind(leaf: Any) -> tuple[Any, bool]:
        aval = jax.typeof(leaf)
        return aval.dtype, aval.weak_type

    def one_step(carry: Any, rows: Any) -> tuple[Any, Any]:
        # On a row of the right types, not a row of ``xs``: there need be none.
        return step(
            carry, jax.tree.map(lambda x: jnp.zeros(x.shape[1:], x.dtype), rows)
        )

    init_leaves, init_structure = jax.tree.flatten(init)
    init_kinds = [kind(leaf) for leaf in init_leaves]
    carry = init
    for _ in range(4 * len(init_leaves) + 1):
        # Abstractly, so that the step adds nothing to the program.
        carry_type, _ = jax.eval_shape(one_step, carry, xs)
        wanted = [(t.dtype, t.weak_type) for t in jax.tree.leaves(carry_type)]
        given = [kind(leaf) for leaf in jax.tree.leaves(carry)]
        carry = jax.tree.unflatten(
            init_structure,
            [
                leaf if have == want else jnp.asarray(leaf, want[0])
                for leaf, have, want in zip(
                    init_leaves, init_kinds, wanted, strict=True
                )
            ],
        )
        if given == wanted:
            break
    return carry


def _scan_blocks(
    scan_block: Callable[[Any, Any, int], tuple[Any, Any]],
    init: Any,
    xs: Any,
    *,
    block_rows: int,
    reverse: bool = False,
) -> tuple[Any, Any]:
    """Scan over rows one block at a time, writing each block's outputs in place.

    The rows are cut into blocks of ``block_rows`` and ``scan_block`` is run
    on the blocks in row order (the last block first with ``reverse``). Each
    block's outputs are written into outputs allocated at their full length,
    so the temporaries of ``scan_block`` are the size of a block, not of the
    recording, and no output is copied to join the blocks. The short block,
    when the row count is not a multiple of the block, is the first in scan
    order, so that XLA writes it as it allocates the outputs (one ``pad``)
    instead of copying the loop's result to update it, and is run with an
    unroll of 1. Fewer rows than one block are a single call, with an unroll
    of ``_HMM_SCAN_UNROLL``.

    Parameters
    ----------
    scan_block : callable
        ``scan_block(carry, block, unroll) -> (carry, rows)``: steps through
        the consecutive rows ``block`` of ``xs`` (any number of them, given
        in row order) and returns their outputs with the same leading axis,
        in row order. ``reverse`` is not passed to it: with ``reverse`` it
        must step through its rows from the last to the first itself.
        ``unroll`` is a hint, the unroll its row loop should use.
    init : pytree
        Initial carry, already of the types ``scan_block`` returns (see
        :func:`_settled_carry`).
    xs : pytree of arrays, each with a leading (n_rows,) axis
        Per-row inputs; ``None`` leaves are passed through.
    block_rows : int
        Rows per block.
    reverse : bool, optional
        Run from the last block to the first.

    Returns
    -------
    carry : pytree
        The carry after the last block.
    outputs : pytree of arrays, each with a leading (n_rows,) axis
        The per-row outputs, in row order.
    """
    n_rows = _scan_length(xs)
    n_blocks, n_short = divmod(n_rows, block_rows)
    if n_blocks == 0:
        return scan_block(init, xs, _HMM_SCAN_UNROLL)

    # Abstractly, so that reading the first row adds nothing to the program.
    _, output_type = jax.eval_shape(
        lambda carry, xs: scan_block(carry, jax.tree.map(lambda x: x[:1], xs), 1),
        init,
        xs,
    )
    outputs = jax.tree.map(
        lambda t: jnp.zeros((n_rows, *t.shape[1:]), t.dtype), output_type
    )

    def run_block(
        carry: Any, outputs: Any, start: Any, n: int, unroll: int
    ) -> tuple[Any, Any]:
        """Step through rows ``start`` to ``start + n`` and store their outputs."""
        # ``start`` is never negative; saying so spares the compiled program
        # the index wrap-around arithmetic of every slice and write.
        block = jax.tree.map(
            lambda x: jax.lax.dynamic_slice(
                x,
                (start, *([0] * (x.ndim - 1))),
                (n, *x.shape[1:]),
                allow_negative_indices=False,
            ),
            xs,
        )
        carry, rows = scan_block(carry, block, unroll)
        outputs = jax.tree.map(
            lambda out, rows: jax.lax.dynamic_update_slice(
                out,
                rows,
                (start, *([0] * (out.ndim - 1))),
                allow_negative_indices=False,
            ),
            outputs,
            rows,
        )
        return carry, outputs

    carry = init
    if n_short:
        # The short block is the first in scan order: the first rows, or the
        # last in reverse. Not unrolled, so its step is compiled once here
        # instead of once per unrolled copy.
        carry, outputs = run_block(
            carry, outputs, n_blocks * block_rows if reverse else 0, n_short, 1
        )

    # A scan over the blocks, not a while_loop, which is not
    # reverse-differentiable. The start row is carried with the outputs:
    # scanned over, it would be read from an array on every trip.
    stride = -block_rows if reverse else block_rows
    first_start = (n_blocks - 1) * block_rows if reverse else n_short

    def trip(
        state: tuple[jax.Array, Any, Any], _: None
    ) -> tuple[tuple[jax.Array, Any, Any], None]:
        start, carry, outputs = state
        carry, outputs = run_block(carry, outputs, start, block_rows, _HMM_SCAN_UNROLL)
        return (start + stride, carry, outputs), None

    (_, carry, outputs), _ = jax.lax.scan(
        trip, (jnp.asarray(first_start), carry, outputs), None, length=n_blocks
    )
    return carry, outputs


def _scan_rows(
    step: Callable[[Any, Any], tuple[Any, Any]],
    init: Any,
    xs: Any,
    *,
    reverse: bool = False,
) -> tuple[Any, Any]:
    """``lax.scan`` over rows, unrolled, without a copy for the leftover rows.

    ``jax.lax.scan(step, init, xs, reverse=reverse, unroll=_HMM_SCAN_UNROLL)``
    runs the rows left over after its last full trip outside the loop and
    concatenates their outputs onto the stacked outputs: a copy of every
    per-row output whenever the row count is not a multiple of the unroll.
    Here each trip is a block of :func:`_scan_blocks`, whose outputs are
    allocated at their full length and written in place, and the leftover
    rows are its short block.

    The steps run in row order (reversed with ``reverse``), as in
    ``lax.scan``; floating-point results can differ from it in the last
    place, as they do between unrolls, because the step is compiled in a
    different program.

    Parameters
    ----------
    step : callable
        ``step(carry, row) -> (carry, output)``, as for ``lax.scan``.
    init : pytree
        Initial carry. Its leaves take the dtypes of the carry ``step``
        returns (:func:`_settled_carry`), so a Python scalar may start a
        carried array total.
    xs : pytree of arrays, each with a leading (n_rows,) axis
        Per-row inputs; ``None`` leaves are passed through.
    reverse : bool, optional
        Run from the last row to the first.

    Returns
    -------
    carry : pytree
        The carry after the last step.
    outputs : pytree of arrays, each with a leading (n_rows,) axis
        The per-row outputs, in row order.
    """
    unroll = _HMM_SCAN_UNROLL
    n_rows = _scan_length(xs)
    carry = _settled_carry(step, init, xs)
    n_trips, n_leftover = divmod(n_rows, unroll)
    if n_leftover == 0 or n_trips == 0:
        return jax.lax.scan(step, carry, xs, reverse=reverse, unroll=unroll)

    def scan_block(carry: Any, block: Any, _unroll: int) -> tuple[Any, Any]:
        # Every row of a block is its own copy of the step, as lax.scan's
        # unroll makes them.
        n = jax.tree.leaves(block)[0].shape[0]
        rows: list[Any] = [None] * n
        for k in reversed(range(n)) if reverse else range(n):
            carry, rows[k] = step(carry, jax.tree.map(lambda x, k=k: x[k], block))
        return carry, jax.tree.map(lambda *rows: jnp.stack(rows), *rows)

    return _scan_blocks(scan_block, carry, xs, block_rows=unroll, reverse=reverse)


## Transition operators and the shared passes ##
# Every HMM pass (filter, smoother, Viterbi) has one scan body below. The
# transition model enters only through an operator: the filter and smoother
# need ``TransitionProducts``, and the smoother's transition statistics need a
# full ``TransitionOperator``. Viterbi uses the dense operators' ``log()``
# twin, whose ``scores`` gives the max-plus terms.


@runtime_checkable
class TransitionProducts(Protocol):
    """Products with a joint transition ``T`` between state bins.

    The minimum interface of an operator for filtering and smoothing: the
    passes see the transition model only through these products, so a
    structured operator never has to build ``T``. An operator is a registered
    JAX pytree whose methods are pure JAX. ``weight`` is None for a stationary
    operator or the row's (n_states, n_states) discrete transition matrix,
    which scales ``T[i, j]`` by ``weight[s_i, s_j]`` (``s`` the discrete state
    of each bin); the checkpointed driver checks the rows on that convention.
    Expected discrete transition counts need a :class:`TransitionOperator`.
    """

    def forward(
        self, probabilities: jax.Array, weight: jax.Array | None, /
    ) -> jax.Array:
        """``probabilities @ T``, shape (n_state_bins,)."""
        ...

    def backward(self, values: jax.Array, weight: jax.Array | None, /) -> jax.Array:
        """``T @ values``, shape (n_state_bins,)."""
        ...


@runtime_checkable
class TransitionOperator(TransitionProducts, Protocol):
    """Transition products plus the per-state-pair terms of EM's statistics.

    The interface an operator needs when the smoother also returns expected
    discrete transition counts. An implementer must define ``forward``,
    ``backward`` and ``pair_products``. ``backward_and_pairs`` is inherited,
    unfused, only by a class that subclasses this protocol; a class that
    satisfies it structurally, without subclassing, must define it too. An
    operator that shares work between the two products overrides it.

    Implementers are the dense ``_StationaryTransition`` and
    ``_CovariateTransition`` here and the structured
    ``BlockTransitionOperator`` and ``FusedBlockTransition`` in
    ``transition_operators``.
    """

    def pair_products(
        self, filtered: jax.Array, ratio: jax.Array, weight: jax.Array | None, /
    ) -> jax.Array:
        """Per discrete-state-pair terms of ``filtered * (T @ ratio)``.

        With a filtered row and the smoother ratio ``smoothed_{t+1} /
        predicted_{t+1}`` these are one step's expected discrete transition
        counts, shape (n_states, n_states), before the smoother divides them
        by ``sum(filtered * backward(ratio))``.

        Multiply as ``backward`` does, not as ``(filtered @ T) * ratio``: the
        two orders differ where products underflow, and only the first sums
        to ``sum(filtered * backward(ratio))`` there.
        """
        ...

    def backward_and_pairs(
        self, values: jax.Array, filtered: jax.Array, weight: jax.Array | None, /
    ) -> tuple[jax.Array, jax.Array]:
        """``backward(values)`` and ``pair_products(filtered, values)``.

        Returns
        -------
        backward : jax.Array, shape (n_state_bins,)
        pairs : jax.Array, shape (n_states, n_states)
        """
        return self.backward(values, weight), self.pair_products(
            filtered, values, weight
        )


def _state_one_hot(
    state_ind: ConcreteArray, n_states: int, dtype: DTypeLike
) -> jax.Array:
    """One-hot discrete-state membership of each state bin.

    Parameters
    ----------
    state_ind : jax.Array, shape (n_state_bins,)
        Maps each state bin to its discrete state.
    n_states : int
        Number of discrete states.
    dtype : dtype
        Dtype of the returned one-hot matrix.

    Returns
    -------
    one_hot : jax.Array, shape (n_states, n_state_bins)
    """
    return (state_ind[None, :] == jnp.arange(n_states)[:, None]).astype(dtype)


# Most discrete states for which an accelerator sums the transition statistics
# as a reduction instead of a matrix product (see ``_state_pair_sums``).
_PAIR_SUM_MAX_STATES = 32


def _state_pair_sums(
    one_hot: ConcreteArray, filtered: ConcreteArray, per_target: ConcreteArray
) -> jax.Array:
    """Sum ``filtered[:, None] * per_target`` over each source state's bins.

    Parameters
    ----------
    one_hot : array, shape (n_states, n_state_bins)
        Discrete-state membership of each state bin.
    filtered : array, shape (n_state_bins,)
        One filtered row.
    per_target : array, shape (n_state_bins, n_states)
        The backward product into each target state.

    Returns
    -------
    sums : jax.Array, shape (n_states, n_states)
        ``(one_hot * filtered) @ per_target``.
    """
    # On an accelerator with few states, a second matrix product per step
    # costs more than the same sums as a reduction over each source state's
    # bins. The reduction has a term per (source state, bin, target state),
    # which a CPU holds in memory and which outgrows the product as states
    # are added. The device is the default backend's, as elsewhere in the
    # package: a pass placed on the CPU of a host whose default backend is an
    # accelerator takes the reduction too.
    if jax.default_backend() != "cpu" and one_hot.shape[0] <= _PAIR_SUM_MAX_STATES:
        return jnp.sum(one_hot[:, :, None] * (filtered[:, None] * per_target), axis=1)
    return jnp.matmul(
        one_hot * filtered, per_target, precision=jax.lax.Precision.HIGHEST
    )


def _covariate_forward_product(
    probs: ConcreteArray,
    discrete_transition_matrix_t: ConcreteArray,
    continuous_transition_matrix: ConcreteArray,
    state_ind: ConcreteArray,
    one_hot: ConcreteArray,
) -> jax.Array:
    """Propagate probabilities forward through one covariate-dependent step.

    Computes ``probs @ T`` for the joint transition
    ``T[i, j] = C[i, j] * D[s_i, s_j]`` without building ``T``: grouping the
    source bins by discrete state ``k`` gives
    ``out[j] = sum_k D[k, s_j] * (probs * (s == k)) @ C[:, j]``, so each step
    reads ``C`` once in a single (n_states, n_state_bins) matrix product.

    Parameters
    ----------
    probs : jax.Array, shape (n_state_bins,)
        Probability of each state bin before the step.
    discrete_transition_matrix_t : jax.Array, shape (n_states, n_states)
        Discrete transition matrix ``D`` of this step.
    continuous_transition_matrix : jax.Array, shape (n_state_bins, n_state_bins)
        Continuous transition matrix ``C`` of this step.
    state_ind : jax.Array, shape (n_state_bins,)
        Maps each state bin to its discrete state.
    one_hot : jax.Array, shape (n_states, n_state_bins)
        ``_state_one_hot(state_ind, n_states, dtype)``.

    Returns
    -------
    propagated : jax.Array, shape (n_state_bins,)
    """
    # HIGHEST: the default CUDA precision (TF32) would round these products.
    per_state = jnp.matmul(
        one_hot * probs,
        continuous_transition_matrix,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.sum(discrete_transition_matrix_t[:, state_ind] * per_state, axis=0)


def _covariate_backward_product(
    values: ConcreteArray,
    discrete_transition_matrix_t: ConcreteArray,
    continuous_transition_matrix: ConcreteArray,
    state_ind: ConcreteArray,
    one_hot: ConcreteArray,
) -> tuple[jax.Array, jax.Array]:
    """Pull values backward through one covariate-dependent step.

    Computes ``T @ values`` for ``T[i, j] = C[i, j] * D[s_i, s_j]`` without
    building ``T``: ``out[i] = sum_k D[s_i, k] * C[i, :] @ (values * (s == k))``.
    The products with ``C``, one per target state, are returned too: the
    smoother's transition statistics are sums of them.

    Parameters
    ----------
    values : jax.Array, shape (n_state_bins,)
        Value of each state bin at the next time step.
    discrete_transition_matrix_t : jax.Array, shape (n_states, n_states)
        Discrete transition matrix ``D`` of this step.
    continuous_transition_matrix : jax.Array, shape (n_state_bins, n_state_bins)
        Continuous transition matrix ``C`` of this step.
    state_ind : jax.Array, shape (n_state_bins,)
        Maps each state bin to its discrete state.
    one_hot : jax.Array, shape (n_states, n_state_bins)
        ``_state_one_hot(state_ind, n_states, dtype)``.

    Returns
    -------
    pulled : jax.Array, shape (n_state_bins,)
    per_target : jax.Array, shape (n_state_bins, n_states)
        ``C @ (values * (s == k))`` for each target state ``k``.
    """
    per_target = jnp.matmul(
        continuous_transition_matrix,
        (one_hot * values).T,
        precision=jax.lax.Precision.HIGHEST,
    )
    pulled = jnp.sum(discrete_transition_matrix_t[state_ind, :] * per_target, axis=1)
    return pulled, per_target


class _LogStationaryTransition(NamedTuple):
    """Log-domain twin of :class:`_StationaryTransition` for Viterbi.

    Attributes
    ----------
    log_matrix : jax.Array, shape (n_state_bins, n_state_bins)
    enterable : jax.Array of bool, shape (n_state_bins,)
        Whether any state moves to each state with nonzero probability.
    """

    log_matrix: jax.Array
    enterable: jax.Array

    @classmethod
    def create(cls, log_matrix: jax.Array) -> "_LogStationaryTransition":
        """Operator for ``log_matrix``, its enterable states precomputed."""
        return cls(log_matrix, jnp.any(~jnp.isneginf(log_matrix), axis=0))

    def scores(
        self,
        best_next_score: jax.Array,
        next_log_likelihood: jax.Array,
        log_weight: None,  # noqa: ARG002 -- operator interface
    ) -> jax.Array:
        """Max-plus terms ``log T[i, j] + best_next[j] + ll_next[j]``.

        Returns
        -------
        scores : jax.Array, shape (n_state_bins, n_state_bins)
        """
        return self.log_matrix + best_next_score + next_log_likelihood

    def enterable_states(self, log_weight: None) -> jax.Array:  # noqa: ARG002
        """Whether any state moves to each state, shape (n_state_bins,)."""
        return self.enterable


class _LogCovariateTransition(NamedTuple):
    """Log-domain twin of :class:`_CovariateTransition` for Viterbi.

    Attributes
    ----------
    log_continuous : jax.Array, shape (n_state_bins, n_state_bins)
    state_ind : jax.Array, shape (n_state_bins,)
    enterable_by_source_state : jax.Array of bool, shape (n_states, n_state_bins)
        Whether any bin of each discrete state moves to each state bin under
        the continuous transition alone.
    """

    log_continuous: jax.Array
    state_ind: jax.Array
    enterable_by_source_state: jax.Array

    @classmethod
    def create(
        cls, log_continuous: jax.Array, state_ind: jax.Array, one_hot: jax.Array
    ) -> "_LogCovariateTransition":
        """Operator for ``log_continuous``, its enterable states precomputed.

        ``one_hot`` is ``_state_one_hot(state_ind, n_states, dtype)``.
        """
        moves = (~jnp.isneginf(log_continuous)).astype(one_hot.dtype)
        enterable = jnp.matmul(one_hot, moves, precision=jax.lax.Precision.HIGHEST)
        return cls(log_continuous, state_ind, enterable > 0)

    def enterable_states(self, log_weight: jax.Array) -> jax.Array:
        """Whether any state moves to each state this row, (n_state_bins,).

        State ``j`` can be entered from a bin of discrete state ``k`` when
        the continuous transition allows it and ``D[k, s_j] > 0``.
        """
        allowed = ~jnp.isneginf(log_weight[:, self.state_ind])
        return jnp.any(allowed & self.enterable_by_source_state, axis=0)

    def scores(
        self,
        best_next_score: jax.Array,
        next_log_likelihood: jax.Array,
        log_weight: jax.Array,
    ) -> jax.Array:
        """Max-plus terms ``log C[i, j] + log D[s_i, s_j] + next[j]``.

        ``log D[s_i, s_j] + next[j]`` depends on ``i`` only through ``s_i``,
        so it is built per source state, (n_states, n_state_bins), and whole
        rows are gathered: a row gather is ~2x faster on CPU than the
        elementwise ``D[s_i, s_j]`` gather.

        Returns
        -------
        scores : jax.Array, shape (n_state_bins, n_state_bins)
        """
        next_score_by_source_state = (
            log_weight[:, self.state_ind] + best_next_score + next_log_likelihood
        )
        return self.log_continuous + next_score_by_source_state[self.state_ind]


@jax.tree_util.register_pytree_node_class
class _StationaryTransition(TransitionOperator):
    """Time-invariant joint transition between state bins, ``T[i, j]``.

    Parameters
    ----------
    matrix : jax.Array, shape (n_state_bins, n_state_bins)
    state_ind : jax.Array, shape (n_state_bins,), optional
        Discrete state of each bin; only ``pair_products`` needs it.
    n_states : int, optional
        Number of discrete states; only ``pair_products`` needs it.

    Notes
    -----
    The products use ``Precision.HIGHEST``, as the covariate and structured
    operators do: the default CUDA precision (TF32) would round them, so the
    paths would disagree on GPU. On CPU the precision has no effect.
    """

    def __init__(
        self,
        matrix: ConcreteArray,
        state_ind: jax.Array | None = None,
        n_states: int | None = None,
    ) -> None:
        self.matrix, self.state_ind, self.n_states = matrix, state_ind, n_states

    def forward(
        self, probabilities: jax.Array, weight: jax.Array | None = None
    ) -> jax.Array:
        """``probabilities @ T``, shape (n_state_bins,)."""
        _reject_weight(weight)
        return jnp.matmul(
            probabilities, self.matrix, precision=jax.lax.Precision.HIGHEST
        )

    def backward(self, values: jax.Array, weight: jax.Array | None = None) -> jax.Array:
        """``T @ values``, shape (n_state_bins,)."""
        _reject_weight(weight)
        return jnp.matmul(self.matrix, values, precision=jax.lax.Precision.HIGHEST)

    def pair_products(
        self, filtered: jax.Array, ratio: jax.Array, weight: jax.Array | None = None
    ) -> jax.Array:
        """Per-state-pair terms of ``filtered * (T @ ratio)``, (n_states, n_states)."""
        _reject_weight(weight)
        if self.state_ind is None or self.n_states is None:
            msg = "pair_products needs state_ind and n_states"
            raise ValueError(msg)
        one_hot = _state_one_hot(self.state_ind, self.n_states, filtered.dtype)
        # ``T @ ratio`` split by target state, the products ``backward``
        # takes: where those underflow, these lose the same terms.
        per_target = jnp.matmul(
            self.matrix, (one_hot * ratio).T, precision=jax.lax.Precision.HIGHEST
        )
        return _state_pair_sums(one_hot, filtered, per_target)

    def log(self) -> _LogStationaryTransition:
        """Log-domain twin for Viterbi."""
        return _LogStationaryTransition.create(_safe_log(self.matrix))

    def tree_flatten(
        self,
    ) -> tuple[tuple[ConcreteArray, jax.Array | None], int | None]:
        return (self.matrix, self.state_ind), self.n_states

    @classmethod
    def tree_unflatten(
        cls,
        aux: int | None,
        children: tuple[ConcreteArray, jax.Array | None],
    ) -> "_StationaryTransition":
        return cls(*children, aux)


def _reject_weight(weight: object) -> None:
    """Trace-time guard: a stationary operator has no per-row weights."""
    if weight is not None:
        msg = "A stationary transition takes no per-row discrete weights"
        raise TypeError(msg)


def _require_weight(weight: jax.Array | None) -> jax.Array:
    """Trace-time guard: a covariate operator needs each row's discrete weights."""
    if weight is None:
        msg = "A covariate-dependent transition needs each row's discrete weights"
        raise TypeError(msg)
    return weight


@jax.tree_util.register_pytree_node_class
class _CovariateTransition(TransitionOperator):
    """Joint transition ``T[i, j] = C[i, j] * D_t[s_i, s_j]``, never built.

    Each product applies the row's discrete matrix ``D_t`` (the ``weight``)
    per discrete state on top of the continuous transition ``C``, so neither
    the per-step (n_state_bins, n_state_bins) joint transition nor the
    (n_time, n_state_bins, n_state_bins) series exists. Build it with
    :meth:`create`.

    Parameters
    ----------
    continuous : jax.Array, shape (n_state_bins, n_state_bins)
    state_ind : jax.Array, shape (n_state_bins,)
    one_hot : jax.Array, shape (n_states, n_state_bins)
        ``_state_one_hot(state_ind, n_states, continuous.dtype)``.
    """

    def __init__(
        self, continuous: jax.Array, state_ind: jax.Array, one_hot: jax.Array
    ) -> None:
        self.continuous, self.state_ind, self.one_hot = continuous, state_ind, one_hot

    @classmethod
    def create(
        cls, continuous: ConcreteArray, state_ind: ConcreteArray, n_states: int
    ) -> "_CovariateTransition":
        """Operator for ``continuous`` with ``n_states`` discrete states."""
        continuous, state_ind = jnp.asarray(continuous), jnp.asarray(state_ind)
        return cls(
            continuous,
            state_ind,
            _state_one_hot(state_ind, n_states, continuous.dtype),
        )

    def forward(self, probabilities: jax.Array, weight: jax.Array | None) -> jax.Array:
        """``probabilities @ T``, shape (n_state_bins,)."""
        return _covariate_forward_product(
            probabilities,
            _require_weight(weight),
            self.continuous,
            self.state_ind,
            self.one_hot,
        )

    def backward(self, values: jax.Array, weight: jax.Array | None) -> jax.Array:
        """``T @ values``, shape (n_state_bins,)."""
        return _covariate_backward_product(
            values,
            _require_weight(weight),
            self.continuous,
            self.state_ind,
            self.one_hot,
        )[0]

    def pair_products(
        self, filtered: jax.Array, ratio: jax.Array, weight: jax.Array | None
    ) -> jax.Array:
        """Per-state-pair terms of ``filtered * (T @ ratio)``, (n_states, n_states).

        ``sum_{i in k, j in l} f_i C[i, j] D[k, l] r_j = D[k, l] *
        ((f * (s == k)) @ C @ (r * (s == l)))``, as ``backward_and_pairs``
        computes them.
        """
        return self.backward_and_pairs(ratio, filtered, weight)[1]

    def backward_and_pairs(
        self, values: jax.Array, filtered: jax.Array, weight: jax.Array | None
    ) -> tuple[jax.Array, jax.Array]:
        """``backward(values)`` and ``pair_products(filtered, values)`` together.

        Both read ``C @ (values * (s == l))``, the continuous transition into
        each discrete state ``l``, so the two cost one product with ``C``.

        Returns
        -------
        backward : jax.Array, shape (n_state_bins,)
        pairs : jax.Array, shape (n_states, n_states)
        """
        weight = _require_weight(weight)
        backward, per_target = _covariate_backward_product(
            values, weight, self.continuous, self.state_ind, self.one_hot
        )
        return backward, weight * _state_pair_sums(self.one_hot, filtered, per_target)

    def log(self) -> _LogCovariateTransition:
        """Log-domain twin for Viterbi."""
        return _LogCovariateTransition.create(
            _safe_log(self.continuous), self.state_ind, self.one_hot
        )

    def tree_flatten(self) -> tuple[tuple[jax.Array, jax.Array, jax.Array], None]:
        return (self.continuous, self.state_ind, self.one_hot), None

    @classmethod
    def tree_unflatten(
        cls,
        aux: None,  # noqa: ARG003 -- pytree protocol
        children: tuple[jax.Array, jax.Array, jax.Array],
    ) -> "_CovariateTransition":
        return cls(*children)


def _filter_scan(
    initial: ConcreteArray,
    evidence: ConcreteArray | float,
    log_likelihoods: ConcreteArray,
    weights: ConcreteArray | None,
    operator: TransitionProducts,
    *,
    keep_rows: bool,
    keep_increments: bool = False,
) -> tuple[tuple[jax.Array, jax.Array], Any]:
    """Forward pass (filter) over consecutive rows: the one filter scan body.

    Parameters
    ----------
    initial : array, shape (n_state_bins,)
        Predicted distribution of the first row.
    evidence : scalar
        Evidence accumulated before the first row (the carried total starts here).
    log_likelihoods : array, shape (n_rows, n_state_bins)
        Log likelihood of each row's observations in each state bin.
    weights : array, shape (n_rows, n_states, n_states), or None
        Per-row discrete transitions handed to ``operator`` (None for a
        stationary operator).
    operator : TransitionProducts
        Transition products used to propagate the predicted distribution.
    keep_rows, keep_increments : bool
        Which per-row outputs to emit (static under jit): ``keep_rows`` the
        filtered and predicted rows, ``keep_increments`` each row's log
        normalizer.

    Returns
    -------
    carry : tuple
        ``(evidence, predicted)``: the running evidence total in the working
        dtype and the predicted distribution of the row after the last.
    outputs : tuple, array or None
        With ``keep_rows``: ``(filtered, predicted, increments or None)``,
        each with a leading (n_rows,) axis. Otherwise the increments (each
        row's log normalizer) or None.

    Notes
    -----
    Each row is conditioned on its likelihood shifted by the row's largest
    log likelihood. The shifts do not depend on the recursion, so they are
    taken a block of ``_FILTER_BLOCK_ROWS`` rows at a time and the row loop
    holds no maximum. While every normalizer of a block is finite and at
    least ``tiny / eps**2`` (the floor in ``step``), the block's rows agree
    with :func:`_condition_on` to rounding, not bit for bit, provided there
    are fewer than ``1 / eps`` state bins (8.4e6 in float32, 4.5e15 in
    float64, 128 in bfloat16). The terms lost to underflow are each below
    ``tiny``, so they total at most ``n_state_bins * tiny``, which is below
    the rounding of a normalizer at the floor only for that many bins.

    Otherwise the block is run again with :func:`_condition_on` from the
    carry it started with, at the cost of a second pass over it. A NaN or
    ``+inf`` log likelihood, a row whose log likelihoods are all ``-inf``,
    or a row whose likelihood is nonzero only where the prediction has no
    mass gives a normalizer that is not finite or is zero; a ``-inf`` in
    some of a row's bins is ordinary and does not. A positive normalizer
    can fall below the floor too, but only when every bin's log likelihood
    plus log predicted mass sits more than about 55 nats below the row's
    largest log likelihood in float32 (about 636 in float64), as where the
    likelihood's largest values fall where the prediction has little mass.
    Under ``vmap`` the ``lax.cond`` that chooses the rerun becomes a select,
    so both steps run for every block.

    The shifted step rounds each row's log likelihoods at the scale of the
    row's largest one, reachable or not, where :func:`_condition_on` shifts
    by the largest among bins the prediction reaches. Where an unreachable
    bin holds that maximum, two reachable log likelihoods that differ by
    less than the rounding at that scale (about ``eps`` times the gap to
    it) become equal. The loss is at most one rounding step per row, but
    rows that repeat it exactly add it up: with 2**18 identical rows whose
    reachable log likelihoods differ by one float32 step, the evidence
    between them is lost and the most probable bin can change.

    In a working dtype narrower than float32 (float16, bfloat16; the
    likelihood's and the prediction's dtypes promoted together) every row
    takes the guarded step, as in :func:`_condition_on`. There the floor
    does not hold the shifted step to it: in float16 the floor, 64, exceeds
    every normalizer (each is at most the prediction's sum, 1, since no
    shifted log likelihood is above 0), and a floor that kept the terms lost
    to underflow below the normalizer's rounding would be about
    ``n_state_bins * tiny / eps``, above 1 beyond 16 state bins. In bfloat16
    the floor, about 1.9e-34, would almost never rerun a block, while the
    rounding of ``log(norm)`` leaves filtered rows, and the predicted
    distribution passed to a following call, summing several percent off 1.

    Under differentiation, both the values and the derivatives are those of
    :func:`_condition_on` on every row, at its cost: a ``custom_jvp`` runs
    the guarded pass in place of the shifted one. Differentiating the
    shifted step would give NaN where a normalizer is zero, which a rerun
    would not repair, since it replaces a block's values, not the
    derivatives taken through the shifted step.
    """

    def emit(filtered: jax.Array, predicted: jax.Array, increment: jax.Array) -> Any:
        if keep_rows:
            return (filtered, predicted, increment if keep_increments else None)
        return increment if keep_increments else None

    def guarded_step(operator: TransitionProducts) -> Callable[[Any, Any], Any]:
        def step(carry: tuple[jax.Array, jax.Array], args: tuple[Any, Any]) -> Any:
            total, predicted = carry
            ll, weight = args
            filtered, increment = _condition_on(predicted, ll)
            return (total + increment, operator.forward(filtered, weight)), emit(
                filtered, predicted, increment
            )

        return step

    def shifted_rows(
        carry: tuple[Any, Any],
        rows: tuple[Any, Any],
        operator: TransitionProducts,
        unroll: int,
    ) -> Any:
        def step(
            carry: tuple[jax.Array, jax.Array, jax.Array], args: tuple[Any, Any, Any]
        ) -> Any:
            total, predicted, exact = carry
            ll, weight, shift = args
            # The barrier keeps XLA from fusing the transition product that
            # made this prediction into the shifted product below. Fused, the
            # product is recomputed there when the program does not emit the
            # predicted rows, and rounds differently from the stored row
            # (XLA CPU, jaxlib 0.12.1): the results would then depend on
            # which rows the caller keeps, which the checkpointed drivers
            # choose by row placement and replay cache.
            predicted = optimization_barrier(predicted)
            joint = predicted * jnp.exp(ll - shift)
            norm = joint.sum()
            # Not joint / norm: a bin whose joint term underflows can still
            # hold a filtered probability the dtype represents, and a bin set
            # to zero here gets no mass back from later rows. Below the floor
            # (checked next) the block is rerun, so -log(norm) stays below
            # -log(tiny / eps**2) and the exponential cannot overflow. Not
            # ll - (shift + log(norm)), which rounds the sum to the scale of
            # a large shift.
            filtered = predicted * jnp.exp((ll - shift) - jnp.log(norm))
            increment = jnp.log(norm) + shift
            # The floor. Each term lost to underflow is below tiny, so at or
            # above it the lost terms total less than the normalizer's
            # rounding while there are fewer than 1 / eps state bins (8.4e6
            # in float32): n_state_bins * tiny < eps * tiny / eps**2.
            limits = finfo(norm.dtype)
            exact = exact & (norm >= limits.tiny / limits.eps**2) & (norm < jnp.inf)
            return (
                total + increment,
                operator.forward(filtered, weight),
                exact,
            ), emit(filtered, predicted, increment)

        values, weights = rows
        # In the prediction's precision when the likelihood's is lower: the
        # floor in ``step`` is the normalizer's, and holds only if no term was
        # lost to a narrower exponential.
        values = values.astype(jnp.result_type(values, carry[1]))
        # A row with a NaN or +inf log likelihood, or whose log likelihoods
        # are all -inf, has a non-finite shift and so a NaN normalizer: its
        # block is rerun.
        shifts = values.max(axis=1)
        (total, predicted, exact), outputs = jax.lax.scan(
            step, (*carry, jnp.ones((), bool)), (values, weights, shifts), unroll=unroll
        )
        return jax.lax.cond(
            exact,
            lambda: ((total, predicted), outputs),
            lambda: jax.lax.scan(guarded_step(operator), carry, rows, unroll=unroll),
        )

    @jax.custom_jvp
    def filter_rows(
        carry: tuple[Any, Any], rows: tuple[Any, Any], operator: TransitionProducts
    ) -> Any:
        return _scan_blocks(
            lambda carry, block, unroll: shifted_rows(carry, block, operator, unroll),
            carry,
            rows,
            block_rows=_FILTER_BLOCK_ROWS,
        )

    @filter_rows.defjvp
    def filter_rows_jvp(primals: tuple[Any, ...], tangents: tuple[Any, ...]) -> Any:
        return jax.jvp(
            lambda carry, rows, operator: _scan_rows(
                guarded_step(operator), carry, rows
            ),
            primals,
            tangents,
        )

    rows = (jnp.asarray(log_likelihoods), weights)
    carry = _settled_carry(guarded_step(operator), (evidence, initial), rows)
    # Narrower than float32, the floor does not hold the shifted step to
    # _condition_on (see Notes): every row takes the guarded step.
    if finfo(jnp.result_type(rows[0], carry[1])).eps > finfo(jnp.float32).eps:
        return cast(
            "tuple[tuple[jax.Array, jax.Array], Any]",
            _scan_rows(guarded_step(operator), carry, rows),
        )
    return cast(
        "tuple[tuple[jax.Array, jax.Array], Any]", filter_rows(carry, rows, operator)
    )


def _smoother_scan(
    filtered: ConcreteArray,
    predicted: ConcreteArray,
    weights: ConcreteArray | None,
    operator: TransitionProducts,
    next_smoothed: ConcreteArray,
    next_predicted: ConcreteArray,
    rows: ConcreteArray,
    n_time: int,
    *,
    pair_statistics: bool = False,
) -> tuple[jax.Array, Any]:
    """Backward pass (smoother) over consecutive rows: the one smoother scan body.

    Each smoothed row is ``filtered_t * T (smoothed_{t+1} / predicted_{t+1})``,
    normalized, where ``predicted_{t+1}`` is the distribution the filter
    conditioned row ``t + 1`` on. Pass the filter's own predicted rows: the
    ratio's errors then cancel the ones the filter made, while a prediction
    recomputed from the filtered row rounds differently, and where the
    discrete states rarely switch each state's difference multiplies over
    the rows, moving the state's smoothed probability away from its filtered
    one (by how much depends on the platform's rounding).

    Parameters
    ----------
    filtered : array, shape (n_rows, n_state_bins)
        Filtered distribution of each row.
    predicted : array, shape (n_rows, n_state_bins)
        The filter's predicted distribution of each row, the one it
        conditioned that row on (:func:`_filter_scan`'s ``predicted``
        output). Row 0's is only carried out, never divided by.
    weights : array, shape (n_rows, n_states, n_states), or None
        Per-row discrete transitions handed to ``operator`` (None for a
        stationary operator).
    operator : TransitionProducts
        Transition products used to pull the smoothed row backward. A
        :class:`TransitionOperator` when ``pair_statistics`` is set.
    next_smoothed : array, shape (n_state_bins,)
        Smoothed row after the last row (any row of the right shape, even a
        non-finite one, for the recording's final row, which is its own
        smoothed row).
    next_predicted : array, shape (n_state_bins,)
        The filter's predicted distribution of the row after the last (any
        row of the right shape, even a non-finite one, for the recording's
        final row).
    rows : array of int, shape (n_rows,)
        Recording row indices; the row ``n_time - 1`` is terminal.
    n_time : int
        Rows in the whole recording.
    pair_statistics : bool
        Also return each row's expected discrete transition counts to the
        next row, ``operator.pair_products`` of the filtered row and
        ``smoothed_{t+1} / predicted_{t+1}`` divided by the smoothed row's
        normalizer (zero on the terminal row), computed with
        ``operator.backward_and_pairs``. Each row's counts sum to one, and
        each source state's counts to its smoothed probability, to the
        rounding of the working dtype's sums over the bins.

    Returns
    -------
    first_smoothed : array, shape (n_state_bins,)
        Smoothed distribution of the first row, which the rows before these
        take as ``next_smoothed`` (and ``predicted[0]`` as
        ``next_predicted``): the first row of ``smoothed``.
    smoothed : array, shape (n_rows, n_state_bins)
        Or ``(smoothed, pairs)`` with ``pair_statistics``, pairs of shape
        (n_rows, n_states, n_states).

    Raises
    ------
    TypeError
        If ``pair_statistics`` is set and ``operator`` is not a
        :class:`TransitionOperator`.

    Notes
    -----
    The ratio ``smoothed_{t+1} / predicted_{t+1}`` overflows where a later
    row has mass over a subnormal prediction, which GPUs keep (CPUs flush
    them to zero); the infinity then makes that row, and every earlier one,
    NaN. Its scale cancels in the normalized smoothed row and in the pair
    statistics, so if any smoothed row or pair statistic is not finite (a
    pair sums a state's bins, which can overflow where each bin's term is
    finite), or any smoothed row sums to zero, the pass is run again with
    each step's ratio divided by the power of two that keeps it in range
    (:func:`_ratio_exponent`). A row's normalizer can overflow where each of
    its terms is finite, and dividing by it leaves the row all zeros, which
    are finite. Every row is checked, not only the first: the earlier rows
    need not inherit the zeros (the row carried to the next step is a
    separate value, which the compiler may round differently from the
    stored one). A row that is zero for another reason is the same after
    the rerun.
    Scaling every step instead cost a third more time per step on an A100
    (an extra reduction per step) and changed results by a float32 ulp.

    The pair statistics are ``current * backward`` split by state pair, the
    smoothed row before it is normalized, so they are divided by the same
    sum. That sum is not one near the smallest normal number, where the
    forward prediction loses terms (CPUs drop subnormal products, GPUs keep
    them with few bits) that the backward product of the ratio keeps.
    """
    paired: TransitionOperator | None = None
    if pair_statistics:
        if not isinstance(operator, TransitionOperator):
            msg = (
                "Transition statistics need a TransitionOperator; "
                f"{type(operator).__name__} has only the transition products"
            )
            raise TypeError(msg)
        paired = operator

    # The recording's last row is its own smoothed row, so the rows after it
    # are unread: replaced here by a zero ratio (a zero smoothed row over a
    # unit prediction), so that no value of theirs (an overflow that would
    # start the scaled rerun, a NaN, or a gradient through their ratio)
    # reaches the posterior. Masking the carry rather than each step leaves
    # the step, and so the rounding of every other row, unchanged.
    ends = rows[-1] == n_time - 1
    next_smoothed = jnp.where(ends, 0.0, next_smoothed)
    next_predicted = jnp.where(ends, 1.0, next_predicted)

    def scan(*, scaled: bool) -> tuple[jax.Array, Any]:
        def step(carry: tuple[Any, Any], args: tuple[Any, Any, Any, Any]) -> Any:
            following, following_predicted = carry
            current, weight, row, current_predicted = args
            if scaled:
                exponent = _ratio_exponent(following, following_predicted)
                # The barrier keeps XLA from dividing before scaling, which
                # would overflow again.
                scale = jnp.ldexp(jnp.ones((), following.dtype), -exponent)
                following = optimization_barrier(following * scale)
            # Correctly rounded: a GPU's float32 division is not, and where
            # the same ratio recurs (a state that keeps its probability) its
            # rounding error repeats at every step, so a state's smoothed
            # probability drifts by the error times the number of steps.
            ratio = _divide_safe(following, following_predicted, rounded=True)
            if paired is not None:
                backward, pairs = paired.backward_and_pairs(ratio, current, weight)
            else:
                backward = operator.backward(ratio, weight)
            smoothed = current * backward * (row < n_time - 1) + current * (
                row == n_time - 1
            )
            smoothed, total = _normalize(smoothed, axis=-1)
            carry = (smoothed, current_predicted)
            if not pair_statistics:
                return carry, smoothed
            pairs = _divide_safe(pairs, total)
            pairs = jnp.where(row < n_time - 1, pairs, 0)
            return carry, (smoothed, pairs)

        _, outputs = _scan_rows(
            step,
            (next_smoothed, next_predicted),
            (filtered, weights, rows, predicted),
            reverse=True,
        )
        # The first row as stored, not the carry, which the compiler may
        # round differently: only the stored rows are checked below.
        return (outputs[0] if pair_statistics else outputs)[0], outputs

    result = scan(scaled=False)
    finite = jnp.all(
        jnp.stack([jnp.isfinite(x).all() for x in jax.tree.leaves(result[1])])
    )
    smoothed = result[1][0] if pair_statistics else result[1]
    # Checked once after the pass rather than at each step.
    return cast(
        "tuple[jax.Array, Any]",
        jax.lax.cond(
            finite & jnp.all(smoothed.sum(axis=-1) > 0),
            lambda: result,
            lambda: scan(scaled=True),
        ),
    )


def _viterbi_scan(
    initial_distribution: ConcreteArray,
    log_likelihoods: ConcreteArray,
    log_weights: ConcreteArray | None,
    log_operator: Any,
    *,
    drop_unsatisfiable: bool,
) -> tuple[jax.Array, jax.Array]:
    """Most likely state-bin sequence: the one Viterbi scan body.

    Parameters
    ----------
    initial_distribution : array, shape (n_state_bins,)
        Initial probability of each state bin.
    log_likelihoods : array, shape (n_time, n_state_bins)
        Log likelihood of each time bin's observations in each state bin.
    log_weights : array, shape (n_time, n_states, n_states), or None
        Log per-row discrete transitions (None for a stationary operator).
    log_operator : log-domain operator
        ``operator.log()``: its ``scores(best_next, ll_next, log_weight)``
        returns the (n_state_bins, n_state_bins) max-plus terms.
    drop_unsatisfiable : bool
        Treat rows whose evidence no path can satisfy as uninformative (see
        Notes). Without it the scan is the plain one, which is exact
        whenever no row is all ``-inf`` and its fourth count is 0, and is
        faster on GPU, where each per-step operation adds a kernel launch;
        :func:`_viterbi_decode` runs it first and repeats the decode with
        the rule only when needed.

    Returns
    -------
    most_likely_state_sequence : jax.Array, shape (n_time,)
    counts : jax.Array, shape (4,)
        Rows treated as uninformative, how many of them were all ``-inf``,
        the steps at which the transition (at the first step, the initial
        distribution) was ignored (see Notes),
        and the scan steps that had no score above ``-inf``.

    Notes
    -----
    Base case at t=T: terminal cost is 0, we accumulate from t=T-1 down.

    The carried best score of the remaining rows is shifted to a maximum of
    0 at every step. A constant shift leaves every argmax unchanged, and
    without it the score grows with the number of rows until float32
    rounding exceeds the differences that choose between neighbouring bins
    (on a simulated 60-bin decode, the score reached 4.8e5 nats at 200,000
    rows, where float32 spacing is 0.03 nats).

    Rows whose evidence no path can satisfy are treated as uninformative
    (log likelihood 0 in every state), as a filter falls back to the
    prediction where the data are impossible. That happens at a step whose
    scores are all ``-inf``: the next row is all ``-inf``, or its finite
    states cannot be entered from any state, or cannot continue to the
    states the rows after it allow. The step is then computed without that
    row's evidence and with the transition kept, so a run of such rows costs
    only the rows needed to reach the next satisfiable row. Whether a step
    has any score above ``-inf`` is decided before its pass over the scores,
    from which states the transition can enter
    (``log_operator.enterable_states``), so each step still makes one pass
    and has no branch; an all-``-inf`` row is replaced by zeros as it is
    read, so no second (n_time, n_state_bins) array is formed. These
    per-step checks still made decodes 19-40% slower on an A100 (100-400
    bins, 50,000 rows), so the drivers run the plain scan first
    (``drop_unsatisfiable``).

    Without the evidence the scores are still all ``-inf`` only when no
    state can enter, with nonzero transition probability at that step, any
    state that has a finite score through the rows after it: a transition
    whose block into those states is all zero. Then the transition is
    ignored as well: every state points to the next row's best state and
    the carried score restarts at 0, so the rows before the step are decoded
    as their own problem and the path may jump between states through a
    zero-probability transition there.

    The first state takes the same rule: if no state is possible under the
    initial distribution, row 0 and the rows after it, row 0's evidence is
    dropped; if that still leaves none, the initial distribution is not used
    and row 0's evidence is kept; if even that leaves none, both are
    dropped. In every case counted, every path through the data has
    probability zero, so no path of nonzero probability is missed.

    The scan works backward, so when two rows conflict the earlier one's
    evidence is dropped and the later one's kept: a single outlier row late
    in a recording can cost several earlier rows, up to the transition's
    reach (every row allowing state 7 and the last allowing only state 2,
    with one-state moves, drops four rows). The filter, working forward,
    makes the opposite choice.
    """
    log_initial_distribution = _safe_log(initial_distribution)
    num_timesteps, num_states = log_likelihoods.shape
    all_states = jnp.arange(num_states)

    def _pick(
        candidate: tuple[jax.Array, jax.Array], kept: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, jax.Array]:
        """``jnp.argmax``'s own comparator: NaN wins, ties keep the lower index."""
        (candidate_value, candidate_index), (kept_value, kept_index) = candidate, kept
        take_value = (candidate_value > kept_value) | jnp.isnan(candidate_value)
        take_index = take_value | (
            (candidate_value == kept_value) & (candidate_index < kept_index)
        )
        return (
            jnp.where(take_value, candidate_value, kept_value),
            jnp.where(take_index, candidate_index, kept_index),
        )

    def _best(
        best_next_score: jax.Array, row: jax.Array, log_weight: Any
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Each state's best score, its best next state, and their maximum."""
        scores = log_operator.scores(best_next_score, row, log_weight)
        # Each row's maximum and its first index from one variadic reduction,
        # the one jnp.argmax lowers to, so both equal jnp.max and jnp.argmax.
        # With separate max and argmax reductions, XLA no longer fuses them
        # once the shift also reads the maxima, and computes the scores twice:
        # that scan step took 23% longer than main's at 400 bins on an Apple
        # M-series CPU.
        best_score, best_next_state = jax.lax.reduce(
            (scores, jax.lax.broadcasted_iota(all_states.dtype, scores.shape, 1)),
            (jnp.array(-jnp.inf, scores.dtype), jnp.array(0, all_states.dtype)),
            _pick,
            (1,),
        )
        return best_score, best_next_state, jnp.max(best_score)

    def _backward_step(
        best_next_score: jax.Array, args: tuple[jax.Array, Any]
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
        t, log_weight = args
        row = log_likelihoods[t + 1]
        if drop_unsatisfiable:
            all_impossible = jnp.all(jnp.isneginf(row))
            row = jnp.where(all_impossible, 0.0, row)
            # Whether any score will be above -inf, decided before the pass
            # over the scores: some state that can be entered has a value
            # above -inf. A NaN or +inf value makes a NaN score whether or not
            # its state can be entered, which is above -inf too. If none, the
            # row is dropped.
            value = best_next_score + row
            unsatisfiable = ~jnp.any(
                ~jnp.isneginf(value)
                & (log_operator.enterable_states(log_weight) | ~jnp.isfinite(value))
            )
            row = jnp.where(unsatisfiable, 0.0, row)
        else:
            all_impossible = unsatisfiable = jnp.zeros((), dtype=bool)
        best_score, best_next_state, peak = _best(best_next_score, row, log_weight)
        stuck = jnp.isneginf(peak)
        if drop_unsatisfiable:
            # No state can be entered: jump to the next row's best state from
            # every state and restart the score, so the rows before this step
            # are decoded as their own problem.
            best_next_state = jnp.where(
                stuck, jnp.argmax(best_next_score), best_next_state
            )
            best_score = jnp.where(stuck, jnp.zeros_like(best_score), best_score - peak)
        else:
            # The plain scan's result is discarded after such a step; this
            # only keeps the carry finite.
            best_next_state = jnp.where(stuck, all_states, best_next_state)
            best_score = jnp.where(stuck, best_next_score, best_score - peak)
        uninformative = all_impossible | unsatisfiable
        return best_score, (best_next_state, uninformative, all_impossible, stuck)

    # The terminal cost takes the scores' dtype. A default-dtype zeros carry
    # is float64 under x64, which promoted every step of a float32 scan.
    score_dtype = jnp.result_type(
        log_likelihoods, *jax.tree_util.tree_leaves((log_operator, log_weights))
    )
    best_second_score, (best_next_states, uninformative, all_impossible, stuck) = (
        jax.lax.scan(
            _backward_step,
            jnp.zeros(num_states, dtype=score_dtype),
            (
                jnp.arange(num_timesteps - 1),
                None if log_weights is None else log_weights[:-1],
            ),
            reverse=True,
        )
    )

    def _forward_step(
        state: jax.Array, best_next_state: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        next_state = best_next_state[state]
        return next_state, next_state

    # The first state, while no state remains possible: drop row 0's
    # evidence; else drop the initial distribution and keep row 0's evidence;
    # else drop both. Each is an (n_state_bins,) vector.
    first_row = log_likelihoods[0]
    first_all_impossible = jnp.all(jnp.isneginf(first_row))
    first_row = jnp.where(first_all_impossible, 0.0, first_row)
    with_both = log_initial_distribution + first_row + best_second_score
    without_row = log_initial_distribution + best_second_score
    without_initial = first_row + best_second_score
    with_both_possible = ~jnp.isneginf(jnp.max(with_both))
    without_row_possible = ~jnp.isneginf(jnp.max(without_row))
    without_initial_possible = ~jnp.isneginf(jnp.max(without_initial))
    first_scores = jnp.where(
        with_both_possible,
        with_both,
        jnp.where(
            without_row_possible,
            without_row,
            jnp.where(without_initial_possible, without_initial, best_second_score),
        ),
    )
    first_row_dropped = first_all_impossible | (
        ~with_both_possible & (without_row_possible | ~without_initial_possible)
    )
    initial_ignored = ~with_both_possible & ~without_row_possible
    first_state = jnp.argmax(first_scores)
    _, states = jax.lax.scan(_forward_step, first_state, best_next_states)

    counts = jnp.stack(
        [
            jnp.sum(uninformative) + first_row_dropped,
            jnp.sum(all_impossible) + first_all_impossible,
            jnp.sum(stuck) + initial_ignored,
            jnp.sum(stuck),
        ]
    )
    return jnp.concatenate([first_state[None], states]), counts


def _filter_impl(
    initial_distribution: ConcreteArray,
    transition_matrix: ConcreteArray,
    log_likelihoods: ConcreteArray,
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
    """JIT-compiled forward pass of the forward-backward algorithm.

    See :func:`filter` for the user-facing wrapper that adds host-side
    diagnostics. This raw implementation runs :func:`_filter_scan` and is
    compiled as ``_filter_jit``, which the public ``filter`` and the chunked
    drivers share.

    The outputs are the filtered and predicted rows and each row's log
    normalizer (evidence increment); the carry holds the prediction of the
    row after the last. The carried total is a running sum in
    the working dtype, which the jit-composable :func:`filter` returns; the
    chunked drivers report :func:`_float64_evidence` of the increments.
    """
    return _filter_scan(
        initial_distribution,
        0.0,
        log_likelihoods,
        None,
        _StationaryTransition(transition_matrix),
        keep_rows=True,
        keep_increments=True,
    )


def _float64_evidence(increments: ConcreteArray) -> float:
    """Sum per-row evidence increments in float64.

    A float32 running total over a long recording drifts by many units (713
    over a million rows of about -17), enough to mislead EM's convergence and
    monotonicity checks; the increments themselves are float32-accurate.
    Infinities and NaNs propagate as in sequential addition.

    Parameters
    ----------
    increments : array-like, shape (n_time,)
        Per-row log normalizers (log evidence increments).

    Returns
    -------
    evidence : float
    """
    return float(np.sum(np.asarray(increments), dtype=np.float64))


# The dense passes (this filter, the smoother and their covariate-dependent
# versions) do not donate their inputs. In the compiled filter and
# smoother a donated input saves no memory: XLA still writes the outputs in
# their own workspace and then copies one into the donated buffer. One
# compiled program per pass also serves every caller, whether or not it keeps
# the array it passes.
_filter_jit = jax.jit(_filter_impl)


def filter(
    initial_distribution: ConcreteArray,
    transition_matrix: ConcreteArray,
    log_likelihoods: ConcreteArray,
) -> tuple[tuple[float, jax.Array], tuple[jax.Array, jax.Array]]:
    """Perform the forward pass of the forward-backward algorithm (filtering).

    Computes the filtered state probabilities P(z_t | x_{1:t}) and the
    one-step-ahead predicted probabilities P(z_t | x_{1:t-1}) iteratively.

    Parameters
    ----------
    initial_distribution : jax.Array, shape (n_states,)
        Probability distribution of the initial state, P(z_1): nonnegative,
        summing to at most 1. A sum below 1 is accepted so that a previous
        call's ``predicted_probs_next`` can start the next call even when
        some transition rows lose mass.
    transition_matrix : jax.Array, shape (n_states, n_states)
        State transition probability matrix, P(z_t | z_{t-1}): nonnegative,
        each row summing to at most 1.
    log_likelihoods : jax.Array, shape (n_time, n_states)
        Log likelihood of the observations for each state at each time step,
        log P(x_t | z_t).

    Returns
    -------
    carry : tuple[float, jax.Array]
        A tuple containing:
            - marginal_likelihood : float
                Log probability of the observations log P(x_{1:T}).
            - predicted_probs_next : jax.Array, shape (n_states,)
                The final one-step-ahead prediction P(z_{T+1} | x_{1:T}).
    outputs : tuple[jax.Array, jax.Array]
         A tuple containing:
            - causal_posterior : jax.Array, shape (n_time, n_states)
                Filtered state probabilities P(z_t | x_{1:t}) for t=1...T.
            - predicted_probs : jax.Array, shape (n_time, n_states)
                One-step-ahead predicted state probabilities P(z_t | x_{1:t-1})
                for t=1...T. Note that `predicted_probs[0]` is equivalent
                to `initial_distribution`.

    Raises
    ------
    ValidationError
        If the inputs are concrete and their shapes disagree or they break
        the probability contract above.
    DataError
        If the inputs are concrete and a time step's log likelihood has a
        ``NaN`` or ``+inf``.

    Notes
    -----
    The inputs are checked only when all of them are concrete arrays. Under
    ``jax.jit``, ``vmap`` or ``grad`` they are tracers, and the checks are
    skipped so the pass stays composable with no host transfer; check such
    inputs before the transformation.

    If any time step has all-``-inf`` log-likelihoods, ``_condition_on``
    falls back to the predicted distribution at that step, and a host-side
    ``logger.warning`` counts those steps. A ``NaN`` or ``+inf`` at a timestep
    signals a likelihood-computation bug, not impossible data: because the
    filter carries state forward, a single NaN contaminates the posterior at
    that step and every step after it, so the pass raises once it has
    finished. Under a JAX transformation it cannot raise and the NaN
    propagates.

    ``_condition_on`` also falls back (and marks the step ``-inf`` in the
    marginal) when the Bayes normalizer is zero for a *finite*-likelihood step —
    a prediction/likelihood support mismatch or an underflow. Such a step is not
    all-``-inf``, so it is surfaced separately: when the returned marginal
    log-likelihood is ``-inf`` but no step was all-``-inf``, an additional
    ``logger.warning`` is emitted.
    """
    if not _is_traced(initial_distribution, transition_matrix, log_likelihoods):
        _check_hmm_arrays(
            n_time=np.shape(log_likelihoods)[0],
            initial_distribution=initial_distribution,
            transition_matrix=transition_matrix,
            log_likelihoods=log_likelihoods,
            initial_mass_loss=True,
        )
    (marginal, predicted_probs_next), (filtered, predicted, _) = _filter_jit(
        initial_distribution, transition_matrix, log_likelihoods
    )
    # Forwarding the marginal surfaces support-mismatch / underflow steps (a
    # -inf marginal with no all-(-inf) step) that the per-step degeneracy
    # check alone cannot see.
    _report_degenerate_timesteps(log_likelihoods, marginal_log_likelihood=marginal)
    return (marginal, predicted_probs_next), (filtered, predicted)


def _smoother_impl(
    transition_matrix: ConcreteArray,
    filtered_probs: ConcreteArray,
    initial: ConcreteArray | None = None,
    ind: ConcreteArray | None = None,
    n_time: int | None = None,
    *,
    predicted_probs: ConcreteArray,
    predicted_probs_next: ConcreteArray | None = None,
) -> jax.Array:
    """Smoother step.

    Parameters
    ----------
    transition_matrix : jax.Array, shape (n_states, n_states)
        Transition matrix
    filtered_probs : jax.Array, shape (n_time, n_states)
        Filtered state probabilities.
    initial : jax.Array, optional
        Smoothed row after the last row; by default the last filtered row,
        a placeholder the public smoothers allow only where it is unread.
    ind : jax.Array, optional
        Row indices of the recording; by default ``arange(n_rows)``.
    n_time : int, optional
        Rows in the whole recording; by default the length of
        ``filtered_probs``.
    predicted_probs, predicted_probs_next : jax.Array, keyword-only
        The filter's predicted rows and its prediction of the row after the
        last (see :func:`smoother`); None for the latter when the rows are
        the whole recording, where it is unread.

    Returns
    -------
    smoothed_probs : jax.Array, shape (n_time, n_states)
        Smoothed state probabilities
    """
    if n_time is None:
        n_time = filtered_probs.shape[0]
    if ind is None:
        # From the static shape: ``n_time`` is traced under jit.
        ind = jnp.arange(filtered_probs.shape[0])
    if initial is None:
        initial = filtered_probs[-1]
    if predicted_probs_next is None:
        # Unread: the public smoothers allow None only for the whole recording.
        predicted_probs_next = predicted_probs[-1]
    return cast(
        jax.Array,
        _smoother_scan(
            filtered_probs,
            predicted_probs,
            None,
            _StationaryTransition(transition_matrix),
            initial,
            predicted_probs_next,
            ind,
            n_time,
        )[1],
    )


_smoother_jit = jax.jit(_smoother_impl)


def smoother(
    transition_matrix: ConcreteArray,
    filtered_probs: ConcreteArray,
    initial: ConcreteArray | None = None,
    ind: ConcreteArray | None = None,
    n_time: int | None = None,
    *,
    predicted_probs: ConcreteArray,
    predicted_probs_next: ConcreteArray | None = None,
) -> jax.Array:
    """Perform the backward pass of the forward-backward algorithm (smoothing).

    Parameters
    ----------
    transition_matrix : jax.Array, shape (n_states, n_states)
        State transition probability matrix: nonnegative, each row summing
        to at most 1.
    filtered_probs : jax.Array, shape (n_time, n_states)
        Filtered state probabilities.
    initial : jax.Array, shape (n_states,), optional
        Smoothed row after the last row, up to scale (the smoothed rows are
        normalized): nonnegative, finite, with a positive sum. Unused when
        the last row is the recording's last (``ind[-1] == n_time - 1``).
        Required unless the rows are the whole recording (``ind`` and
        ``n_time`` not given, or ``n_time`` the row count); by default None,
        allowed only then.
    ind : jax.Array of int, shape (n_time,), optional
        Row indices of the recording, in ``[0, n_time)``; by default
        ``arange(n_time)``, the recording's first rows.
    n_time : int, optional
        Rows in the whole recording: a positive integer, at least the row
        count when ``ind`` is not given; by default the length of
        ``filtered_probs``.
    predicted_probs : jax.Array, shape (n_time, n_states), keyword-only
        The predictions the filter conditioned ``filtered_probs`` on
        (``filter(...)[1][1]``; row ``t`` is ``P(z_t | x_{1:t-1})``), of
        ``filtered_probs``' dtype and aligned with it row for row; the
        smoother divides by them. ``filtered_probs`` is not a substitute:
        given as the predictions, it passes the checks and gives a wrong
        posterior. Alignment is not checked, so rows shifted by one or taken
        from another pass also give a wrong posterior, usually without an
        error.
    predicted_probs_next : jax.Array, shape (n_states,), optional, keyword-only
        The filter's prediction of the row after the last row given
        (``filter(...)[0][1]``); for rows ``ind`` within a longer recording,
        the prediction of row ``ind[-1] + 1``. Unread when the last row is
        the recording's last; otherwise zero only where ``initial`` is (a
        row the filter predicts zero has a zero smoothed row there).
        Required unless the rows are the whole recording (``ind`` and
        ``n_time`` not given, or ``n_time`` the row count); by default None,
        allowed only then.

    Returns
    -------
    smoothed_probs : jax.Array, shape (n_time, n_states)
        Smoothed state probabilities.

    Raises
    ------
    ValidationError
        If the inputs are concrete and ``filtered_probs`` is not
        (n_time, n_states), ``initial``, ``ind`` or a prediction does not
        match it or breaks its contract above, or the matrix does not have
        shape (n_states, n_states) or breaks the probability contract above.
        Under ``jax.jit`` too, if a concrete ``n_time`` breaks its contract,
        or ``initial`` or ``predicted_probs_next`` is None for rows that are
        not the whole recording.

    Notes
    -----
    The input values are checked only when they are concrete arrays (as
    arrays a jitted function closes over are). Under ``jax.jit``, ``vmap``
    or ``grad`` they are tracers, and those checks are skipped so the pass
    stays composable with no host transfer; check such inputs before the
    transformation. The checks that need only Python values and static
    shapes, of ``n_time`` and of the rows after the last being given, run
    under ``jax.jit`` too.
    """
    _require_next_rows(
        filtered_probs,
        ind,
        n_time,
        initial=initial,
        predicted_probs_next=predicted_probs_next,
    )
    if not _is_traced(
        transition_matrix,
        filtered_probs,
        initial,
        ind,
        predicted_probs,
        predicted_probs_next,
    ):
        n_rows, n_bins = _check_smoother_rows(
            filtered_probs, initial, ind, n_time, predicted_probs, predicted_probs_next
        )
        _check_hmm_arrays(
            n_time=n_rows, n_bins=n_bins, transition_matrix=transition_matrix
        )
    return cast(
        jax.Array,
        _smoother_jit(
            transition_matrix,
            filtered_probs,
            initial,
            ind,
            n_time,
            predicted_probs=predicted_probs,
            predicted_probs_next=predicted_probs_next,
        ),
    )


ROW_SLICE_ATTRIBUTE = "accepts_row_slice"


def row_slice_aware(
    log_likelihood_func: Callable[..., ConcreteArray],
) -> Callable[..., ConcreteArray]:
    """Mark a likelihood callback as accepting the ``row_slice`` keyword.

    Every driver calls a likelihood callback as
    ``log_likelihood_func(*log_likelihood_args, time_edges=time_edges,
    is_missing=...)``, the signature of the detectors'
    ``compute_log_likelihood``. A marked callback bins the spikes against the
    FULL ``time_edges`` it is handed and returns only the rows named by
    ``row_slice``, so chunked prediction owns every spike exactly once. The
    drivers require the mark whenever they evaluate the likelihood chunk by
    chunk; an unmarked callback is only ever called once, with the full
    ``time_edges`` and no ``row_slice``.

    Parameters
    ----------
    log_likelihood_func : callable
        Function (or unbound method) accepting the keywords ``time_edges``,
        ``is_missing=None`` and ``row_slice=None``. When a row range is
        requested, ``time_edges`` has shape ``(n_time + 1,)`` but
        ``is_missing`` is already sliced to ``(n_rows,)``; the callback must
        not slice the missing-data mask again. It returns
        ``(n_rows, n_state_bins)``. With ``row_slice=None``, both inputs and
        the result cover the full timeline.

    Returns
    -------
    log_likelihood_func : callable
        The same object, marked.
    """
    setattr(log_likelihood_func, ROW_SLICE_ATTRIBUTE, True)
    return log_likelihood_func


def accepts_row_slice(log_likelihood_func: Callable[..., ConcreteArray]) -> bool:
    """Whether a likelihood callback was marked by :func:`row_slice_aware`.

    Bound methods forward the lookup to their underlying function, so marking
    the method in the class body is enough. ``functools.partial`` objects and
    decorators that only record their wrappee in ``__wrapped__`` do not forward
    attribute lookups, so both are unwrapped here: a marked callback hidden
    behind one would otherwise be rejected for chunked evaluation.

    Parameters
    ----------
    log_likelihood_func : callable
        The callback a chunked driver was given.

    Returns
    -------
    accepts_row_slice : bool
        True if the callback (or anything it wraps) was marked by
        :func:`row_slice_aware`, in which case it is called with the full
        ``time_edges`` and a ``row_slice``.
    """
    func: object = log_likelihood_func
    seen: set[int] = set()
    while id(func) not in seen:
        if getattr(func, ROW_SLICE_ATTRIBUTE, False):
            return True
        seen.add(id(func))
        if isinstance(func, functools.partial):
            func = func.func
        elif hasattr(func, "__wrapped__"):
            func = func.__wrapped__
        else:
            break
    return False


def _require_row_slice_aware(
    log_likelihood_func: Callable[..., ConcreteArray],
    n_chunks: int,
    *,
    chunking: str,
    hint: str,
) -> None:
    """Reject chunk-by-chunk evaluation of an unmarked likelihood callback.

    An unmarked callback cannot be told which rows a chunk needs: it always
    returns every row of the ``time_edges`` it is given. Only a
    ``row_slice_aware`` callback can be evaluated per chunk.

    Parameters
    ----------
    log_likelihood_func : callable
        The driver's likelihood callback.
    n_chunks : int
        Number of chunks the driver evaluates the likelihood in.
    chunking : str
        The driver setting that splits the rows, for the error message.
    hint : str
        How to avoid the chunks with that driver, for the error message.

    Raises
    ------
    ValidationError
        If ``n_chunks > 1`` and the callback is not ``row_slice_aware``.
    """
    if n_chunks > 1 and not accepts_row_slice(log_likelihood_func):
        msg = (
            f"{chunking} evaluates the likelihood callback in {n_chunks} "
            "chunks, which needs a callback marked with "
            "non_local_detector.core.row_slice_aware"
        )
        raise ValidationError(
            msg,
            expected="a row_slice_aware callback that bins against the full "
            "time_edges and returns the rows of row_slice",
            got=f"unmarked {type(log_likelihood_func).__name__}",
            hint=hint,
        )


_SUPPORTED_DTYPES = (np.dtype(np.float32), np.dtype(np.float64))

_CALLBACK_SHAPE_HINT = (
    "log_likelihood_func must return one row per requested time bin (not one "
    "per edge: time_edges has n_time + 1 entries) and one column per state "
    "bin (len(initial_distribution))."
)


def _check_shape(
    name: str, value: Any, expected: tuple[int, ...], hint: str | None = None
) -> None:
    """Raise ``ValidationError`` unless ``value`` (an array) has shape ``expected``."""
    if np.shape(value) != expected:
        msg = f"{name} has the wrong shape"
        raise ValidationError(
            msg,
            expected=f"shape {expected}",
            got=f"shape {np.shape(value)}",
            hint=hint,
        )


def _validate_dtype(dtype: DTypeLike) -> np.dtype[Any]:
    """Return the working dtype: float32, or float64 with JAX's 64-bit mode on."""
    dtype = np.dtype(dtype)
    if dtype not in _SUPPORTED_DTYPES:
        msg = "dtype must be float32 or float64"
        raise ValidationError(
            msg,
            expected="float32 or float64",
            got=str(dtype),
            hint="Pass dtype=np.float32 (the default) or np.float64; other "
            "dtypes are rejected, not converted.",
        )
    if dtype == np.float64 and not jax.config.x64_enabled:  # type: ignore[attr-defined]  # jax.config attributes are defined dynamically
        msg = "float64 requires JAX's 64-bit mode; precision is not silently downgraded"
        raise ValidationError(
            msg,
            expected="JAX_ENABLE_X64=1 for dtype=float64",
            got="64-bit mode disabled",
            hint="Set the environment variable JAX_ENABLE_X64=1 before "
            "importing JAX, or call jax.config.update('jax_enable_x64', True) "
            "at startup; otherwise pass dtype=np.float32.",
        )
    return dtype


def _validate_time_edges(time_edges: Any) -> int:
    """Return the number of time bins of a dense driver's ``time_edges`` vector."""
    if np.ndim(time_edges) != 1 or np.shape(time_edges)[0] < 2:
        msg = "time_edges must be a vector of at least two bin edges"
        raise ValidationError(
            msg,
            expected="shape (n_time + 1,) with n_time >= 1",
            got=f"shape {np.shape(time_edges)}",
            hint="Pass the decoding bin boundaries as a 1-D array, one more "
            "than the number of time bins.",
        )
    return int(np.shape(time_edges)[0]) - 1


def _bad_entries(
    values: np.ndarray, sums: np.ndarray, describe: Callable[[tuple[int, ...]], str]
) -> str | None:
    """Describe a non-finite or negative entry of ``values``, or return None.

    ``sums`` are the row sums already computed, which carry any infinity.
    """
    minimum = values.min()
    if not (np.isfinite(minimum) and np.all(np.isfinite(sums))):
        return "non-finite entries (nan or inf)"
    if minimum < 0:
        where = np.unravel_index(int(np.argmin(values)), values.shape)
        return (
            f"minimum entry {float(minimum):.6g} at {describe(tuple(map(int, where)))}"
        )
    return None


def _check_distribution(
    name: str, values: np.ndarray, *, allow_mass_loss: bool = False
) -> None:
    """Raise unless ``values`` is nonnegative, finite and sums to 1.

    With ``allow_mass_loss``, a sum below 1 is accepted too: the final
    prediction of a filter whose transition loses mass (a row below 1)
    sums below 1 and starts the next pass over the recording.
    """
    total = values.sum(dtype=np.float64)
    got = _bad_entries(values, total, lambda where: f"state bin {where[0]}")
    lowest = -np.inf if allow_mass_loss else 1 - PROBABILITY_SUM_TOLERANCE
    if got is None and not lowest <= total <= 1 + PROBABILITY_SUM_TOLERANCE:
        got = f"sums to {total:.6g}"
    if got is not None:
        msg = f"{name} must be a probability distribution over state bins"
        raise ValidationError(
            msg,
            expected="nonnegative, finite entries summing to "
            + ("at most " if allow_mass_loss else "")
            + f"1 (within {PROBABILITY_SUM_TOLERANCE:g})"
            + (
                "; a sum below 1 is mass a previous pass's transitions lost"
                if allow_mass_loss
                else ""
            ),
            got=got,
            hint=f"Pass nonnegative probabilities normalized to sum to 1, e.g. "
            f"{name} / {name}.sum().",
        )


def _check_transition_rows(name: str, matrix: np.ndarray) -> None:
    """Raise unless no row of the joint transition ``matrix`` creates mass.

    A row may sum to less than 1: the detectors build all-zero continuous
    rows for bins nothing can leave, such as an ``EmpiricalMovement`` bin
    never visited, so the joint row keeps only its other discrete states'
    mass. Such a row lowers the evidence; a row above 1 would inflate it.
    """
    row_sums = matrix.sum(axis=1, dtype=np.float64)
    got = _bad_entries(
        matrix, row_sums, lambda where: f"row {where[0]}, column {where[1]}"
    )
    if got is None:
        above = ~(row_sums <= 1 + PROBABILITY_SUM_TOLERANCE)
        if above.any():
            first = int(np.argmax(above))
            got = (
                f"{int(above.sum())} of {above.size} rows sum above 1 "
                f"(row {first} sums to {row_sums[first]:.6g})"
            )
    if got is not None:
        msg = f"{name} rows must be probability distributions"
        raise ValidationError(
            msg,
            expected="nonnegative, finite entries with each row summing to at "
            f"most 1 (within {PROBABILITY_SUM_TOLERANCE:g}); a row below 1 "
            "loses probability, as for a bin with no outgoing transition",
            got=got,
            hint=f"Normalize each row: {name} / {name}.sum(axis=1, "
            "keepdims=True), leaving all-zero rows for bins nothing can leave.",
        )


def _check_discrete_rows(discrete_transition_matrix: np.ndarray) -> None:
    """Raise unless every row of every time bin is a probability distribution."""
    name = "discrete_transition_matrix"
    row_sums = discrete_transition_matrix.sum(axis=-1, dtype=np.float64)
    got = _bad_entries(
        discrete_transition_matrix,
        row_sums,
        lambda where: f"time {where[0]}, from state {where[1]} to state {where[2]}",
    )
    if got is None:
        off = ~(np.abs(row_sums - 1) <= PROBABILITY_SUM_TOLERANCE)
        if off.any():
            time_ind, state = np.unravel_index(int(np.argmax(off)), off.shape)
            got = (
                f"{int(off.sum())} of {off.size} rows sum to other than 1 (time "
                f"{time_ind}, from state {state}, sums to "
                f"{row_sums[time_ind, state]:.6g})"
            )
    if got is not None:
        msg = f"{name} rows must be probability distributions"
        raise ValidationError(
            msg,
            expected="nonnegative, finite entries with each row of each time "
            f"bin summing to 1 (within {PROBABILITY_SUM_TOLERANCE:g})",
            got=got,
            hint=f"Normalize each row: {name} / {name}.sum(axis=-1, keepdims=True).",
        )


def _check_continuous_block_rows(
    continuous_transition_matrix: np.ndarray, state_ind: np.ndarray, n_states: int
) -> None:
    """Raise unless each bin's row sums to at most 1 within each target state.

    The covariate-dependent joint transition is ``C[i, j] * D_t[s_i, s_j]``,
    whose row ``i`` sums to ``sum_k D_t[s_i, k] * R[i, k]`` with ``R[i, k]``
    the sum of ``C[i]`` over the bins of state ``k``. With every ``D_t`` row a
    distribution, ``R <= 1`` is exactly what keeps every joint row at most 1
    for every ``D_t``, without building a joint matrix.
    """
    name = "continuous_transition_matrix"
    states = np.zeros(
        (len(state_ind), n_states),
        dtype=np.result_type(continuous_transition_matrix.dtype, np.float32),
    )
    states[np.arange(len(state_ind)), state_ind] = 1
    block_sums = continuous_transition_matrix @ states
    got = _bad_entries(
        continuous_transition_matrix,
        block_sums,
        lambda where: f"row {where[0]}, column {where[1]}",
    )
    if got is None:
        above = ~(block_sums <= 1 + PROBABILITY_SUM_TOLERANCE)
        if above.any():
            row, state = np.unravel_index(int(np.argmax(above)), above.shape)
            got = (
                f"{int(above.sum())} of {above.size} (bin, target state) rows "
                f"sum above 1 (bin {row} to discrete state {state} sums to "
                f"{block_sums[row, state]:.6g})"
            )
    if got is not None:
        msg = f"{name} rows must be probability distributions"
        raise ValidationError(
            msg,
            expected="nonnegative, finite entries with each bin's row summing "
            f"to at most 1 (within {PROBABILITY_SUM_TOLERANCE:g}) over the bins "
            "of each discrete state",
            got=got,
            hint="Each block of continuous_transition_matrix between the bins "
            "of two discrete states is a conditional transition: normalize its "
            "rows to 1, or leave them zero for bins nothing can leave.",
        )


@functools.partial(jax.jit, static_argnames=("n_bins", "dtype", "n_states"))
def _operator_row_sums(
    operator: TransitionProducts,
    n_bins: int,
    dtype: np.dtype[Any],
    n_states: int | None,
) -> jax.Array:
    """Row sums ``T @ 1`` of an operator, or its per-target-state block sums.

    Jitted: dispatching the products' operations one by one compiled each
    of them, about 1 s for a 7,202-bin structured operator, against 0.1 s
    for one compilation.

    Parameters
    ----------
    operator : TransitionProducts
        Transition operator.
    n_bins : int
        Number of state bins.
    dtype : np.dtype
        Dtype of the all-ones vector and the indicator weights.
    n_states : int or None
        Number of discrete states of per-row weights; None for a stationary
        operator.

    Returns
    -------
    sums : jax.Array, shape (n_bins,) or (n_bins, n_states)
        ``operator.backward(1, None)`` for a stationary operator. With
        weights, column ``k`` is the product with the weight whose column
        ``k`` is one: ``R[i, k]``, the sum of ``T[i, j]`` over the bins ``j``
        of state ``k``, for an operator that scales ``T[i, j]`` by
        ``weight[s_i, s_j]``.
    """
    ones = jnp.ones(n_bins, dtype=dtype)
    if n_states is None:
        return operator.backward(ones, None)
    indicator = jnp.zeros((n_states, n_states), dtype=dtype)
    return jnp.stack(
        [operator.backward(ones, indicator.at[:, k].set(1)) for k in range(n_states)],
        axis=-1,
    )


@functools.partial(jax.jit, static_argnames=("pairs",))
def _operator_adjoint_terms(
    operator: TransitionProducts,
    left: jax.Array,
    right: jax.Array,
    weight: jax.Array | None,
    *,
    pairs: bool,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """Both sides of ``left @ T @ right`` and, optionally, its state-pair terms.

    Parameters
    ----------
    operator : TransitionProducts
        Transition operator; a :class:`TransitionOperator` with ``pairs``.
    left, right : jax.Array, shape (n_state_bins,)
        Probe vectors.
    weight : jax.Array, shape (n_states, n_states), or None
        Per-row discrete weight, None for a stationary operator.
    pairs : bool
        Also return ``operator.pair_products(left, right, weight)``.

    Returns
    -------
    through_backward : jax.Array, shape ()
        ``left @ backward(right)``.
    through_forward : jax.Array, shape ()
        ``forward(left) @ right``.
    pair_terms : jax.Array, shape (n_states, n_states), or None
    """
    precision = jax.lax.Precision.HIGHEST
    through_backward = jnp.dot(
        left, operator.backward(right, weight), precision=precision
    )
    through_forward = jnp.dot(
        operator.forward(left, weight), right, precision=precision
    )
    pair_terms = (
        cast(TransitionOperator, operator).pair_products(left, right, weight)
        if pairs
        else None
    )
    return through_backward, through_forward, pair_terms


def _check_operator_rows(
    operator: TransitionProducts,
    n_bins: int,
    dtype: DTypeLike,
    n_states: int | None = None,
    *,
    pair_states: int | None = None,
) -> None:
    """Raise unless no row of ``operator``'s transition creates mass.

    An operator exposes only its products, so its rows are checked through
    their sums ``T @ 1 = operator.backward(1, weight)``, with the dense
    checks' semantics: as :func:`_check_transition_rows` for a stationary
    operator, and as :func:`_check_continuous_block_rows`, per target state,
    for one given per-row discrete weights (``n_states``), which assumes the
    operator scales ``T[i, j]`` by ``weight[s_i, s_j]`` as every operator in
    the package does. A negative entry that its row's other entries
    outweigh is not visible in the sums. The check costs one product
    (``n_states`` with weights) and its compilation, measured at 0.2 ms and
    0.1 s for a 7,202-bin structured operator, against seconds for the
    checkpointed passes over 10,000 rows.

    The products must also apply one transition: for one fixed pair of
    random nonnegative vectors ``u``, ``v`` (and, with weights, one random
    row-stochastic weight), ``u @ backward(v)`` and ``forward(u) @ v`` must
    agree, and so must the sum of ``pair_products(u, v)`` with
    ``pair_states``, to a relative ``PROBABILITY_SUM_TOLERANCE``. With
    nonnegative terms there is no cancellation, so float32 rounding stays
    far below it (about 1e-6 for 2,000 dense bins).

    Parameters
    ----------
    operator : TransitionProducts
        Transition operator, applied to all-ones vectors.
    n_bins : int
        Number of state bins.
    dtype : dtype
        Working dtype of the products.
    n_states : int, optional
        Number of discrete states of the per-row weights; None for a
        stationary operator.
    pair_states : int, optional, keyword-only
        Number of discrete states of the transition statistics, when they
        are requested; ``pair_products`` must then return
        ``(pair_states, pair_states)``.

    Raises
    ------
    ValidationError
        If applying the operator to an all-ones vector raises ``TypeError``
        or ``ValueError``, or the row sums do not have one entry per state
        bin, are not finite, are negative, or exceed 1 (per target state
        with weights) beyond ``PROBABILITY_SUM_TOLERANCE``; or if
        ``forward``, ``backward`` and ``pair_products`` disagree on the
        probes, ``pair_products`` has another shape, or applying them to the
        probes raises ``TypeError`` or ``ValueError``.
    """
    name = "transition_operator"
    weight = (
        "None"
        if n_states is None
        else f"each ({n_states}, {n_states}) column-indicator weight"
    )
    try:
        sums = np.asarray(
            _operator_row_sums(operator, n_bins, np.dtype(dtype), n_states),
            dtype=np.float64,
        )
    except (TypeError, ValueError) as error:
        msg = f"{name} could not be applied to an all-ones vector"
        raise ValidationError(
            msg,
            expected=f"backward(ones({n_bins}), {weight}) to return row sums",
            got=f"{type(error).__name__}: {error}",
            hint="The operator must act on the state bins of "
            "initial_distribution, and take per-row weights exactly when "
            "discrete_transition_matrix is given.",
        ) from error
    if sums.shape[:1] != (n_bins,):
        msg = f"{name} gives row sums of the wrong shape"
        raise ValidationError(
            msg,
            expected=f"shape ({n_bins},), one sum per state bin",
            got=f"shape {sums.shape[:1]}",
            hint="The operator's state bins must be those of "
            "initial_distribution and state_ind.",
        )
    got = None
    if not np.all(np.isfinite(sums)):
        got = "non-finite row sums (nan or inf)"
    elif sums.min() < 0:
        where = np.unravel_index(int(np.argmin(sums)), sums.shape)
        got = f"negative row sum {sums.min():.6g} at row {where[0]}"
    else:
        above = ~(sums <= 1 + PROBABILITY_SUM_TOLERANCE)
        if above.any():
            where = np.unravel_index(int(np.argmax(above)), above.shape)
            got = (
                f"{int(above.sum())} of {above.size} rows sum above 1 (row "
                f"{where[0]} sums to {sums[where]:.6g})"
                if n_states is None
                else f"{int(above.sum())} of {above.size} (bin, target state) "
                f"rows sum above 1 (bin {where[0]} to discrete state "
                f"{where[1]} sums to {sums[where]:.6g})"
            )
    if got is not None:
        msg = f"{name} rows must be probability distributions"
        raise ValidationError(
            msg,
            expected="rows summing to at most 1 (within "
            f"{PROBABILITY_SUM_TOLERANCE:g})"
            + ("" if n_states is None else " over the bins of each discrete state")
            + "; a row below 1 loses probability, as for a bin with no "
            "outgoing transition",
            got=got,
            hint="Normalize the operator's conditional transitions so each "
            "row sums to 1, leaving zero rows for bins nothing can leave. A "
            "detector's operator holds its continuous transitions' blocks, "
            "such as a custom transition's structured_block.",
        )
    _check_operator_adjoint(operator, n_bins, dtype, n_states, pair_states)


def _check_operator_adjoint(
    operator: TransitionProducts,
    n_bins: int,
    dtype: DTypeLike,
    n_states: int | None,
    pair_states: int | None,
) -> None:
    """Raise unless the operator's products apply one transition.

    See :func:`_check_operator_rows`, which calls it after the row sums pass.
    """
    rng = np.random.default_rng(0)
    left, right = rng.random((2, n_bins)).astype(dtype)
    weight = None
    if n_states is not None:
        weight = rng.random((n_states, n_states)).astype(dtype)
        weight /= weight.sum(axis=1, keepdims=True)
    pairs = pair_states is not None
    try:
        through_backward, through_forward, pair_terms = jax.device_get(
            _operator_adjoint_terms(operator, left, right, weight, pairs=pairs)
        )
    except (TypeError, ValueError) as error:
        products = "forward, backward" + (" and pair_products" if pairs else "")
        msg = "transition_operator could not be applied to probe vectors"
        raise ValidationError(
            msg,
            expected=f"{products} of two ({n_bins},) vectors"
            + ("" if weight is None else f" with a ({n_states}, {n_states}) weight"),
            got=f"{type(error).__name__}: {error}",
            hint="forward must act on the same state bins as backward; "
            "transition statistics also need pair_products, with the discrete "
            "state of each bin.",
        ) from error
    if pairs and np.shape(pair_terms) != (pair_states, pair_states):
        msg = "transition_operator.pair_products has the wrong shape"
        raise ValidationError(
            msg,
            expected=f"shape ({pair_states}, {pair_states}), one term per "
            "pair of discrete states",
            got=f"shape {np.shape(pair_terms)}",
            hint="The operator's discrete states must be those of state_ind "
            "and discrete_transition_matrix.",
        )
    reference = float(through_backward)
    sides = {"forward(u) @ v": float(through_forward)}
    if pairs:
        sides["pair_products(u, v).sum()"] = float(np.sum(pair_terms, dtype=np.float64))
    for side, value in sides.items():
        scale = max(abs(reference), abs(value))
        if not abs(value - reference) <= PROBABILITY_SUM_TOLERANCE * scale:
            msg = "transition_operator's products do not apply one transition"
            raise ValidationError(
                msg,
                expected=f"u @ backward(v) = {side} for nonnegative u and v, "
                f"to a relative {PROBABILITY_SUM_TOLERANCE:g}",
                got=f"u @ backward(v) = {reference:.8g}, {side} = {value:.8g}",
                hint="forward must be the transpose product of backward "
                "(probabilities @ T and T @ values with the same T and "
                "weight), and pair_products must split probabilities * (T @ "
                "values) by discrete state pair.",
            )


def _validate_hmm_inputs(
    *,
    n_time: int,
    initial_distribution: Any,
    dtype: DTypeLike,
    state_ind: Any = None,
    n_states: Any = None,
    transition_matrix: Any = None,
    discrete_transition_matrix: Any = None,
    continuous_transition_matrix: Any = None,
    is_missing: Any = None,
    log_likelihoods: Any = None,
) -> tuple[np.dtype[Any], int | None]:
    """Check the inputs of a forward-backward or Viterbi driver at its entry.

    The one input contract of the dense and checkpointed drivers. It runs on
    the host before any likelihood is evaluated, and reads each transition
    once (a minimum and a float64 row sum), cheap next to the scans that
    apply it every time bin.

    Parameters
    ----------
    n_time : int
        Number of decoding time bins.
    initial_distribution : array_like, shape (n_state_bins,)
        Nonnegative, summing to 1.
    dtype : dtype
        Working dtype; see :func:`_validate_dtype`.
    state_ind : array_like of int, shape (n_state_bins,), optional
        Nonnegative discrete state of each state bin.
    n_states : int, optional
        Number of discrete states; by default the last axis of
        ``discrete_transition_matrix``, or one more than the largest
        ``state_ind``.
    transition_matrix : array_like, shape (n_state_bins, n_state_bins), optional
        Stationary joint transition; rows sum to at most 1.
    discrete_transition_matrix : array_like, shape (n_time, n_states, n_states), optional
        Per-time discrete transitions; rows sum to 1. Needs ``state_ind``.
    continuous_transition_matrix : array_like, shape (n_state_bins, n_state_bins), optional
        Covariate-path continuous transition; each bin's row sums to at most
        1 over the bins of each discrete state.
    is_missing : array_like, shape (n_time,), optional
        True for time bins without observations; checked for shape only.
    log_likelihoods : array_like, shape (n_time, n_state_bins), optional
        Precomputed log likelihoods; checked for shape only.

    Returns
    -------
    dtype : np.dtype
        The validated working dtype.
    n_states : int or None
        The number of discrete states, or None without ``state_ind``.

    Raises
    ------
    ValidationError
        If any input breaks the contract above.
    """
    dtype = _validate_dtype(dtype)
    return dtype, _check_hmm_arrays(
        n_time=n_time,
        initial_distribution=initial_distribution,
        state_ind=state_ind,
        n_states=n_states,
        transition_matrix=transition_matrix,
        discrete_transition_matrix=discrete_transition_matrix,
        continuous_transition_matrix=continuous_transition_matrix,
        is_missing=is_missing,
        log_likelihoods=log_likelihoods,
    )


def _check_hmm_arrays(
    *,
    n_time: int,
    initial_distribution: Any = None,
    n_bins: int | None = None,
    state_ind: Any = None,
    n_states: Any = None,
    transition_matrix: Any = None,
    discrete_transition_matrix: Any = None,
    continuous_transition_matrix: Any = None,
    is_missing: Any = None,
    log_likelihoods: Any = None,
    initial_mass_loss: bool = False,
) -> int | None:
    """Check the shapes and probabilities of :func:`_validate_hmm_inputs`.

    Everything that function checks except the dtype, for the passes that
    compute in their inputs' dtype. The smoothers have no
    ``initial_distribution`` and pass ``n_bins`` instead. The public passes
    set ``initial_mass_loss``, accepting an initial distribution that sums
    below 1, such as a previous call's final prediction.

    Parameters
    ----------
    n_time : int
        Number of time bins.
    initial_distribution : array_like, shape (n_state_bins,), optional
        Nonnegative, summing to 1; sets ``n_state_bins``.
    n_bins : int, optional
        Number of state bins, without ``initial_distribution``.
    state_ind, n_states, transition_matrix, discrete_transition_matrix, continuous_transition_matrix, is_missing, log_likelihoods : optional
        As in :func:`_validate_hmm_inputs`.
    initial_mass_loss : bool, optional
        Accept an ``initial_distribution`` summing below 1. By default False.

    Returns
    -------
    n_states : int or None
        The number of discrete states, or None without ``state_ind``.

    Raises
    ------
    ValidationError
        If any input breaks the contract of :func:`_validate_hmm_inputs`.
    """
    if initial_distribution is None:
        bins_source = "filtered_probs.shape[1]"
    else:
        initial = np.asarray(initial_distribution)
        if initial.ndim != 1 or initial.size == 0:
            msg = "initial_distribution must be a nonempty vector over state bins"
            raise ValidationError(
                msg,
                expected="shape (n_state_bins,) with n_state_bins >= 1",
                got=f"shape {initial.shape}",
                hint="Pass one initial probability per state bin.",
            )
        n_bins, bins_source = initial.size, "len(initial_distribution)"
        _check_distribution(
            "initial_distribution", initial, allow_mass_loss=initial_mass_loss
        )
    assert n_bins is not None  # given directly or by initial_distribution
    shape_hint = (
        f"n_time = {n_time} decoding time bins and n_state_bins = {n_bins} "
        f"({bins_source}) set every input's shape."
    )
    if is_missing is not None:
        _check_shape("is_missing", is_missing, (n_time,), shape_hint)
    if log_likelihoods is not None:
        _check_shape("log_likelihoods", log_likelihoods, (n_time, n_bins), shape_hint)
    if transition_matrix is not None:
        _check_shape(
            "transition_matrix", transition_matrix, (n_bins, n_bins), shape_hint
        )
        _check_transition_rows("transition_matrix", np.asarray(transition_matrix))
    if continuous_transition_matrix is not None:
        _check_shape(
            "continuous_transition_matrix",
            continuous_transition_matrix,
            (n_bins, n_bins),
            shape_hint,
        )
    if state_ind is None:
        return None

    state_ind = np.asarray(state_ind)
    _check_shape("state_ind", state_ind, (n_bins,), shape_hint)
    if state_ind.dtype.kind not in "iu" or state_ind.min() < 0:
        msg = "state_ind must hold nonnegative integers"
        raise ValidationError(
            msg,
            expected="the integer discrete state of each state bin",
            got=f"dtype {state_ind.dtype}"
            if state_ind.dtype.kind not in "iu"
            else f"minimum {state_ind.min()}",
            hint="Pass state_ind as a nonnegative integer array, e.g. "
            "np.asarray(state_ind, dtype=int).",
        )
    source = "n_states"
    if n_states is None and discrete_transition_matrix is not None:
        n_states, source = (
            np.shape(discrete_transition_matrix)[-1],
            "discrete_transition_matrix",
        )
    minimum_states = int(state_ind.max()) + 1
    if n_states is None:
        n_states = minimum_states
    if isinstance(n_states, bool) or not isinstance(n_states, (int, np.integer)):
        msg = "n_states must be an integer"
        raise ValidationError(
            msg,
            expected=f"an integer of at least {minimum_states}",
            got=repr(n_states),
            hint="Pass the number of discrete states, or None to infer it.",
        )
    n_states = int(n_states)
    if n_states < minimum_states:
        msg = "state_ind refers to a discrete state the transitions do not have"
        raise ValidationError(
            msg,
            expected=f"state_ind values below {n_states}",
            got=f"discrete state {minimum_states - 1} with {source} of "
            f"{n_states} states",
            hint="Every state bin's discrete state needs a row and column of "
            "the discrete transitions.",
        )
    if discrete_transition_matrix is not None:
        _check_shape(
            "discrete_transition_matrix",
            discrete_transition_matrix,
            (n_time, n_states, n_states),
            shape_hint,
        )
        _check_discrete_rows(np.asarray(discrete_transition_matrix))
        if continuous_transition_matrix is not None:
            _check_continuous_block_rows(
                np.asarray(continuous_transition_matrix), state_ind, n_states
            )
    return cast(int, n_states)


# What each row after the last row is, for the message of _require_next_rows.
_NEXT_ROW_HINTS = {
    "initial": "initial, the smoothed row after the last row (the first "
    "smoothed row of the following rows)",
    "predicted_probs_next": "predicted_probs_next, the filter's prediction of "
    "the row after the last row (the first predicted row of the following "
    "rows, or filter(...)[0][1] after the recording's last row)",
}


def _check_n_time(n_time: Any, n_rows: int | None) -> None:
    """Raise unless a concrete ``n_time`` is a positive integer row count.

    Parameters
    ----------
    n_time : int-like
        Rows in the whole recording: a Python int (not bool), NumPy integer
        or 0-d integer array.
    n_rows : int or None
        The row count it must reach (rows given without ``ind`` are the
        recording's first rows); None to check only that it is positive.

    Raises
    ------
    ValidationError
        If ``n_time`` is not an integer scalar, is not positive, or is below
        ``n_rows``.
    """
    value = np.asarray(n_time)
    if value.ndim != 0:
        got = f"shape {value.shape}"
    elif not np.issubdtype(value.dtype, np.integer):
        got = f"{n_time!r} of type {type(n_time).__name__}"
    elif value < 1:
        got = f"n_time = {value}"
    elif n_rows is not None and value < n_rows:
        got = f"n_time = {value} with {n_rows} rows and no ind"
    else:
        return
    msg = "n_time must be the number of rows in the whole recording"
    raise ValidationError(
        msg,
        expected="a positive integer (int, NumPy integer or 0-d integer "
        "array, not bool)"
        + ("" if n_rows is None else f", at least the row count ({n_rows})"),
        got=got,
        hint="Pass the recording's length as an int, or omit n_time for rows "
        "that are the whole recording. Rows within a longer recording also "
        "take ind, their row in it.",
    )


def _require_next_rows(
    filtered_probs: Any, ind: Any, n_time: Any, **next_rows: Any
) -> None:
    """Check ``n_time``; raise if rows within a longer recording lack the next.

    A concrete ``n_time`` must be a positive integer, and without ``ind``
    (the rows are the recording's first) at least the row count: a smaller
    one would make the rows from ``n_time`` on zero. The smoother reads the
    rows after the last row (``next_rows``, by argument name) unless the
    rows are the whole recording: ``ind`` not given, and ``n_time`` not
    given or the row count. That is decided from Python values and static
    shapes alone, so the checks run under ``jax.jit`` too, where a missing
    row could not be caught later and the scan would read a placeholder. A
    traced ``n_time`` is not checked and counts as a longer recording.

    Raises
    ------
    ValidationError
        If a concrete ``n_time`` breaks the contract above, or a
        ``next_rows`` value is None and the rows are not the whole
        recording.
    """
    shape = np.shape(filtered_probs)
    # A malformed shape is reported by the checks of the rows.
    n_rows = shape[0] if len(shape) == 2 and 0 not in shape else None
    if n_time is not None and not _is_traced(n_time):
        _check_n_time(n_time, n_rows if ind is None else None)
    missing = [name for name, value in next_rows.items() if value is None]
    if not missing or n_rows is None:
        return
    if ind is None and (
        n_time is None or (not _is_traced(n_time) and int(n_time) == n_rows)
    ):
        return
    names = " and ".join(missing)
    msg = f"{names} must be given for rows within a longer recording"
    raise ValidationError(
        msg,
        expected=f"{names} whenever ind or n_time is given, unless n_time is "
        f"the row count ({n_rows})",
        got=f"{names} None with "
        + ("ind given" if ind is not None else f"n_time = {n_time}"),
        hint="Pass "
        + "; and ".join(_NEXT_ROW_HINTS[name] for name in missing)
        + ". Omit them only when smoothing the whole recording.",
    )


def _check_smoother_rows(
    filtered_probs: Any,
    initial: Any,
    ind: Any,
    n_time: Any,
    predicted_probs: Any,
    predicted_probs_next: Any,
) -> tuple[int, int]:
    """Check the rows a public smoother pass is given and return their shape.

    Parameters
    ----------
    filtered_probs : array, shape (n_rows, n_state_bins)
        Filtered distribution of each row.
    initial : array_like, shape (n_state_bins,), or None
        Smoothed row after the last row, up to scale: nonnegative and finite
        with a positive sum (the smoothed rows are normalized).
    ind : array_like of int, shape (n_rows,), or None
        Recording row index of each row, in ``[0, n_time)``.
    n_time : int or None
        Rows in the whole recording; None for ``n_rows``. A traced value is
        not checked against ``ind``.
    predicted_probs : array, shape (n_rows, n_state_bins)
        The filter's predicted row of each row: of ``filtered_probs``'
        floating dtype, nonnegative and finite, and nonzero wherever the
        filtered row is (the filter's own rows always are).
    predicted_probs_next : array, shape (n_state_bins,), or None
        The filter's prediction of the row after the last: of
        ``filtered_probs``' floating dtype, nonnegative and finite, and for
        rows before the recording's end zero only where ``initial`` is
        (:func:`_check_next_rows_agree`). None is not checked
        (:func:`_require_next_rows` decides when it is allowed).

    Returns
    -------
    n_rows, n_state_bins : int

    Raises
    ------
    ValidationError
        If ``filtered_probs`` is not a nonempty 2-D array, or ``initial``,
        ``ind`` or a prediction breaks the contract above.
    """
    shape = np.shape(filtered_probs)
    if len(shape) != 2 or 0 in shape:
        msg = "filtered_probs must have one row of state bins per time bin"
        raise ValidationError(
            msg,
            expected="shape (n_time, n_state_bins) with both at least 1",
            got=f"shape {shape}",
            hint="Pass the filtered rows a filter pass returns, such as "
            "filter(...)[1][0].",
        )
    n_rows, n_bins = shape
    shape_hint = (
        f"filtered_probs sets n_time = {n_rows} rows and n_state_bins = {n_bins}."
    )
    if initial is not None:
        _check_shape("initial", initial, (n_bins,), shape_hint)
        values = np.asarray(initial)
        total = values.sum(dtype=np.float64)
        got = _bad_entries(values, total, lambda where: f"state bin {where[0]}")
        if got is None and not total > 0:
            got = f"sums to {total:.6g}"
        if got is not None:
            msg = "initial must be nonnegative weights over state bins"
            raise ValidationError(
                msg,
                expected="nonnegative, finite entries with a positive sum (the "
                "smoothed rows are normalized, so the scale does not matter)",
                got=got,
                hint="Pass the smoothed row after the last row, such as the "
                "first row of the next chunk's smoother output.",
            )
    if ind is not None:
        _check_shape("ind", ind, (n_rows,), shape_hint)
        rows = np.asarray(ind)
        n_recording = n_rows if n_time is None else n_time
        got = None
        if rows.dtype.kind not in "iu":
            got = f"dtype {rows.dtype}"
        elif rows.min() < 0:
            got = f"minimum {rows.min()}"
        elif not _is_traced(n_recording) and rows.max() >= n_recording:
            got = f"maximum {rows.max()} with n_time = {n_recording}"
        if got is not None:
            msg = "ind must hold recording row indices"
            raise ValidationError(
                msg,
                expected=f"integers in [0, n_time), n_time = {n_recording}",
                got=got,
                hint="Pass the integer row of the whole recording for each "
                "row of filtered_probs, e.g. np.arange(start, stop), and the "
                "recording's length as n_time.",
            )
    dtype = filtered_probs.dtype
    _check_shape("predicted_probs", predicted_probs, (n_rows, n_bins), shape_hint)
    _check_prediction("predicted_probs", predicted_probs, dtype, filtered_probs)
    if predicted_probs_next is not None:
        _check_shape(
            "predicted_probs_next", predicted_probs_next, (n_bins,), shape_hint
        )
        _check_prediction("predicted_probs_next", predicted_probs_next, dtype)
        n_recording = n_rows if n_time is None else n_time
        last = n_rows - 1 if ind is None else int(np.asarray(ind)[-1])
        if (
            initial is not None
            and not _is_traced(n_recording)
            and last < n_recording - 1
        ):
            _check_next_rows_agree(initial, predicted_probs_next)
    return n_rows, n_bins


def _check_next_rows_agree(initial: Any, predicted_probs_next: Any) -> None:
    """Raise unless ``initial`` is zero wherever ``predicted_probs_next`` is.

    Where the filter predicts zero for the row after the last, that row's
    filtered and smoothed probabilities are zero too, so the two rows after
    the last disagree, and the smoother would divide the smoothed mass by
    the zero away, silently zeroing the posterior. Checked only for rows
    before the recording's end, where both are read.
    """
    initial_values = np.asarray(initial)
    stranded = (np.asarray(predicted_probs_next) == 0) & (initial_values > 0)
    if not stranded.any():
        return
    where = int(np.argmax(stranded))
    msg = "initial must be zero wherever predicted_probs_next is"
    raise ValidationError(
        msg,
        expected="the smoothed and the filter's predicted row of the same row "
        "after the last: where the filter predicts zero, the row's filtered "
        "and smoothed probabilities are zero too",
        got=f"initial {float(initial_values[where]):.6g} at state bin {where}, where "
        "predicted_probs_next is 0",
        hint="Pass the first smoothed row and the first predicted row of the "
        "following rows, as initial and predicted_probs_next.",
    )


@jax.jit
def _predicted_rows_summary(
    predicted_probs: jax.Array, filtered_probs: jax.Array
) -> tuple[jax.Array, ...]:
    """Scalars the checks of the predicted rows read, from one fused device pass.

    Reductions instead of host copies: the rows are posterior-sized, and a
    device array caches its host copy for its lifetime.

    Returns
    -------
    all_finite : bool
    minimum : scalar
        The smallest entry, first found (row-major) at ``minimum_row``,
        ``minimum_bin``.
    minimum_row, minimum_bin : int
    lost : bool
        Whether a predicted entry is zero where its filtered entry is
        positive, first at ``lost_row``, ``lost_bin``.
    lost_row, lost_bin : int
    """
    row_minimum = predicted_probs.min(axis=1)
    minimum_row = jnp.argmin(row_minimum)
    lost_rows = ((predicted_probs == 0) & (filtered_probs > 0)).any(axis=1)
    lost_row = jnp.argmax(lost_rows)
    return (
        jnp.isfinite(predicted_probs).all(),
        row_minimum[minimum_row],
        minimum_row,
        jnp.argmin(predicted_probs[minimum_row]),
        lost_rows.any(),
        lost_row,
        jnp.argmax((predicted_probs[lost_row] == 0) & (filtered_probs[lost_row] > 0)),
    )


def _predicted_rows_fault(
    predicted_probs: ConcreteArray, filtered_probs: ConcreteArray
) -> str | None:
    """Describe the first fault of the predicted rows, or return None.

    A non-finite or negative entry, or a zero where the filtered row is
    positive: a row's filtered distribution is its prediction times the
    likelihood, normalized, so a bin its prediction gives zero has zero
    filtered probability, and a predicted row that is zero where its
    filtered row is not is misaligned or was zeroed.

    Concrete rows are checked inside a ``jax.jit`` trace too (rows a jitted
    function closes over); None, unchecked, if the summary cannot be
    evaluated there.
    """
    # Concrete rows a jitted function closes over are not tracers, but a
    # jitted call inside its trace returns tracers: evaluated now instead.
    with jax.ensure_compile_time_eval():
        summary = _predicted_rows_summary(predicted_probs, filtered_probs)
    if _is_traced(*summary):
        return None  # not evaluable here, as for traced rows
    all_finite, minimum, minimum_row, minimum_bin, lost, lost_row, lost_bin = (
        jax.device_get(summary)
    )
    if not all_finite:
        return "non-finite entries (nan or inf)"
    if minimum < 0:
        return (
            f"minimum entry {float(minimum):.6g} at row {minimum_row}, "
            f"state bin {minimum_bin}"
        )
    if lost:
        return (
            f"zero at row {lost_row}, state bin {lost_bin}, where "
            "filtered_probs is positive"
        )
    return None


def _check_prediction(
    name: str,
    prediction: ConcreteArray,
    dtype: np.dtype[Any],
    filtered_probs: ConcreteArray | None = None,
) -> None:
    """Raise unless ``prediction`` could be the filter's prediction.

    Parameters
    ----------
    name : str
        Argument name for the message.
    prediction : array, shape (n_rows, n_state_bins) or (n_state_bins,)
        The filter's predicted rows, or its prediction of the row after the
        last.
    dtype : np.dtype
        The dtype of the filtered rows, which the filter's predictions take.
    filtered_probs : array, shape (n_rows, n_state_bins), optional
        The filtered rows, given with the predicted rows: those are checked
        on the device (:func:`_predicted_rows_fault`), and must also be
        nonzero wherever the filtered row is positive. Without it,
        ``prediction`` is the small next prediction, checked on the host.

    Raises
    ------
    ValidationError
        If ``prediction`` is not floating or not of ``dtype``, has a
        negative or non-finite entry, or (with ``filtered_probs``) is zero
        where the filtered row is positive.
    """
    msg = f"{name} must be the filter's prediction"
    # jnp.issubdtype, as bfloat16's NumPy kind is "V", not "f".
    floating = jnp.issubdtype(prediction.dtype, jnp.floating)
    if not floating or prediction.dtype != dtype:
        # A wider prediction would silently widen the posterior and the scan.
        raise ValidationError(
            msg,
            expected=f"dtype {dtype}, the dtype of filtered_probs"
            if floating
            else "a floating dtype"
            + (
                f", {dtype} as filtered_probs"
                if jnp.issubdtype(dtype, jnp.floating)
                else ""
            ),
            got=f"dtype {prediction.dtype}",
            hint="The filter returns its predictions in the dtype of its "
            "filtered rows: pass both as filter(...) returned them, without "
            "casting either.",
        )
    if filtered_probs is None:
        values = np.asarray(prediction)
        got = _bad_entries(
            values,
            values.sum(dtype=np.float64),
            lambda where: f"state bin {where[0]}",
        )
        expected = "nonnegative, finite entries"
        hint = (
            "Pass the filter's prediction of the row after the last: "
            "filter(...)[0][1] after the recording's last row, or the first "
            "predicted row of the following rows."
        )
    else:
        got = _predicted_rows_fault(prediction, filtered_probs)
        expected = "nonnegative, finite entries, positive wherever the filtered row is"
        hint = (
            "Pass the predicted rows the filter returned with filtered_probs, "
            "aligned with them row for row: filter(...)[1][1]."
        )
    if got is not None:
        raise ValidationError(msg, expected=expected, got=got, hint=hint)


def _chunk_rows(array: jax.Array, rows: np.ndarray) -> jax.Array:
    """Take a chunk's consecutive rows: the array itself when they are all of it.

    Read where it is, a single chunk adds no copy of its rows beside the
    array through the pass; a shorter chunk is a contiguous slice.

    Parameters
    ----------
    array : jax.Array, shape (n_time, ...)
        Rows of the whole recording.
    rows : np.ndarray of int, shape (n_rows,)
        Consecutive, increasing row indices.

    Returns
    -------
    chunk : jax.Array, shape (n_rows, ...)
    """
    start, stop = int(rows[0]), int(rows[-1]) + 1
    if start == 0 and stop == array.shape[0]:
        return array
    return array[start:stop]


def _store_chunk_rows(
    buffer: np.ndarray | None,
    chunk: jax.Array,
    time_inds: np.ndarray,
    n_time: int,
) -> np.ndarray:
    """Copy one chunk's rows into the host log-likelihood buffer, allocating it first.

    Assignment copies into the final host buffer, so the chunk can be freed
    after the filter. Retaining a NumPy view would keep the device chunk
    alive on CPU; retaining separate chunk copies would double host storage.
    """
    if buffer is None:
        buffer = np.empty((n_time, chunk.shape[1]), dtype=chunk.dtype)
    buffer[int(time_inds[0]) : int(time_inds[-1]) + 1] = np.asarray(chunk)
    return buffer


def _call_log_likelihood_chunk(
    log_likelihood_func: Callable[..., ConcreteArray],
    time_edges: npt.ArrayLike,
    log_likelihood_args: tuple[Any, ...],
    rows: slice,
    is_missing_chunk: np.ndarray | None,
) -> ConcreteArray:
    """Evaluate one chunk's log likelihood with global spike binning.

    A ``row_slice_aware`` callback receives the FULL ``time_edges`` plus the
    chunk's global row range ``rows``, so a spike lands in the row that owns it
    on the full timeline. An unmarked callback reaches here only as the single
    chunk (see :func:`_require_row_slice_aware`) and is called on the full
    timeline. ``time_edges`` is passed through unchanged, as the driver's
    caller gave it.
    """
    if not accepts_row_slice(log_likelihood_func):
        return log_likelihood_func(
            *log_likelihood_args, time_edges=time_edges, is_missing=is_missing_chunk
        )
    return log_likelihood_func(
        *log_likelihood_args,
        time_edges=time_edges,
        is_missing=is_missing_chunk,
        row_slice=rows,
    )


def _state_marginals(posterior: jax.Array, aggregation: jax.Array) -> jax.Array:
    """Sum state-bin probabilities into discrete states at full float32 precision.

    Parameters
    ----------
    posterior : jax.Array, shape (n_time, n_state_bins)
        Probability of each state bin at each time bin.
    aggregation : jax.Array, shape (n_state_bins, n_states)
        One-hot state membership.

    Returns
    -------
    state_probabilities : jax.Array, shape (n_time, n_states)
    """
    # The default CUDA precision (TF32) visibly changes these sums.
    return jnp.matmul(posterior, aggregation, precision=jax.lax.Precision.HIGHEST)


class FilterSmootherResult(NamedTuple):
    """Outputs of the chunked forward-backward drivers.

    Returned by :func:`chunked_filter_smoother` and
    :func:`chunked_filter_smoother_covariate_dependent`. It unpacks by
    position: the eight fields through ``predictive_posterior`` keep the order
    of the tuple those drivers returned before, and later fields follow them.

    Attributes
    ----------
    acausal_posterior : np.ndarray or jax.Array, shape (n_time, n_state_bins)
        Smoothed state probabilities. A JAX array with ``host_outputs=False``.
    acausal_state_probabilities : np.ndarray, shape (n_time, n_states)
        Smoothed state probabilities for each state index.
    marginal_log_likelihood : float
        Log marginal likelihood of the observations, summed in float64.
    causal_state_probabilities : np.ndarray, shape (n_time, n_states)
        Filtered state probabilities for each state index.
    predictive_state_probabilities : np.ndarray, shape (n_time, n_states)
        One-step-ahead predicted state probabilities for each state index.
    log_likelihoods : np.ndarray, shape (n_time, n_state_bins), or None
        Log likelihoods for each state bin at each time point; None when they
        were neither given, cached nor accumulated. Given or cached, they are
        the caller's array or the callback's values as returned, so the rows
        of bins marked missing keep whatever those held; accumulated, those
        rows are 0, the neutral values the filter used.
    causal_posterior : np.ndarray or jax.Array, shape (n_time, n_state_bins), or None
        Filtered state probabilities. A JAX array with ``host_outputs=False``;
        None when ``outputs`` leaves it out.
    predictive_posterior : np.ndarray or jax.Array, shape (n_time, n_state_bins), or None
        One-step-ahead predicted state probabilities over state bins. A JAX
        array with ``host_outputs=False``; None when ``outputs`` leaves it
        out.
    degenerate_indices : np.ndarray of int, shape (n_degenerate,)
        Increasing time indices whose log likelihoods are ``-inf`` in every
        state bin. Found during the forward pass, so they are available even
        when the log likelihoods are not cached (``log_likelihoods`` is None).
    transition_responses : np.ndarray, shape (n_time - 1, n_states, n_states), or None
        Expected discrete transitions from each row to the next, when
        :func:`chunked_filter_smoother_covariate_dependent` was asked for them
        (``transition_responses=True``); otherwise None.
    """

    acausal_posterior: np.ndarray | jax.Array
    acausal_state_probabilities: np.ndarray
    marginal_log_likelihood: float
    causal_state_probabilities: np.ndarray
    predictive_state_probabilities: np.ndarray
    log_likelihoods: np.ndarray | None
    causal_posterior: np.ndarray | jax.Array | None
    predictive_posterior: np.ndarray | jax.Array | None
    degenerate_indices: np.ndarray
    transition_responses: np.ndarray | None = None


# The posteriors over state bins that the chunked drivers return only on request.
_OPTIONAL_POSTERIORS = frozenset({"causal_posterior", "predictive_posterior"})


def _chunked_filter_smoother(
    filter_chunk: Callable[..., tuple[Any, ...]],
    smoother_chunk: Callable[..., tuple[jax.Array, jax.Array | None]],
    *,
    time_edges: ConcreteArray,
    state_ind: np.ndarray,
    n_states: int,
    initial_distribution: np.ndarray,
    log_likelihood_func: Callable[..., ConcreteArray],
    log_likelihood_args: tuple[Any, ...],
    is_missing: np.ndarray | None,
    n_chunks: int,
    log_likelihoods: np.ndarray | None,
    cache_log_likelihoods: bool,
    dtype: DTypeLike,
    accumulate_log_likelihoods: bool,
    host_outputs: bool,
    outputs: Collection[str],
) -> FilterSmootherResult:
    """Chunked forward-backward shared by the stationary and covariate drivers.

    The transition model enters only through the per-chunk steps, which
    close over the device transition arrays. They must leave their inputs
    intact: a single chunk of kept log likelihoods, or of the returned causal
    posterior, is passed as the kept array itself.

    Parameters
    ----------
    filter_chunk : callable
        ``filter_chunk(initial_distribution, log_likelihoods, time_inds)``
        filters one chunk from the predicted distribution of its first row,
        returning ``((_, predicted_probs_next), (causal_posterior,
        predicted_probs, increments))`` as :func:`_filter_impl` does.
        ``time_inds`` is the chunk's global row indices (device array).
    smoother_chunk : callable
        ``smoother_chunk(filtered_probs, predicted_probs, initial,
        predicted_probs_next, time_inds, n_time)`` smooths one chunk
        backward from ``initial``, the smoothed row after the chunk (the
        last filtered row for the final chunk), dividing by the filter's
        predicted rows and its prediction of the row after the chunk, as
        :func:`_smoother_impl` does, and returns ``(smoothed, pairs)``.
        ``pairs`` is None, or each row's expected discrete transitions to the
        next row, shape (n_rows, n_states, n_states), which the driver
        returns as ``transition_responses``.

    time_edges : array_like, shape (n_time + 1,)
        Boundaries of the decoding bins; their number sets the time bins.
    state_ind : np.ndarray, shape (n_state_bins,)
        Connects the discrete states to the state space.
    n_states : int
        Number of discrete states, as validated: a state may have no bins.
    initial_distribution : np.ndarray, shape (n_state_bins,)
        Initial probability of each state bin.
    log_likelihood_func : callable
        Called as ``log_likelihood_func(*log_likelihood_args,
        time_edges=time_edges, is_missing=...)``; a callable marked by
        :func:`row_slice_aware` also receives ``row_slice=slice(start, stop)``
        per chunk.
    log_likelihood_args : tuple
        Extra positional arguments passed to ``log_likelihood_func``.
    is_missing : np.ndarray, shape (n_time,), or None
        True for time bins without observations.
    n_chunks : int
        Number of chunks to split the time bins into.
    log_likelihoods : np.ndarray, shape (n_time, n_state_bins), or None
        Precomputed log likelihoods used instead of calling
        ``log_likelihood_func``.
    cache_log_likelihoods : bool
        If True, compute and cache the log likelihoods before the loop.
    dtype : dtype
        Working dtype, float32 or float64.
    accumulate_log_likelihoods : bool
        If True and the log likelihoods are not cached, copy each chunk's rows
        into one host array that is returned.
    host_outputs : bool
        If True, return the posteriors as NumPy arrays; otherwise keep them on
        the device as JAX arrays.
    outputs : collection of str
        Names of the optional posteriors to return, from
        ``_OPTIONAL_POSTERIORS``; other names are ignored. Without
        ``"causal_posterior"`` or ``"predictive_posterior"``, hand each
        chunk's filtered or predicted rows to its smoother step (their last
        reader) instead of concatenating them, and return that posterior
        None, so they are released during the backward pass instead of held
        next to the smoothed posterior. The smoother reads both, so both are
        built whatever is returned.

    The returns are those of :func:`chunked_filter_smoother`.
    """
    keep_causal_posterior = "causal_posterior" in outputs
    keep_predictive_posterior = "predictive_posterior" in outputs
    causal_posterior = []
    predictive_posterior = []
    predictive_state_probabilities = []
    causal_state_probabilities = []
    acausal_posterior = []
    acausal_state_probabilities = []
    transition_pairs = []
    # Device increments, summed in float64 after the loop so the host does not
    # wait for each chunk's filter.
    chunk_increments = []
    degenerate_indices = []
    n_nan_total = 0

    n_time = len(time_edges) - 1
    # Validate n_chunks: ensure it doesn't exceed n_time to avoid empty chunks
    if n_chunks > n_time:
        msg = f"n_chunks ({n_chunks}) cannot exceed n_time ({n_time})"
        raise ValidationError(
            msg,
            expected=f"1 <= n_chunks <= {n_time}",
            got=f"n_chunks={n_chunks}",
            hint="Each chunk must contain at least one time bin; use fewer chunks.",
        )
    time_chunks = np.array_split(np.arange(n_time), n_chunks)

    # Convert inputs to JAX arrays once at the top - keep data on device
    # Cast to desired dtype for precision control
    state_ind_jax = jnp.asarray(state_ind)  # Keep as integer
    initial_distribution_jax = jnp.asarray(initial_distribution, dtype=dtype)

    # Create aggregation matrix for marginalizing state bins -> discrete states
    # This is reused across all chunks. In the working dtype, so the state
    # probabilities have the posteriors' dtype: one_hot's default follows
    # JAX's 64-bit mode instead.
    state_aggregation_matrix = jax.nn.one_hot(
        state_ind_jax, n_states, dtype=dtype
    )  # (n_state_bins, n_states)

    # Initialize variables that may be referenced in loop conditionals
    predicted_probs_next: jax.Array | None = None
    acausal_posterior_chunk: jax.Array | None = None

    # Precompute or convert log_likelihoods to JAX once
    if cache_log_likelihoods and log_likelihoods is None:
        log_likelihoods = cast(
            np.ndarray,
            log_likelihood_func(
                *log_likelihood_args, time_edges=time_edges, is_missing=is_missing
            ),
        )
        _check_shape(
            "log_likelihood_func output",
            log_likelihoods,
            (n_time, len(initial_distribution)),
            _CALLBACK_SHAPE_HINT,
        )
    log_likelihoods_jax = (
        jnp.asarray(log_likelihoods, dtype=dtype)
        if log_likelihoods is not None
        else None
    )
    accumulated_log_likelihoods: np.ndarray | None = None
    if log_likelihoods_jax is None:
        _require_row_slice_aware(
            log_likelihood_func,
            n_chunks,
            chunking=f"n_chunks={n_chunks} without cached log likelihoods",
            hint="Mark the callback, pass log_likelihoods or "
            "cache_log_likelihoods=True, or use n_chunks=1.",
        )

    # Forward pass: accumulate JAX arrays
    for chunk_id, time_inds_np in enumerate(time_chunks):
        # Convert time_inds to JAX once to avoid repeated host↔device syncs
        time_inds = jnp.asarray(time_inds_np)

        is_missing_chunk = is_missing[time_inds_np] if is_missing is not None else None
        if log_likelihoods_jax is not None:
            log_likelihood_chunk: ConcreteArray = _neutralize_missing(
                _chunk_rows(log_likelihoods_jax, time_inds_np), is_missing_chunk
            )
        else:
            log_likelihood_chunk = _call_log_likelihood_chunk(
                log_likelihood_func,
                time_edges,
                log_likelihood_args,
                slice(int(time_inds_np[0]), int(time_inds_np[-1]) + 1),
                is_missing_chunk,
            )
            _check_shape(
                "log_likelihood_func output",
                log_likelihood_chunk,
                (len(time_inds_np), len(initial_distribution)),
                _CALLBACK_SHAPE_HINT,
            )
            log_likelihood_chunk = _neutralize_missing(
                jnp.asarray(log_likelihood_chunk, dtype=dtype), is_missing_chunk
            )
            if accumulate_log_likelihoods:
                accumulated_log_likelihoods = _store_chunk_rows(
                    accumulated_log_likelihoods,
                    log_likelihood_chunk,
                    time_inds_np,
                    n_time,
                )

        # Tally degenerate (all -inf) and NaN timesteps at one host sync
        # point. Accumulated across chunks and reported once after the forward
        # pass.
        chunk_degenerate, n_nan = _accumulate_chunk_degeneracy(
            log_likelihood_chunk, time_inds_np
        )
        degenerate_indices.append(chunk_degenerate)
        n_nan_total += n_nan

        chunk_initial = cast(
            jax.Array,
            initial_distribution_jax if chunk_id == 0 else predicted_probs_next,
        )
        (
            (_, predicted_probs_next),
            (causal_posterior_chunk, predicted_probs_chunk, increments),
        ) = filter_chunk(
            initial_distribution=chunk_initial,
            log_likelihoods=log_likelihood_chunk,
            time_inds=time_inds,
        )
        # A chunk's own rows (computed, or copied from the kept array) are
        # freed here, not when the next chunk replaces them.
        del log_likelihood_chunk

        # Keep as JAX arrays - no conversion to NumPy yet
        # Marginalize state bins -> discrete states by summing probabilities
        causal_posterior.append(causal_posterior_chunk)
        causal_state_probabilities.append(
            _state_marginals(causal_posterior_chunk, state_aggregation_matrix)
        )
        predictive_posterior.append(predicted_probs_chunk)
        predictive_state_probabilities.append(
            _state_marginals(predicted_probs_chunk, state_aggregation_matrix)
        )
        # The names must not keep a chunk alive into the backward pass.
        del causal_posterior_chunk, predicted_probs_chunk

        chunk_increments.append(increments)

    marginal_likelihood = 0.0
    for increments in chunk_increments:
        marginal_likelihood += _float64_evidence(increments)
    del chunk_increments
    degenerate_time_indices = np.concatenate(degenerate_indices)
    _report_degenerate_and_nan_timesteps(
        len(degenerate_time_indices),
        n_nan_total,
        n_time,
        marginal_log_likelihood=float(marginal_likelihood),
    )

    if accumulated_log_likelihoods is not None:
        log_likelihoods = accumulated_log_likelihoods
    # Converted from host rows or another dtype, the device log likelihoods
    # belong to this function alone: not held through the backward pass.
    del log_likelihoods_jax

    # Concatenate JAX arrays on device. Unkept, the filtered and predicted
    # chunks are not concatenated: the backward pass consumes them one by one.
    # Each kept list's chunks are released right after their concatenation,
    # so they never coexist with the other posterior's chunks and its
    # concatenation.
    causal_posterior_jax: jax.Array | None = None
    if keep_causal_posterior:
        causal_posterior_jax = jnp.concatenate(causal_posterior)
        causal_posterior.clear()
    causal_state_probabilities_jax = jnp.concatenate(causal_state_probabilities)
    predictive_posterior_jax: jax.Array | None = None
    if keep_predictive_posterior:
        predictive_posterior_jax = jnp.concatenate(predictive_posterior)
        predictive_posterior.clear()
    predictive_state_probabilities_jax = jnp.concatenate(predictive_state_probabilities)

    # Backward pass: accumulate JAX arrays. Each chunk's last row is divided
    # by the prediction of the row after it: the next chunk's first predicted
    # row, or for the last chunk the filter's final prediction (unread there,
    # as the recording's last row is its own smoothed row).
    following_predicted = cast(jax.Array, predicted_probs_next)
    for chunk_id, time_inds_np in enumerate(reversed(time_chunks)):
        time_inds = jnp.asarray(time_inds_np)

        # The filtered and predicted rows are the unkept chunk itself, which
        # nothing reads again, or rows of the kept concatenation.
        filtered_probs = (
            causal_posterior.pop()
            if causal_posterior_jax is None
            else _chunk_rows(causal_posterior_jax, time_inds_np)
        )
        predicted_probs = (
            predictive_posterior.pop()
            if predictive_posterior_jax is None
            else _chunk_rows(predictive_posterior_jax, time_inds_np)
        )
        acausal_posterior_chunk, pairs = smoother_chunk(
            filtered_probs=filtered_probs,
            predicted_probs=predicted_probs,
            initial=(
                filtered_probs[-1]
                if chunk_id == 0
                else cast(jax.Array, acausal_posterior_chunk)[0]
            ),
            predicted_probs_next=following_predicted,
            time_inds=time_inds,
            n_time=n_time,
        )
        following_predicted = predicted_probs[0]
        del filtered_probs, predicted_probs
        acausal_posterior.append(acausal_posterior_chunk)
        acausal_state_probabilities.append(
            _state_marginals(acausal_posterior_chunk, state_aggregation_matrix)
        )
        if pairs is not None:
            transition_pairs.append(pairs)

    # Concatenate JAX arrays on device
    acausal_posterior_jax = jnp.concatenate(acausal_posterior[::-1])
    acausal_state_probabilities_jax = jnp.concatenate(acausal_state_probabilities[::-1])
    del acausal_posterior
    # The last row has no successor (its pairs are zero).
    transition_responses = (
        np.asarray(jnp.concatenate(transition_pairs[::-1])[: n_time - 1])
        if transition_pairs
        else None
    )

    # The state probabilities are small and always go to the host; the
    # (n_time, n_state_bins) posteriors only when the caller wants host arrays.
    spatial = np.asarray if host_outputs else jnp.asarray
    return FilterSmootherResult(
        acausal_posterior=spatial(acausal_posterior_jax),
        acausal_state_probabilities=np.asarray(acausal_state_probabilities_jax),
        marginal_log_likelihood=float(marginal_likelihood),
        causal_state_probabilities=np.asarray(causal_state_probabilities_jax),
        predictive_state_probabilities=np.asarray(predictive_state_probabilities_jax),
        # Keep as original (may be None or NumPy)
        log_likelihoods=log_likelihoods,
        causal_posterior=None
        if causal_posterior_jax is None
        else spatial(causal_posterior_jax),
        predictive_posterior=None
        if predictive_posterior_jax is None
        else spatial(predictive_posterior_jax),
        degenerate_indices=degenerate_time_indices,
        transition_responses=transition_responses,
    )


def chunked_filter_smoother(
    time_edges: ConcreteArray,
    state_ind: np.ndarray,
    initial_distribution: np.ndarray,
    transition_matrix: np.ndarray,
    log_likelihood_func: Callable[..., ConcreteArray],
    log_likelihood_args: tuple[Any, ...],
    is_missing: np.ndarray | None = None,
    n_chunks: int = 1,
    log_likelihoods: np.ndarray | None = None,
    # positional: ``dtype`` after it is public positional API (a test pins it)
    cache_log_likelihoods: bool = True,  # noqa: FBT001, FBT002
    dtype: DTypeLike = jnp.float32,
    *,
    accumulate_log_likelihoods: bool = False,
    host_outputs: bool = True,
    outputs: Collection[str] = _OPTIONAL_POSTERIORS,
) -> FilterSmootherResult:
    """Filter and smooth the state probabilities in chunks.

    Parameters
    ----------
    time_edges : array_like, shape (n_time + 1,)
        Boundaries of the decoding bins (in seconds), passed to
        ``log_likelihood_func``; their number sets the time bins.
    state_ind : np.ndarray, shape (n_state_bins,)
        Connects the discrete states to the state space.
    initial_distribution : np.ndarray, shape (n_state_bins,)
        Initial probability of each state bin: nonnegative, summing to 1
        (within ``PROBABILITY_SUM_TOLERANCE``).
    transition_matrix : np.ndarray, shape (n_state_bins, n_state_bins)
        Stationary transition probability between state bins: nonnegative,
        each row summing to at most 1. A row below 1 loses probability, as an
        all-zero row does for a bin nothing can leave.
    log_likelihood_func : callable
        Called as ``log_likelihood_func(*log_likelihood_args,
        time_edges=time_edges, is_missing=...)`` with the FULL ``time_edges``,
        the signature of the detectors' ``compute_log_likelihood``. Without
        cached or given log likelihoods, a callable marked by
        :func:`row_slice_aware` is called per chunk and also receives
        ``row_slice=slice(start, stop)`` and the chunk's ``is_missing`` rows,
        so each decoding spike is binned once against the whole timeline and
        lands in the row that owns it. An unmarked callable is called once for
        the whole timeline; with ``n_chunks > 1`` and no cached likelihoods it
        raises ``ValidationError``.
    log_likelihood_args : tuple
        Positional arguments passed to ``log_likelihood_func``.
    is_missing : np.ndarray, shape (n_time,), optional
        True for time bins without observations, which get neutral
        likelihoods. By default None (none missing).
    n_chunks : int, optional
        Number of chunks to split the data into, by default 1.
    log_likelihoods : np.ndarray | None, optional
        Precomputed log likelihoods, shape (n_time, n_state_bins), used
        instead of calling ``log_likelihood_func``. By default None.
    cache_log_likelihoods : bool, optional
        If True, log likelihoods are cached, by default True.
    dtype : dtype, optional
        Working dtype, float32 (the default) or float64. Use float64 for
        numerically challenging problems; it requires JAX's 64-bit mode
        (``JAX_ENABLE_X64=1``) and raises ``ValidationError`` without it.
    accumulate_log_likelihoods : bool, optional, keyword-only
        If True and the log likelihoods are not cached, each chunk's rows are
        copied into a single preallocated host array so the returned
        ``log_likelihoods`` covers every row in global order instead of being
        ``None``. This allocates the full (n_time, n_state_bins) array, so set
        it only when the caller explicitly asked for the log likelihoods.
        Keyword-only, and last, so that it cannot capture a positional argument
        aimed at a parameter that predates it (``dtype``). By default False.
    host_outputs : bool, optional, keyword-only
        If True (the default), the (n_time, n_state_bins) posteriors that are
        returned are NumPy arrays. If False, they stay on the device as JAX
        arrays, so a caller that needs only some of them, or computes on them
        on the device, does not copy them all to the host.
    outputs : collection of str, optional, keyword-only
        Names of the optional posteriors to return, ``"causal_posterior"``
        and ``"predictive_posterior"``; other names are ignored, and the
        other results are always returned. One left out is None and is not
        held: the filter builds the filtered and predicted rows either way,
        as the smoother divides by the predicted rows, but unrequested rows
        are not concatenated, and each chunk's rows are released once the
        smoother has used them, so they are never held next to the smoothed
        posterior. Their state probabilities are returned either way. By default
        both.

    Returns
    -------
    result : FilterSmootherResult
        Named tuple of ``acausal_posterior``, ``acausal_state_probabilities``,
        ``marginal_log_likelihood``, ``causal_state_probabilities``,
        ``predictive_state_probabilities``, ``log_likelihoods``,
        ``causal_posterior``, ``predictive_posterior`` and
        ``degenerate_indices``; see :class:`FilterSmootherResult` for shapes.

    Raises
    ------
    ValidationError
        If ``dtype`` is neither float32 nor float64 with JAX's 64-bit mode
        on; an input's shape does not match ``n_time = len(time_edges) - 1`` and
        ``n_state_bins = len(initial_distribution)``; an input breaks the
        probability contract of its parameter description; or
        ``log_likelihood_func`` returns the wrong shape.
    DataError
        If a log likelihood outside the bins marked missing is NaN or ``+inf``.
    """
    _, n_states = _validate_hmm_inputs(
        n_time=_validate_time_edges(time_edges),
        initial_distribution=initial_distribution,
        dtype=dtype,
        state_ind=state_ind,
        transition_matrix=transition_matrix,
        is_missing=is_missing,
        log_likelihoods=log_likelihoods,
    )
    transition_matrix_jax = jnp.asarray(transition_matrix, dtype=dtype)

    def filter_chunk(
        initial_distribution: jax.Array,
        log_likelihoods: jax.Array,
        time_inds: jax.Array,  # noqa: ARG001 -- chunked-filter callback signature
    ) -> tuple[Any, ...]:
        return cast(
            tuple[Any, ...],
            _filter_jit(
                initial_distribution=initial_distribution,
                transition_matrix=transition_matrix_jax,
                log_likelihoods=log_likelihoods,
            ),
        )

    def smoother_chunk(
        filtered_probs: jax.Array,
        predicted_probs: jax.Array,
        initial: jax.Array,
        predicted_probs_next: jax.Array,
        time_inds: jax.Array,
        n_time: int,
    ) -> tuple[jax.Array, None]:
        smoothed = _smoother_jit(
            transition_matrix=transition_matrix_jax,
            filtered_probs=filtered_probs,
            initial=initial,
            ind=time_inds,
            n_time=n_time,
            predicted_probs=predicted_probs,
            predicted_probs_next=predicted_probs_next,
        )
        return cast(jax.Array, smoothed), None

    return _chunked_filter_smoother(
        filter_chunk,
        smoother_chunk,
        time_edges=time_edges,
        state_ind=state_ind,
        n_states=cast(int, n_states),
        initial_distribution=initial_distribution,
        log_likelihood_func=log_likelihood_func,
        log_likelihood_args=log_likelihood_args,
        is_missing=is_missing,
        n_chunks=n_chunks,
        log_likelihoods=log_likelihoods,
        cache_log_likelihoods=cache_log_likelihoods,
        dtype=dtype,
        accumulate_log_likelihoods=accumulate_log_likelihoods,
        host_outputs=host_outputs,
        outputs=outputs,
    )


def _viterbi_impl(
    initial_distribution: ConcreteArray,
    transition_matrix: ConcreteArray,
    log_likelihoods: ConcreteArray,
    *,
    drop_unsatisfiable: bool,
) -> tuple[jax.Array, jax.Array]:
    r"""Compute the most likely state sequence. This is called the Viterbi algorithm.

    Parameters
    ----------
    initial_distribution : jax.Array, shape (n_states,)
        Initial state distribution
    transition_matrix : jax.Array, shape (n_states, n_states)
        Transition matrix
    log_likelihoods : jax.Array, shape (n_time, n_states)
        Log likelihoods for each state at each time point.
    drop_unsatisfiable : bool
        As for :func:`_viterbi_scan`.

    Returns
    -------
    most_likely_state_sequence : jax.Array, shape (n_time,)
    counts : jax.Array, shape (4,)
        As counted by :func:`_viterbi_scan`.

    Notes
    -----
    Base case at t=T: terminal cost is 0, we accumulate from t=T-1 down.
    """
    # The log transition is computed once, outside the scan; _safe_log maps
    # zero probabilities to -inf, not NaN.
    return _viterbi_scan(
        initial_distribution,
        log_likelihoods,
        None,
        _StationaryTransition(transition_matrix).log(),
        drop_unsatisfiable=drop_unsatisfiable,
    )


# JIT-compiled non-donating implementation (safe to reuse inputs across calls)
_viterbi_jit = jax.jit(_viterbi_impl, static_argnames="drop_unsatisfiable")


def _viterbi_decode(
    jitted: Callable[..., tuple[jax.Array, jax.Array]],
    n_all_impossible: int | None,
    **arrays: Any,
) -> tuple[jax.Array, jax.Array]:
    """Run a jitted Viterbi pass, with the dropping rule only where needed.

    The plain scan is exact when no row is all ``-inf`` and no step lost
    every score, which the host knows (``n_all_impossible``) or the scan
    reports (its fourth count); otherwise the decode is repeated with
    ``drop_unsatisfiable=True``. Traced inputs (``n_all_impossible`` None)
    leave no host decision, so they get the dropping scan directly; it
    returns the same path whenever nothing is dropped.

    Parameters
    ----------
    jitted : callable
        ``_viterbi_jit`` or ``_viterbi_covariate_dependent_jit``.
    n_all_impossible : int or None
        Number of all-``-inf`` rows, None if the inputs are traced.
    **arrays
        The jitted function's array arguments.

    Returns
    -------
    most_likely_state_sequence : jax.Array, shape (n_time,)
    counts : jax.Array, shape (4,)
    """
    if n_all_impossible == 0:
        states, counts = jitted(**arrays, drop_unsatisfiable=False)
        if int(counts[3]) == 0:
            return states, counts
    return jitted(**arrays, drop_unsatisfiable=True)


def viterbi(
    initial_distribution: ConcreteArray,
    transition_matrix: ConcreteArray,
    log_likelihoods: ConcreteArray,
) -> jax.Array:
    """Compute the most likely state sequence with the Viterbi algorithm.

    Parameters
    ----------
    initial_distribution : jax.Array, shape (n_states,)
        Initial state distribution: nonnegative, summing to at most 1, as
        for :func:`filter`.
    transition_matrix : jax.Array, shape (n_states, n_states)
        State transition probability matrix: nonnegative, each row summing
        to at most 1.
    log_likelihoods : jax.Array, shape (n_time, n_states)
        Log likelihoods for each state at each time point.

    Returns
    -------
    most_likely_state_sequence : jax.Array, shape (n_time,)
        Most likely state sequence.

    Raises
    ------
    ValidationError
        If the inputs are concrete and their shapes disagree or they break
        the probability contract above.
    DataError
        If the inputs are concrete and a time step's log likelihood has a
        ``NaN`` or ``+inf``.

    Notes
    -----
    The inputs are checked only when all of them are concrete arrays. Under
    ``jax.jit``, ``vmap`` or ``grad`` they are tracers, and the checks are
    skipped so the pass stays composable with no host transfer; check such
    inputs before the transformation.

    Time steps whose evidence no path can satisfy are treated as
    uninformative (log likelihood 0 in every state), as :func:`filter`
    falls back to the prediction where the data are impossible. Such a
    step is one whose log-likelihoods are all ``-inf``, or whose finite
    states cannot be entered from the step before or cannot continue to the
    states the steps after it allow; working backward, each is dropped only
    if no path satisfies it together with the steps after it. The
    transition still applies across a dropped step, so the path changes
    only near it. If even that leaves no possible state (the transition has
    no nonzero entry into any state that can continue), the transition is
    ignored there too: the path jumps to the best state of the next step,
    possibly through a zero-probability transition, and the steps before
    are decoded as their own problem. At the first step, the initial
    distribution conflicting with the data is dropped instead (keeping the
    first step's evidence if that is then possible). A dropped step other
    than an all-``-inf`` one occurs only when every path through the data
    has probability zero, so no path of nonzero probability is missed.

    The steps are worked through backward, so when two conflict the earlier
    one's evidence is dropped: a single outlier late in a recording can cost
    several earlier steps, up to the transition's reach, where
    :func:`filter` would instead discount the outlier.

    A host-side ``logger.warning`` counts the dropped steps and ignored
    transitions, and a NaN or ``+inf`` (where the path is undefined) raises
    ``DataError``, unless the inputs are traced.
    """
    traced = _is_traced(initial_distribution, transition_matrix, log_likelihoods)
    if not traced:
        _check_hmm_arrays(
            n_time=np.shape(log_likelihoods)[0],
            initial_distribution=initial_distribution,
            transition_matrix=transition_matrix,
            log_likelihoods=log_likelihoods,
            initial_mass_loss=True,
        )
    log_likelihoods = jnp.asarray(log_likelihoods)
    # A NaN or +inf step leaves the path undefined.
    n_all_impossible = None if traced else _check_viterbi_rows(log_likelihoods)
    states, counts = _viterbi_decode(
        _viterbi_jit,
        n_all_impossible,
        initial_distribution=initial_distribution,
        transition_matrix=transition_matrix,
        log_likelihoods=log_likelihoods,
    )
    _report_viterbi_uninformative_rows(counts, log_likelihoods.shape[0])
    return states


def most_likely_sequence(
    time_edges: ConcreteArray,
    initial_distribution: np.ndarray,
    transition_matrix: np.ndarray,
    log_likelihood_func: Callable[..., ConcreteArray],
    log_likelihood_args: tuple[Any, ...],
    is_missing: np.ndarray | None = None,
    log_likelihoods: np.ndarray | None = None,
    n_chunks: int = 1,
    dtype: DTypeLike = jnp.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the most likely state sequence using the Viterbi algorithm.

    Parameters
    ----------
    time_edges : array_like, shape (n_time + 1,)
        Boundaries of the decoding bins, passed to ``log_likelihood_func``;
        their number sets the time bins.
    initial_distribution : np.ndarray, shape (n_states,)
        Initial state distribution: nonnegative, summing to 1.
    transition_matrix : np.ndarray, shape (n_states, n_states)
        State transition probability matrix: nonnegative, each row summing
        to at most 1.
    log_likelihood_func : callable
        Called once as ``log_likelihood_func(*log_likelihood_args,
        time_edges=time_edges, is_missing=...)`` unless ``log_likelihoods`` is
        given; returns shape (n_time, n_state_bins).
    log_likelihood_args : tuple
        Positional arguments passed to ``log_likelihood_func``.
    is_missing : np.ndarray, shape (n_time,), optional
        Boolean array indicating missing observations, by default None.
    log_likelihoods : np.ndarray, shape (n_time, n_states), optional
        Pre-computed log likelihoods, by default None.
    n_chunks : int, optional
        Number of chunks (not yet implemented for > 1), by default 1.
    dtype : dtype, optional
        Working dtype, float32 (the default) or float64. float64 requires
        JAX's 64-bit mode (``JAX_ENABLE_X64=1``) and raises
        ``ValidationError`` without it.

    Returns
    -------
    most_likely_sequence : np.ndarray, shape (n_time,)
        Most likely state sequence.
    log_likelihoods : np.ndarray, shape (n_time, n_states)
        Log likelihoods for each state at each time point.

    Raises
    ------
    ValidationError
        If ``dtype`` is neither float32 nor float64 with JAX's 64-bit mode
        on; an input's shape does not match ``n_time = len(time_edges) - 1`` and
        ``n_state_bins = len(initial_distribution)``; an input breaks the
        probability contract of its parameter description; or
        ``log_likelihood_func`` returns the wrong shape.

    Notes
    -----
    Time steps whose evidence no path can satisfy are treated as
    uninformative and reported as by :func:`viterbi`.

    The transition matrix is cast to ``dtype``. In float32, transition
    probabilities below about 1e-38 become 0, so a jump that float64 allows
    with a tiny probability can be impossible in float32, and a step that
    needs it is then treated as uninformative.
    """
    if n_chunks > 1:
        msg = "Chunked Viterbi is not yet implemented."
        raise NotImplementedError(msg)
    _validate_hmm_inputs(
        n_time=_validate_time_edges(time_edges),
        initial_distribution=initial_distribution,
        dtype=dtype,
        transition_matrix=transition_matrix,
        is_missing=is_missing,
        log_likelihoods=log_likelihoods,
    )

    if log_likelihoods is None:
        log_likelihoods = cast(
            np.ndarray,
            log_likelihood_func(
                *log_likelihood_args, time_edges=time_edges, is_missing=is_missing
            ),
        )
        _check_shape(
            "log_likelihood_func output",
            log_likelihoods,
            (len(time_edges) - 1, len(initial_distribution)),
            _CALLBACK_SHAPE_HINT,
        )

    # Cast to desired dtype for precision control
    log_likelihoods_jax = _neutralize_missing(
        jnp.asarray(log_likelihoods, dtype=dtype), is_missing
    )

    # Raise if a step has a NaN or +inf, as the filter/smoother drivers do;
    # the scan counts the steps it treats as uninformative, warned of below.
    n_all_impossible = _check_viterbi_rows(log_likelihoods_jax)

    initial_distribution_jax = jnp.asarray(initial_distribution, dtype=dtype)
    transition_matrix_jax = jnp.asarray(transition_matrix, dtype=dtype)

    most_likely_states, counts = _viterbi_decode(
        _viterbi_jit,
        n_all_impossible,
        initial_distribution=initial_distribution_jax,
        transition_matrix=transition_matrix_jax,
        log_likelihoods=log_likelihoods_jax,
    )
    _report_viterbi_uninformative_rows(counts, log_likelihoods_jax.shape[0])

    # Return NumPy array for API consistency
    return np.asarray(most_likely_states), log_likelihoods


## Covariate dependent filtering and smoothing ##
def _filter_covariate_dependent_impl(
    initial_distribution: ConcreteArray,
    discrete_transition_matrix: ConcreteArray,
    continuous_transition_matrix: ConcreteArray,
    state_ind: ConcreteArray,
    log_likelihoods: ConcreteArray,
) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array]]:
    """JIT-compiled covariate-dependent forward pass.

    See :func:`filter_covariate_dependent` for the user-facing wrapper that
    adds host-side diagnostics. Outputs as in :func:`_filter_impl`.
    """
    return _filter_scan(
        initial_distribution,
        0.0,
        log_likelihoods,
        discrete_transition_matrix,
        _CovariateTransition.create(
            continuous_transition_matrix,
            state_ind,
            discrete_transition_matrix.shape[-1],
        ),
        keep_rows=True,
        keep_increments=True,
    )


_filter_covariate_dependent_jit = jax.jit(_filter_covariate_dependent_impl)


def filter_covariate_dependent(
    initial_distribution: ConcreteArray,
    discrete_transition_matrix: ConcreteArray,
    continuous_transition_matrix: ConcreteArray,
    state_ind: ConcreteArray,
    log_likelihoods: ConcreteArray,
) -> tuple[tuple[float, jax.Array], tuple[jax.Array, jax.Array]]:
    """Run a filtering step with covariate dependent transitions.

    Parameters
    ----------
    initial_distribution : jax.Array, shape (n_state_bins,)
        Initial probability of each state bin: nonnegative, summing to at
        most 1. A sum below 1 is accepted so that a previous call's
        ``predicted_probs_next`` can start the next call even when some
        transition rows lose mass.
    discrete_transition_matrix : jax.Array, shape (n_time, n_states, n_states)
        Discrete state transition probabilities at each time bin:
        nonnegative, each row summing to 1.
    continuous_transition_matrix : jax.Array, shape (n_state_bins, n_state_bins)
        Transition probability between state bins within the continuous
        state space: nonnegative, each bin's row summing to at most 1 over
        the bins of each discrete state.
    state_ind : jax.Array, shape (n_state_bins,)
        Connects the discrete states to the state space.
    log_likelihoods : jax.Array, shape (n_time, n_state_bins)
        Log likelihood of the observations for each state bin at each time.

    Returns
    -------
    marginal_likelihood : float
        Log marginal likelihood of the observations.
    predicted_probs_next : jax.Array, shape (n_state_bins,)
        Next one-step-ahead predicted state probabilities.
    causal_posterior : jax.Array, shape (n_time, n_state_bins)
        Filtered state probabilities.
    predicted_probs : jax.Array, shape (n_time, n_state_bins)
        One-step-ahead predicted state probabilities.

    Raises
    ------
    ValidationError
        If the inputs are concrete and their shapes disagree or they break
        the probability contract above.
    DataError
        If the inputs are concrete and a time step's log likelihood has a
        ``NaN`` or ``+inf``.

    Notes
    -----
    The inputs are checked only when all of them are concrete arrays. Under
    ``jax.jit``, ``vmap`` or ``grad`` they are tracers, and the checks are
    skipped so the pass stays composable with no host transfer; check such
    inputs before the transformation.

    If any time step has all-``-inf`` log-likelihoods, ``_condition_on``
    falls back to the predicted distribution at that step, and a host-side
    ``logger.warning`` counts those steps. A ``NaN`` or ``+inf`` at a timestep
    signals a likelihood-computation bug, not impossible data: because the
    filter carries state forward, a single NaN contaminates the posterior at
    that step and every step after it, so the pass raises once it has
    finished. Under a JAX transformation it cannot raise and the NaN
    propagates.

    ``_condition_on`` also falls back (and marks the step ``-inf`` in the
    marginal) when the Bayes normalizer is zero for a *finite*-likelihood step —
    a prediction/likelihood support mismatch or an underflow. Such a step is not
    all-``-inf``, so it is surfaced separately: when the returned marginal
    log-likelihood is ``-inf`` but no step was all-``-inf``, an additional
    ``logger.warning`` is emitted.
    """
    if not _is_traced(
        initial_distribution,
        discrete_transition_matrix,
        continuous_transition_matrix,
        state_ind,
        log_likelihoods,
    ):
        _check_hmm_arrays(
            n_time=np.shape(log_likelihoods)[0],
            initial_distribution=initial_distribution,
            state_ind=state_ind,
            discrete_transition_matrix=discrete_transition_matrix,
            continuous_transition_matrix=continuous_transition_matrix,
            log_likelihoods=log_likelihoods,
            initial_mass_loss=True,
        )
    (marginal, predicted_probs_next), (filtered, predicted, _) = (
        _filter_covariate_dependent_jit(
            initial_distribution,
            discrete_transition_matrix,
            continuous_transition_matrix,
            state_ind,
            log_likelihoods,
        )
    )
    # Forwarding the marginal surfaces support-mismatch / underflow steps that
    # are not all-(-inf).
    _report_degenerate_timesteps(log_likelihoods, marginal_log_likelihood=marginal)
    return (marginal, predicted_probs_next), (filtered, predicted)


def _smoother_covariate_dependent_impl(
    discrete_transition_matrix: ConcreteArray,
    continuous_transition_matrix: ConcreteArray,
    state_ind: ConcreteArray,
    filtered_probs: ConcreteArray,
    initial: ConcreteArray | None = None,
    ind: ConcreteArray | None = None,
    n_time: int | None = None,
    *,
    predicted_probs: ConcreteArray,
    predicted_probs_next: ConcreteArray | None = None,
    pair_statistics: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Smoother step with covariate dependent transitions.

    Parameters
    ----------
    discrete_transition_matrix : jax.Array, shape (n_time, n_states, n_states)
        Per-time discrete transition matrices.
    continuous_transition_matrix : jax.Array, shape (n_state_bins, n_state_bins)
        Continuous transition matrix.
    state_ind : jax.Array, shape (n_state_bins,)
        Maps each state bin to its discrete state.
    filtered_probs : jax.Array, shape (n_time, n_state_bins)
        Filtered distribution of each time bin.
    initial : jax.Array, shape (n_state_bins,), optional
        Smoothed row after the last row; by default the last filtered row,
        a placeholder the public smoothers allow only where it is unread.
    ind : jax.Array, shape (n_time,), optional
        Row indices of the recording; by default ``arange(n_time)``.
    n_time : int, optional
        Rows in the whole recording; by default the length of
        ``filtered_probs``.
    predicted_probs, predicted_probs_next : jax.Array, keyword-only
        The filter's predicted rows and its prediction of the row after the
        last (see :func:`smoother_covariate_dependent`); None for the latter
        when the rows are the whole recording, where it is unread.
    pair_statistics : bool, optional, keyword-only
        Also return each row's expected discrete transitions to the next row
        (see :func:`_smoother_scan`). By default False.

    Returns
    -------
    smoothed_probs : jax.Array, shape (n_time, n_state_bins)
        Or ``(smoothed_probs, pairs)`` with ``pair_statistics``, pairs of
        shape (n_time, n_states, n_states) and zero on the recording's last
        row.
    """
    if n_time is None:
        n_time = filtered_probs.shape[0]
    if ind is None:
        # From the static shape: ``n_time`` is traced under jit.
        ind = jnp.arange(filtered_probs.shape[0])
    if initial is None:
        initial = filtered_probs[-1]
    if predicted_probs_next is None:
        # Unread: the public smoothers allow None only for the whole recording.
        predicted_probs_next = predicted_probs[-1]
    return cast(
        "jax.Array | tuple[jax.Array, jax.Array]",
        _smoother_scan(
            filtered_probs,
            predicted_probs,
            discrete_transition_matrix,
            _CovariateTransition.create(
                continuous_transition_matrix,
                state_ind,
                discrete_transition_matrix.shape[-1],
            ),
            initial,
            predicted_probs_next,
            ind,
            n_time,
            pair_statistics=pair_statistics,
        )[1],
    )


_smoother_covariate_dependent_jit = jax.jit(
    _smoother_covariate_dependent_impl, static_argnames=("pair_statistics",)
)


def smoother_covariate_dependent(
    discrete_transition_matrix: ConcreteArray,
    continuous_transition_matrix: ConcreteArray,
    state_ind: ConcreteArray,
    filtered_probs: ConcreteArray,
    initial: ConcreteArray | None = None,
    ind: ConcreteArray | None = None,
    n_time: int | None = None,
    *,
    predicted_probs: ConcreteArray,
    predicted_probs_next: ConcreteArray | None = None,
) -> jax.Array:
    """Run the smoother with covariate dependent transitions.

    Parameters
    ----------
    discrete_transition_matrix : jax.Array, shape (n_rows, n_states, n_states)
        Discrete transition matrix of each row of ``filtered_probs``:
        nonnegative, each row summing to 1.
    continuous_transition_matrix : jax.Array, shape (n_state_bins, n_state_bins)
        Continuous transition matrix: nonnegative, each bin's row summing to
        at most 1 over the bins of each discrete state.
    state_ind : jax.Array, shape (n_state_bins,)
        Maps each state bin to its discrete state.
    filtered_probs : jax.Array, shape (n_rows, n_state_bins)
        Filtered distribution of each time bin.
    initial : jax.Array, shape (n_state_bins,), optional
        Smoothed row after the last row, up to scale (the smoothed rows are
        normalized): nonnegative, finite, with a positive sum. Unused when
        the last row is the recording's last (``ind[-1] == n_time - 1``).
        Required unless the rows are the whole recording (``ind`` and
        ``n_time`` not given, or ``n_time`` the row count); by default None,
        allowed only then.
    ind : jax.Array of int, shape (n_rows,), optional
        Row indices of the recording, in ``[0, n_time)``; by default
        ``arange(n_rows)``, the recording's first rows.
    n_time : int, optional
        Rows in the whole recording, as for :func:`smoother`; by default the
        length of ``filtered_probs``.
    predicted_probs : jax.Array, shape (n_rows, n_state_bins), keyword-only
        The predictions the filter conditioned ``filtered_probs`` on
        (``filter_covariate_dependent(...)[1][1]``), of ``filtered_probs``'
        dtype and aligned with it row for row, as for :func:`smoother`.
        ``filtered_probs`` is not a substitute: given as the predictions, it
        passes the checks and gives a wrong posterior. Alignment is not
        checked, so rows shifted by one or taken from another pass also give
        a wrong posterior, usually without an error.
    predicted_probs_next : jax.Array, shape (n_state_bins,), optional, keyword-only
        The filter's prediction of the row after the last row given
        (``filter_covariate_dependent(...)[0][1]``); for rows ``ind`` within
        a longer recording, the prediction of row ``ind[-1] + 1``. Unread
        when the last row is the recording's last; otherwise zero only where
        ``initial`` is. Required unless the rows are the whole recording, as
        for :func:`smoother`.

    Returns
    -------
    smoothed_probs : jax.Array, shape (n_rows, n_state_bins)
        Smoothed state probabilities.

    Raises
    ------
    ValidationError
        If the inputs are concrete and their shapes disagree or they break
        the contracts above. Under ``jax.jit`` too, if a concrete ``n_time``
        breaks its contract, or ``initial`` or ``predicted_probs_next`` is
        None for rows that are not the whole recording.

    Notes
    -----
    The input values are checked only when all of them are concrete arrays
    (as arrays a jitted function closes over are). Under ``jax.jit``,
    ``vmap`` or ``grad`` they are tracers, and those checks are skipped so
    the pass stays composable with no host transfer; check such inputs
    before the transformation. The checks that need only Python values and
    static shapes, of ``n_time`` and of the rows after the last being given,
    run under ``jax.jit`` too.
    """
    _require_next_rows(
        filtered_probs,
        ind,
        n_time,
        initial=initial,
        predicted_probs_next=predicted_probs_next,
    )
    if not _is_traced(
        discrete_transition_matrix,
        continuous_transition_matrix,
        state_ind,
        filtered_probs,
        initial,
        ind,
        predicted_probs,
        predicted_probs_next,
    ):
        n_rows, n_bins = _check_smoother_rows(
            filtered_probs, initial, ind, n_time, predicted_probs, predicted_probs_next
        )
        _check_hmm_arrays(
            n_time=n_rows,
            n_bins=n_bins,
            state_ind=state_ind,
            discrete_transition_matrix=discrete_transition_matrix,
            continuous_transition_matrix=continuous_transition_matrix,
        )
    return cast(
        jax.Array,
        _smoother_covariate_dependent_jit(
            discrete_transition_matrix,
            continuous_transition_matrix,
            state_ind,
            filtered_probs,
            initial,
            ind,
            n_time,
            predicted_probs=predicted_probs,
            predicted_probs_next=predicted_probs_next,
        ),
    )


def chunked_filter_smoother_covariate_dependent(
    time_edges: ConcreteArray,
    state_ind: np.ndarray,
    initial_distribution: np.ndarray,
    discrete_transition_matrix: np.ndarray,
    continuous_transition_matrix: np.ndarray,
    log_likelihood_func: Callable[..., ConcreteArray],
    log_likelihood_args: tuple[Any, ...],
    is_missing: np.ndarray | None = None,
    n_chunks: int = 1,
    log_likelihoods: np.ndarray | None = None,
    # positional: ``dtype`` after it is public positional API (a test pins it)
    cache_log_likelihoods: bool = True,  # noqa: FBT001, FBT002
    dtype: DTypeLike = jnp.float32,
    *,
    accumulate_log_likelihoods: bool = False,
    host_outputs: bool = True,
    transition_responses: bool = False,
    outputs: Collection[str] = _OPTIONAL_POSTERIORS,
) -> FilterSmootherResult:
    """Filter and smooth the state probabilities in chunks with covariate dependent transitions.

    Parameters
    ----------
    time_edges : array_like, shape (n_time + 1,)
        Boundaries of the decoding bins (in seconds), passed to
        ``log_likelihood_func``; their number sets the time bins.
    state_ind : np.ndarray, shape (n_state_bins,)
        Connects the discrete states to the state space.
    initial_distribution : np.ndarray, shape (n_state_bins,)
        Initial probability of each state bin: nonnegative, summing to 1.
    discrete_transition_matrix : np.ndarray, shape (n_time, n_states, n_states)
        Discrete state transition probabilities at each time bin: nonnegative,
        each row summing to 1.
    continuous_transition_matrix : np.ndarray, shape (n_state_bins, n_state_bins)
        Transition probability between state bins within the continuous
        state space: nonnegative, each bin's row summing to at most 1 over
        the bins of each discrete state.
    log_likelihood_func : callable
        Called as ``log_likelihood_func(*log_likelihood_args,
        time_edges=time_edges, is_missing=...)`` with the FULL ``time_edges``,
        the signature of the detectors' ``compute_log_likelihood``. Without
        cached or given log likelihoods, a callable marked by
        :func:`row_slice_aware` is called per chunk and also receives
        ``row_slice=slice(start, stop)`` and the chunk's ``is_missing`` rows,
        so each decoding spike is binned once against the whole timeline and
        lands in the row that owns it. An unmarked callable is called once for
        the whole timeline; with ``n_chunks > 1`` and no cached likelihoods it
        raises ``ValidationError``.
    log_likelihood_args : tuple
        Positional arguments passed to ``log_likelihood_func``.
    is_missing : np.ndarray, shape (n_time,), optional
        True for time bins without observations, which get neutral
        likelihoods. By default None (none missing).
    n_chunks : int, optional
        Number of chunks to split the data into, by default 1.
        Each step applies the discrete transition per discrete state on top of
        the continuous transition, so no joint (n_state_bins, n_state_bins)
        transition is built per step and the (n_time, n_state_bins,
        n_state_bins) one never exists; ``n_chunks=1`` is feasible even on long
        sessions.
    log_likelihoods : np.ndarray, optional
        Precomputed log likelihoods, shape (n_time, n_state_bins), used
        instead of calling ``log_likelihood_func``. By default None.
    cache_log_likelihoods : bool, optional
        If True, log likelihoods are cached instead of recomputed for each
        chunk, by default True.
    dtype : dtype, optional
        Working dtype, float32 (the default) or float64. Use float64 for
        numerically challenging problems; it requires JAX's 64-bit mode
        (``JAX_ENABLE_X64=1``) and raises ``ValidationError`` without it.
    accumulate_log_likelihoods : bool, optional, keyword-only
        If True and the log likelihoods are not cached, each chunk's rows are
        copied into a single preallocated host array so the returned
        ``log_likelihoods`` covers every row in global order instead of being
        ``None``. This allocates the full (n_time, n_state_bins) array, so set
        it only when the caller explicitly asked for the log likelihoods.
        Keyword-only, and last, so that it cannot capture a positional argument
        aimed at a parameter that predates it (``dtype``). By default False.
    host_outputs : bool, optional, keyword-only
        If True (the default), the (n_time, n_state_bins) posteriors that are
        returned are NumPy arrays. If False, they stay on the device as JAX
        arrays, so a caller that needs only some of them, or computes on them
        on the device, does not copy them all to the host.
    transition_responses : bool, optional, keyword-only
        If True, the smoother also returns the expected discrete transitions
        between consecutive rows, the responses of the covariate M-step, as
        ``transition_responses``. They are computed in the smoother's scan
        from the filtered and predicted rows, so no posterior is read again.
        By default False.
    outputs : collection of str, optional, keyword-only
        Names of the optional posteriors to return, ``"causal_posterior"``
        and ``"predictive_posterior"``; other names are ignored, and the
        other results are always returned. One left out is None and is not
        held: the filter builds the filtered and predicted rows either way,
        as the smoother divides by the predicted rows, but unrequested rows
        are not concatenated, and each chunk's rows are released once the
        smoother has used them, so they are never held next to the smoothed
        posterior. Their state probabilities are returned either way. By
        default both.

    Returns
    -------
    result : FilterSmootherResult
        Named tuple of ``acausal_posterior``, ``acausal_state_probabilities``,
        ``marginal_log_likelihood``, ``causal_state_probabilities``,
        ``predictive_state_probabilities``, ``log_likelihoods``,
        ``causal_posterior``, ``predictive_posterior``,
        ``degenerate_indices`` and ``transition_responses``; see
        :class:`FilterSmootherResult` for shapes.

    Raises
    ------
    ValidationError
        If ``dtype`` is neither float32 nor float64 with JAX's 64-bit mode
        on; an input's shape does not match ``n_time = len(time_edges) - 1`` and
        ``n_state_bins = len(initial_distribution)``; an input breaks the
        probability contract of its parameter description; or
        ``log_likelihood_func`` returns the wrong shape.
    DataError
        If a log likelihood outside the bins marked missing is NaN or ``+inf``.
    """
    _, n_states = _validate_hmm_inputs(
        n_time=_validate_time_edges(time_edges),
        initial_distribution=initial_distribution,
        dtype=dtype,
        state_ind=state_ind,
        discrete_transition_matrix=discrete_transition_matrix,
        continuous_transition_matrix=continuous_transition_matrix,
        is_missing=is_missing,
        log_likelihoods=log_likelihoods,
    )
    state_ind_jax = jnp.asarray(state_ind)  # Keep as integer
    continuous_transition_matrix_jax = jnp.asarray(
        continuous_transition_matrix, dtype=dtype
    )
    # Convert the discrete transitions but do not expand them to state bins:
    # each chunk takes its time slice, and the scan body applies them per
    # discrete state, so no joint (n_state_bins, n_state_bins) transition is
    # materialized.
    discrete_transition_matrix_jax = jnp.asarray(
        discrete_transition_matrix, dtype=dtype
    )

    def filter_chunk(
        initial_distribution: jax.Array,
        log_likelihoods: jax.Array,
        time_inds: jax.Array,
    ) -> tuple[Any, ...]:
        return cast(
            tuple[Any, ...],
            _filter_covariate_dependent_jit(
                initial_distribution=initial_distribution,
                discrete_transition_matrix=discrete_transition_matrix_jax[time_inds],
                continuous_transition_matrix=continuous_transition_matrix_jax,
                state_ind=state_ind_jax,
                log_likelihoods=log_likelihoods,
            ),
        )

    def smoother_chunk(
        filtered_probs: jax.Array,
        predicted_probs: jax.Array,
        initial: jax.Array,
        predicted_probs_next: jax.Array,
        time_inds: jax.Array,
        n_time: int,
    ) -> tuple[jax.Array, jax.Array | None]:
        smoothed = _smoother_covariate_dependent_jit(
            discrete_transition_matrix=discrete_transition_matrix_jax[time_inds],
            continuous_transition_matrix=continuous_transition_matrix_jax,
            state_ind=state_ind_jax,
            filtered_probs=filtered_probs,
            initial=initial,
            ind=time_inds,
            n_time=n_time,
            predicted_probs=predicted_probs,
            predicted_probs_next=predicted_probs_next,
            pair_statistics=transition_responses,
        )
        if transition_responses:
            return cast("tuple[jax.Array, jax.Array]", smoothed)
        return cast(jax.Array, smoothed), None

    return _chunked_filter_smoother(
        filter_chunk,
        smoother_chunk,
        time_edges=time_edges,
        state_ind=state_ind,
        n_states=cast(int, n_states),
        initial_distribution=initial_distribution,
        log_likelihood_func=log_likelihood_func,
        log_likelihood_args=log_likelihood_args,
        is_missing=is_missing,
        n_chunks=n_chunks,
        log_likelihoods=log_likelihoods,
        cache_log_likelihoods=cache_log_likelihoods,
        dtype=dtype,
        accumulate_log_likelihoods=accumulate_log_likelihoods,
        host_outputs=host_outputs,
        outputs=outputs,
    )


def _viterbi_covariate_dependent_impl(
    initial_distribution: ConcreteArray,
    discrete_transition_matrix: ConcreteArray,
    continuous_transition_matrix: ConcreteArray,
    state_ind: ConcreteArray,
    log_likelihoods: ConcreteArray,
    *,
    drop_unsatisfiable: bool,
) -> tuple[jax.Array, jax.Array]:
    r"""Compute the most likely state sequence with covariate dependent transitions.

    Uses the Viterbi algorithm with time-varying transition matrices.

    Parameters
    ----------
    initial_distribution : jax.Array, shape (n_state_bins,)
        Initial state distribution.
    discrete_transition_matrix : jax.Array, shape (n_time, n_states, n_states)
        Time-varying discrete transition matrices.
    continuous_transition_matrix : jax.Array, shape (n_state_bins, n_state_bins)
        Continuous transition matrix.
    state_ind : jax.Array, shape (n_state_bins,)
        State indices connecting discrete states to state space bins.
    log_likelihoods : jax.Array, shape (n_time, n_state_bins)
        Log likelihoods for each state bin at each time point.
    drop_unsatisfiable : bool
        As for :func:`_viterbi_scan`.

    Returns
    -------
    most_likely_state_sequence : jax.Array, shape (n_time,)
        Most likely state sequence.
    counts : jax.Array, shape (4,)
        As counted by :func:`_viterbi_scan`.

    Notes
    -----
    Base case at t=T: terminal cost is 0, we accumulate from t=T-1 down.
    """
    # The logs are computed once, outside the scan; _safe_log maps zero
    # probabilities to -inf, not NaN. The (n_time, n_states, n_states)
    # discrete matrices are logged, not the expanded (n_state_bins,
    # n_state_bins) ones: same values, n_states**2 logs per step, and the
    # discrete transitions are indexed per step, so no (n_time, n_state_bins,
    # n_state_bins) array is materialized.
    return _viterbi_scan(
        initial_distribution,
        log_likelihoods,
        _safe_log(discrete_transition_matrix),
        _CovariateTransition.create(
            continuous_transition_matrix,
            state_ind,
            discrete_transition_matrix.shape[-1],
        ).log(),
        drop_unsatisfiable=drop_unsatisfiable,
    )


# JIT-compiled non-donating implementation (safe to reuse inputs across calls)
_viterbi_covariate_dependent_jit = jax.jit(
    _viterbi_covariate_dependent_impl, static_argnames="drop_unsatisfiable"
)


def viterbi_covariate_dependent(
    initial_distribution: ConcreteArray,
    discrete_transition_matrix: ConcreteArray,
    continuous_transition_matrix: ConcreteArray,
    state_ind: ConcreteArray,
    log_likelihoods: ConcreteArray,
) -> jax.Array:
    """Compute the most likely state sequence with covariate dependent transitions.

    Parameters
    ----------
    initial_distribution : jax.Array, shape (n_state_bins,)
        Initial state distribution: nonnegative, summing to at most 1, as
        for :func:`filter_covariate_dependent`.
    discrete_transition_matrix : jax.Array, shape (n_time, n_states, n_states)
        Time-varying discrete transition matrices: nonnegative, each row
        summing to 1.
    continuous_transition_matrix : jax.Array, shape (n_state_bins, n_state_bins)
        Continuous transition matrix: nonnegative, each bin's row summing to
        at most 1 over the bins of each discrete state.
    state_ind : jax.Array, shape (n_state_bins,)
        State indices connecting discrete states to state space bins.
    log_likelihoods : jax.Array, shape (n_time, n_state_bins)
        Log likelihoods for each state bin at each time point.

    Returns
    -------
    most_likely_state_sequence : jax.Array, shape (n_time,)
        Most likely state sequence.

    Raises
    ------
    ValidationError
        If the inputs are concrete and their shapes disagree or they break
        the probability contract above.

    Notes
    -----
    The inputs are checked only when all of them are concrete arrays. Under
    ``jax.jit``, ``vmap`` or ``grad`` they are tracers, and the checks are
    skipped so the pass stays composable with no host transfer; check such
    inputs before the transformation.

    Time steps whose evidence no path can satisfy are treated as
    uninformative, and they and NaN or ``+inf`` time steps are reported, as
    by :func:`viterbi`.
    """
    traced = _is_traced(
        initial_distribution,
        discrete_transition_matrix,
        continuous_transition_matrix,
        state_ind,
        log_likelihoods,
    )
    if not traced:
        _check_hmm_arrays(
            n_time=np.shape(log_likelihoods)[0],
            initial_distribution=initial_distribution,
            state_ind=state_ind,
            discrete_transition_matrix=discrete_transition_matrix,
            continuous_transition_matrix=continuous_transition_matrix,
            log_likelihoods=log_likelihoods,
            initial_mass_loss=True,
        )
    log_likelihoods = jnp.asarray(log_likelihoods)
    n_all_impossible = None if traced else _check_viterbi_rows(log_likelihoods)
    states, counts = _viterbi_decode(
        _viterbi_covariate_dependent_jit,
        n_all_impossible,
        initial_distribution=initial_distribution,
        discrete_transition_matrix=discrete_transition_matrix,
        continuous_transition_matrix=continuous_transition_matrix,
        state_ind=state_ind,
        log_likelihoods=log_likelihoods,
    )
    _report_viterbi_uninformative_rows(counts, log_likelihoods.shape[0])
    return states


def most_likely_sequence_covariate_dependent(
    time_edges: ConcreteArray,
    state_ind: np.ndarray,
    initial_distribution: np.ndarray,
    discrete_transition_matrix: np.ndarray,
    continuous_transition_matrix: np.ndarray,
    log_likelihood_func: Callable[..., ConcreteArray],
    log_likelihood_args: tuple[Any, ...],
    is_missing: np.ndarray | None = None,
    log_likelihoods: np.ndarray | None = None,
    n_chunks: int = 1,
    dtype: DTypeLike = jnp.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the most likely state sequence with covariate dependent transitions.

    Wrapper function for Viterbi algorithm with time-varying transition matrices.

    Parameters
    ----------
    time_edges : array_like, shape (n_time + 1,)
        Boundaries of the decoding bins, passed to ``log_likelihood_func``;
        their number sets the time bins.
    state_ind : np.ndarray, shape (n_state_bins,)
        State indices connecting discrete states to state space bins.
    initial_distribution : np.ndarray, shape (n_state_bins,)
        Initial state distribution: nonnegative, summing to 1.
    discrete_transition_matrix : np.ndarray, shape (n_time, n_states, n_states)
        Time-varying discrete transition matrices: nonnegative, each row
        summing to 1.
    continuous_transition_matrix : np.ndarray, shape (n_state_bins, n_state_bins)
        Continuous transition matrix: nonnegative, each bin's row summing to
        at most 1 over the bins of each discrete state.
    log_likelihood_func : callable
        Called once as ``log_likelihood_func(*log_likelihood_args,
        time_edges=time_edges, is_missing=...)`` unless ``log_likelihoods`` is
        given; returns shape (n_time, n_state_bins).
    log_likelihood_args : tuple
        Positional arguments passed to ``log_likelihood_func``.
    is_missing : np.ndarray, shape (n_time,), optional
        Boolean array indicating missing observations, by default None.
    log_likelihoods : np.ndarray, shape (n_time, n_state_bins), optional
        Pre-computed log likelihoods, by default None.
    n_chunks : int, optional
        Number of chunks (not yet implemented for > 1), by default 1.
    dtype : dtype, optional
        Working dtype, float32 (the default) or float64. float64 requires
        JAX's 64-bit mode (``JAX_ENABLE_X64=1``) and raises
        ``ValidationError`` without it.

    Returns
    -------
    most_likely_sequence : np.ndarray, shape (n_time,)
        Most likely state sequence.
    log_likelihoods : np.ndarray, shape (n_time, n_state_bins)
        Log likelihoods for each state bin at each time point.

    Raises
    ------
    ValidationError
        If ``dtype`` is neither float32 nor float64 with JAX's 64-bit mode
        on; an input's shape does not match ``n_time = len(time_edges) - 1`` and
        ``n_state_bins = len(initial_distribution)``; an input breaks the
        probability contract of its parameter description; or
        ``log_likelihood_func`` returns the wrong shape.

    Notes
    -----
    Time steps whose evidence no path can satisfy are treated as
    uninformative and reported as by :func:`viterbi`.

    The transition matrices are cast to ``dtype``. In float32, transition
    probabilities below about 1e-38 become 0, so a jump that float64 allows
    with a tiny probability can be impossible in float32, and a step that
    needs it is then treated as uninformative.
    """
    if n_chunks > 1:
        msg = "Chunked Viterbi is not yet implemented."
        raise NotImplementedError(msg)
    _validate_hmm_inputs(
        n_time=_validate_time_edges(time_edges),
        initial_distribution=initial_distribution,
        dtype=dtype,
        state_ind=state_ind,
        discrete_transition_matrix=discrete_transition_matrix,
        continuous_transition_matrix=continuous_transition_matrix,
        is_missing=is_missing,
        log_likelihoods=log_likelihoods,
    )

    if log_likelihoods is None:
        log_likelihoods = cast(
            np.ndarray,
            log_likelihood_func(
                *log_likelihood_args, time_edges=time_edges, is_missing=is_missing
            ),
        )
        _check_shape(
            "log_likelihood_func output",
            log_likelihoods,
            (len(time_edges) - 1, len(initial_distribution)),
            _CALLBACK_SHAPE_HINT,
        )

    # Cast to desired dtype for precision control
    log_likelihoods_jax = _neutralize_missing(
        jnp.asarray(log_likelihoods, dtype=dtype), is_missing
    )

    # Raise if a step has a NaN or +inf, as the filter/smoother drivers do;
    # the scan counts the steps it treats as uninformative, warned of below.
    n_all_impossible = _check_viterbi_rows(log_likelihoods_jax)

    initial_distribution_jax = jnp.asarray(initial_distribution, dtype=dtype)
    discrete_transition_matrix_jax = jnp.asarray(
        discrete_transition_matrix, dtype=dtype
    )
    continuous_transition_matrix_jax = jnp.asarray(
        continuous_transition_matrix, dtype=dtype
    )
    state_ind_jax = jnp.asarray(state_ind)  # Keep as integer

    most_likely_states, counts = _viterbi_decode(
        _viterbi_covariate_dependent_jit,
        n_all_impossible,
        initial_distribution=initial_distribution_jax,
        discrete_transition_matrix=discrete_transition_matrix_jax,
        continuous_transition_matrix=continuous_transition_matrix_jax,
        state_ind=state_ind_jax,
        log_likelihoods=log_likelihoods_jax,
    )
    _report_viterbi_uninformative_rows(counts, log_likelihoods_jax.shape[0])

    # Return NumPy array for API consistency
    return np.asarray(most_likely_states), log_likelihoods


## Convergence check ##
# A relative decrease this small is float rounding, not a monotonicity
# violation: the per-row evidence increments are float32-accurate (their sum
# is float64), so two evaluations of the same objective can differ by a few
# float32 ulps relative to its magnitude.
EM_MONOTONICITY_SLACK = 10 * float(np.finfo(np.float32).eps)


def check_converged(
    log_likelihood: float,
    previous_log_likelihood: float,
    tolerance: float = 1e-5,
    *,
    n_time_bins: int,
) -> tuple[bool, bool]:
    """Check EM convergence and monotonicity from two objective values.

    EM has converged when the objective no longer decreases and its change
    per time bin, ``|f(t) - f(t-1)| / n_time_bins``, falls below
    ``tolerance`` nats. A decrease larger than float rounding
    (``EM_MONOTONICITY_SLACK`` relative to the objective's magnitude) is a
    monotonicity violation and never counts as convergence, however small it
    is.

    Parameters
    ----------
    log_likelihood : float
        Current objective (marginal log-likelihood plus any log prior the
        M-step maximizes).
    previous_log_likelihood : float
        Previous objective.
    tolerance : float, optional
        Convergence threshold on the objective's gain, in nats per time bin,
        by default 1e-5.
    n_time_bins : int
        Number of observed (non-missing) time bins the objective sums over.
        Missing bins have a log-likelihood of zero and add nothing to the
        objective, so they do not count.

    Returns
    -------
    is_converged : bool
        True if the objective did not decrease and its change per time bin
        is below ``tolerance``. False while the objective stays ``-inf``.
    is_increasing : bool
        True if the objective did not decrease by more than float rounding.
    """
    log_likelihood = float(log_likelihood)
    previous_log_likelihood = float(previous_log_likelihood)
    if not (np.isfinite(log_likelihood) and np.isfinite(previous_log_likelihood)):
        # A -inf objective (an impossible timestep, or a prior on a zero
        # transition) has no finite change: compare the values directly,
        # without a NaN ratio. -inf after -inf is no decrease, but leaves no
        # change to judge convergence by; NaN is never an increase.
        return False, bool(log_likelihood >= previous_log_likelihood)

    change = log_likelihood - previous_log_likelihood
    # Rounding error scales with the objective's magnitude, so the
    # monotonicity slack is relative to it.
    avg_log_likelihood = (
        abs(log_likelihood) + abs(previous_log_likelihood) + np.spacing(1)
    ) / 2
    is_increasing = bool(change / avg_log_likelihood >= -EM_MONOTONICITY_SLACK)
    # Convergence is judged per time bin, not relative to the objective: the
    # objective's magnitude is set by the spike or mark likelihood (and shifts
    # with mark or rate units), not by how much EM is still improving the fit,
    # while the gain per bin does not depend on recording length.
    is_converged = is_increasing and bool(abs(change) / n_time_bins < tolerance)

    return is_converged, is_increasing
