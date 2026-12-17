"""Comparability and flag rules for benchmark-record rows.

Everything here is a pure function of rows (dictionaries read from the
``rows/*.jsonl`` files of the record branch). Nothing reads a file, a device or
the network, and nothing here decides an exit status: a flag is information.

Terms
-----
point
    All rows whose ``commit`` is the same. Only a point with
    ``ref_kind == "main"`` can be a baseline.
range
    The smallest and largest value of one measurement over the ``"ok"`` plain
    repetitions of one case at one point.
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

Row = dict[str, Any]

# Rows are comparable when they agree on all of these; anything else is refused.
COMPARABILITY_FIELDS = (
    "case",
    "case_key",
    "method_version",
    "host",
    "device_kind",
    "jax",
    "x64",
)
# A difference in one of these is answered by recording an earlier commit again.
ENVIRONMENT_FIELDS = ("jax", "x64", "host", "device_kind")

TIMING = ("fit_first_s", "predict_first_s", "em_first_s")
HOST_MEMORY = ("fit_host_peak_bytes", "predict_host_peak_bytes", "em_host_peak_bytes")
DEVICE_MEMORY = (
    "fit_device_peak_bytes",
    "predict_device_peak_bytes",
    "em_device_peak_bytes",
)
HIGHER_IS_BETTER = ("heldout_log_likelihood_per_s",)
LOWER_IS_BETTER_SCORES = ("position_error_cm",)
SCORES = HIGHER_IS_BETTER + LOWER_IS_BETTER_SCORES
RANGE_MEASUREMENTS = (
    TIMING + HOST_MEMORY + DEVICE_MEMORY + HIGHER_IS_BETTER + LOWER_IS_BETTER_SCORES
)
MOVEMENT = ("state_probability_max_abs", "posterior_max_abs")
INVARIANTS = "invariants_ok"
# Printed beside a flag, never a reason for one.
CONTEXT_MEASUREMENTS = (
    "predict_repeat_s",
    "nonlocal_probability_share",
    "position_error_excluded_bins",
)

# The allocator reports whole blocks, so a smaller device-peak change is not real.
DEVICE_BLOCK_BYTES = 128 * 2**20
# Nats per second. Below this a log-likelihood change is rounding or too small
# to matter: repetitions of one commit spread by up to 0.03. Absolute, because
# the total's size depends on the recording, not on how well it is decoded.
MIN_LOG_LIKELIHOOD_GAP = 0.1

_FLOOR_FIELD = {
    "state_probability_max_abs": "floor_state_probability_max_abs",
    "posterior_max_abs": "floor_posterior_max_abs",
}


@dataclass(frozen=True)
class Flag:
    """One change worth a person's attention.

    Parameters
    ----------
    case, measurement : str
        What moved.
    direction : {"worse", "better", "changed"}
        ``"changed"`` only for output movement, where better or worse is not
        defined. A failed invariant, a non-finite score and a score that
        stopped being measured are ``"worse"``.
    commit : str
        The point the flag is raised at.
    against_commit : str or None
        The baseline's commit; None for a failed invariant.
    against_role : {"previous", "reference"} or None
        Which baseline; None for a failed invariant.
    target_range, baseline_range : tuple of float or None
        ``(smallest, largest)`` over the ok repetitions of each side. For
        movement, ``target_range`` is the single value.
    floor : float or None
        Movement only: the floor the value exceeded.
    detail : str or None
        A failed invariant only: the failing repetitions and their checks.
    """

    case: str
    measurement: str
    direction: str
    commit: str
    against_commit: str | None
    against_role: str | None
    target_range: tuple[float, float] | None = None
    baseline_range: tuple[float, float] | None = None
    floor: float | None = None
    detail: str | None = None


@dataclass(frozen=True)
class Acknowledged:
    """A flag that a line of ``acknowledged.jsonl`` has accepted."""

    flag: Flag
    reason: str
    date: str


@dataclass(frozen=True)
class NotCompared:
    """Something that could not be compared, and why.

    Parameters
    ----------
    kind : str
        ``"refused"`` (rows not comparable), ``"too_few"`` (fewer than two ok
        repetitions), ``"new"``, ``"missing"``, ``"one_sided"`` (a measurement
        present on one side only), ``"stale_reference"`` (a movement row
        against a reference that an acknowledgement has since moved),
        ``"stale_previous"`` (a movement row against a commit that is not the
        previous main point holding the case), ``"no_movement"`` (the point
        saved its outputs but has no movement row against a baseline it was
        otherwise compared with) or ``"no_baseline"``.
    fields : list of str
        For ``"refused"``, the fields that differ.
    bridge_commit : str or None
        For an environment difference, the commit to record again under the
        new environment.
    """

    case: str
    kind: str
    reason: str
    against_role: str | None = None
    against_commit: str | None = None
    measurement: str | None = None
    fields: list[str] = field(default_factory=list)
    bridge_commit: str | None = None


@dataclass(frozen=True)
class Note:
    """Something a reader should know about a comparison that was made."""

    case: str
    reason: str
    against_role: str | None = None
    against_commit: str | None = None


@dataclass(frozen=True)
class Point:
    """All rows for one commit."""

    commit: str
    commit_date: str
    ref_kind: str
    ref_name: str
    rows: list[Row]
    order: tuple[datetime, str, str]


@dataclass
class Comparison:
    """Everything known about one point after comparing it with its baselines.

    ``previous_commit`` is the latest ``main`` point before this one;
    ``previous_by_case`` holds, per case, the previous point it was actually
    compared with: the latest ``main`` point before this one with an ok run
    of the case (None when none has). They differ when a point holds only
    some cases, such as a follow-up run of one case, or when the case only
    failed there.
    """

    commit: str
    commit_date: str
    ref_kind: str
    ref_name: str
    previous_commit: str | None
    reference_commit: str | None
    cases: list[str]
    previous_by_case: dict[str, str | None] = field(default_factory=dict)
    flags: list[Flag] = field(default_factory=list)
    acknowledged: list[Acknowledged] = field(default_factory=list)
    acknowledgements_in_effect: list[Mapping[str, Any]] = field(default_factory=list)
    unmatched_acknowledgements: list[Mapping[str, Any]] = field(default_factory=list)
    not_compared: list[NotCompared] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)
    failed_rows: list[Row] = field(default_factory=list)
    unplaced_rows: list[Row] = field(default_factory=list)


def parse_jsonl(text: str, source: str = "<text>") -> list[Row]:
    """Parse JSON lines, skipping blank lines.

    Parameters
    ----------
    text : str
        File content, one JSON object per line.
    source : str, optional
        The file's name, for the error message.

    Returns
    -------
    list of dict

    Raises
    ------
    ValueError
        If a line is not JSON (a truncated file, for instance), naming
        ``source`` and the line number.
    """
    rows = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            msg = f"{source}, line {number}: not a JSON row ({error})"
            raise ValueError(msg) from error
    return rows


def short(commit: str) -> str:
    """Return the first seven characters of a commit."""
    return commit[:7]


def same_commit(a: str, b: str) -> bool:
    """Whether two commit strings name one commit, allowing a short prefix.

    Parameters
    ----------
    a, b : str
        Commit SHAs, either full or at least seven characters.
    """
    a, b = a.lower(), b.lower()
    return min(len(a), len(b)) >= 7 and (a.startswith(b) or b.startswith(a))


def differing_fields(a: Mapping[str, Any], b: Mapping[str, Any]) -> list[str]:
    """Return the comparability fields on which two rows differ.

    Parameters
    ----------
    a, b : mapping
        Rows.

    Returns
    -------
    list of str
        In the order of ``COMPARABILITY_FIELDS``; empty when comparable.
    """
    return [f for f in COMPARABILITY_FIELDS if a.get(f) != b.get(f)]


def _instant(text: str) -> datetime:
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _placeable(row: Row) -> bool:
    """Whether a row names its commit and a commit date that can be ordered."""
    if not row.get("commit") or not isinstance(row.get("commit_date"), str):
        return False
    try:
        _instant(row["commit_date"])
    except ValueError:
        return False
    return True


def unplaced_rows(rows: Iterable[Row]) -> list[Row]:
    """Return the rows that belong to no point.

    A row without a commit, or whose commit date is missing or not an ISO
    time, cannot be placed in the record's order. ``build_points`` leaves it
    out; reports list it.

    Parameters
    ----------
    rows : iterable of dict
        Rows.

    Returns
    -------
    list of dict
    """
    return [row for row in rows if not _placeable(row)]


def build_points(rows: Iterable[Row]) -> list[Point]:
    """Group rows into points, oldest first.

    Parameters
    ----------
    rows : iterable of dict
        Run and movement rows. Rows that ``unplaced_rows`` returns are left
        out.

    Returns
    -------
    list of Point
        Ordered by commit date, then by the first run time, then by commit.
    """
    by_commit: dict[str, list[Row]] = {}
    for row in rows:
        if _placeable(row):
            by_commit.setdefault(row["commit"], []).append(row)
    points = []
    for commit, group in by_commit.items():
        first = min(group, key=lambda r: r["run_started"])
        points.append(
            Point(
                commit=commit,
                commit_date=group[0]["commit_date"],
                ref_kind=group[0]["ref_kind"],
                ref_name=group[0]["ref_name"],
                rows=group,
                order=(_instant(group[0]["commit_date"]), first["run_started"], commit),
            )
        )
    return sorted(points, key=lambda p: p.order)


def _is_ok_plain(row: Row) -> bool:
    return (
        row.get("kind") == "run"
        and row.get("process_kind") == "plain"
        and row.get("exit_status") == "ok"
    )


def values_of(rows: Iterable[Row], measurement: str) -> list[float]:
    """Return a measurement's non-null, non-NaN values over rows.

    Parameters
    ----------
    rows : iterable of dict
        Rows.
    measurement : str
        Field name.
    """
    out = []
    for row in rows:
        value = row.get(measurement)
        if value is None or math.isnan(value):
            continue
        out.append(float(value))
    return out


def value_range(
    rows: Iterable[Row], measurement: str
) -> tuple[float, float, float] | None:
    """Return ``(smallest, median, largest)`` of a measurement, or None if absent.

    Parameters
    ----------
    rows : iterable of dict
        Rows, already restricted to the ones that count.
    measurement : str
        Field name.
    """
    values = values_of(rows, measurement)
    if not values:
        return None
    return min(values), statistics.median(values), max(values)


def _is_undefined(value: Any) -> bool:
    """Whether a value was computed and came out NaN or infinite (null is not)."""
    return value is not None and not math.isfinite(value)


def _separation(
    target: Sequence[float], baseline: Sequence[float]
) -> tuple[str, float] | None:
    """Return ``("above" | "below", gap)`` when the ranges do not overlap.

    Ranges that touch at one value overlap and give None.
    """
    if min(target) > max(baseline):
        return "above", min(target) - max(baseline)
    if max(target) < min(baseline):
        return "below", min(baseline) - max(target)
    return None


def _range_direction(measurement: str, side: str) -> str:
    higher_is_better = measurement in HIGHER_IS_BETTER
    if side == "above":
        return "better" if higher_is_better else "worse"
    return "worse" if higher_is_better else "better"


def group_key(row: Row) -> tuple[Any, ...]:
    """Return a row's values of ``COMPARABILITY_FIELDS``, in that order.

    Rows with equal keys are comparable.

    Parameters
    ----------
    row : dict
        A row.

    Returns
    -------
    tuple
    """
    return tuple(row.get(f) for f in COMPARABILITY_FIELDS)


def _defining_row(rows: list[Row]) -> Row:
    """Return the latest-started row that reached its environment fields.

    A process that died before it knew its JAX or device (killed while
    starting) has nulls there, so it cannot say which rows it is comparable
    with; the latest row of all is used only when no row reached them.
    """
    reached = [r for r in rows if all(r.get(f) is not None for f in ENVIRONMENT_FIELDS)]
    return max(reached or rows, key=lambda r: r["run_started"])


def latest_group(rows: list[Row]) -> list[Row]:
    """Return the rows sharing the comparability key of the latest-started row.

    The latest-started row that reached its environment fields
    (``_defining_row``).
    """
    key = group_key(_defining_row(rows))
    return [r for r in rows if group_key(r) == key]


def _holds(point: Point, case: str) -> bool:
    """Whether ``point`` has an ok plain row of ``case``, so can be its baseline."""
    return any(_is_ok_plain(r) and r["case"] == case for r in point.rows)


def _previous_holding(
    points: Sequence[Point], target: Point, case: str
) -> Point | None:
    """Return the latest ``main`` point before ``target`` with an ok run of ``case``."""
    previous = None
    for point in points:
        if (
            point.ref_kind == "main"
            and point.order < target.order
            and _holds(point, case)
        ):
            previous = point
    return previous


def previous_in_effect(
    rows: Iterable[Row], case: str, target_commit: str
) -> str | None:
    """Return the commit that ``case`` at ``target_commit`` is compared with as previous.

    This is the latest ``main`` point ordered before the target with an ok
    plain row of the case, so a point holding only some cases (a follow-up
    run), or one where the case only failed, does not hide the case's last
    good point. Movement rows with role ``"previous"`` are written against
    it.

    Parameters
    ----------
    rows : iterable of dict
        Every row of the record; it must include rows of ``target_commit``.
    case : str
        Case name.
    target_commit : str
        The point being measured: a full SHA or a prefix of at least seven
        characters.

    Returns
    -------
    str or None
        Full SHA; None when no earlier main point has an ok run of the case.

    Raises
    ------
    ValueError
        If the record has no rows for ``target_commit``.
    """
    points = build_points(rows)
    target = _find_point(points, target_commit)
    if target is None:
        msg = f"no rows for commit {target_commit}"
        raise ValueError(msg)
    previous = _previous_holding(points, target, case)
    return None if previous is None else previous.commit


def _find_point(points: Sequence[Point], commit: str) -> Point | None:
    for point in points:
        if same_commit(point.commit, commit):
            return point
    return None


def _refusal(
    case: str, role: str, baseline: Point, target_row: Row, baseline_row: Row
) -> NotCompared:
    fields = differing_fields(target_row, baseline_row)
    detail = ", ".join(
        f"{f} (this {target_row.get(f)!r}, baseline {baseline_row.get(f)!r})"
        for f in fields
    )
    reason = f"not comparable with the {role} point {short(baseline.commit)}: {detail} differ"
    bridge = None
    if any(f in ENVIRONMENT_FIELDS for f in fields):
        bridge = baseline.commit
        reason += (
            f"; record {short(baseline.commit)} again under the new environment "
            "to bridge the gap"
        )
    return NotCompared(
        case=case,
        kind="refused",
        reason=reason,
        against_role=role,
        against_commit=baseline.commit,
        fields=fields,
        bridge_commit=bridge,
    )


def _measuring_changes(
    case: str, target: Point, baseline: Point, role: str
) -> list[Note]:
    """Return notes on what else differs between two points' compared rows.

    The recording file, and the code that measured: neither makes rows
    incomparable, but either can move a number without the package changing.
    """

    def ok_rows(point: Point) -> list[Row]:
        return [r for r in point.rows if _is_ok_plain(r) and r["case"] == case]

    mine, theirs = ok_rows(target), ok_rows(baseline)
    shared = {group_key(r) for r in mine} & {group_key(r) for r in theirs}

    def digests(rows: list[Row], name: str) -> set[str]:
        return {r[name][:12] for r in rows if group_key(r) in shared and r.get(name)}

    notes = []
    for name, what, advice in (
        (
            "recording_sha256",
            "the recording differs",
            "a change may come from the recording, not the package",
        ),
        (
            "runner_sha256",
            "the runner's code differs",
            "if it changed what a row measures, METHOD_VERSION should have been raised",
        ),
    ):
        here, there = digests(mine, name), digests(theirs, name)
        if here and there and here != there:
            notes.append(
                Note(
                    case,
                    f"{what} from the {role} point {short(baseline.commit)} "
                    f"(sha256 {', '.join(sorted(there))} there, "
                    f"{', '.join(sorted(here))} here): {advice}",
                    role,
                    baseline.commit,
                )
            )
    return notes


def _ok_groups(case_rows: list[Row]) -> list[list[Row]]:
    """Group the ok plain rows of one case at one point by comparability key.

    The group of the latest-started row that reached its environment fields
    (``_defining_row``) comes first, even with fewer than two ok rows; the
    others follow only with two or more.
    """
    first = group_key(_defining_row(case_rows))
    groups: dict[tuple[Any, ...], list[Row]] = {first: []}
    for row in case_rows:
        if _is_ok_plain(row):
            groups.setdefault(group_key(row), []).append(row)
    return [
        groups.pop(first),
        *(group for group in groups.values() if len(group) >= 2),
    ]


def _compare_ranges(
    case: str,
    target: Point,
    target_groups: list[list[Row]],
    baseline: Point,
    role: str,
    measurements: Sequence[str],
) -> tuple[list[Flag], list[NotCompared]]:
    """Compare one case's range measurements with one baseline point.

    ``target_groups`` comes from ``_ok_groups``. The first group comparable
    with a baseline row is used: a point recorded again under a new
    environment (a bridge) is compared with its baselines in the old one.
    """
    baseline_rows = [
        r for r in baseline.rows if r.get("kind") == "run" and r["case"] == case
    ]
    if not baseline_rows:
        note = NotCompared(
            case,
            "new",
            f"not in the {role} point {short(baseline.commit)}",
            role,
            baseline.commit,
        )
        return [], [note]
    baseline_keys = {group_key(r) for r in baseline_rows}
    target_ok = next(
        (g for g in target_groups if group_key(g[0]) in baseline_keys), None
    )
    if target_ok is None:
        latest = latest_group(baseline_rows)[0]
        return [], [_refusal(case, role, baseline, target_groups[0][0], latest)]
    key = group_key(target_ok[0])
    matching = [r for r in baseline_rows if group_key(r) == key]
    baseline_ok = [r for r in matching if _is_ok_plain(r)]
    if len(baseline_ok) < 2:
        note = NotCompared(
            case,
            "too_few",
            f"{len(baseline_ok)} ok repetition(s) at the {role} point "
            f"{short(baseline.commit)}; two are needed",
            role,
            baseline.commit,
        )
        return [], [note]
    flags: list[Flag] = []
    notes: list[NotCompared] = []
    for measurement in measurements:
        mine = values_of(target_ok, measurement)
        theirs = values_of(baseline_ok, measurement)
        if not mine and not theirs:
            continue
        if not mine and measurement in SCORES:
            # Null at the target is a score that stopped being measured; it is
            # reported only because the baseline had a finite value.
            flags.append(
                Flag(
                    case=case,
                    measurement=measurement,
                    direction="worse",
                    commit=target.commit,
                    against_commit=baseline.commit,
                    against_role=role,
                    baseline_range=(min(theirs), max(theirs)),
                )
            )
            continue
        if not mine or not theirs:
            notes.append(
                NotCompared(
                    case,
                    "one_sided",
                    f"{measurement} is recorded at only one of {short(target.commit)} "
                    f"and the {role} point {short(baseline.commit)}",
                    role,
                    baseline.commit,
                    measurement,
                )
            )
            continue
        separated = _separation(mine, theirs)
        if separated is None:
            continue
        side, gap = separated
        if measurement in DEVICE_MEMORY and gap < DEVICE_BLOCK_BYTES:
            continue
        if (
            measurement == "heldout_log_likelihood_per_s"
            and gap < MIN_LOG_LIKELIHOOD_GAP
        ):
            continue
        flags.append(
            Flag(
                case=case,
                measurement=measurement,
                direction=_range_direction(measurement, side),
                commit=target.commit,
                against_commit=baseline.commit,
                against_role=role,
                target_range=(min(mine), max(mine)),
                baseline_range=(min(theirs), max(theirs)),
            )
        )
    return flags, notes


def _acks_for(
    acknowledged: Sequence[Mapping[str, Any]], case: str, measurement: str
) -> list[Mapping[str, Any]]:
    """Acknowledgements that cover ``case`` and ``measurement``.

    The two movement measurements come from one movement row against one
    baseline, so an acknowledgement of either covers both.
    """
    names = MOVEMENT if measurement in MOVEMENT else (measurement,)
    return [a for a in acknowledged if a["case"] == case and a["measurement"] in names]


def _effective_reference(
    points: Sequence[Point],
    reference: Point | None,
    acknowledged: Sequence[Mapping[str, Any]],
    case: str,
    measurement: str,
    target: Point,
) -> Point | None:
    """Return the reference for one case and measurement, after acknowledgements.

    An acknowledgement moves the reference to the acknowledged commit when that
    commit is a main point strictly before the target. An acknowledgement at the
    target itself leaves the reference alone, so the flag it accepts is still
    computed (and then listed as acknowledged).
    """
    best = reference
    for ack in _acks_for(acknowledged, case, measurement):
        point = _find_point(points, ack["commit"])
        if point is None or point.ref_kind != "main" or point.order >= target.order:
            continue
        if best is None or point.order > best.order:
            best = point
    return best


def reference_in_effect(
    rows: Iterable[Row],
    acknowledged: Sequence[Mapping[str, Any]],
    case: str,
    measurement: str,
    target_commit: str,
    reference_commit: str | None = None,
) -> str | None:
    """Return the commit that ``case`` and ``measurement`` are compared against.

    This is the reference a point is judged by: ``reference_commit`` moved
    forward by the acknowledgements of that case and measurement whose commit
    is a ``main`` point strictly before the target.

    Parameters
    ----------
    rows : iterable of dict
        Every row of the record; it must include rows of ``target_commit``.
    acknowledged : sequence of dict
        Lines of ``acknowledged.jsonl``.
    case, measurement : str
        What is being compared.
    target_commit : str
        The point being measured: a full SHA or a prefix of at least seven
        characters.
    reference_commit : str, optional
        The reference from ``reference.json``.

    Returns
    -------
    str or None
        Full SHA of the reference in effect; None when there is none, or when
        the target is itself that reference or older.

    Raises
    ------
    ValueError
        If the record has no rows for ``target_commit``.
    """
    points = build_points(rows)
    target = _find_point(points, target_commit)
    if target is None:
        msg = f"no rows for commit {target_commit}"
        raise ValueError(msg)
    reference = None
    if reference_commit is not None:
        reference = _find_point(
            [p for p in points if p.ref_kind == "main"], reference_commit
        )
    effective = _effective_reference(
        points, reference, acknowledged, case, measurement, target
    )
    if effective is None or effective.order >= target.order:
        return None
    return effective.commit


def compare_point(
    rows: Iterable[Row],
    commit: str,
    reference_commit: str | None = None,
    acknowledged: Sequence[Mapping[str, Any]] = (),
) -> Comparison:
    """Compare one point with the previous ``main`` point and with the reference.

    Parameters
    ----------
    rows : iterable of dict
        Every row of the record (all points), run and movement rows.
    commit : str
        The point to examine: a full SHA or a prefix of at least seven
        characters.
    reference_commit : str, optional
        The reference from ``reference.json``. None means no reference
        comparison is made.
    acknowledged : sequence of dict
        Lines of ``acknowledged.jsonl`` (``case``, ``measurement``,
        ``commit``, ``reason``, ``date``). ``commit`` names the recorded
        point where the flag first appears; an acknowledgement of a flag at
        ``commit`` moves that case and measurement's reference to it. One
        naming no recorded point has no effect and is listed.

    Returns
    -------
    Comparison
        Flags (open), flags that an acknowledgement has accepted, what could
        not be compared, the failed or contaminated rows of the point, and
        the record's rows that belong to no point.

    Raises
    ------
    ValueError
        If the record has no rows for ``commit``.

    Notes
    -----
    Each case is compared with the latest ``main`` point ordered before this
    one by commit date that has an ok run of the case (``previous_in_effect``). A branch
    point is compared with ``main`` like any other but is never chosen as
    previous or reference. Nothing is raised or returned that should change a
    process exit status.
    """
    rows = list(rows)
    points = build_points(rows)
    target = _find_point(points, commit)
    if target is None:
        msg = f"no rows for commit {commit}"
        raise ValueError(msg)
    main_points = [p for p in points if p.ref_kind == "main"]
    previous = None
    for p in main_points:
        if p.order < target.order:
            previous = p
    reference = None
    if reference_commit is not None:
        reference = _find_point(main_points, reference_commit)

    run_rows = [r for r in target.rows if r.get("kind") == "run"]
    cases = sorted({r["case"] for r in run_rows})
    comparison = Comparison(
        commit=target.commit,
        commit_date=target.commit_date,
        ref_kind=target.ref_kind,
        ref_name=target.ref_name,
        previous_commit=previous.commit if previous else None,
        reference_commit=reference.commit if reference else None,
        cases=cases,
        unplaced_rows=unplaced_rows(rows),
    )
    if reference_commit is not None and reference is None:
        comparison.not_compared.append(
            NotCompared(
                "*",
                "no_baseline",
                f"reference {short(reference_commit)} has no rows on the main line",
                "reference",
            )
        )

    found: list[Flag] = []
    for case in cases:
        case_rows = [r for r in run_rows if r["case"] == case]
        comparison.failed_rows.extend(
            r for r in case_rows if r.get("exit_status") != "ok"
        )
        case_previous = _previous_holding(main_points, target, case)
        comparison.previous_by_case[case] = (
            None if case_previous is None else case_previous.commit
        )
        group = latest_group(case_rows)
        failing = [
            r
            for r in group
            if r.get("process_kind") == "plain" and r.get("invariants_ok") is False
        ]
        if failing:
            detail = "; ".join(
                f"repetition {r.get('repetition')}: "
                + ", ".join(f"{k} {v}" for k, v in (r.get("invariants") or {}).items())
                for r in failing
            )
            found.append(
                Flag(
                    case,
                    INVARIANTS,
                    "worse",
                    target.commit,
                    None,
                    None,
                    detail=detail,
                )
            )
        target_groups = _ok_groups(case_rows)
        target_ok = target_groups[0]
        bad_scores = {
            m for m in SCORES if any(_is_undefined(r.get(m)) for r in target_ok)
        }
        found += [
            Flag(case, m, "worse", target.commit, None, None)
            for m in SCORES
            if m in bad_scores
        ]
        measurements = [m for m in RANGE_MEASUREMENTS if m not in bad_scores]
        if len(target_ok) < 2:
            comparison.not_compared.append(
                NotCompared(
                    case,
                    "too_few",
                    f"{len(target_ok)} ok repetition(s) at {short(target.commit)}; "
                    "two are needed",
                )
            )
            continue
        if case_previous is not None:
            flags, notes = _compare_ranges(
                case, target, target_groups, case_previous, "previous", measurements
            )
            found += flags
            comparison.not_compared += notes
            comparison.notes += _measuring_changes(
                case, target, case_previous, "previous"
            )
        elif previous is not None:
            comparison.not_compared.append(
                NotCompared(
                    case,
                    "new",
                    "new: no earlier main point has an ok run of this case",
                    "previous",
                )
            )
        by_reference: dict[str, tuple[Point, list[str]]] = {}
        for measurement in measurements:
            ref = _effective_reference(
                points, reference, acknowledged, case, measurement, target
            )
            if ref is None or ref.order >= target.order:
                continue
            by_reference.setdefault(ref.commit, (ref, []))[1].append(measurement)
        for ref, measurements in by_reference.values():
            flags, notes = _compare_ranges(
                case, target, target_groups, ref, "reference", measurements
            )
            found += flags
            if ref.commit != (case_previous.commit if case_previous else None):
                comparison.not_compared += notes
                comparison.notes += _measuring_changes(case, target, ref, "reference")

    _movement_flags(points, target, reference, acknowledged, found, comparison)
    _split_acknowledged(found, acknowledged, comparison)
    comparison.acknowledgements_in_effect = [
        a
        for a in acknowledged
        if (point := _find_point(points, a["commit"])) is not None
        and point.order <= target.order
    ]
    comparison.unmatched_acknowledgements = [
        a for a in acknowledged if _find_point(points, a["commit"]) is None
    ]
    _list_missing(previous, run_rows, comparison)
    return comparison


def _movement_flags(
    points: Sequence[Point],
    target: Point,
    reference: Point | None,
    acknowledged: Sequence[Mapping[str, Any]],
    found: list[Flag],
    comparison: Comparison,
) -> None:
    movement = [r for r in target.rows if r.get("kind") == "movement"]
    stale: set[tuple[str, str]] = set()
    for case in sorted({r["case"] for r in movement} | set(comparison.cases)):
        for role in ("previous", "reference"):
            rows = [
                r for r in movement if r["case"] == case and r["against_role"] == role
            ]
            if not rows:
                note = _missing_movement(
                    points, target, reference, acknowledged, case, role, comparison
                )
                if note is not None:
                    comparison.not_compared.append(note)
                continue
            row = max(rows, key=lambda r: r["run_started"])
            if role == "previous":
                previous = _previous_holding(points, target, case)
                if previous is None or not same_commit(
                    previous.commit, row["against_commit"]
                ):
                    expected = "none" if previous is None else short(previous.commit)
                    comparison.not_compared.append(
                        NotCompared(
                            case,
                            "stale_previous",
                            f"output movement was measured against "
                            f"{short(row['against_commit'])}, but the previous "
                            f"main point holding this case is {expected}",
                            role,
                            row["against_commit"],
                        )
                    )
                    continue
            for measurement in MOVEMENT:
                if role == "reference":
                    ref = _effective_reference(
                        points, reference, acknowledged, case, measurement, target
                    )
                    if ref is None or ref.order >= target.order:
                        continue
                    if not same_commit(ref.commit, row["against_commit"]):
                        if (case, ref.commit) not in stale:
                            stale.add((case, ref.commit))
                            comparison.not_compared.append(
                                NotCompared(
                                    case,
                                    "stale_reference",
                                    f"output movement was measured against "
                                    f"{short(row['against_commit'])}, but the "
                                    f"reference for {measurement} is now "
                                    f"{short(ref.commit)}",
                                    role,
                                    row["against_commit"],
                                    measurement,
                                )
                            )
                        continue
                value = float(row[measurement])
                floor = float(row[_FLOOR_FIELD[measurement]])
                if value > floor:
                    found.append(
                        Flag(
                            case=case,
                            measurement=measurement,
                            direction="changed",
                            commit=target.commit,
                            against_commit=row["against_commit"],
                            against_role=role,
                            target_range=(value, value),
                            floor=floor,
                        )
                    )


def _missing_movement(
    points: Sequence[Point],
    target: Point,
    reference: Point | None,
    acknowledged: Sequence[Mapping[str, Any]],
    case: str,
    role: str,
    comparison: Comparison,
) -> NotCompared | None:
    """Return a note when saved outputs were not compared with a baseline.

    None when the point saved no output of the case, when there is no such
    baseline (or the reference is the previous point, noted once), and when
    the case is already listed as not comparable with it.
    """
    if not any(
        _is_ok_plain(r) and r["case"] == case and r.get("saved_output")
        for r in target.rows
    ):
        return None
    previous = _previous_holding(points, target, case)
    baseline = previous
    if role == "reference":
        baseline = _effective_reference(
            points, reference, acknowledged, case, MOVEMENT[0], target
        )
        if baseline is not None and (
            baseline.order >= target.order or baseline is previous
        ):
            return None
    if baseline is None or any(
        n.case == case
        and n.kind in ("refused", "too_few")
        and n.against_commit in (None, baseline.commit)
        for n in comparison.not_compared
    ):
        return None
    return NotCompared(
        case,
        "no_movement",
        f"output movement against the {role} point {short(baseline.commit)} was "
        "not measured; finish the point again (finish_point.py) while both "
        "points' saved outputs exist",
        role,
        baseline.commit,
        MOVEMENT[0],
    )


def _split_acknowledged(
    found: list[Flag],
    acknowledged: Sequence[Mapping[str, Any]],
    comparison: Comparison,
) -> None:
    for flag in found:
        match = next(
            (
                a
                for a in _acks_for(acknowledged, flag.case, flag.measurement)
                if same_commit(a["commit"], flag.commit)
            ),
            None,
        )
        if match is None:
            comparison.flags.append(flag)
        else:
            comparison.acknowledged.append(
                Acknowledged(flag, match.get("reason", ""), match.get("date", ""))
            )


def _list_missing(
    previous: Point | None, run_rows: list[Row], comparison: Comparison
) -> None:
    if previous is None:
        return
    here = {r["case"] for r in run_rows}
    gone = sorted({r["case"] for r in previous.rows if r.get("kind") == "run"} - here)
    for case in gone:
        comparison.not_compared.append(
            NotCompared(
                case,
                "missing",
                f"in the previous point {short(previous.commit)} but not here",
                "previous",
                previous.commit,
            )
        )
