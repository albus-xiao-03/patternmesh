"""Authoritative logical-version planner and per-version tensors.

A *version* is one logical observation of a canonical ``[D, S]`` timeline: an
independent feature reveal under its own temporal visibility state. The plan is
generated from the timeline length ``D`` and the prediction length ``P = d_p`` by
the CONFIRMED scheduling rule (user decision, 2026-12-06); ``V`` is the length of
that plan. ``V`` is never a configuration value, a batch size or a window count,
and ``T`` (``d_model``) only limits how many calendar days one version can see.

Confirmed rule (zero-based rows)::

    prediction origins  o = P, P+1, ..., D-1 (one calendar day apart)   V = max(0, D - P)
    history             rows [max(0, o - T), o) in chronological order from input slot 0
                        (left-aligned); the remaining slots are zero-padded and masked;
                        once o > T only the most recent T rows are kept (rolling context)
    targets             rows [o, o + P); positions past row D-1 are zero-padded with
                        M_Y = False (the incomplete final interval is retained)

The first version (``o = P``) observes the first ``P`` calendar-day positions and
predicts the next ``P``. Consecutive versions overlap by design: each is computed
independently, and overlapping prediction targets are never deduplicated. ``V``
does not depend on ``d_model``, observation sparsity, batch size or execution
chunking; empty or training-ineligible versions keep their place in the plan.

For every version ``v`` the plan records

* ``prediction_origin[v]`` - row of the FIRST predicted calendar day (the last
  visible day, the *cutoff*, is the calendar day before it);
* ``input_rows[v, t]`` for the ``T`` input slots - canonical row, or ``-1`` for
  the padding that follows the history;
* ``input_visible[v, t]`` - the slot holds a row dated before the origin;
* ``target_rows[v, p]`` for the ``P`` prediction slots - canonical row, or ``-1``
  for boundary padding past the timeline end.

Tensors are then built per version, never broadcast across versions::

    M_X[b,v,s,t] = valid_input_slot[b,v,t] & visible_at_cutoff[b,v,t] & observed[row, s]
    X[b,v,s,t]   = source value if M_X else 0
    M_Y[b,v,s,p] = valid_target_slot[b,v,p] & observed[row, s]      (separately)
    Y[b,v,s,p]   = source value if M_Y else 0
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .config import positive_int
from .splits import DateRange, SplitSpec

__all__ = [
    "EMPTY_HISTORY_POLICY",
    "PARTITION_BOUNDARY_POLICY",
    "SCHEDULE_DEFINITIONS",
    "SCHEDULE_FORMAT",
    "SCHEDULE_RULE",
    "PartitionAssignment",
    "VersionBatch",
    "VersionPlan",
    "VersionStatistics",
    "VersionedTimeline",
    "assign_partitions",
    "check_schedule_metadata",
    "plan_summary",
    "plan_versions",
    "schedule_metadata",
    "to_model_tensors",
    "verify_plan",
    "version_rows",
    "version_statistics",
]

SCHEDULE_FORMAT = "patternmash_network.version_schedule.v2"
SCHEDULE_RULE = "origins_P_to_D-1_daily.left_aligned_rolling_history.padded_final_targets"
SCHEDULE_DECISION = "confirmed by the user on 2026-12-06"
SCHEDULE_DEFINITIONS: dict[str, str] = {
    "prediction_origins": "o = P, P+1, ..., D-1 (zero-based rows, one calendar day apart); the first version "
    "observes the first P calendar-day positions and predicts the next P",
    "V": "max(0, D - P), the length of the generated plan; independent of d_model, observation sparsity, batch "
    "size and execution chunk size; empty or training-ineligible versions keep their place",
    "history": "rows [max(0, o - T), o) placed in chronological order from input slot 0 (left-aligned); the "
    "remaining slots are zero-padded and masked; once o > T only the most recent T rows are kept (rolling context)",
    "targets": "rows [o, o + P); positions past the last row are zero-padded with M_Y = False (the incomplete "
    "final interval is retained)",
    "prediction_origin": "row index / date of the first predicted calendar day; the cutoff (last visible day) "
    "is the calendar day before it",
    "overlap": "consecutive versions overlap by design; each is an independent feature reveal under its own "
    "visibility state, computed separately; overlapping prediction targets are never deduplicated",
}

# Accepted policies recovered from the user's Session B specification.
EMPTY_HISTORY_POLICY = (
    "versions with no visible observation are retained (stable IDs, exact-zero features) but are not "
    "training- or evaluation-eligible; accepted Session B policy: 'skip empty-history training examples "
    "instead of forcing the predictions to zero'"
)
PARTITION_BOUNDARY_POLICY = (
    "a version belongs to a partition only when every valid target date of its prediction interval lies "
    "inside that partition's target-date range; intervals crossing a boundary are excluded from every "
    "partition; accepted Session B policy: 'exclude target blocks crossing partition boundaries'"
)

_NO_ROW = -1
_BLOCK_OUTSIDE = -1
_BLOCK_CROSSING = -2
_BLOCK_NO_TARGET = -3


# ============================================================================ schedule metadata
def schedule_metadata(T: int, P: int) -> dict[str, Any]:  # noqa: N803 - specification symbols
    """Version-generation policy recorded in checkpoints, exports, extractions and reports."""
    return {
        "format": SCHEDULE_FORMAT,
        "rule": SCHEDULE_RULE,
        "confirmed": True,
        "decision": SCHEDULE_DECISION,
        "T": int(T),
        "P": int(P),
        "definitions": dict(SCHEDULE_DEFINITIONS),
        "empty_history": EMPTY_HISTORY_POLICY,
        "partition_boundary": PARTITION_BOUNDARY_POLICY,
    }


def check_schedule_metadata(meta: Any, *, T: int, P: int, source: str) -> None:  # noqa: N803
    """Require that a saved file was produced under the confirmed rule with the network's T and P."""
    rule = meta.get("rule") if isinstance(meta, Mapping) else None
    if not isinstance(meta, Mapping) or meta.get("format") != SCHEDULE_FORMAT or rule != SCHEDULE_RULE:
        found = (meta.get("schedule") or rule or meta.get("format")) if isinstance(meta, Mapping) else meta
        raise ValueError(
            f"{source} was produced under a different version schedule ({found!r}). Only the confirmed rule "
            f"{SCHEDULE_RULE!r} is supported; versions are never reinterpreted - retrain"
        )
    if meta.get("T") != T or meta.get("P") != P:
        raise ValueError(
            f"{source}: version_policy T/P = ({meta.get('T')}, {meta.get('P')}) disagree with the network "
            f"configuration (T={T}, P={P})"
        )


# ============================================================================ plan
def _ordinals(dates: Sequence[dt.date]) -> np.ndarray:
    return np.fromiter((d.toordinal() for d in dates), dtype=np.int64, count=len(dates))


@dataclass(frozen=True, eq=False)
class VersionPlan:
    """The logical version schedule of one canonical timeline (read-only arrays)."""

    T: int
    P: int
    dates: tuple[dt.date, ...]
    prediction_origin: np.ndarray  # [V] int64, row of the first predicted day
    input_rows: np.ndarray  # [V, T] int64, -1 = padding after the history
    input_valid: np.ndarray  # [V, T] bool
    input_visible: np.ndarray  # [V, T] bool
    target_rows: np.ndarray  # [V, P] int64, -1 = boundary padding
    target_valid: np.ndarray  # [V, P] bool

    @property
    def V(self) -> int:  # noqa: N802 - specification symbol
        return int(self.prediction_origin.shape[0])

    @property
    def D(self) -> int:  # noqa: N802
        return len(self.dates)

    @property
    def version_ids(self) -> np.ndarray:
        """Stable IDs: the position in the deterministic plan (0..V-1)."""
        return np.arange(self.V, dtype=np.int64)

    @property
    def history_length(self) -> np.ndarray:
        """[V] number of history slots (= min(T, prediction_origin))."""
        return self.input_valid.sum(axis=1)

    def calendar_date(self, row: int) -> dt.date:
        """Calendar date of a (possibly out-of-range) row position."""
        return self.dates[0] + dt.timedelta(days=int(row))

    def origin_date(self, v: int) -> dt.date:
        return self.calendar_date(int(self.prediction_origin[v]))

    def cutoff_date(self, v: int) -> dt.date:
        """Last visible calendar day (the day before ``prediction_origin``)."""
        return self.calendar_date(int(self.prediction_origin[v]) - 1)

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        header = {
            "format": SCHEDULE_FORMAT,
            "rule": SCHEDULE_RULE,
            "T": self.T,
            "P": self.P,
            "D": self.D,
            "first_date": self.dates[0].isoformat(),
            "last_date": self.dates[-1].isoformat(),
        }
        digest.update(json.dumps(header, sort_keys=True).encode("utf-8"))
        for array in (self.prediction_origin, self.input_rows, self.input_visible, self.target_rows):
            digest.update(np.ascontiguousarray(array).tobytes())
        return digest.hexdigest()

    def subset(self, versions: Sequence[int]) -> np.ndarray:
        """Validated version indices (IDs are kept; nothing is renumbered)."""
        idx = np.asarray(list(versions), dtype=np.int64)
        if idx.ndim != 1 or (idx.size and (idx.min() < 0 or idx.max() >= self.V)):
            raise IndexError(f"version indices must lie in [0, {self.V})")
        return idx


def plan_versions(dates: Sequence[dt.date], *, T: int, P: int) -> VersionPlan:  # noqa: N803
    """Generate the logical version plan of a timeline under the confirmed rule (``V = max(0, D - P)``)."""
    T = positive_int("T (d_model)", T)  # noqa: N806
    P = positive_int("P (d_p)", P)  # noqa: N806
    dates = tuple(dates)
    D = len(dates)  # noqa: N806
    if D == 0:
        raise ValueError("the timeline is empty")
    ordinals = _ordinals(dates)
    if not np.array_equal(ordinals - ordinals[0], np.arange(D)):
        raise ValueError("timeline dates must be consecutive calendar days in ascending order (gaps are empty rows)")

    origins = np.arange(P, D, dtype=np.int64)  # o = P .. D-1; empty when D <= P
    start = np.maximum(origins - T, 0)  # first history row (rolling once o > T)
    slots = np.arange(T, dtype=np.int64)[None, :]
    input_valid = slots < (origins - start)[:, None]  # left-aligned: history fills slots 0 .. min(o, T) - 1
    rows = start[:, None] + slots
    input_visible = input_valid & (rows < origins[:, None])
    input_rows = np.where(input_valid, rows, _NO_ROW)
    trows = origins[:, None] + np.arange(P, dtype=np.int64)[None, :]
    target_valid = trows < D  # the incomplete final interval is retained with padded slots
    target_rows = np.where(target_valid, trows, _NO_ROW)
    for array in (origins, input_rows, input_valid, input_visible, target_rows, target_valid):
        array.setflags(write=False)
    plan = VersionPlan(T, P, dates, origins, input_rows, input_valid, input_visible, target_rows, target_valid)
    verify_plan(plan)
    return plan


def verify_plan(plan: VersionPlan) -> None:
    """Independent calendar check of a plan against the confirmed rule.

    Everything is re-derived from calendar ordinals rather than from the
    planner's arithmetic: the origins are the consecutive days from the
    ``(P+1)``-th day to the last day (``V = max(0, D - P)``); each version's valid
    input slots form a prefix (left alignment) holding the consecutive days that
    end on the cutoff, ``min(T, days before the origin)`` of them; all of them are
    visible and none is dated at or after the origin; valid targets are the ``P``
    days from the origin, and padded target slots are exactly those after the last day.
    """
    ordinals = _ordinals(plan.dates)
    first, last = int(ordinals[0]), int(ordinals[-1])
    D, T, P, V = plan.D, plan.T, plan.P, plan.V  # noqa: N806
    if V != max(0, D - P):
        raise AssertionError(f"V={V} but the confirmed rule generates max(0, D - P) = {max(0, D - P)} versions")
    shapes = {
        "input_rows": (plan.input_rows.shape, (V, T)),
        "input_valid": (plan.input_valid.shape, (V, T)),
        "input_visible": (plan.input_visible.shape, (V, T)),
        "target_rows": (plan.target_rows.shape, (V, P)),
        "target_valid": (plan.target_valid.shape, (V, P)),
    }
    for name, (found, expected) in shapes.items():
        if found != expected:
            raise AssertionError(f"{name} has shape {found}, expected {expected}")
    if V == 0:
        return
    if np.any(plan.prediction_origin < 0) or np.any(plan.prediction_origin >= D):
        raise AssertionError("a prediction origin lies outside the timeline")
    origin_ord = ordinals[plan.prediction_origin]
    if origin_ord[0] != first + P or origin_ord[-1] != last or np.any(np.diff(origin_ord) != 1):
        raise AssertionError("prediction origins are not the consecutive days from the (P+1)-th day to the last day")

    rows = plan.input_rows
    valid = rows >= 0
    if not np.array_equal(valid, plan.input_valid):
        raise AssertionError("input_valid disagrees with the row mapping")
    if np.any(rows >= D):
        raise AssertionError("an input slot maps past the timeline end")
    if np.any(~valid[:, :-1] & valid[:, 1:]):
        raise AssertionError("padding precedes history: inputs are not left-aligned")
    n_valid = valid.sum(axis=1)
    if np.any(n_valid != np.minimum(origin_ord - first, T)):
        raise AssertionError("history length is not min(T, number of days before the origin)")
    row_ord = np.where(valid, ordinals[np.clip(rows, 0, D - 1)], 0)
    expected_ord = origin_ord[:, None] - n_valid[:, None] + np.arange(T)[None, :]
    if np.any(valid & (row_ord != expected_ord)):
        raise AssertionError("history slots are not the consecutive days ending at the cutoff, from slot 0")
    if np.any(plan.input_visible & ~valid):
        raise AssertionError("a padding slot is marked visible")
    if np.any(valid & (row_ord >= origin_ord[:, None])):
        raise AssertionError("a history slot is dated at or after its prediction origin")
    if np.any(valid & ~plan.input_visible):
        raise AssertionError("a history slot dated before the origin is hidden")

    trows = plan.target_rows
    t_valid = trows >= 0
    if not np.array_equal(t_valid, plan.target_valid):
        raise AssertionError("target_valid disagrees with the row mapping")
    if np.any(trows >= D):
        raise AssertionError("a target slot maps past the timeline end")
    expected_t = origin_ord[:, None] + np.arange(P)[None, :]
    t_ord = np.where(t_valid, ordinals[np.clip(trows, 0, D - 1)], 0)
    if np.any(t_valid & (t_ord != expected_t)):
        raise AssertionError("valid target dates are not the P consecutive days starting at the origin")
    if not np.array_equal(t_valid, expected_t <= last):
        raise AssertionError("target padding does not match the timeline end (the final interval is retained, padded)")


# ============================================================================ partitions
@dataclass(frozen=True, eq=False)
class PartitionAssignment:
    names: tuple[str, ...]
    target_partition: np.ndarray  # [V, P] int16: partition index of each valid target slot, -1 otherwise
    block: np.ndarray  # [V] int16: partition index, -1 outside, -2 crossing, -3 no valid target slot

    def index(self, name: str) -> int:
        if name not in self.names:
            raise KeyError(f"partition {name!r} is not defined (defined: {list(self.names)})")
        return self.names.index(name)

    def versions_in(self, name: str) -> np.ndarray:
        return self.block == self.index(name)

    def target_slots_in(self, name: str) -> np.ndarray:
        """[V, P] valid target slots of versions assigned (as a whole block) to ``name``."""
        i = self.index(name)
        return (self.block[:, None] == i) & (self.target_partition == i)

    def block_label(self, v: int) -> str:
        code = int(self.block[v])
        if code >= 0:
            return self.names[code]
        return {_BLOCK_OUTSIDE: "outside", _BLOCK_CROSSING: "crossing_boundary", _BLOCK_NO_TARGET: "no_target_slot"}[code]


def assign_partitions(plan: VersionPlan, splits: SplitSpec | Sequence[tuple[str, DateRange]]) -> PartitionAssignment:
    ranges = splits.partitions() if isinstance(splits, SplitSpec) else list(splits)
    names = tuple(name for name, _ in ranges)
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate partition names {list(names)}")
    ordinals = _ordinals(plan.dates)
    t_ord = np.where(plan.target_valid, ordinals[np.clip(plan.target_rows, 0, None)], 0)
    target_partition = np.full(plan.target_rows.shape, -1, dtype=np.int16)
    for i, (_, rng) in enumerate(ranges):
        inside = plan.target_valid & (t_ord >= rng.first.toordinal()) & (t_ord <= rng.last.toordinal())
        target_partition[inside] = i
    block = np.empty(plan.V, dtype=np.int16)
    for v in range(plan.V):
        slots = target_partition[v][plan.target_valid[v]]
        if slots.size == 0:
            block[v] = _BLOCK_NO_TARGET
        elif (slots == slots[0]).all() and slots[0] >= 0:
            block[v] = slots[0]
        elif (slots >= 0).any():
            block[v] = _BLOCK_CROSSING
        else:
            block[v] = _BLOCK_OUTSIDE
    target_partition.setflags(write=False)
    block.setflags(write=False)
    return PartitionAssignment(names, target_partition, block)


# ============================================================================ statistics
@dataclass(frozen=True, eq=False)
class VersionStatistics:
    visible_slots: np.ndarray  # [V]
    padded_slots: np.ndarray  # [V]
    visible_observed: np.ndarray  # [V] observed cells inside visible slots
    target_slots: np.ndarray  # [V] valid target slots
    target_observed_by_slot: np.ndarray  # [V, P] observed cells per valid target slot

    @property
    def empty_history(self) -> np.ndarray:
        return self.visible_observed == 0

    @property
    def history_eligible(self) -> np.ndarray:
        """Training/evaluation eligibility (accepted empty-history policy)."""
        return ~self.empty_history

    @property
    def target_observed(self) -> np.ndarray:
        return self.target_observed_by_slot.sum(axis=1)


def version_statistics(plan: VersionPlan, mask: np.ndarray | torch.Tensor) -> VersionStatistics:
    mask = mask.cpu().numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
    if mask.dtype != np.bool_ or mask.shape[0] != plan.D:
        raise ValueError("mask must be bool [D, S] for the plan's timeline")
    per_row = mask.sum(axis=1).astype(np.int64)
    rows = np.clip(plan.input_rows, 0, None)
    visible_observed = np.where(plan.input_visible, per_row[rows], 0).sum(axis=1)
    trows = np.clip(plan.target_rows, 0, None)
    target_observed_by_slot = np.where(plan.target_valid, per_row[trows], 0)
    return VersionStatistics(
        visible_slots=plan.input_visible.sum(axis=1),
        padded_slots=(~plan.input_valid).sum(axis=1),
        visible_observed=visible_observed,
        target_slots=plan.target_valid.sum(axis=1),
        target_observed_by_slot=target_observed_by_slot,
    )


# ============================================================================ tensors
def to_model_tensors(observations: np.ndarray, mask: np.ndarray, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert float64 storage to the model dtype at runtime; masks stay bool.

    Raises when the conversion makes an observed value non-finite. Values are
    never rescaled, clipped or imputed.
    """
    if not dtype.is_floating_point:
        raise TypeError(f"model dtype must be floating point, got {dtype}")
    values = torch.from_numpy(np.array(observations, dtype=np.float64, copy=True)).to(dtype)
    flags = torch.from_numpy(np.array(mask, dtype=bool, copy=True))
    bad = flags & ~torch.isfinite(values)
    if bool(bad.any()):
        examples = [tuple(int(v) for v in cell) for cell in bad.nonzero()[:5].tolist()]
        raise ValueError(
            f"converting observations to {dtype} made {int(bad.sum())} observed value(s) non-finite; "
            f"examples (day, signal): {examples}. Nothing was rescaled or clipped."
        )
    return values, flags


class VersionedTimeline:
    """One batch item: a canonical timeline, its authoritative plan and (optionally) partitions."""

    def __init__(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
        plan: VersionPlan,
        *,
        assignment: PartitionAssignment | None = None,
        name: str = "",
    ) -> None:
        if values.ndim != 2 or values.shape != mask.shape:
            raise ValueError("values and mask must both be [D, S]")
        if mask.dtype != torch.bool:
            raise TypeError("mask must be bool")
        if not values.is_floating_point():
            raise TypeError("values must be floating point")
        if values.shape[0] != plan.D:
            raise ValueError(f"the plan covers D={plan.D} days but the arrays have {values.shape[0]}")
        self.values, self.mask, self.plan = values, mask, plan
        self.assignment = assignment
        self.name = name
        self.stats = version_statistics(plan, mask)
        self._ordinals = torch.from_numpy(_ordinals(plan.dates))
        self._start = int(self._ordinals[0])

    @property
    def V(self) -> int:  # noqa: N802
        return self.plan.V

    @property
    def S(self) -> int:  # noqa: N802
        return int(self.values.shape[1])

    def target_slot_validity(self, partition: str | None) -> np.ndarray:
        """[V, P] target slots that may be scored: eligible version and (if given) the partition block."""
        if partition is None:
            slots = self.plan.target_valid.copy()
        else:
            if self.assignment is None:
                raise ValueError("this timeline has no partition assignment")
            slots = self.assignment.target_slots_in(partition)
        return slots & self.stats.history_eligible[:, None]

    def valid_target_counts(self, partition: str | None) -> np.ndarray:
        """[V] number of scorable observed target cells per version."""
        slots = self.target_slot_validity(partition)
        return (slots * self.stats.target_observed_by_slot).sum(axis=1)

    def tensors(self, versions: Sequence[int], *, targets: bool = True) -> dict[str, torch.Tensor]:
        """Per-version tensors ``x, x_mask: [n,S,T]`` and ``y, y_mask: [n,S,P]`` for the given versions."""
        idx = self.plan.subset(versions)
        plan = self.plan
        rows = torch.from_numpy(plan.input_rows[idx])
        slot_valid = torch.from_numpy(plan.input_valid[idx])
        slot_visible = torch.from_numpy(plan.input_visible[idx])
        safe = rows.clamp(min=0)
        observed = self.mask[safe]  # [n, T, S]
        x_mask = slot_valid[..., None] & slot_visible[..., None] & observed
        x = torch.where(x_mask, self.values[safe], torch.zeros((), dtype=self.values.dtype))
        # Independent temporal guard (calendar ordinals, not the planner's masks):
        origin_ord = self._start + torch.from_numpy(plan.prediction_origin[idx])
        leak = x_mask.any(-1) & (self._ordinals[safe] >= origin_ord[:, None])
        if bool(leak.any()):
            raise AssertionError("temporal leak: an observed input is dated at or after its prediction origin")
        out = {
            "x": x.transpose(-1, -2).contiguous(),
            "x_mask": x_mask.transpose(-1, -2).contiguous(),
            "version_id": torch.from_numpy(idx.copy()),
            "prediction_origin": torch.from_numpy(plan.prediction_origin[idx].copy()),
        }
        if targets:
            trows = torch.from_numpy(plan.target_rows[idx])
            t_valid = torch.from_numpy(plan.target_valid[idx])
            t_safe = trows.clamp(min=0)
            y_mask = t_valid[..., None] & self.mask[t_safe]
            y = torch.where(y_mask, self.values[t_safe], torch.zeros((), dtype=self.values.dtype))
            t_ord = self._ordinals[t_safe]
            outside = y_mask.any(-1) & ((t_ord < origin_ord[:, None]) | (t_ord >= origin_ord[:, None] + plan.P))
            if bool(outside.any()):
                raise AssertionError("an observed target lies outside its prediction interval")
            out["y"] = y.transpose(-1, -2).contiguous()
            out["y_mask"] = y_mask.transpose(-1, -2).contiguous()
        return out


class VersionBatch:
    """``B`` timelines with their logical versions; padded to a common ``V`` with ``version_valid``.

    Padding versions (beyond an item's own ``V_b``) have all-False masks, zero
    storage and ``version_id = -1``; they never become training or evaluation
    examples.
    """

    def __init__(self, items: Sequence[VersionedTimeline]) -> None:
        items = list(items)
        if not items:
            raise ValueError("a batch needs at least one timeline")
        first = items[0]
        for item in items[1:]:
            if (item.S, item.plan.T, item.plan.P) != (first.S, first.plan.T, first.plan.P):
                raise ValueError("all timelines in a batch must share S, T and P")
            if item.values.dtype != first.values.dtype:
                raise ValueError("all timelines in a batch must share the model dtype")
        self.items = items
        self.S, self.T, self.P = first.S, first.plan.T, first.plan.P

    @property
    def B(self) -> int:  # noqa: N802
        return len(self.items)

    @property
    def V(self) -> int:  # noqa: N802
        return max(item.V for item in self.items)

    @property
    def version_counts(self) -> list[int]:
        return [item.V for item in self.items]

    def version_valid(self) -> torch.Tensor:
        valid = torch.zeros(self.B, self.V, dtype=torch.bool)
        for b, item in enumerate(self.items):
            valid[b, : item.V] = True
        return valid

    def materialize(self, v0: int = 0, v1: int | None = None, *, targets: bool = True) -> dict[str, torch.Tensor]:
        """Public tensors for versions ``[v0, v1)``: ``x, x_mask [B,V,S,T]``, ``y, y_mask [B,V,S,P]``."""
        v1 = self.V if v1 is None else v1
        if not 0 <= v0 <= v1 <= self.V:
            raise IndexError(f"version range [{v0}, {v1}) outside [0, {self.V}]")
        n = v1 - v0
        dtype = self.items[0].values.dtype
        out = {
            "x": torch.zeros(self.B, n, self.S, self.T, dtype=dtype),
            "x_mask": torch.zeros(self.B, n, self.S, self.T, dtype=torch.bool),
            "version_valid": torch.zeros(self.B, n, dtype=torch.bool),
            "version_id": torch.full((self.B, n), -1, dtype=torch.int64),
            "prediction_origin": torch.full((self.B, n), -1, dtype=torch.int64),
        }
        if targets:
            out["y"] = torch.zeros(self.B, n, self.S, self.P, dtype=dtype)
            out["y_mask"] = torch.zeros(self.B, n, self.S, self.P, dtype=torch.bool)
        for b, item in enumerate(self.items):
            stop = min(v1, item.V)
            if stop <= v0:
                continue
            part = item.tensors(range(v0, stop), targets=targets)
            k = stop - v0
            for key, value in part.items():
                out[key][b, :k] = value
            out["version_valid"][b, :k] = True
        return out

    def pairs(self, partition: str | None = None, *, scored_only: bool = False) -> np.ndarray:
        """``[n, 2]`` real ``(b, v)`` pairs (padding excluded); optionally only those with scorable targets."""
        out = []
        for b, item in enumerate(self.items):
            vs = np.arange(item.V)
            if scored_only:
                vs = vs[item.valid_target_counts(partition) > 0]
            out.extend((b, int(v)) for v in vs)
        return np.asarray(out, dtype=np.int64).reshape(-1, 2)

    def gather_pairs(
        self, pairs: np.ndarray, *, targets: bool = True, partition: str | None | bool = False
    ) -> dict[str, torch.Tensor]:
        """Execution packing of independent ``(b, v)`` pairs as ``[1, n, ...]`` tensors.

        This is vectorisation only: each pair keeps its own context, masks and
        targets, and ``pair_b`` / ``pair_v`` restore its identity. With
        ``partition`` (a name or None), ``valid`` adds the scorable-target mask.
        """
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        parts: dict[str, list[torch.Tensor]] = {}
        order: list[np.ndarray] = []
        for b in np.unique(pairs[:, 0]):
            sel = np.nonzero(pairs[:, 0] == b)[0]
            item = self.items[int(b)]
            vs = pairs[sel, 1]
            got = item.tensors(vs, targets=targets)
            if partition is not False:
                slots = torch.from_numpy(item.target_slot_validity(partition)[vs])  # [n, P]
                got["valid"] = got["y_mask"] & slots[:, None, :]
            for key, value in got.items():
                parts.setdefault(key, []).append(value)
            order.append(sel)
        position = np.concatenate(order) if order else np.zeros(0, dtype=np.int64)
        inverse = torch.from_numpy(np.argsort(position, kind="stable"))
        out = {key: torch.cat(values)[inverse].unsqueeze(0) for key, values in parts.items()}
        out["pair_b"] = torch.from_numpy(pairs[:, 0].copy())
        out["pair_v"] = torch.from_numpy(pairs[:, 1].copy())
        return out


# ============================================================================ reports
def _date(plan: VersionPlan, row: int) -> str:
    return plan.calendar_date(row).isoformat()


def version_rows(
    plan: VersionPlan, stats: VersionStatistics | None = None, assignment: PartitionAssignment | None = None
) -> list[dict[str, Any]]:
    """One record per logical version (dates and counts only; never values)."""
    rows = []
    for v in range(plan.V):
        o = int(plan.prediction_origin[v])
        history = int(plan.input_valid[v].sum())
        valid_t = plan.target_rows[v][plan.target_valid[v]]
        record: dict[str, Any] = {
            "version_id": v,
            "prediction_origin_row": o,
            "prediction_origin_date": _date(plan, o),
            "cutoff_date": _date(plan, o - 1),
            "context_first_date": _date(plan, int(plan.input_rows[v, 0])) if history else "",
            "context_last_date": _date(plan, int(plan.input_rows[v, history - 1])) if history else "",
            "context_valid_slots": history,
            "context_visible_slots": int(plan.input_visible[v].sum()),
            "context_padding_slots": int((~plan.input_valid[v]).sum()),
            "target_first_date": _date(plan, o),
            "target_last_date": _date(plan, o + plan.P - 1),
            "target_valid_slots": int(plan.target_valid[v].sum()),
            "target_padding_slots": int((~plan.target_valid[v]).sum()),
            "target_last_valid_date": _date(plan, int(valid_t[-1])) if valid_t.size else "",
        }
        if stats is not None:
            record.update(
                visible_observed_cells=int(stats.visible_observed[v]),
                empty_history=bool(stats.empty_history[v]),
                observed_target_cells=int(stats.target_observed[v]),
            )
        if assignment is not None:
            record["partition"] = assignment.block_label(v)
            if stats is not None:
                eligible = int(assignment.block[v]) >= 0 and bool(stats.history_eligible[v])
                record["eligible"] = eligible
                record["eligible_target_cells"] = int(stats.target_observed[v]) if eligible else 0
        rows.append(record)
    return rows


def plan_summary(
    plan: VersionPlan, stats: VersionStatistics | None = None, assignment: PartitionAssignment | None = None
) -> dict[str, Any]:
    """Inspection report of a plan: derived V, cutoffs, date ranges and counts (no values)."""
    has = plan.V > 0
    visible = plan.input_visible.sum(axis=1)
    summary: dict[str, Any] = {
        "version_policy": schedule_metadata(plan.T, plan.P),
        "D_days": plan.D,
        "T_context_slots": plan.T,
        "P_prediction_slots": plan.P,
        "V_derived": plan.V,
        "first_prediction_origin_date": plan.origin_date(0).isoformat() if has else None,
        "last_prediction_origin_date": plan.origin_date(plan.V - 1).isoformat() if has else None,
        "first_cutoff_date": plan.cutoff_date(0).isoformat() if has else None,
        "last_cutoff_date": plan.cutoff_date(plan.V - 1).isoformat() if has else None,
        "versions_with_context_padding": int((~plan.input_valid).any(axis=1).sum()),
        "versions_with_boundary_padded_targets": int((~plan.target_valid).any(axis=1).sum()),
        "visible_slots_per_version": {
            "min": int(visible.min()) if has else None,
            "max": int(visible.max()) if has else None,
        },
        "plan_fingerprint": plan.fingerprint(),
    }
    if stats is not None:
        summary["empty_history_versions"] = int(stats.empty_history.sum())
        summary["observed_target_cells_all_versions"] = int(stats.target_observed.sum())
    if assignment is not None:
        parts: dict[str, Any] = {}
        for name in assignment.names:
            inside = assignment.versions_in(name)
            entry: dict[str, Any] = {"versions": int(inside.sum())}
            if stats is not None:
                eligible = inside & stats.history_eligible
                entry.update(
                    eligible_versions=int(eligible.sum()),
                    empty_history_versions=int((inside & stats.empty_history).sum()),
                    eligible_observed_targets=int(stats.target_observed[eligible].sum()),
                    eligible_versions_with_targets=int((eligible & (stats.target_observed > 0)).sum()),
                )
            ids = np.nonzero(inside)[0]
            entry["first_prediction_origin_date"] = plan.origin_date(int(ids[0])).isoformat() if ids.size else None
            entry["last_prediction_origin_date"] = plan.origin_date(int(ids[-1])).isoformat() if ids.size else None
            parts[name] = entry
        summary["partitions"] = parts
        summary["versions_crossing_partition_boundary"] = int((assignment.block == _BLOCK_CROSSING).sum())
        summary["versions_outside_all_partitions"] = int((assignment.block == _BLOCK_OUTSIDE).sum())
    return summary
