"""Historical windows, chronological target-date partitions and torch datasets.

For forecast origin ``o`` (a day index)::

    history      = X[o-T:o, :].T      # [S, T]
    history_mask = M[o-T:o, :].T
    target       = X[o:o+P, :].T      # [S, P]
    target_mask  = M[o:o+P, :].T

Every history date precedes every target date. ``P = 1`` is the next calendar
day (not the next observed record); daily gaps are kept. Only complete
histories are used. Windows are assigned to a partition only when *all* their
target dates fall inside it; target blocks crossing a boundary are excluded and
counted. Windows with no observed history or no observed target are skipped and
counted — the canonical dataset itself is never altered.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import positive_int

__all__ = [
    "PARTITIONS",
    "DateRange",
    "ForecastWindowDataset",
    "HistoryWindowDataset",
    "PartitionWindows",
    "SplitSpec",
    "WindowPlan",
    "extraction_origins",
    "plan_windows",
    "to_model_tensors",
]

PARTITIONS = ("train", "validation", "test")


def _parse_date(value: Any, where: str) -> dt.date:
    if isinstance(value, dt.date):
        return value
    if not isinstance(value, str):
        raise TypeError(f"{where} must be a YYYY-MM-DD string, got {type(value).__name__}")
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{where} must be a YYYY-MM-DD date, got {value!r}") from None


@dataclass(frozen=True)
class DateRange:
    """Inclusive range of target dates."""

    first: dt.date
    last: dt.date

    def __post_init__(self) -> None:
        if self.first > self.last:
            raise ValueError(f"date range starts after it ends: {self.first} > {self.last}")

    def contains(self, day: dt.date) -> bool:
        return self.first <= day <= self.last

    def to_dict(self) -> dict[str, str]:
        return {"first_target_date": self.first.isoformat(), "last_target_date": self.last.isoformat()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], where: str) -> DateRange:
        if not isinstance(data, Mapping):
            raise TypeError(f"{where} must be a mapping with first_target_date/last_target_date")
        keys = {"first_target_date", "last_target_date"}
        if set(data) != keys:
            raise ValueError(f"{where} must have exactly the keys {sorted(keys)}, got {sorted(data)}")
        return cls(
            _parse_date(data["first_target_date"], f"{where}.first_target_date"),
            _parse_date(data["last_target_date"], f"{where}.last_target_date"),
        )


@dataclass(frozen=True)
class SplitSpec:
    """Chronological partitions by *target* date: train < validation < test."""

    train: DateRange | None
    validation: DateRange | None
    test: DateRange | None

    def __post_init__(self) -> None:
        present = self.partitions()
        for (name_a, a), (name_b, b) in zip(present, present[1:], strict=False):
            if not a.last < b.first:
                raise ValueError(
                    f"partitions must be chronological and disjoint: {name_a} ends {a.last}, {name_b} starts {b.first}"
                )

    def partitions(self) -> list[tuple[str, DateRange]]:
        return [(name, rng) for name in PARTITIONS if (rng := getattr(self, name)) is not None]

    def to_dict(self) -> dict[str, Any]:
        return {name: (None if getattr(self, name) is None else getattr(self, name).to_dict()) for name in PARTITIONS}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SplitSpec:
        if not isinstance(data, Mapping):
            raise TypeError("splits must be a mapping")
        if set(data) != set(PARTITIONS):
            raise ValueError(
                f"splits must list exactly {list(PARTITIONS)} (use null for an absent partition), got {sorted(data)}"
            )
        return cls(
            **{
                name: None if data[name] is None else DateRange.from_dict(data[name], f"splits.{name}")
                for name in PARTITIONS
            }
        )


@dataclass
class PartitionWindows:
    name: str
    date_range: DateRange
    origins: list[int] = field(default_factory=list)  # usable forecast origins
    in_partition: int = 0
    no_observed_history: int = 0
    no_observed_target: int = 0
    observed_target_elements: int = 0
    observed_history_elements: int = 0
    first_origin_date: str | None = None
    last_origin_date: str | None = None

    @property
    def usable(self) -> int:
        return len(self.origins)

    def report(self) -> dict[str, Any]:
        return {
            "target_date_range": self.date_range.to_dict(),
            "windows_with_targets_in_partition": self.in_partition,
            "skipped_no_observed_history": self.no_observed_history,
            "skipped_no_observed_target": self.no_observed_target,
            "usable_windows": self.usable,
            "observed_target_elements": self.observed_target_elements,
            "observed_history_elements": self.observed_history_elements,
            "first_usable_origin_date": self.first_origin_date,
            "last_usable_origin_date": self.last_origin_date,
        }


@dataclass
class WindowPlan:
    history: int
    horizon: int
    stride: int
    candidate_windows: int
    crossing_partition_boundary: int
    outside_all_partitions: int
    partitions: dict[str, PartitionWindows]

    def report(self) -> dict[str, Any]:
        return {
            "history_T": self.history,
            "horizon_P": self.horizon,
            "stride": self.stride,
            "complete_candidate_windows": self.candidate_windows,
            "excluded_crossing_partition_boundary": self.crossing_partition_boundary,
            "outside_all_partitions": self.outside_all_partitions,
            "partitions": {name: part.report() for name, part in self.partitions.items()},
        }


def plan_windows(
    mask: np.ndarray,
    dates: Sequence[dt.date],
    *,
    history: int,
    horizon: int,
    stride: int,
    ranges: Sequence[tuple[str, DateRange]],
) -> WindowPlan:
    """Assign complete windows to target-date partitions and count skips."""
    history = positive_int("history (T)", history)
    horizon = positive_int("horizon (P)", horizon)
    stride = positive_int("stride", stride)
    mask = np.asarray(mask, dtype=bool)
    n_days = mask.shape[0]
    if len(dates) != n_days:
        raise ValueError("dates and mask disagree on the number of days")
    names = [name for name, _ in ranges]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate partition names {names}")
    parts = {name: PartitionWindows(name, rng) for name, rng in ranges}
    candidates = crossing = outside = 0
    for origin in range(history, n_days - horizon + 1, stride):
        candidates += 1
        first, last = dates[origin], dates[origin + horizon - 1]
        assigned: PartitionWindows | None = None
        overlaps = False
        for name, rng in ranges:
            if rng.first <= first and last <= rng.last:
                assigned = parts[name]
                break
            if first <= rng.last and last >= rng.first:
                overlaps = True
        if assigned is None:
            if overlaps:
                crossing += 1
            else:
                outside += 1
            continue
        assigned.in_partition += 1
        hist = mask[origin - history : origin]
        target = mask[origin : origin + horizon]
        if not hist.any():
            assigned.no_observed_history += 1
            continue
        if not target.any():
            assigned.no_observed_target += 1
            continue
        assigned.origins.append(origin)
        assigned.observed_target_elements += int(target.sum())
        assigned.observed_history_elements += int(hist.sum())
    for part in parts.values():
        if part.origins:
            part.first_origin_date = dates[part.origins[0]].isoformat()
            part.last_origin_date = dates[part.origins[-1]].isoformat()
    return WindowPlan(history, horizon, stride, candidates, crossing, outside, parts)


def extraction_origins(
    n_days: int,
    dates: Sequence[dt.date],
    *,
    history: int,
    stride: int,
    first_origin_date: dt.date | None = None,
    last_origin_date: dt.date | None = None,
) -> list[int]:
    """History-only origins ``o`` in ``[T, D]`` (``o = D`` uses the final T days; no targets needed)."""
    history = positive_int("history (T)", history)
    stride = positive_int("stride", stride)
    origins = []
    for origin in range(history, n_days + 1, stride):
        origin_date = dates[origin] if origin < n_days else dates[-1] + dt.timedelta(days=origin - n_days + 1)
        if first_origin_date is not None and origin_date < first_origin_date:
            continue
        if last_origin_date is not None and origin_date > last_origin_date:
            continue
        origins.append(origin)
    return origins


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


class ForecastWindowDataset(Dataset):
    """Items ``x, x_mask: [1,S,T]`` and ``y, y_mask: [1,S,P]`` (V = 1 version axis)."""

    def __init__(
        self,
        values: torch.Tensor,
        mask: torch.Tensor,
        origins: Sequence[int],
        *,
        history: int,
        horizon: int,
    ) -> None:
        if values.ndim != 2 or values.shape != mask.shape:
            raise ValueError("values and mask must both be [D, S]")
        if mask.dtype != torch.bool:
            raise TypeError("mask must be bool")
        self.values, self.mask = values, mask
        self.history = positive_int("history (T)", history)
        self.horizon = positive_int("horizon (P)", horizon)
        n_days = values.shape[0]
        self.origins = [int(o) for o in origins]
        for origin in self.origins:
            if not self.history <= origin <= n_days - self.horizon:
                raise ValueError(f"origin {origin} does not have a complete history and target block")

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, i: int) -> dict[str, Any]:
        o, t, p = self.origins[i], self.history, self.horizon
        return {
            "x": self.values[o - t : o].transpose(0, 1).unsqueeze(0),
            "x_mask": self.mask[o - t : o].transpose(0, 1).unsqueeze(0),
            "y": self.values[o : o + p].transpose(0, 1).unsqueeze(0),
            "y_mask": self.mask[o : o + p].transpose(0, 1).unsqueeze(0),
            "origin": o,
        }


class HistoryWindowDataset(Dataset):
    """History-only items for feature extraction: ``x, x_mask: [1,S,T]``."""

    def __init__(self, values: torch.Tensor, mask: torch.Tensor, origins: Sequence[int], *, history: int) -> None:
        if values.ndim != 2 or values.shape != mask.shape:
            raise ValueError("values and mask must both be [D, S]")
        self.values, self.mask = values, mask
        self.history = positive_int("history (T)", history)
        self.origins = [int(o) for o in origins]
        for origin in self.origins:
            if not self.history <= origin <= values.shape[0]:
                raise ValueError(f"origin {origin} does not have a complete history")

    def __len__(self) -> int:
        return len(self.origins)

    def __getitem__(self, i: int) -> dict[str, Any]:
        o, t = self.origins[i], self.history
        return {
            "x": self.values[o - t : o].transpose(0, 1).unsqueeze(0),
            "x_mask": self.mask[o - t : o].transpose(0, 1).unsqueeze(0),
            "origin": o,
        }
