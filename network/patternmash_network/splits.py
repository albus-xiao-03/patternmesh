"""Chronological partitions by *target* date (train < validation < test).

Partitions are inclusive calendar ranges of prediction-target dates. The version
planner (:mod:`patternmash_network.versions`) assigns each logical version to a
partition only when every valid target date of its prediction interval lies in
that partition; target blocks crossing a boundary are excluded from every
partition (accepted policy carried over from the Session B specification).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["PARTITIONS", "DateRange", "SplitSpec"]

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
