"""EXPLICITLY SYNTHETIC ``patternmash.dataset.v1`` fixtures.

Values are generated sinusoids with noise. They exist only to exercise the
reader, windowing, training and extraction wiring in the network's own test
area, and carry no biomedical meaning. Real canonical datasets are produced by
Session A; this module never touches them.

Generations are published with the shared protocol: payloads are written into a
staging directory, the manifest is written last, the staged generation is
validated, and the directory is atomically renamed into place.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import os
import shutil
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import (
    FEATURE_COLUMNS,
    MANIFEST_NAME,
    PROVENANCE_COLUMNS,
    SCHEMA_VERSION,
    load_dataset,
    sha256_file,
)

__all__ = ["SyntheticPayload", "SyntheticSpec", "synthetic_payload", "write_generation", "write_synthetic_dataset"]

_UNITS = ("mg/dL", "10^9/L", "U/L", "%", "ng/mL")


@dataclass(frozen=True)
class SyntheticSpec:
    days: int = 120
    signals: int = 3
    start_date: dt.date = dt.date(2024, 1, 1)
    observe_probability: float = 0.7
    empty_day_indices: tuple[int, ...] = ()
    seed: int = 0
    genuine_zero: bool = True
    duplicate_provenance: bool = True

    def __post_init__(self) -> None:
        for name in ("days", "signals"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"SyntheticSpec.{name} must be a positive int, got {value!r}")
        if not 0.0 < float(self.observe_probability) <= 1.0:
            raise ValueError("SyntheticSpec.observe_probability must lie in (0, 1]")
        if any(not 0 <= i < self.days for i in self.empty_day_indices):
            raise ValueError("SyntheticSpec.empty_day_indices must index existing days")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SyntheticSpec:
        allowed = {
            "days",
            "signals",
            "start_date",
            "observe_probability",
            "empty_day_indices",
            "seed",
            "genuine_zero",
            "duplicate_provenance",
        }
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(f"synthetic_data: unknown field(s) {unknown}")
        kwargs = dict(data)
        if "start_date" in kwargs:
            kwargs["start_date"] = dt.date.fromisoformat(kwargs["start_date"])
        if "empty_day_indices" in kwargs:
            kwargs["empty_day_indices"] = tuple(kwargs["empty_day_indices"])
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "days": self.days,
            "signals": self.signals,
            "start_date": self.start_date.isoformat(),
            "observe_probability": self.observe_probability,
            "empty_day_indices": list(self.empty_day_indices),
            "seed": self.seed,
            "genuine_zero": self.genuine_zero,
            "duplicate_provenance": self.duplicate_provenance,
        }


@dataclass(frozen=True)
class SyntheticPayload:
    observations: np.ndarray
    mask: np.ndarray
    dates: tuple[dt.date, ...]
    features: list[dict[str, Any]]
    provenance: list[dict[str, Any]]


def synthetic_payload(spec: SyntheticSpec) -> SyntheticPayload:
    rng = np.random.default_rng(spec.seed)
    days, signals = spec.days, spec.signals
    t = np.arange(days, dtype=np.float64)[:, None]
    idx = np.arange(signals, dtype=np.float64)[None, :]
    periods = 5.0 + (np.arange(signals) % 5)[None, :]
    phases = rng.uniform(0.0, 2.0 * math.pi, size=(1, signals))
    offsets = 4.0 + 1.5 * (idx % 4)
    amplitudes = 1.0 + 0.5 * (idx % 3)
    full = offsets + amplitudes * np.sin(2.0 * math.pi * t / periods + phases)
    full = full + 0.05 * rng.standard_normal((days, signals))

    mask = rng.random((days, signals)) < spec.observe_probability
    if spec.empty_day_indices:
        mask[list(spec.empty_day_indices), :] = False
    if spec.genuine_zero and mask.any():
        observed = np.argwhere(mask)
        r, c = observed[len(observed) // 2]
        full[r, c] = 0.0  # a genuine observed zero (mask stays True)
    observations = np.where(mask, full, 0.0).astype(np.float64)

    dates = tuple(spec.start_date + dt.timedelta(days=i) for i in range(days))
    # Identifiers deliberately run in descending order so that any accidental
    # sorting by a reader would be visible.
    features = [
        {
            "column_index": s,
            "feature_id": f"SYN-{signals - s:03d}-{_UNITS[s % len(_UNITS)]}",
            "group_id": "SYN",
            "variable_name": f"synthetic_signal_{s}",
            "unit": _UNITS[s % len(_UNITS)],
            "assay_id": "synthetic-generator",
            "assay_version": "1",
        }
        for s in range(signals)
    ]
    provenance = [
        {
            "row_index": int(r),
            "column_index": int(c),
            "source_file": "synthetic://patternmash_network.synthetic",
            "source_locator": f"row={int(r)};column={int(c)}",
            "original_timestamp": dates[int(r)].isoformat(),
            "timestamp_precision": "day",
        }
        for r, c in np.argwhere(mask)
    ]
    if spec.duplicate_provenance and provenance:
        provenance.insert(1, dict(provenance[0]))  # consolidated exact duplicate -> two records, one cell
    return SyntheticPayload(observations, mask, dates, features, provenance)


def _write_csv(path: Path, required: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    extra: list[str] = []
    for row in rows:
        for key in row:
            if key not in required and key not in extra:
                extra.append(key)
    header = list(required) + extra
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        writer.writerow(["" if row.get(column) is None else row.get(column) for column in header])
    path.write_bytes(buffer.getvalue().encode("utf-8"))


def write_generation(
    destination: str | Path,
    *,
    observations: np.ndarray,
    mask: np.ndarray,
    dates: Sequence[dt.date],
    features: Sequence[Mapping[str, Any]],
    provenance: Sequence[Mapping[str, Any]],
    extra_manifest: Mapping[str, Any] | None = None,
    validate: bool = True,
) -> Path:
    """Publish a generation: stage payloads, write manifest last, validate, rename."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"{destination} already exists; published generations are never rewritten")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / f".{destination.name}.staging-{uuid.uuid4().hex}"
    staging.mkdir()
    try:
        np.save(staging / "observations.npy", np.asarray(observations), allow_pickle=False)
        np.save(staging / "mask.npy", np.asarray(mask), allow_pickle=False)
        _write_csv(
            staging / "timestamps.csv",
            ("row_index", "date"),
            [{"row_index": i, "date": d.isoformat()} for i, d in enumerate(dates)],
        )
        _write_csv(staging / "features.csv", FEATURE_COLUMNS, features)
        _write_csv(staging / "provenance.csv", PROVENANCE_COLUMNS, provenance)
        payloads = ("observations.npy", "mask.npy", "timestamps.csv", "features.csv", "provenance.csv")
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "axes": ["calendar_day", "signal"],
            "shape": [int(np.asarray(observations).shape[0]), int(np.asarray(observations).shape[1])],
            "observations_dtype": "float64",
            "mask_dtype": "bool",
            "time_step": "calendar_day",
            "normalization": "none",
            "sha256": {name: sha256_file(staging / name) for name in payloads},
        }
        if extra_manifest:
            manifest.update(extra_manifest)
        # The manifest is written last: its presence marks a complete generation.
        (staging / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if validate:
            load_dataset(staging, allow_staging_name=True)
        if destination.exists():
            raise FileExistsError(f"{destination} appeared while staging; refusing to replace it")
        os.rename(staging, destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination


def write_synthetic_dataset(destination: str | Path, spec: SyntheticSpec | None = None) -> Path:
    spec = spec or SyntheticSpec()
    payload = synthetic_payload(spec)
    return write_generation(
        destination,
        observations=payload.observations,
        mask=payload.mask,
        dates=payload.dates,
        features=payload.features,
        provenance=payload.provenance,
        extra_manifest={
            "producer": "patternmash_network.synthetic (EXPLICITLY SYNTHETIC test fixture)",
            "synthetic_spec": spec.to_dict(),
        },
    )
