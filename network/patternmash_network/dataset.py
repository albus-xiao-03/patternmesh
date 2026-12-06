"""Read-only consumer of the shared ``patternmash.dataset.v1`` contract.

The reader validates the manifest and every payload — including SHA-256 hashes
— before anything is used. Each payload is hashed and parsed from the *same*
in-memory bytes, so the validated content is exactly the hashed content.

The reader never infers tensor orientation from sizes, never reorders signals
or days, never normalises and never writes to the dataset directory. Session A
owns production of this format.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "FEATURE_COLUMNS",
    "MANIFEST_NAME",
    "PAYLOAD_FILES",
    "PROVENANCE_COLUMNS",
    "SCHEMA_VERSION",
    "TIMESTAMP_COLUMNS",
    "DatasetContractError",
    "FeatureRecord",
    "PreparedDataset",
    "ProvenanceSummary",
    "feature_schema_sha256",
    "load_dataset",
    "sha256_bytes",
    "sha256_file",
]

SCHEMA_VERSION = "patternmash.dataset.v1"
MANIFEST_NAME = "manifest.json"
PAYLOAD_FILES = ("observations.npy", "mask.npy", "timestamps.csv", "features.csv", "provenance.csv")
TIMESTAMP_COLUMNS = ("row_index", "date")
FEATURE_COLUMNS = ("column_index", "feature_id", "group_id", "variable_name", "unit", "assay_id", "assay_version")
PROVENANCE_COLUMNS = (
    "row_index",
    "column_index",
    "source_file",
    "source_locator",
    "original_timestamp",
    "timestamp_precision",
)
MANIFEST_REQUIRED = (
    "schema_version",
    "axes",
    "shape",
    "observations_dtype",
    "mask_dtype",
    "time_step",
    "normalization",
    "sha256",
)
FEATURE_SCHEMA_FORMAT = "patternmash_network.feature_schema.v1"

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_INDEX = re.compile(r"^[0-9]+$")
_DATE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")


class DatasetContractError(ValueError):
    """The directory does not satisfy ``patternmash.dataset.v1``."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ----------------------------------------------------------------------------- records
@dataclass(frozen=True)
class FeatureRecord:
    column_index: int
    feature_id: str
    group_id: str
    variable_name: str
    unit: str
    assay_id: str
    assay_version: str

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in FEATURE_COLUMNS}


@dataclass(frozen=True)
class ProvenanceSummary:
    n_records: int
    n_observed_cells: int
    n_cells_with_records: int
    n_duplicate_records: int
    n_records_for_unobserved_cells: int
    n_records_blank_source_file: int


def feature_schema_sha256(columns: Sequence[dict[str, Any]]) -> str:
    """Hash of the ordered contract-level feature metadata (extra CSV columns excluded)."""
    payload = {"format": FEATURE_SCHEMA_FORMAT, "columns": [dict(c) for c in columns]}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256_bytes(text.encode("utf-8"))


@dataclass(frozen=True, eq=False)
class PreparedDataset:
    """A validated, read-only canonical dataset generation."""

    root: Path
    manifest: dict[str, Any]
    manifest_sha256: str
    observations: np.ndarray  # float64 [D, S], read-only
    mask: np.ndarray  # bool [D, S], read-only
    dates: tuple[dt.date, ...]
    features: tuple[FeatureRecord, ...]
    provenance: ProvenanceSummary
    feature_schema_sha256: str
    warnings: tuple[str, ...]
    unverified_manifest_hash_entries: tuple[str, ...]

    @property
    def D(self) -> int:  # noqa: N802 - contract symbol
        return int(self.observations.shape[0])

    @property
    def S(self) -> int:  # noqa: N802
        return int(self.observations.shape[1])

    @property
    def feature_ids(self) -> tuple[str, ...]:
        return tuple(record.feature_id for record in self.features)

    def feature_schema(self) -> dict[str, Any]:
        return {
            "format": FEATURE_SCHEMA_FORMAT,
            "feature_ids": list(self.feature_ids),
            "columns": [record.to_dict() for record in self.features],
            "sha256": self.feature_schema_sha256,
        }

    def date_of(self, index: int) -> dt.date:
        """Calendar date of a day index; indices past the end extrapolate by whole days."""
        if index < 0:
            raise ValueError(f"negative day index {index}")
        if index < self.D:
            return self.dates[index]
        return self.dates[-1] + dt.timedelta(days=index - self.D + 1)

    def identity(self) -> dict[str, Any]:
        """Dataset fingerprint recorded in checkpoints and reports."""
        return {
            "schema_version": self.manifest["schema_version"],
            "manifest_sha256": self.manifest_sha256,
            "payload_sha256": {name: self.manifest["sha256"][name] for name in PAYLOAD_FILES},
            "shape": [self.D, self.S],
            "first_date": self.dates[0].isoformat(),
            "last_date": self.dates[-1].isoformat(),
            "normalization": self.manifest["normalization"],
            "path": str(self.root),
        }

    def summary(self) -> dict[str, Any]:
        per_signal = self.mask.sum(axis=0)
        per_day = self.mask.sum(axis=1)
        observed = int(self.mask.sum())
        return {
            "path": str(self.root),
            "schema_version": self.manifest["schema_version"],
            "manifest_sha256": self.manifest_sha256,
            "D_days": self.D,
            "S_signals": self.S,
            "first_date": self.dates[0].isoformat(),
            "last_date": self.dates[-1].isoformat(),
            "observed_cells": observed,
            "observed_fraction": observed / float(self.D * self.S),
            "observed_zero_values": int(((self.observations == 0) & self.mask).sum()),
            "days_without_observations": int((per_day == 0).sum()),
            "signals_without_observations": int((per_signal == 0).sum()),
            "observations_per_signal": {
                "min": int(per_signal.min()),
                "median": float(np.median(per_signal)),
                "max": int(per_signal.max()),
            },
            "feature_schema_sha256": self.feature_schema_sha256,
            "provenance": self.provenance.__dict__,
            "normalization": self.manifest["normalization"],
            "warnings": list(self.warnings),
        }


# ----------------------------------------------------------------------------- parsing
def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise DatasetContractError(f"manifest.json repeats the key {key!r}")
        out[key] = value
    return out


def _reject_constant(name: str) -> Any:
    raise DatasetContractError(f"manifest.json contains the non-standard JSON constant {name}")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_manifest(raw: bytes) -> dict[str, Any]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DatasetContractError(f"manifest.json is not UTF-8: {exc}") from None
    try:
        manifest = json.loads(text, object_pairs_hook=_no_duplicate_keys, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise DatasetContractError(f"manifest.json is not valid JSON: {exc}") from None
    if not isinstance(manifest, dict):
        raise DatasetContractError("manifest.json must contain a JSON object")
    missing = [key for key in MANIFEST_REQUIRED if key not in manifest]
    if missing:
        raise DatasetContractError(f"manifest.json is missing required field(s) {missing}")
    expected_constants = {
        "schema_version": SCHEMA_VERSION,
        "axes": ["calendar_day", "signal"],
        "observations_dtype": "float64",
        "mask_dtype": "bool",
        "time_step": "calendar_day",
        "normalization": "none",
    }
    for key, expected in expected_constants.items():
        if manifest[key] != expected:
            raise DatasetContractError(f"manifest.json {key} must be {expected!r}, got {manifest[key]!r}")
    shape = manifest["shape"]
    if not (isinstance(shape, list) and len(shape) == 2 and all(_is_int(v) and v > 0 for v in shape)):
        raise DatasetContractError(f"manifest.json shape must be [D, S] with positive integers, got {shape!r}")
    hashes = manifest["sha256"]
    if not isinstance(hashes, dict):
        raise DatasetContractError("manifest.json sha256 must be a mapping from payload filename to hash")
    if MANIFEST_NAME in hashes:
        raise DatasetContractError("manifest.json must not hash itself")
    for name in PAYLOAD_FILES:
        value = hashes.get(name)
        if value is None:
            raise DatasetContractError(f"manifest.json sha256 lacks an entry for {name}")
        if not isinstance(value, str) or not _HEX64.match(value):
            raise DatasetContractError(
                f"manifest.json sha256[{name!r}] must be 64 lowercase hexadecimal characters, got {value!r}"
            )
    return manifest


def _read_csv(name: str, raw: bytes, required: Sequence[str]) -> tuple[dict[str, int], list[tuple[int, list[str]]]]:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DatasetContractError(f"{name} is not UTF-8: {exc}") from None
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = next(reader)
    except StopIteration:
        raise DatasetContractError(f"{name} is empty (no header row)") from None
    except csv.Error as exc:
        raise DatasetContractError(f"{name}: malformed CSV header: {exc}") from None
    duplicates = sorted({column for column in header if header.count(column) > 1})
    if duplicates:
        raise DatasetContractError(f"{name} repeats header column(s) {duplicates}")
    missing = [column for column in required if column not in header]
    if missing:
        raise DatasetContractError(f"{name} lacks required column(s) {missing}; found {header}")
    rows: list[tuple[int, list[str]]] = []
    try:
        for row in reader:
            if len(row) != len(header):
                raise DatasetContractError(
                    f"{name} line {reader.line_num}: expected {len(header)} fields, found {len(row)}"
                )
            rows.append((reader.line_num, row))
    except csv.Error as exc:
        raise DatasetContractError(f"{name}: malformed CSV near line {reader.line_num}: {exc}") from None
    return {column: header.index(column) for column in header}, rows


def _parse_index(value: str, *, where: str, column: str) -> int:
    if not _INDEX.match(value):
        raise DatasetContractError(f"{where}: {column} must be a non-negative integer, got {value!r}")
    return int(value)


def _parse_timestamps(raw: bytes, n_days: int) -> tuple[dt.date, ...]:
    index, rows = _read_csv("timestamps.csv", raw, TIMESTAMP_COLUMNS)
    if len(rows) != n_days:
        raise DatasetContractError(f"timestamps.csv has {len(rows)} rows, manifest shape says D={n_days}")
    dates: list[dt.date] = []
    for position, (line, row) in enumerate(rows):
        where = f"timestamps.csv line {line}"
        row_index = _parse_index(row[index["row_index"]], where=where, column="row_index")
        if row_index != position:
            raise DatasetContractError(
                f"{where}: row_index {row_index} at position {position}; rows must be in array order 0..D-1"
            )
        text = row[index["date"]]
        if not _DATE.match(text):
            raise DatasetContractError(f"{where}: date must be YYYY-MM-DD, got {text!r}")
        try:
            day = dt.date.fromisoformat(text)
        except ValueError:
            raise DatasetContractError(f"{where}: invalid calendar date {text!r}") from None
        if dates and day != dates[-1] + dt.timedelta(days=1):
            raise DatasetContractError(
                f"{where}: dates must be ascending consecutive calendar days; {day} follows {dates[-1]}"
            )
        dates.append(day)
    return tuple(dates)


def _parse_features(raw: bytes, n_signals: int) -> tuple[FeatureRecord, ...]:
    index, rows = _read_csv("features.csv", raw, FEATURE_COLUMNS)
    if len(rows) != n_signals:
        raise DatasetContractError(f"features.csv has {len(rows)} rows, manifest shape says S={n_signals}")
    records: list[FeatureRecord] = []
    seen: dict[str, int] = {}
    for position, (line, row) in enumerate(rows):
        where = f"features.csv line {line}"
        column_index = _parse_index(row[index["column_index"]], where=where, column="column_index")
        if column_index != position:
            raise DatasetContractError(
                f"{where}: column_index {column_index} at position {position}; rows must be in array order "
                "0..S-1 (the reader never reorders signals)"
            )
        feature_id = row[index["feature_id"]]
        if not feature_id.strip():
            raise DatasetContractError(f"{where}: feature_id must be non-empty")
        if feature_id in seen:
            raise DatasetContractError(
                f"{where}: feature_id {feature_id!r} duplicates column {seen[feature_id]}; identifiers must be unique"
            )
        seen[feature_id] = column_index
        records.append(
            FeatureRecord(
                column_index=column_index,
                feature_id=feature_id,
                group_id=row[index["group_id"]],
                variable_name=row[index["variable_name"]],
                unit=row[index["unit"]],
                assay_id=row[index["assay_id"]],
                assay_version=row[index["assay_version"]],
            )
        )
    return tuple(records)


def _parse_provenance(raw: bytes, mask: np.ndarray) -> ProvenanceSummary:
    n_days, n_signals = mask.shape
    index, rows = _read_csv("provenance.csv", raw, PROVENANCE_COLUMNS)
    covered = np.zeros(mask.shape, dtype=bool)
    unobserved = 0
    blank_source = 0
    for line, row in rows:
        where = f"provenance.csv line {line}"
        r = _parse_index(row[index["row_index"]], where=where, column="row_index")
        c = _parse_index(row[index["column_index"]], where=where, column="column_index")
        if r >= n_days or c >= n_signals:
            raise DatasetContractError(f"{where}: cell ({r}, {c}) lies outside the [D={n_days}, S={n_signals}] array")
        covered[r, c] = True
        if not mask[r, c]:
            unobserved += 1
        if not row[index["source_file"]].strip():
            blank_source += 1
    missing = mask & ~covered
    if missing.any():
        examples = [tuple(int(v) for v in cell) for cell in np.argwhere(missing)[:5]]
        raise DatasetContractError(
            f"{int(missing.sum())} observed cell(s) have no provenance record; examples (row, column): {examples}"
        )
    n_cells = int(covered.sum())
    return ProvenanceSummary(
        n_records=len(rows),
        n_observed_cells=int(mask.sum()),
        n_cells_with_records=n_cells,
        n_duplicate_records=len(rows) - n_cells,
        n_records_for_unobserved_cells=unobserved,
        n_records_blank_source_file=blank_source,
    )


def _load_npy(name: str, raw: bytes) -> np.ndarray:
    try:
        array = np.load(io.BytesIO(raw), allow_pickle=False)
    except ValueError as exc:
        raise DatasetContractError(f"{name} cannot be loaded with allow_pickle=False: {exc}") from None
    except Exception as exc:  # malformed header, truncated data, ...
        raise DatasetContractError(f"{name} is not a valid .npy file: {exc}") from None
    if not isinstance(array, np.ndarray):
        raise DatasetContractError(f"{name} must contain a single NumPy array")
    return array


def _check_shape(name: str, array: np.ndarray, n_days: int, n_signals: int) -> None:
    if array.ndim != 2 or array.shape != (n_days, n_signals):
        hint = ""
        if array.ndim == 2 and array.shape == (n_signals, n_days) and n_days != n_signals:
            hint = " (it looks transposed; the reader never infers orientation from sizes)"
        raise DatasetContractError(
            f"{name} has shape {array.shape}; manifest axes [calendar_day, signal] require ({n_days}, {n_signals}){hint}"
        )


def _looks_like_staging(path: Path) -> bool:
    name = path.name.lower()
    return name.startswith(".") or "staging" in name or name.endswith((".tmp", ".partial", ".incomplete"))


def load_dataset(path: str | Path, *, allow_staging_name: bool = False) -> PreparedDataset:
    """Validate and load a published ``patternmash.dataset.v1`` generation (read-only)."""
    root = Path(path).expanduser()
    if not root.is_dir():
        raise DatasetContractError(f"{root} is not a directory")
    if not allow_staging_name and _looks_like_staging(root.resolve()):
        raise DatasetContractError(
            f"{root} looks like a staging/temporary directory; the network reads only published generations"
        )
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise DatasetContractError(
            f"{manifest_path} is missing: not a completed patternmash.dataset.v1 generation "
            "(it may still be staging, or it predates the contract)"
        )
    raw_manifest = manifest_path.read_bytes()
    manifest = parse_manifest(raw_manifest)
    n_days, n_signals = manifest["shape"]

    payloads: dict[str, bytes] = {}
    for name in PAYLOAD_FILES:
        file_path = root / name
        if not file_path.is_file():
            raise DatasetContractError(f"required payload {name} is missing from {root}")
        raw = file_path.read_bytes()
        digest = sha256_bytes(raw)
        if digest != manifest["sha256"][name]:
            raise DatasetContractError(
                f"{name}: SHA-256 mismatch (manifest {manifest['sha256'][name]}, file {digest})"
            )
        payloads[name] = raw

    observations = _load_npy("observations.npy", payloads["observations.npy"])
    if observations.dtype.kind != "f" or observations.dtype.itemsize != 8:
        raise DatasetContractError(f"observations.npy must be float64, got {observations.dtype}")
    _check_shape("observations.npy", observations, n_days, n_signals)
    mask = _load_npy("mask.npy", payloads["mask.npy"])
    if mask.dtype.kind != "b":
        raise DatasetContractError(f"mask.npy must be bool, got {mask.dtype}")
    _check_shape("mask.npy", mask, n_days, n_signals)
    observations = np.ascontiguousarray(observations, dtype=np.float64)
    mask = np.ascontiguousarray(mask, dtype=bool)
    if not np.isfinite(observations).all():
        raise DatasetContractError(f"observations.npy contains {int((~np.isfinite(observations)).sum())} non-finite value(s)")
    if not (observations[~mask] == 0).all():
        raise DatasetContractError(
            f"observations.npy has {int((observations[~mask] != 0).sum())} non-zero value(s) where mask is False"
        )

    dates = _parse_timestamps(payloads["timestamps.csv"], n_days)
    features = _parse_features(payloads["features.csv"], n_signals)
    provenance = _parse_provenance(payloads["provenance.csv"], mask)

    if sha256_bytes(manifest_path.read_bytes()) != sha256_bytes(raw_manifest):
        raise DatasetContractError("manifest.json changed while the generation was being read")

    warnings: list[str] = []
    if provenance.n_records_for_unobserved_cells:
        warnings.append(
            f"{provenance.n_records_for_unobserved_cells} provenance record(s) reference cells with mask=False"
        )
    if provenance.n_records_blank_source_file:
        warnings.append(f"{provenance.n_records_blank_source_file} provenance record(s) have a blank source_file")
    extra = tuple(sorted(set(manifest["sha256"]) - set(PAYLOAD_FILES)))
    if extra:
        warnings.append(f"manifest hashes additional files not required by the network reader (not verified): {list(extra)}")

    observations.setflags(write=False)
    mask.setflags(write=False)
    return PreparedDataset(
        root=root,
        manifest=manifest,
        manifest_sha256=sha256_bytes(raw_manifest),
        observations=observations,
        mask=mask,
        dates=dates,
        features=features,
        provenance=provenance,
        feature_schema_sha256=feature_schema_sha256([record.to_dict() for record in features]),
        warnings=tuple(warnings),
        unverified_manifest_hash_entries=extra,
    )
