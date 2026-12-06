#!/usr/bin/env python3
"""PatternMash — data preparation (structure only, no modelling): canonical dataset patternmash.dataset.v1.

Publishes the selected temporal groups of the case dataset as one immutable dataset generation:

    observations.npy   X  float64 [D, S]  raw numerical value; 0 where no usable value was observed
    mask.npy           M  bool    [D, S]  True only where X holds an observed, usable numerical value
    timestamps.csv     row_index, date (+ audit columns); D consecutive calendar days in array order
    features.csv       column_index, feature_id, group_id, variable_name, unit, assay_id, assay_version (+ ...)
    provenance.csv     row_index, column_index, source_file, source_locator, original_timestamp,
                       timestamp_precision (+ ...); every source record behind every M = True cell
    manifest.json      schema, axes, shape, dtypes, time step, normalization "none", SHA-256 of the five files

plus audit sidecars: preprocessing report, availability heatmaps, collisions, quarantined / non-numeric /
undated observations, record reconciliation, identity review items, reference metadata and coverage.

D is every calendar day from the earliest to the latest accepted observation, empty days included. S is
every numerical measurement identity (group, source variable, unit, assay, assay version and the other
identity fields), stable across dates. A model's history-window length is not part of the stored shape.

Included groups: B (per-scan volumes), C (lab results), D (ECG), F (ctDNA tests), F′ (ctDNA variants).
Excluded: A (MRI/PET volume arrays), E (vaccine T-cell tensors).

Usage (from any directory; the defaults are located relative to this file):
    python baseline/reorganize.py [--data-dir DATA] [--datasets-dir DIR] [--export-csv] [--no-plots]
                                  [--plot-renderer {auto,matplotlib,builtin}]
    python baseline/reorganize.py --validate GENERATION_DIR

Publication: every file is written to a staging directory inside --datasets-dir (default
<repository>/outputs/datasets) and validated against the contract; manifest.json is written last; the
directory is then renamed atomically to <datasets-dir>/dataset-v1-<content hash>. A published generation is
never rewritten: an identical rerun finds and reuses it. <datasets-dir>/LATEST names the latest generation.

Requirements: Python 3.8+ and NumPy; everything else is the standard library. matplotlib is optional:
without it the heatmaps are drawn by a built-in PNG writer (no text in the image; the report has the legend).

Guarantees:
  * The dataset is opened read-only; its input files are hashed before reading and again before
    publication, and nothing is published if any of them changed.
  * Raw values only: no normalization, unit conversion, interpolation, imputation, aggregation, smoothing,
    feature extraction, outlier removal, ordinal encoding or merging of identities.
  * Same-day repeats of one signal: identical values share one cell (every record stays in provenance);
    conflicting values are quarantined (cell masked, reported). No averaging, last-value-wins or replicate
    columns.
  * Every non-empty observation cell of the inputs ends up in exactly one place: provenance (accepted or
    consolidated), the quarantine list, the non-numeric list or the undated list.
  * Reference metadata is an audit sidecar: it never changes M, and failing to produce it never blocks
    publication.
  * Terminal output carries counts only. Outputs carry no wall-clock time: unchanged inputs give
    byte-identical generations. No network access is needed.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import re
import shutil
import struct
import sys
import uuid
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

SCRIPT_VERSION = "2.0.0"
EXIT_STRUCTURE = 2      # unsupported input structure or arguments; nothing published
EXIT_INVALID = 3        # contract validation failed; nothing published (or --validate found a problem)

# Default locations, relative to the repository that contains baseline/reorganize.py.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, "data")
DEFAULT_DATASETS_DIR = os.path.join(REPO_ROOT, "outputs", "datasets")

# --------------------------------------------------------------------------- shared dataset contract

SCHEMA_VERSION = "patternmash.dataset.v1"
PAYLOAD_FILES = ("observations.npy", "mask.npy", "timestamps.csv", "features.csv", "provenance.csv")
MANIFEST_FILE = "manifest.json"
REPORT_FILE = "preprocessing_report.md"
GENERATION_INFO_FILE = "generation.json"
GENERATION_PREFIX = "dataset-v1-"
LATEST_FILE = "LATEST"
TIMESTAMP_COLUMNS = ("row_index", "date")
FEATURE_COLUMNS = ("column_index", "feature_id", "group_id", "variable_name", "unit", "assay_id", "assay_version")
PROVENANCE_COLUMNS = ("row_index", "column_index", "source_file", "source_locator", "original_timestamp",
                      "timestamp_precision")
MANIFEST_FIXED = (("schema_version", SCHEMA_VERSION), ("axes", ["calendar_day", "signal"]),
                  ("observations_dtype", "float64"), ("mask_dtype", "bool"), ("time_step", "calendar_day"),
                  ("normalization", "none"))
REFERENCE_FILES = ("reference_metadata.csv", "reference_coverage_observations.csv",
                   "reference_coverage_features.csv", "reference_inventory.csv")

# Order in which identity fields enter a feature's canonical key.
IDENTITY_FIELDS = (
    "assay", "assay_version", "site_or_device", "variable", "unit", "loinc",
    "estimate_lead", "gene", "protein_change", "dna_change", "transcript", "alteration_type",
)
CONTRACT_IDENTITY = ("variable", "unit", "assay", "assay_version")   # -> variable_name, unit, assay_id, assay_version
EXTRA_IDENTITY = tuple(k for k in IDENTITY_FIELDS if k not in CONTRACT_IDENTITY)

R_CENSORED = "censored value (comparison qualifier, not a single number)"
R_TEXT = "non-numeric text in a numeric column"
R_NONFINITE = "non-finite number"
R_EMPTY_RESULT = "empty result value in a result record"
R_CATEGORICAL = "categorical observation column (no numerical encoding applied)"
R_NO_VALUE = "record without any observation value"
R_CONFLICT_VALUES = "different numerical values for the same signal on the same day"
R_CONFLICT_MIXED = "numerical and non-numerical values for the same signal on the same day"

# Disposition of every observation (record × observation column).
ACCEPTED = "accepted"            # the only record of its cell
CONSOLIDATED = "consolidated"    # one of several records with the identical value; they share one cell
QUARANTINED = "quarantined"      # numerical value in a cell with conflicting same-day values; cell masked
EXCLUDED = "excluded"            # dated, but not representable as a number (reason recorded)
UNDATED = "undated"              # ambiguous or unidentified observation date

# Reference metadata vocabulary.
REF_STATUSES = ("BOTH", "UPPER_ONLY", "LOWER_ONLY", "NONE", "INVALID")
REF_AVAILABLE = ("BOTH", "UPPER_ONLY", "LOWER_ONLY")
REF_KINDS = ("clinical_reference_interval", "clinical_decision_threshold", "detection_limit",
             "quantification_limit", "instrument_limit", "observed_statistical_range", "unknown")
OTHER_BOUNDARY_KINDS = ("clinical_decision_threshold", "quantification_limit", "instrument_limit",
                        "observed_statistical_range")


class StructureError(Exception):
    """An unsupported structural inconsistency in the inputs or the arguments."""


class ValidationFailed(Exception):
    """The staged dataset does not satisfy the contract; nothing is published."""

    def __init__(self, checks):
        super().__init__("contract validation failed")
        self.checks = checks


# --------------------------------------------------------------------------- group specifications


@dataclass(frozen=True)
class GroupSpec:
    code: str                       # ASCII group id, used in feature ids and as group_id
    display: str                    # display name (F′ for Fp)
    title: str
    path: str                       # relative to the dataset directory
    layout: str                     # "wide": one column per variable; "long": one result per record
    columns: tuple                  # exact expected header (order-insensitive)
    date_column: str
    key_fields: tuple = ()          # (source column, identity field): identity shared by the record's values
    required_keys: tuple = ()       # source columns that must be non-empty in every record
    long_value_column: str = ""     # "long" layout only
    numeric_columns: tuple = ()     # (column, unit) pairs, "wide" layout
    categorical_columns: tuple = ()  # observation columns holding text categories
    metadata_columns: tuple = ()    # carried into provenance, never into X
    column_extra_keys: tuple = ()   # (value column, ((source column, identity field), ...))
    sort_fields: tuple = ()         # identity fields, plus "col_index" and "variable_cf"
    allow_comment_rows: bool = False
    review_context_columns: tuple = ()  # metadata whose variation within one feature is flagged
    review_blank_fields: tuple = ()     # identity fields whose emptiness is flagged
    reference_fields: tuple = ()    # (observation column or "*", metadata column, boundary kind, unit or None)
    color: str = "#257de0"


GROUP_ORDER = ("B", "C", "D", "F", "Fp")

SPECS = {
    "B": GroupSpec(
        code="B", display="B", title="Per-scan scalar volumes",
        path="5 Imaging/MRI NIfTI (aligned, face removed)/viewer_volumes.csv",
        layout="wide",
        columns=("date", "flair_signal_ml_broad_96th", "flair_signal_ml_strict_99_5th", "cavity_ml"),
        date_column="date",
        numeric_columns=(("flair_signal_ml_broad_96th", "mL"), ("flair_signal_ml_strict_99_5th", "mL"),
                         ("cavity_ml", "mL")),
        sort_fields=("col_index",),
        color="#257de0",
    ),
    "C": GroupSpec(
        code="C", display="C", title="Laboratory results",
        path="6 Clinical/Lab-results_full_2023-11_to_2026-12.csv",
        layout="long",
        columns=("Date", "Lab", "Test", "LOINC", "Value", "Unit", "Reference_range", "Flag", "Lab_attribution"),
        date_column="Date",
        key_fields=(("Lab", "assay"), ("Test", "variable"), ("LOINC", "loinc"), ("Unit", "unit")),
        required_keys=("Lab", "Test"),
        long_value_column="Value",
        metadata_columns=("Reference_range", "Flag", "Lab_attribution"),
        sort_fields=("variable_cf", "variable", "assay", "loinc", "unit"),
        review_context_columns=("Reference_range",),
        reference_fields=(("*", "Reference_range", "clinical_reference_interval", None),),
        color="#f47230",
    ),
    "D": GroupSpec(
        code="D", display="D", title="ECG measurements",
        path="6 Clinical/ECG-results_clinical-and-Kardia_2023-12_to_2026-11.csv",
        layout="wide",
        columns=("Date", "Type", "Site_or_device", "Heart_rate_bpm", "Atrial_rate_bpm", "PR_ms", "QRS_ms", "QT_ms",
                 "QTc_on_record_ms", "Est_QTcF_ms", "Est_QTcB_ms", "Estimate_lead", "P_axis_deg", "R_axis_deg",
                 "T_axis_deg", "Rhythm_or_interpretation", "Source"),
        date_column="Date",
        key_fields=(("Type", "assay"), ("Site_or_device", "site_or_device")),
        required_keys=("Type", "Site_or_device"),
        numeric_columns=(("Heart_rate_bpm", "bpm"), ("Atrial_rate_bpm", "bpm"), ("PR_ms", "ms"), ("QRS_ms", "ms"),
                         ("QT_ms", "ms"), ("QTc_on_record_ms", "ms"), ("Est_QTcF_ms", "ms"), ("Est_QTcB_ms", "ms"),
                         ("P_axis_deg", "deg"), ("R_axis_deg", "deg"), ("T_axis_deg", "deg")),
        categorical_columns=("Rhythm_or_interpretation",),
        metadata_columns=("Estimate_lead", "Source"),
        column_extra_keys=(("Est_QTcF_ms", (("Estimate_lead", "estimate_lead"),)),
                           ("Est_QTcB_ms", (("Estimate_lead", "estimate_lead"),))),
        sort_fields=("assay", "site_or_device", "col_index", "estimate_lead"),
        allow_comment_rows=True,
        color="#00b894",
    ),
    "F": GroupSpec(
        code="F", display="F", title="ctDNA tests",
        path="1 Genomics/ctDNA/ctdna_tests_v1.0.csv",
        layout="wide",
        columns=("table_version", "collection_date", "assay", "assay_version", "test_number", "report_date",
                 "result_call", "TMS", "days_since_baseline", "tumor_fraction", "TMB_mut_per_Mb", "MSI", "ctDNA_PPM",
                 "n_informative", "n_vus", "low_sensitivity", "primary_report_available", "source_file",
                 "reported_in", "note"),
        date_column="collection_date",
        key_fields=(("assay", "assay"), ("assay_version", "assay_version")),
        required_keys=("assay",),
        numeric_columns=(("TMS", "score"), ("tumor_fraction", "%"), ("TMB_mut_per_Mb", "mut/Mb"),
                         ("ctDNA_PPM", "ppm"), ("n_informative", "count"), ("n_vus", "count")),
        categorical_columns=("result_call", "MSI"),
        metadata_columns=("table_version", "test_number", "report_date", "days_since_baseline", "low_sensitivity",
                          "primary_report_available", "source_file", "reported_in", "note"),
        sort_fields=("assay", "assay_version", "col_index"),
        review_blank_fields=("assay_version",),
        color="#f2a600",
    ),
    "Fp": GroupSpec(
        code="Fp", display="F′", title="ctDNA variants",
        path="1 Genomics/ctDNA/ctdna_variants_v1.0.csv",
        layout="wide",
        columns=("table_version", "collection_date", "assay", "gene", "protein_change", "dna_change", "transcript",
                 "alteration_type", "vaf_pct", "copy_number", "assay_stated_LOD_pct", "below_stated_LOD",
                 "lab_classification", "origin_note", "source_file"),
        date_column="collection_date",
        key_fields=(("assay", "assay"), ("gene", "gene"), ("protein_change", "protein_change"),
                    ("dna_change", "dna_change"), ("transcript", "transcript"), ("alteration_type", "alteration_type")),
        required_keys=("assay", "gene"),
        numeric_columns=(("vaf_pct", "%"), ("copy_number", "copies")),
        metadata_columns=("table_version", "assay_stated_LOD_pct", "below_stated_LOD", "lab_classification",
                          "origin_note", "source_file"),
        sort_fields=("assay", "gene", "protein_change", "dna_change", "transcript", "alteration_type", "col_index"),
        reference_fields=(("vaf_pct", "assay_stated_LOD_pct", "detection_limit", "%"),),
        color="#ee7fac",
    ),
}

# Why an observation has no reference information (sources inspected by the reference investigation).
NO_REFERENCE_REASON = {
    "B": "no reference interval in source; '96th'/'99.5th' in the column names are segmentation intensity "
         "percentiles (method parameters), not boundaries of the volume",
    "C": "Reference_range is empty in the source record",
    "D": "no reference interval in source (the ECG table has no reference columns)",
    "F": "no reference interval in source; assay reportable ranges and thresholds appear only in the report "
         "documents, not per record",
    "Fp": "no reference interval or limit field for this variable in the source table",
}


def _check_specs() -> None:
    """Every header column has exactly one role (none ignored silently); reference fields are metadata."""
    for spec in SPECS.values():
        roles = [spec.date_column, *(c for c, _ in spec.key_fields), *(c for c, _ in spec.numeric_columns),
                 *spec.categorical_columns, *spec.metadata_columns]
        if spec.long_value_column:
            roles.append(spec.long_value_column)
        if len(roles) != len(set(roles)) or set(roles) != set(spec.columns):
            raise AssertionError(f"group spec {spec.code}: every column must have exactly one role")
        applies = [a for a, *_ in spec.reference_fields]
        if len(applies) != len(set(applies)) or ("*" in applies and len(applies) > 1):
            raise AssertionError(f"group spec {spec.code}: at most one reference field per observation column")
        for _, column, kind, _ in spec.reference_fields:
            if column not in spec.metadata_columns or kind not in REF_KINDS:
                raise AssertionError(f"group spec {spec.code}: invalid reference field {column}")


_check_specs()

# --------------------------------------------------------------------------- parsing helpers

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
NUMERIC_RE = re.compile(_NUMBER)
CENSORED_RE = re.compile(r"(?:<=|>=|<|>|≤|≥)\s*" + _NUMBER + r"\s*%?")
CENSORED_PARTS_RE = re.compile(r"\s*(<=|>=|<|>|≤|≥)\s*(" + _NUMBER + r"\s*%?)\s*")


def classify_value(raw: str):
    """Return (kind, value, reason); kind is 'numeric', 'non_numeric' or 'empty'."""
    text = raw.strip()
    if not text:
        return "empty", None, None
    if NUMERIC_RE.fullmatch(text):
        value = float(text)
        if math.isfinite(value):
            return "numeric", value, None
        return "non_numeric", None, R_NONFINITE
    if CENSORED_RE.fullmatch(text):
        return "non_numeric", None, R_CENSORED
    return "non_numeric", None, R_TEXT


def censored_parts(raw: str) -> tuple:
    """(comparator, limit as written) of a censored value such as '<0.1%'; ('', '') otherwise."""
    m = CENSORED_PARTS_RE.fullmatch(raw)
    return (m.group(1), m.group(2).replace(" ", "")) if m else ("", "")


def parse_date(raw: str):
    """Return (date or None, precision, reason or None). Only full calendar dates are placeable."""
    text = raw.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        try:
            return dt.date.fromisoformat(text), "day", None
        except ValueError:
            return None, "invalid", "unidentified date (invalid calendar date)"
    if re.fullmatch(r"\d{4}-\d{2}", text):
        return None, "month", "ambiguous date (month precision only)"
    if re.fullmatch(r"\d{4}", text):
        return None, "year", "ambiguous date (year precision only)"
    if not text:
        return None, "missing", "unidentified date (empty)"
    return None, "unrecognised", "unidentified date (unrecognised format)"


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_key(code: str, identity: dict) -> tuple:
    return (("group", code),) + tuple((k, identity[k]) for k in IDENTITY_FIELDS if k in identity)


def canonical_json(key: tuple) -> str:
    return json.dumps([list(pair) for pair in key], ensure_ascii=False, separators=(",", ":"))


def feature_id_for(key: tuple) -> str:
    """`<group>-<first 12 hex of SHA-256(canonical identity)>`: independent of dates, order and other features."""
    return f"{key[0][1]}-{hashlib.sha256(canonical_json(key).encode('utf-8')).hexdigest()[:12]}"


def feature_label(spec: GroupSpec, identity: dict) -> str:
    variable = identity.get("variable", "")
    unit = identity.get("unit", "") or "no unit"
    if spec.code == "C":
        return f"{spec.display} · {variable} [{unit}] · {identity['assay']} · LOINC {identity['loinc'] or '—'}"
    if spec.code == "Fp":
        variant = " ".join(x for x in (identity["gene"], identity["protein_change"], identity["dna_change"],
                                       identity["transcript"]) if x)
        return (f"{spec.display} · {variant} ({identity['alteration_type'] or 'type n/a'}) · "
                f"{variable} [{unit}] · {identity['assay']}")
    parts = [f"{spec.display} · {variable} [{unit}]"]
    parts += [identity[k] for k in ("assay", "assay_version", "site_or_device") if identity.get(k)]
    if identity.get("estimate_lead"):
        parts.append(f"lead {identity['estimate_lead']}")
    return " · ".join(parts)


def sort_key(spec: GroupSpec, identity: dict, col_index: int) -> tuple:
    out = []
    for name in spec.sort_fields:
        if name == "col_index":
            out.append(f"{col_index:04d}")
        elif name == "variable_cf":
            out.append(identity.get("variable", "").casefold())
        else:
            out.append(identity.get(name, ""))
    return tuple(out)


# --------------------------------------------------------------------------- data classes


@dataclass
class Record:
    record_no: int          # 1-based data-record number (comment and blank rows not counted)
    line_no: int            # 1-based physical line where the record starts
    fields: dict
    raw: tuple


@dataclass
class Table:
    spec: GroupSpec
    path: str
    records: list
    blank_lines: list
    comment_rows: list      # (line, text)


@dataclass
class Obs:
    spec: GroupSpec
    key: tuple
    identity: dict
    col_index: int
    column: str
    record: Record
    raw_date: str
    date: dt.date | None
    precision: str
    date_reason: str | None
    raw_value: str
    kind: str               # "numeric" or "non_numeric"
    value: float | None
    reason: str | None
    disposition: str = ""
    conflict: str = ""      # quarantined observations: why the cell is ambiguous


@dataclass
class Feature:
    spec: GroupSpec
    key: tuple
    identity: dict
    column: str
    col_index: int
    feature_id: str
    label: str
    sort: tuple


@dataclass
class Result:
    tables: dict
    dates: list
    features: list
    X: np.ndarray
    M: np.ndarray
    observations: list      # every observation of the inputs, each with its disposition
    placed: list            # accepted and consolidated observations, in (row, column, source) order
    empty_records: list     # (spec, record, date, precision, date_reason) of records without any value
    collisions: list
    review_items: list
    row_of: dict            # date -> row index
    col_of: dict            # identity key -> column index
    input_hashes: dict = field(default_factory=dict)

    def having(self, *dispositions) -> list:
        return [o for o in self.observations if o.disposition in dispositions]


def locator(o: Obs) -> str:
    return f"line={o.record.line_no};record={o.record.record_no};column={o.column}"


def record_locator(rec: Record) -> str:
    return f"line={rec.line_no};record={rec.record_no}"


# --------------------------------------------------------------------------- reading and validation


def read_table(data_dir: str, spec: GroupSpec) -> Table:
    path = os.path.join(data_dir, spec.path)
    if not os.path.isfile(path):
        raise StructureError(f"group {spec.display}: expected file not found: {spec.path}")
    records, blank_lines, comment_rows = [], [], []
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.reader(fh, strict=True)
            try:
                header = next(reader)
            except StopIteration:
                raise StructureError(f"{spec.path}: file is empty") from None
            duplicated = sorted(c for c, n in Counter(header).items() if n > 1)
            missing = sorted(set(spec.columns) - set(header))
            unexpected = sorted(set(header) - set(spec.columns))
            if duplicated or missing or unexpected:
                raise StructureError(
                    f"{spec.path}: header does not match the expected structure "
                    f"(missing: {missing or 'none'}; unexpected: {unexpected or 'none'}; duplicated: {duplicated or 'none'})")
            previous = reader.line_num
            for row in reader:
                start, previous = previous + 1, reader.line_num
                if not row:
                    blank_lines.append(start)
                    continue
                if row[0].lstrip().startswith("#"):
                    if spec.allow_comment_rows and len(row) <= len(header):
                        comment_rows.append((start, ",".join(row)))
                        continue
                    raise StructureError(f"{spec.path}: line {start}: comment rows are not supported in this file")
                if len(row) != len(header):
                    raise StructureError(f"{spec.path}: line {start}: {len(row)} fields, expected {len(header)}")
                fields = dict(zip(header, row))
                for column in spec.required_keys:
                    if not fields[column].strip():
                        raise StructureError(f"{spec.path}: line {start}: required identity field '{column}' is empty")
                records.append(Record(len(records) + 1, start, fields, tuple(row)))
    except csv.Error as exc:
        raise StructureError(f"{spec.path}: malformed CSV ({exc})") from None
    except UnicodeDecodeError as exc:
        raise StructureError(f"{spec.path}: not valid UTF-8 ({exc.reason})") from None
    if not records:
        raise StructureError(f"{spec.path}: no data records")
    return Table(spec, spec.path, records, blank_lines, comment_rows)


# --------------------------------------------------------------------------- extraction


def extract(table: Table):
    """Split every record into observations. Returns (observations, records_without_any_value)."""
    spec = table.spec
    extra_keys = dict(spec.column_extra_keys)
    observations, empty_records = [], []
    for rec in table.records:
        f = rec.fields
        date, precision, date_reason = parse_date(f[spec.date_column])
        base = {ident: f[col] for col, ident in spec.key_fields}
        produced = []

        def emit(identity, col_index, column, raw, kind, value, reason):
            produced.append(Obs(spec, make_key(spec.code, identity), identity, col_index, column, rec,
                                f[spec.date_column], date, precision, date_reason, raw, kind, value, reason))

        if spec.layout == "long":
            raw = f[spec.long_value_column]
            kind, value, reason = classify_value(raw)
            if kind == "empty":
                kind, reason = "non_numeric", R_EMPTY_RESULT
            emit(dict(base), 0, spec.long_value_column, raw, kind, value, reason)
        else:
            for i, (column, unit) in enumerate(spec.numeric_columns):
                raw = f[column]
                kind, value, reason = classify_value(raw)
                if kind == "empty":
                    continue                     # blank cell in a wide table: not measured
                identity = {**base, "variable": column, "unit": unit}
                for source, ident in extra_keys.get(column, ()):
                    identity[ident] = f[source]
                emit(identity, i, column, raw, kind, value, reason)
            for j, column in enumerate(spec.categorical_columns):
                raw = f[column]
                if not raw.strip():
                    continue
                emit({**base, "variable": column, "unit": ""}, len(spec.numeric_columns) + j, column, raw,
                     "non_numeric", None, R_CATEGORICAL)
        if not produced:
            empty_records.append((spec, rec, date, precision, date_reason))
        observations.extend(produced)
    return observations, empty_records


# --------------------------------------------------------------------------- reorganization


def reorganize(data_dir: str) -> Result:
    """Read, validate and reorganize. Pure: writes nothing."""
    tables = {code: read_table(data_dir, SPECS[code]) for code in GROUP_ORDER}   # validate all inputs first
    all_obs, empty_records = [], []
    for code in GROUP_ORDER:
        obs, empty = extract(tables[code])
        all_obs.extend(obs)
        empty_records.extend(empty)
    for o in all_obs:
        if o.date is None:
            o.disposition = UNDATED
        elif o.kind == "non_numeric":
            o.disposition = EXCLUDED
    dated = [o for o in all_obs if o.date is not None]
    numeric = [o for o in dated if o.kind == "numeric"]

    # ---- signals: one column per measurement identity with at least one dated numerical observation
    first_obs = {}
    for o in numeric:
        first_obs.setdefault(o.key, o)
    features = [Feature(o.spec, key, o.identity, o.column, o.col_index, feature_id_for(key),
                        feature_label(o.spec, o.identity), sort_key(o.spec, o.identity, o.col_index))
                for key, o in first_obs.items()]
    features.sort(key=lambda ft: (GROUP_ORDER.index(ft.spec.code), ft.sort, ft.feature_id))
    known = {}
    for o in all_obs:
        if known.setdefault(feature_id_for(o.key), o.key) != o.key:
            raise StructureError("feature identifier collision (hash prefix clash); identifiers would not be unique")

    # ---- cells: all dated observations of one signal on one calendar day
    by_cell = defaultdict(list)
    for o in dated:
        by_cell[(o.key, o.date)].append(o)
    accepted_cells, multi = {}, []
    for (key, date), lst in by_cell.items():
        lst.sort(key=lambda o: (o.record.record_no, o.col_index))
        nums = [o for o in lst if o.kind == "numeric"]
        values = [o for o in lst if o.kind == "non_numeric" and o.reason != R_EMPTY_RESULT]
        if not nums:
            outcome = "no_numerical_value"
        elif len({o.value for o in nums}) == 1 and not values:
            for o in nums:
                o.disposition = ACCEPTED if len(nums) == 1 else CONSOLIDATED
            accepted_cells[(key, date)] = nums
            outcome = "duplicates_consolidated"
        else:
            why = R_CONFLICT_VALUES if len({o.value for o in nums}) > 1 else R_CONFLICT_MIXED
            for o in nums:
                o.disposition, o.conflict = QUARANTINED, why
            outcome = "conflict_quarantined"
        if len(nums) + len(values) > 1:
            multi.append((key, date, [o for o in lst if o.kind == "numeric" or o.reason != R_EMPTY_RESULT],
                          nums, values, outcome))
    if not accepted_cells:
        raise StructureError("no accepted numerical observation with a full calendar date was found")

    # ---- daily index: every calendar day from the earliest to the latest accepted observation
    start = min(d for _, d in accepted_cells)
    end = max(d for _, d in accepted_cells)
    dates = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    row_of = {d: i for i, d in enumerate(dates)}
    col_of = {ft.key: j for j, ft in enumerate(features)}

    # ---- arrays
    X = np.zeros((len(dates), len(features)), dtype=np.float64)
    M = np.zeros((len(dates), len(features)), dtype=bool)
    for (key, date), nums in accepted_cells.items():
        t, j = row_of[date], col_of[key]
        X[t, j] = nums[0].value
        M[t, j] = True
    placed = sorted((o for nums in accepted_cells.values() for o in nums),
                    key=lambda o: (row_of[o.date], col_of[o.key], o.record.record_no, o.col_index))

    # ---- self-checks (contract invariants and accounting)
    assert X.shape == M.shape and X.ndim == 2
    assert int(M.sum()) == len(accepted_cells)
    assert np.all(np.isfinite(X)) and not np.any(X[~M])
    assert all(o.disposition for o in all_obs)

    collisions = []
    for key, date, recs, nums, values, outcome in multi:
        spec = recs[0].spec
        collisions.append({
            "spec": spec, "key": key, "feature_id": feature_id_for(key), "label": feature_label(spec, recs[0].identity),
            "date": date, "row_index": row_of.get(date), "column_index": col_of.get(key), "outcome": outcome,
            "n_records": len(recs), "n_numeric": len(nums), "n_non_numeric": len(values),
            "distinct_numeric_values": len({o.value for o in nums}), "records": recs,
            "exact_duplicates": len({o.record.raw for o in recs}) == 1,
            "n_duplicate_records": len(recs) - len({o.record.raw for o in recs}),
        })
    collisions.sort(key=lambda c: (GROUP_ORDER.index(c["spec"].code), c["date"], c["label"]))
    review_items = find_review_items(tables, all_obs, features)
    return Result(tables, dates, features, X, M, all_obs, placed, empty_records, collisions, review_items,
                  row_of, col_of)


def find_review_items(tables: dict, all_obs: list, features: list) -> list:
    """Identity questions a human should decide; nothing here changes the arrays."""
    items = []
    with_column = {ft.key for ft in features}
    identities = {}                               # key -> (spec, identity), every observed variable
    for o in all_obs:
        identities.setdefault(o.key, (o.spec, o.identity))

    def label(key):
        spec, identity = identities[key]
        return feature_label(spec, identity)

    def add(severity, item_type, code, description, keys):
        keys = sorted(keys, key=label)
        items.append({"severity": severity, "item_type": item_type, "group": code,
                      "description": description, "feature_ids": [feature_id_for(k) for k in keys],
                      "labels": [label(k) for k in keys]})

    for code in GROUP_ORDER:
        keys = [k for k, (s, _) in identities.items() if s.code == code]
        # identical after case/whitespace normalisation, but not exactly identical
        norm = defaultdict(list)
        for k in keys:
            norm[tuple((n, v.strip().casefold()) for n, v in k)].append(k)
        for cluster in norm.values():
            if len(cluster) > 1:
                add("conflict", "case_or_whitespace_variants", code,
                    "Variables identical except for letter case or whitespace; kept as separate features.", cluster)
        # identical except for one identity field
        for fld, severity, text in (
                ("unit", "conflict", "Same variable reported in different units; kept as separate features."),
                ("assay_version", "info", "Same variable from different assay versions; kept apart by design."),
                ("estimate_lead", "info", "Same estimate computed from different ECG leads; kept apart."),
                ("site_or_device", "info", "Same measurement from different sites/devices; kept apart."),
                ("assay", "info", "Same variable name from different labs/assays; kept apart.")):
            clusters = defaultdict(list)
            for k in keys:
                d = dict(k)
                if fld in d:
                    clusters[tuple((n, v) for n, v in k if n != fld)].append(k)
            for cluster in clusters.values():
                if len({dict(k)[fld] for k in cluster}) > 1:
                    add(severity, f"differs_only_by_{fld}", code, text, cluster)
        spec = SPECS[code]
        for column in spec.review_context_columns:
            values = defaultdict(set)
            for o in all_obs:
                if o.spec.code == code:
                    values[o.key].add(o.record.fields[column])
            for k in sorted(values, key=label):
                if len(values[k]) > 1:
                    add("conflict", f"multiple_{column.lower()}", code,
                        f"{len(values[k])} distinct values of '{column}' within one feature "
                        f"(possible assay or method change); not split.", [k])
        for fld in spec.review_blank_fields:
            blank = [k for k in keys if dict(k).get(fld, None) == ""]
            if blank:
                add("info", f"blank_{fld}", code, f"'{fld}' is empty; the version cannot be distinguished.", blank)
        loincs = defaultdict(list)
        for k in keys:
            if dict(k).get("loinc"):
                loincs[dict(k)["loinc"]].append(k)
        for code_value in sorted(loincs):
            if len(loincs[code_value]) > 1:
                add("info", "shared_loinc", code,
                    f"LOINC {code_value} is shared by {len(loincs[code_value])} features "
                    f"(different lab, name or unit); not merged.", loincs[code_value])
        no_column = [k for k in keys if k not in with_column]
        for k in sorted(no_column, key=label):
            add("info", "no_numeric_observation", code,
                "Variable has no dated numerical observation, so it has no column; "
                "its values are in non_numeric_observations.csv or undated_observations.csv.", [k])
    return items


# --------------------------------------------------------------------------- reference metadata
#
# The parsing rules, unit check, boundary types and flags below are carried over from the completed reference
# investigation (reference/investigate_references.py v1.0.0, commit 94e0c71, outputs/reference_coverage/).
# Only fields of the accepted source records are used; nothing is looked up, inferred or invented, and
# reference information never changes M. Differences: inclusivity of the 'a-b' notation is left blank (not
# stated in the source) instead of "assumed inclusive", and labelled ranges whose form matches a clinical
# decision threshold get reference_kind 'unknown' (type unconfirmed) plus a flag.

DECISION_LIKE = re.compile(
    r"(?i)(cholesterol|chol/hdl|triglycerid|\bldl\b|ldl-|ldl particle|non hdl|\bhdl\b|a1c|glycohemoglobin|"
    r"\begfr|^gfr$|\bapob\b|lp\(a\)|c-reactive|\bhs crp\b|\bcrp\b|homa)")
_REF_NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
RR_TWO = re.compile(rf"^\s*({_REF_NUM})\s*-\s*({_REF_NUM})\s*([^\d\s].*?)?\s*$")
RR_ONE = re.compile(rf"^\s*(<=|>=|≤|≥|<|>)\s*({_REF_NUM})\s*([^\d\s].*?)?\s*$")


def norm_unit(unit: str) -> str:
    return (unit or "").strip().lower().replace("µ", "u").replace("μ", "u").replace(" ", "")


def parse_reference_text(raw: str, obs_unit: str) -> dict:
    """Parse one reference text such as '3.5-5.1', '<1.0' or '>=60 mL/min'. Never invents a boundary."""
    out = {"status": "NONE", "lower": None, "upper": None, "lower_inclusive": "", "upper_inclusive": "",
           "stated_unit": "", "reason": ""}
    text = raw.strip()
    if not text:
        out["reason"] = "reference field empty in the source record"
        return out
    m2, m1 = RR_TWO.match(text), RR_ONE.match(text)
    if m2:
        lo, hi = float(m2.group(1)), float(m2.group(2))
        out.update(lower=lo, upper=hi, stated_unit=(m2.group(3) or "").strip())
        if lo > hi:
            out.update(status="INVALID", reason="lower bound greater than upper bound")
        elif lo == hi:
            out.update(status="INVALID", reason="zero-width interval (lower and upper bound identical)")
        else:
            out["status"] = "BOTH"
    elif m1:
        op, val = m1.group(1), float(m1.group(2))
        out["stated_unit"] = (m1.group(3) or "").strip()
        if op in ("<", "<=", "≤"):
            out.update(upper=val, upper_inclusive="false" if op == "<" else "true", status="UPPER_ONLY")
        else:
            out.update(lower=val, lower_inclusive="false" if op == ">" else "true", status="LOWER_ONLY")
    else:
        out.update(status="INVALID", reason="reference text is not a numeric interval")
        return out
    if out["stated_unit"] and norm_unit(out["stated_unit"]) != norm_unit(obs_unit):
        out.update(status="INVALID", reason="unit stated in the reference text differs from the observation unit")
    if out["status"] == "INVALID":
        out.update(lower=None, upper=None, lower_inclusive="", upper_inclusive="")
    return out


def reference_for_record(o: Obs) -> dict:
    """Reference information that one accepted record carries for its observation."""
    spec, fields = o.spec, o.record.fields
    obs_unit = o.identity.get("unit", "")
    out = {"kind": "", "status": "NONE", "lower": None, "upper": None, "lower_inclusive": "", "upper_inclusive": "",
           "unit": "", "unit_basis": "", "text": "", "field": "", "reason": "", "flags": []}
    applicable = [rf for rf in spec.reference_fields if rf[0] in ("*", o.column)]
    if not applicable:
        out["reason"] = NO_REFERENCE_REASON[spec.code]
        return out
    _, column, kind, fixed_unit = applicable[0]
    text = fields[column].strip()
    out["field"], out["text"] = column, text
    if kind == "detection_limit":
        if not text:
            out["reason"] = f"{column} is empty in the source record"
        elif NUMERIC_RE.fullmatch(text) and math.isfinite(float(text)):
            out.update(kind=kind, status="LOWER_ONLY", lower=float(text), unit=fixed_unit,
                       unit_basis=f"documented unit of {column}",
                       reason="assay-stated detection limit (not a reference interval)")
            if o.value < float(text):
                out["flags"].append("value_below_detection_limit")
        else:
            out.update(kind=kind, status="INVALID", reason="detection limit is not a single number")
        return out

    ref = parse_reference_text(text, obs_unit)
    for k in ("status", "lower", "upper", "lower_inclusive", "upper_inclusive", "reason"):
        out[k] = ref[k]
    if ref["status"] == "NONE":
        out["reason"] = NO_REFERENCE_REASON[spec.code]
        return out
    out["kind"] = kind
    flags = out["flags"]
    attribution = fields.get("Lab_attribution", "").strip().lower()
    if "lab-history sheet" in attribution:
        flags.append("range_from_physician_sheet")
    if text.lower().startswith("see table"):
        out["reason"] = ("condition-dependent reference table printed on the report; the applicable row needs "
                         "clinical context")
    if DECISION_LIKE.search(o.identity.get("variable", "")) and ref["status"] != "INVALID":
        out["kind"] = "unknown"
        flags.append("possible_decision_threshold")
        out["reason"] = ("labelled Reference_range, but its form matches a clinical decision threshold; "
                         "type unconfirmed (original lab report not in the dataset)")
    if attribution.startswith("inferred from report format"):
        flags.append("lab_identity_inferred_from_reference_range")
    if attribution.startswith("not stated"):
        flags.append("lab_not_named")
    if ref["status"] in REF_AVAILABLE:
        out["unit"] = ref["stated_unit"] or obs_unit
        if ref["stated_unit"]:
            out["unit_basis"] = "stated in the reference text"
        elif obs_unit.strip():
            out["unit_basis"] = "observation unit (no unit stated in the reference text)"
        else:
            flags.append("observation_unit_missing")
        v, lo, hi = o.value, ref["lower"], ref["upper"]
        if ref["status"] == "UPPER_ONLY" and hi <= 0:
            flags.append("degenerate_upper_limit_le_zero")
        if ref["status"] == "LOWER_ONLY" and lo <= 0:
            flags.append("degenerate_lower_limit_le_zero")
        if (hi is not None and hi > 0 and v > 100 * hi) or (lo is not None and lo > 0 and 0 < v < lo / 100):
            flags.append("scale_mismatch_suspected")
        printed = fields.get("Flag", "").strip().upper()
        above = hi is not None and (v >= hi if ref["upper_inclusive"] == "false" else v > hi)
        below = lo is not None and (v <= lo if ref["lower_inclusive"] == "false" else v < lo)
        if (printed == "H" and not above) or (printed == "L" and not below):
            flags.append("printed_flag_contradicts_interval")
        elif not printed and (above or below):
            flags.append("outside_interval_without_printed_flag")
    return out


def _ref_signature(ref: dict) -> tuple:
    return (ref["kind"], ref["status"], ref["lower"], ref["upper"], ref["lower_inclusive"], ref["upper_inclusive"],
            ref["unit"], ref["text"])


def reference_rows(result: Result) -> list:
    """One row per observed cell (M = True). Records consolidated into one cell must agree."""
    cells = defaultdict(list)
    for o in result.placed:
        cells[(result.row_of[o.date], result.col_of[o.key])].append(o)
    rows = []
    for (r, c), obs in sorted(cells.items()):
        refs = [reference_for_record(o) for o in obs]
        if all(_ref_signature(x) == _ref_signature(refs[0]) for x in refs[1:]):
            ref = dict(refs[0])
            ref["flags"] = sorted({f for x in refs for f in x["flags"]})
        else:
            kinds = {x["kind"] for x in refs}
            ref = {"kind": kinds.pop() if len(kinds) == 1 else "unknown", "status": "INVALID", "lower": None,
                   "upper": None, "lower_inclusive": "", "upper_inclusive": "", "unit": "", "unit_basis": "",
                   "text": " | ".join(dict.fromkeys(x["text"] for x in refs)), "field": refs[0]["field"],
                   "reason": "records consolidated into this cell carry different reference information",
                   "flags": sorted({f for x in refs for f in x["flags"]})}
        ref.update(row_index=r, column_index=c, obs=obs)
        rows.append(ref)
    return rows


def is_clinical(ref: dict) -> bool:
    return ref["kind"] == "clinical_reference_interval" and ref["status"] in REF_AVAILABLE


def reference_spec_key(ref: dict) -> tuple:
    if ref["status"] == "INVALID":
        return (ref["kind"], "INVALID", ref["text"], ref["reason"])
    return (ref["kind"], ref["status"], ref["lower"], ref["upper"], ref["lower_inclusive"], ref["upper_inclusive"],
            ref["unit"])


def _available(kinds: Counter, kind_set: tuple) -> int:
    return sum(n for (k, s), n in kinds.items() if k in kind_set and s in REF_AVAILABLE)


def coverage_by_group(refs: list) -> list:
    out = []
    for code in GROUP_ORDER + ("ALL",):
        rs = [r for r in refs if code == "ALL" or r["obs"][0].spec.code == code]
        status = Counter(r["status"] for r in rs)
        kinds = Counter((r["kind"], r["status"]) for r in rs)
        clinical = _available(kinds, ("clinical_reference_interval",))
        out.append({
            "group_id": code, "group_label": SPECS[code].display if code in SPECS else "all groups",
            "observed_cells": len(rs), "clinical_reference_cells": clinical,
            "clinical_reference_share": ratio(clinical, len(rs)),
            "clinical_both": kinds[("clinical_reference_interval", "BOTH")],
            "clinical_upper_only": kinds[("clinical_reference_interval", "UPPER_ONLY")],
            "clinical_lower_only": kinds[("clinical_reference_interval", "LOWER_ONLY")],
            "clinical_invalid": kinds[("clinical_reference_interval", "INVALID")],
            "unconfirmed_type_cells": _available(kinds, ("unknown",)),
            "detection_limit_cells": _available(kinds, ("detection_limit",)),
            "other_boundary_cells": _available(kinds, OTHER_BOUNDARY_KINDS),
            "status_both": status["BOTH"], "status_upper_only": status["UPPER_ONLY"],
            "status_lower_only": status["LOWER_ONLY"], "status_none": status["NONE"],
            "status_invalid": status["INVALID"],
        })
    return out


def coverage_by_feature(refs: list, result: Result) -> list:
    by_col = defaultdict(list)
    for r in refs:
        by_col[r["column_index"]].append(r)
    out = []
    for j, ft in enumerate(result.features):
        rs = by_col.get(j, [])
        status = Counter(r["status"] for r in rs)
        clinical = sum(is_clinical(r) for r in rs)
        distinct = list(dict.fromkeys(reference_spec_key(r) for r in rs if r["status"] != "NONE"))
        if not rs:
            cls = "no observed cells"
        elif clinical == len(rs):
            cls = "complete"
        elif clinical:
            cls = "partial"
        else:
            cls = "none"
        out.append({
            "column_index": j, "feature_id": ft.feature_id, "group_id": ft.spec.code, "label": ft.label,
            "unit": ft.identity.get("unit", ""), "observed_cells": len(rs), "clinical_reference_cells": clinical,
            "clinical_reference_share": ratio(clinical, len(rs)), "clinical_coverage": cls,
            "status_both": status["BOTH"], "status_upper_only": status["UPPER_ONLY"],
            "status_lower_only": status["LOWER_ONLY"], "status_none": status["NONE"],
            "status_invalid": status["INVALID"],
            "reference_kinds": ";".join(sorted({r["kind"] for r in rs if r["kind"]})),
            "distinct_references": len(distinct), "reference_changes_over_time": "yes" if len(distinct) > 1 else "no",
            "flags": ";".join(f"{k}={n}" for k, n in sorted(Counter(f for r in rs for f in r["flags"]).items())),
        })
    return out


def reference_inventory(refs: list, result: Result) -> list:
    """Every distinct reference specification of every signal, with its date range (varying ranges kept)."""
    groups = defaultdict(list)
    for r in refs:
        groups[(r["column_index"], reference_spec_key(r))].append(r)
    out = []
    for (j, _), rs in sorted(groups.items(), key=lambda kv: (kv[0][0], min(r["row_index"] for r in kv[1]))):
        first, ft = rs[0], result.features[j]
        out.append({
            "column_index": j, "feature_id": ft.feature_id, "group_id": ft.spec.code, "label": ft.label,
            "reference_kind": first["kind"], "reference_status": first["status"],
            "lower_bound": fmt_opt(first["lower"]), "upper_bound": fmt_opt(first["upper"]),
            "lower_inclusive": first["lower_inclusive"], "upper_inclusive": first["upper_inclusive"],
            "reference_unit": first["unit"],
            "reference_texts": " | ".join(dict.fromkeys(r["text"] for r in rs if r["text"])),
            "observed_cells": len(rs), "first_date": result.dates[min(r["row_index"] for r in rs)].isoformat(),
            "last_date": result.dates[max(r["row_index"] for r in rs)].isoformat(), "reason": first["reason"],
        })
    return out


# --------------------------------------------------------------------------- statistics


def ratio(n: int, d: int) -> str:
    return f"{n / d:.4f}" if d else ""


def fmt_float(x: float) -> str:
    return repr(float(x))


def fmt_opt(x) -> str:
    return "" if x is None else repr(float(x))


def ctx_json(spec: GroupSpec, rec: Record) -> str:
    return json.dumps({c: rec.fields[c] for c in spec.metadata_columns}, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def group_spans(features: list) -> list:
    spans, start = [], 0
    for code in GROUP_ORDER:
        n = sum(1 for ft in features if ft.spec.code == code)
        spans.append((code, start, start + n))
        start += n
    return spans


def feature_stats(result: Result) -> list:
    D = len(result.dates)
    q_cells = Counter(key for key, _ in {(o.key, o.date) for o in result.having(QUARANTINED)})
    c_cells = Counter(key for key, _ in {(o.key, o.date) for o in result.having(CONSOLIDATED)})
    stats = []
    for j, ft in enumerate(result.features):
        col = result.M[:, j]
        n = int(col.sum())
        idx = np.flatnonzero(col)
        stats.append({"n_observed": n, "n_unobserved": D - n, "missingness": 1 - n / D,
                      "n_quarantined_cells": q_cells[ft.key], "n_consolidated_cells": c_cells[ft.key],
                      "first": result.dates[idx[0]].isoformat() if n else "",
                      "last": result.dates[idx[-1]].isoformat() if n else ""})
    return stats


def reconciliation(result: Result) -> list:
    """Where every source record and observation went, per group; 'balanced' checks the accounting."""
    rows = []
    for code in GROUP_ORDER + ("ALL",):
        obs = [o for o in result.observations if code == "ALL" or o.spec.code == code]
        tables = [result.tables[c] for c in GROUP_ORDER if code in ("ALL", c)]
        disp = Counter(o.disposition for o in obs)
        excl = Counter(o.reason for o in obs if o.disposition == EXCLUDED)
        accepted_records = {(o.spec.code, o.record.record_no) for o in obs if o.disposition in (ACCEPTED, CONSOLIDATED)}
        row = {
            "group_id": code, "data_records": sum(len(t.records) for t in tables),
            "records_with_accepted_value": len(accepted_records),
            "records_without_any_value": sum(1 for e in result.empty_records if code in ("ALL", e[0].code)),
            "comment_rows": sum(len(t.comment_rows) for t in tables),
            "blank_lines": sum(len(t.blank_lines) for t in tables),
            "observations": len(obs), "accepted": disp[ACCEPTED], "consolidated": disp[CONSOLIDATED],
            "consolidated_cells": len({(o.key, o.date) for o in obs if o.disposition == CONSOLIDATED}),
            "quarantined": disp[QUARANTINED],
            "quarantined_cells": len({(o.key, o.date) for o in obs if o.disposition == QUARANTINED}),
            "excluded_censored": excl[R_CENSORED], "excluded_text": excl[R_TEXT],
            "excluded_categorical": excl[R_CATEGORICAL], "excluded_empty_result": excl[R_EMPTY_RESULT],
            "excluded_non_finite": excl[R_NONFINITE], "undated": disp[UNDATED],
        }
        row["observed_cells"] = row["accepted"] + row["consolidated_cells"]
        row["balanced"] = row["observations"] == (row["accepted"] + row["consolidated"] + row["quarantined"]
                                                  + sum(excl.values()) + row["undated"])
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- writing


def write_table(path: str, columns, rows) -> None:
    """UTF-8 CSV with a header row, minimal quoting and '\\n' line ends."""
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(list(columns))
        writer.writerows(["" if v is None else str(v) for v in row] for row in rows)


def write_records(path: str, records: list) -> None:
    """A list of dicts with identical keys as a CSV table."""
    columns = list(records[0].keys())
    write_table(path, columns, [[r[c] for c in columns] for r in records])


def write_payloads(result: Result, out_dir: str) -> dict:
    """The five contract payload files."""
    X, M, dates, features = result.X, result.M, result.dates, result.features
    np.save(os.path.join(out_dir, "observations.npy"), X, allow_pickle=False)
    np.save(os.path.join(out_dir, "mask.npy"), M, allow_pickle=False)
    spans = group_spans(features)
    write_table(os.path.join(out_dir, "timestamps.csv"), TIMESTAMP_COLUMNS + ("n_observed", "groups_observed"),
                [[t, d.isoformat(), int(M[t].sum()), ";".join(c for c, a, b in spans if b > a and M[t, a:b].any())]
                 for t, d in enumerate(dates)])
    stats = feature_stats(result)
    fcols = FEATURE_COLUMNS + ("group_label", "label") + EXTRA_IDENTITY + (
        "source_file", "source_column", "n_observed", "n_unobserved", "missingness", "n_quarantined_cells",
        "n_consolidated_cells", "first_observed", "last_observed", "identity_json")
    frows = []
    for j, (ft, st) in enumerate(zip(features, stats)):
        ident = ft.identity
        frows.append([j, ft.feature_id, ft.spec.code, *(ident.get(k, "") for k in CONTRACT_IDENTITY),
                      ft.spec.display, ft.label, *(ident.get(k, "") for k in EXTRA_IDENTITY), ft.spec.path, ft.column,
                      st["n_observed"], st["n_unobserved"], f"{st['missingness']:.6f}", st["n_quarantined_cells"],
                      st["n_consolidated_cells"], st["first"], st["last"], canonical_json(ft.key)])
    write_table(os.path.join(out_dir, "features.csv"), fcols, frows)
    prows = []
    for o in result.placed:
        t, j = result.row_of[o.date], result.col_of[o.key]
        prows.append([t, j, o.spec.path, locator(o), o.raw_date, o.precision, features[j].feature_id, o.spec.code,
                      o.date.isoformat(), fmt_float(o.value), o.raw_value, o.record.record_no, o.record.line_no,
                      o.column, o.disposition, ctx_json(o.spec, o.record)])
    write_table(os.path.join(out_dir, "provenance.csv"),
                PROVENANCE_COLUMNS + ("feature_id", "group_id", "date", "value", "raw_value", "source_record",
                                      "source_line", "source_column", "disposition", "record_context"), prows)
    return {"spans": spans, "stats": stats}


def write_audit(result: Result, out_dir: str, export_csv: bool) -> dict:
    """Audit sidecars (not needed to read the dataset): every observation that did not set M = True."""
    row_of, col_of = result.row_of, result.col_of

    def obs_order(o):
        return GROUP_ORDER.index(o.spec.code), o.record.record_no, o.col_index

    write_table(os.path.join(out_dir, "quarantined_observations.csv"),
                ["row_index", "column_index", "feature_id", "group_id", "date", "original_timestamp",
                 "timestamp_precision", "variable_label", "raw_value", "conflict", "source_file", "source_locator",
                 "source_record", "source_line", "source_column", "record_context"],
                [[row_of.get(o.date), col_of.get(o.key), feature_id_for(o.key), o.spec.code, o.date.isoformat(),
                  o.raw_date, o.precision, feature_label(o.spec, o.identity), o.raw_value, o.conflict, o.spec.path,
                  locator(o), o.record.record_no, o.record.line_no, o.column, ctx_json(o.spec, o.record)]
                 for o in sorted(result.having(QUARANTINED), key=obs_order)])

    quarantined_cells = {(o.key, o.date) for o in result.having(QUARANTINED)}
    nrows = []
    for o in sorted(result.having(EXCLUDED), key=obs_order):
        comparator, limit = censored_parts(o.raw_value) if o.reason == R_CENSORED else ("", "")
        nrows.append([o.spec.code, feature_id_for(o.key), o.key in col_of, row_of.get(o.date), col_of.get(o.key),
                      o.date.isoformat(), o.raw_date, o.precision, feature_label(o.spec, o.identity), o.raw_value,
                      o.reason, comparator, limit, (o.key, o.date) in quarantined_cells, o.spec.path, locator(o),
                      o.record.record_no, o.record.line_no, o.column, ctx_json(o.spec, o.record)])
    for spec, rec, date, precision, _ in result.empty_records:
        nrows.append([spec.code, "", False, row_of.get(date) if date else None, None,
                      date.isoformat() if date else "", rec.fields[spec.date_column], precision, "", "", R_NO_VALUE,
                      "", "", False, spec.path, record_locator(rec), rec.record_no, rec.line_no, "",
                      ctx_json(spec, rec)])
    write_table(os.path.join(out_dir, "non_numeric_observations.csv"),
                ["group_id", "feature_id", "has_column", "row_index", "column_index", "date", "original_timestamp",
                 "timestamp_precision", "variable_label", "raw_value", "reason", "censor_comparator",
                 "censor_limit", "in_quarantined_cell", "source_file", "source_locator", "source_record",
                 "source_line", "source_column", "record_context"], nrows)

    urows = []
    for o in sorted(result.having(UNDATED), key=obs_order):
        comparator, limit = censored_parts(o.raw_value) if o.reason == R_CENSORED else ("", "")
        urows.append([o.spec.code, feature_id_for(o.key), feature_label(o.spec, o.identity), o.raw_date, o.precision,
                      o.date_reason, o.kind, o.raw_value, o.reason or "", comparator, limit, o.spec.path, locator(o),
                      o.record.record_no, o.record.line_no, o.column, ctx_json(o.spec, o.record)])
    write_table(os.path.join(out_dir, "undated_observations.csv"),
                ["group_id", "feature_id", "variable_label", "original_timestamp", "timestamp_precision",
                 "date_reason", "value_kind", "raw_value", "value_reason", "censor_comparator", "censor_limit",
                 "source_file", "source_locator", "source_record", "source_line", "source_column", "record_context"],
                urows)

    write_table(os.path.join(out_dir, "collisions.csv"),
                ["group_id", "feature_id", "variable_label", "date", "row_index", "column_index", "outcome",
                 "n_records", "n_numeric", "n_non_numeric", "distinct_numeric_values", "raw_values",
                 "source_locators", "exact_duplicate_records", "n_duplicate_records"],
                [[c["spec"].code, c["feature_id"], c["label"], c["date"].isoformat(), c["row_index"],
                  c["column_index"], c["outcome"], c["n_records"], c["n_numeric"], c["n_non_numeric"],
                  c["distinct_numeric_values"], " | ".join(o.raw_value for o in c["records"]),
                  " | ".join(locator(o) for o in c["records"]), c["exact_duplicates"], c["n_duplicate_records"]]
                 for c in result.collisions])

    recon = reconciliation(result)
    write_records(os.path.join(out_dir, "record_reconciliation.csv"), recon)

    write_table(os.path.join(out_dir, "review_items.csv"),
                ["severity", "item_type", "group_id", "description", "n_features", "feature_ids", "labels"],
                [[i["severity"], i["item_type"], i["group"], i["description"], len(i["feature_ids"]),
                  ";".join(i["feature_ids"]), " ;; ".join(i["labels"])] for i in result.review_items])

    if export_csv:
        header = ["row_index", "date", *(ft.feature_id for ft in result.features)]
        write_table(os.path.join(out_dir, "observations.csv"), header,
                    [[t, d.isoformat(), *(fmt_float(x) for x in result.X[t])] for t, d in enumerate(result.dates)])
        write_table(os.path.join(out_dir, "mask.csv"), header,
                    [[t, d.isoformat(), *(int(x) for x in result.M[t])] for t, d in enumerate(result.dates)])
    return {"reconciliation": recon}


def write_reference_sidecars(result: Result, out_dir: str, refs: list) -> dict:
    """reference_metadata.csv (one row per observed cell) and the coverage and inventory tables."""
    features, dates = result.features, result.dates
    write_table(os.path.join(out_dir, "reference_metadata.csv"),
                ["row_index", "column_index", "feature_id", "group_id", "date", "reference_kind", "reference_status",
                 "lower_bound", "upper_bound", "lower_inclusive", "upper_inclusive", "reference_unit",
                 "reference_unit_basis", "reference_text", "reference_field", "source_file", "source_locator",
                 "reason", "flags"],
                [[r["row_index"], r["column_index"], features[r["column_index"]].feature_id, r["obs"][0].spec.code,
                  dates[r["row_index"]].isoformat(), r["kind"], r["status"], fmt_opt(r["lower"]), fmt_opt(r["upper"]),
                  r["lower_inclusive"], r["upper_inclusive"], r["unit"], r["unit_basis"], r["text"], r["field"],
                  r["obs"][0].spec.path, " | ".join(locator(o) for o in r["obs"]), r["reason"], ";".join(r["flags"])]
                 for r in refs])
    extra = {"coverage_groups": coverage_by_group(refs), "coverage_features": coverage_by_feature(refs, result),
             "inventory": reference_inventory(refs, result)}
    write_records(os.path.join(out_dir, "reference_coverage_observations.csv"), extra["coverage_groups"])
    write_records(os.path.join(out_dir, "reference_coverage_features.csv"), extra["coverage_features"])
    if extra["inventory"]:
        write_records(os.path.join(out_dir, "reference_inventory.csv"), extra["inventory"])
    else:
        write_table(os.path.join(out_dir, "reference_inventory.csv"), ["column_index", "feature_id"], [])
    return extra


def build_manifest(out_dir: str, shape: tuple) -> dict:
    fixed = dict(MANIFEST_FIXED)
    return {"schema_version": fixed["schema_version"], "axes": fixed["axes"], "shape": [int(shape[0]), int(shape[1])],
            "observations_dtype": fixed["observations_dtype"], "mask_dtype": fixed["mask_dtype"],
            "time_step": fixed["time_step"], "normalization": fixed["normalization"],
            "sha256": {name: sha256_file(os.path.join(out_dir, name)) for name in PAYLOAD_FILES}}


def manifest_bytes(manifest: dict) -> bytes:
    return (json.dumps(manifest, indent=2) + "\n").encode("utf-8")


# --------------------------------------------------------------------------- contract validation


def _int_text(s: str) -> bool:
    return re.fullmatch(r"0|[1-9][0-9]*", s) is not None


def _read_csv(path: str):
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh, strict=True))
    if not rows:
        raise ValueError("empty file")
    header, body = rows[0], rows[1:]
    if any(len(r) != len(header) for r in body):
        raise ValueError("ragged rows")
    return header, [dict(zip(header, r)) for r in body]


def validate_dataset(path: str, expect_manifest: bool = True, manifest: dict | None = None) -> list:
    """Check a dataset directory against patternmash.dataset.v1. Returns [(check, passed, detail)]; never raises
    and never reports values. expect_manifest=False skips the manifest checks (staging, before the manifest);
    `manifest` checks an in-memory manifest instead of manifest.json (before it is written)."""
    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), "" if ok else detail))
        return bool(ok)

    from_file = expect_manifest and manifest is None
    required = PAYLOAD_FILES + ((MANIFEST_FILE,) if from_file else ())
    missing = [n for n in required if not os.path.isfile(os.path.join(path, n))]
    if not check("required files present", not missing, "missing: " + ", ".join(missing)):
        return checks
    try:
        X = np.load(os.path.join(path, "observations.npy"), allow_pickle=False)
        M = np.load(os.path.join(path, "mask.npy"), allow_pickle=False)
    except Exception as exc:                                  # noqa: BLE001 - report, never raise
        check("arrays load with allow_pickle=False", False, type(exc).__name__)
        return checks
    check("arrays load with allow_pickle=False", True)
    if not check("observations.npy is float64 and 2-D", X.dtype == np.float64 and X.ndim == 2,
                 f"dtype {X.dtype}, ndim {X.ndim}"):
        return checks
    if not check("mask.npy is bool with the shape of observations.npy", M.dtype == np.bool_ and M.shape == X.shape,
                 f"dtype {M.dtype}, shape {M.shape} vs {X.shape}"):
        return checks
    D, S = X.shape
    check("every value is finite", bool(np.all(np.isfinite(X))), f"{int(np.sum(~np.isfinite(X)))} non-finite")
    check("X is exactly 0 wherever M is False", not np.any(X[~M]), f"{int(np.count_nonzero(X[~M]))} non-zero")

    def table(name, columns):
        try:
            header, rows = _read_csv(os.path.join(path, name))
        except (OSError, UnicodeDecodeError, ValueError, csv.Error) as exc:
            check(f"{name} is a readable UTF-8 CSV", False, type(exc).__name__)
            return None, None
        absent = [c for c in columns if c not in header]
        if not check(f"{name} has the required columns", not absent, "missing: " + ", ".join(absent)):
            return None, None
        return header, rows

    _, ts = table("timestamps.csv", TIMESTAMP_COLUMNS)
    if ts is not None:
        idx_ok = len(ts) == D and all(_int_text(r["row_index"]) and int(r["row_index"]) == i for i, r in enumerate(ts))
        check("timestamps.csv has D rows with row_index 0..D-1 in order", idx_ok, f"{len(ts)} rows for D = {D}")
        try:
            days = [dt.date.fromisoformat(r["date"]) if re.fullmatch(r"\d{4}-\d{2}-\d{2}", r["date"]) else None
                    for r in ts]
        except ValueError:
            days = [None]
        ok = bool(days) and None not in days and all((b - a).days == 1 for a, b in zip(days, days[1:]))
        check("timestamps.csv dates are YYYY-MM-DD, ascending and consecutive", ok, "date sequence broken")
    _, fs = table("features.csv", FEATURE_COLUMNS)
    if fs is not None:
        idx_ok = len(fs) == S and all(_int_text(r["column_index"]) and int(r["column_index"]) == j
                                      for j, r in enumerate(fs))
        check("features.csv has S rows with column_index 0..S-1 in order", idx_ok, f"{len(fs)} rows for S = {S}")
        ids = [r["feature_id"] for r in fs]
        check("features.csv feature_id values are unique and non-empty", all(ids) and len(set(ids)) == len(ids),
              "duplicate or empty feature_id")
        check("features.csv group_id is non-empty", all(r["group_id"] for r in fs), "empty group_id")
    pv_header, pv = table("provenance.csv", PROVENANCE_COLUMNS)
    if pv is not None:
        ints = all(_int_text(r["row_index"]) and _int_text(r["column_index"]) for r in pv)
        inside = ints and all(int(r["row_index"]) < D and int(r["column_index"]) < S for r in pv)
        if check("provenance.csv indices are integers inside (D, S)", inside, "index outside the arrays"):
            cells = {(int(r["row_index"]), int(r["column_index"])) for r in pv}
            check("provenance.csv points only to M = True cells", all(M[c] for c in cells),
                  f"{sum(1 for c in cells if not M[c])} cells with M = False")
            observed = {(int(t), int(f)) for t, f in zip(*np.nonzero(M))}
            check("every M = True cell has a provenance record", observed <= cells,
                  f"{len(observed - cells)} cells without provenance")
            if "value" in pv_header:
                def same(r):
                    try:
                        return float(r["value"]) == X[int(r["row_index"]), int(r["column_index"])]
                    except ValueError:
                        return False
                check("provenance.csv values equal X at their cells", all(same(r) for r in pv),
                      f"{sum(1 for r in pv if not same(r))} mismatching records")
        check("provenance.csv source and timestamp fields are non-empty",
              all(r["source_file"] and r["source_locator"] and r["original_timestamp"] and r["timestamp_precision"]
                  for r in pv), "empty source or timestamp field")
    if not expect_manifest and manifest is None:
        return checks
    if manifest is None:
        try:
            with open(os.path.join(path, MANIFEST_FILE), encoding="utf-8") as fh:
                manifest = json.load(fh)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            check("manifest.json is a JSON object", False, type(exc).__name__)
            return checks
    if not check("manifest.json is a JSON object", isinstance(manifest, dict), type(manifest).__name__):
        return checks
    check("manifest.json schema, axes, dtypes, time step and normalization",
          all(manifest.get(k) == v for k, v in MANIFEST_FIXED), "field mismatch")
    shape = manifest.get("shape")
    check("manifest.json shape equals the arrays",
          isinstance(shape, list) and len(shape) == 2 and all(type(v) is int for v in shape) and shape == [D, S],
          f"manifest shape {shape} vs ({D}, {S})")
    hashes = manifest.get("sha256")
    ok = isinstance(hashes, dict) and set(hashes) == set(PAYLOAD_FILES) and all(
        isinstance(hashes[n], str) and re.fullmatch(r"[0-9a-f]{64}", hashes[n]) is not None
        and hashes[n] == sha256_file(os.path.join(path, n)) for n in PAYLOAD_FILES)
    check("manifest.json sha256 matches the five payload files", ok, "missing or mismatching hash")
    return checks


def all_passed(checks: list) -> bool:
    return all(ok for _, ok, _ in checks)


# --------------------------------------------------------------------------- heatmap

HEATMAP_FILES = (("mask_heatmap.png", False), ("mask_heatmap_observed_days.png", True))
RENDERERS = ("auto", "matplotlib", "builtin")
INK, FRAME, TICK = (0x19, 0x19, 0x19), (0xC2, 0xC2, 0xC2), (0x66, 0x66, 0x66)


def resolve_renderer(plots: bool, renderer: str) -> str:
    """'matplotlib', 'builtin' or 'none'. Decided before anything is written."""
    if not plots:
        return "none"
    if renderer not in RENDERERS:
        raise StructureError(f"unknown plot renderer: {renderer}")
    if renderer == "builtin":
        return "builtin"
    try:
        import matplotlib  # noqa: F401
    except Exception as exc:                      # not installed, or installed but broken
        if renderer == "matplotlib":
            raise StructureError(f"matplotlib is not available ({type(exc).__name__}); "
                                 "use --plot-renderer builtin or auto") from None
        return "builtin"
    return "matplotlib"


def draw_heatmaps(result: Result, spans: list, out_dir: str, renderer: str, auto: bool) -> tuple:
    """Draw both heatmaps. Returns (renderer used, names of the files written)."""
    if renderer == "none":
        return "none", []
    if renderer == "matplotlib":
        try:
            return "matplotlib", [name for name, observed_only in HEATMAP_FILES
                                  if plot_mask(result, spans, os.path.join(out_dir, name), observed_only)]
        except Exception as exc:
            if not auto:
                raise
            print(f"warning: matplotlib could not draw the heatmaps ({type(exc).__name__}); "
                  "using the built-in renderer", file=sys.stderr)
    return "builtin", [name for name, observed_only in HEATMAP_FILES
                       if plot_mask_builtin(result, spans, os.path.join(out_dir, name), observed_only)]


def hex_rgb(color: str) -> tuple:
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def heatmap_geometry(n_t: int, n_f: int, spans: list, observed_only: bool) -> dict:
    """Pixel layout of the built-in heatmap. Cell (signal f, shown day i) covers rows row_top[f] to
    row_top[f] + px_f and columns x0 + i·px_t to x0 + (i + 1)·px_t. Groups are separated by one dark row."""
    px_t, px_f = (8 if observed_only else 2), 4
    margin, gutter_w, gap, tick_space = 20, 8, 8, 12
    x0, y0 = margin + gutter_w + gap, margin
    row_top, separators, y = [0] * n_f, [], y0
    for _, a, b in spans:
        if b <= a:
            continue
        if y > y0:
            separators.append(y)
            y += 1
        for f in range(a, b):
            row_top[f] = y
            y += px_f
    return {"px_t": px_t, "px_f": px_f, "x0": x0, "y0": y0, "plot_w": n_t * px_t, "plot_h": y - y0,
            "gutter_x": margin, "gutter_w": gutter_w, "row_top": row_top, "separators": separators,
            "width": x0 + n_t * px_t + margin, "height": y + tick_space + margin}


def write_png(path: str, img: np.ndarray) -> None:
    """8-bit RGB PNG from an (H, W, 3) uint8 array with the standard library only; deterministic bytes."""
    h, w = img.shape[:2]
    raw = np.zeros((h, 1 + 3 * w), dtype=np.uint8)       # each row starts with filter type 0 (none)
    raw[:, 1:] = img.reshape(h, 3 * w)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                 + chunk(b"IDAT", zlib.compress(raw.tobytes(), 9)) + chunk(b"IEND", b""))


def plot_mask_builtin(result: Result, spans: list, path: str, observed_only: bool) -> bool:
    """The heatmap without matplotlib: NumPy pixels and a stdlib PNG. No text; the report has the legend."""
    M, dates = result.M, result.dates
    rows = np.flatnonzero(M.any(axis=1)) if observed_only else np.arange(M.shape[0])
    n_t, n_f = len(rows), M.shape[1]
    if n_t == 0 or n_f == 0:
        return False
    g = heatmap_geometry(n_t, n_f, spans, observed_only)
    img = np.full((g["height"], g["width"], 3), 255, dtype=np.uint8)
    x0, x1, px_t, px_f = g["x0"], g["x0"] + g["plot_w"], g["px_t"], g["px_f"]
    gutter = slice(g["gutter_x"], g["gutter_x"] + g["gutter_w"])
    sub = M[rows].T                                       # signals × shown days
    for code, a, b in spans:
        colour = hex_rgb(SPECS[code].color)
        for f in range(a, b):
            band = img[g["row_top"][f]:g["row_top"][f] + px_f]
            band[:, x0:x1][:, np.repeat(sub[f], px_t)] = colour
            band[:, gutter] = colour
    for y in g["separators"]:
        img[y, g["gutter_x"]:x1] = INK
    top, bottom = g["y0"] - 1, g["y0"] + g["plot_h"]
    img[top, x0 - 1:x1 + 1] = FRAME
    img[bottom, x0 - 1:x1 + 1] = FRAME
    img[top:bottom + 1, x0 - 1] = FRAME
    img[top:bottom + 1, x1] = FRAME
    for i in range(1, n_t):                               # tick: first shown day of a new quarter (long: new year)
        prev, cur = dates[rows[i - 1]], dates[rows[i]]
        if (prev.year, (prev.month - 1) // 3) != (cur.year, (cur.month - 1) // 3):
            img[bottom + 1:bottom + (9 if prev.year != cur.year else 5), x0 + i * px_t] = TICK
    write_png(path, img)
    return True


def plot_mask(result: Result, spans: list, path: str, observed_only: bool) -> bool:
    """The heatmap with matplotlib: labelled groups and date axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    M, dates = result.M, result.dates
    rows = np.flatnonzero(M.any(axis=1)) if observed_only else np.arange(M.shape[0])
    n_t, n_f = len(rows), M.shape[1]
    if n_t == 0 or n_f == 0:
        return False
    sub = M[rows].T                                       # signals × time
    img = np.ones((n_f, n_t, 3))
    gutter = np.ones((n_f, 1, 3))
    for code, a, b in spans:
        if b > a:
            img[a:b][sub[a:b]] = to_rgb(SPECS[code].color)
            gutter[a:b] = to_rgb(SPECS[code].color)

    px_t, px_f = (8 if observed_only else 2), 4
    left, right, top = 300, 40, 110
    bottom = 125 if observed_only else 80
    plot_w, plot_h = max(n_t * px_t, 900), n_f * px_f
    W, H, dpi = left + plot_w + right, top + plot_h + bottom, 100
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
    ax = fig.add_axes([left / W, bottom / H, plot_w / W, plot_h / H])
    ax.imshow(img, aspect="auto", interpolation="nearest")
    gax = fig.add_axes([(left - 16) / W, bottom / H, 8 / W, plot_h / H])
    gax.imshow(gutter, aspect="auto", interpolation="nearest")
    gax.set_axis_off()
    for spine in ax.spines.values():
        spine.set_color("#c2c2c2")
    for code, a, b in spans:
        if 0 < a < n_f:
            ax.axhline(a - 0.5, color="#191919", linewidth=0.9)
    ax.set_yticks([])

    # group labels in the left margin, pushed apart so small groups stay legible
    wanted = []
    for code, a, b in spans:
        if b > a:
            centre_px = bottom + plot_h - ((a + b) / 2) * px_f
            wanted.append([centre_px, centre_px, code, b - a])
    min_gap = 42
    for i in range(1, len(wanted)):
        wanted[i][1] = min(wanted[i][1], wanted[i - 1][1] - min_gap)
    overflow = (bottom + 14) - wanted[-1][1] if wanted else 0
    if overflow > 0:
        for item in wanted:
            item[1] += overflow
    for centre_px, label_px, code, n in wanted:
        spec = SPECS[code]
        fig.text((left - 30) / W, label_px / H, f"{spec.display} · {spec.title}\n{n} signal{'s' if n != 1 else ''}",
                 ha="right", va="center", fontsize=10, color="#191919", linespacing=1.3)
        fig.add_artist(plt.Line2D([(left - 28) / W, (left - 18) / W], [label_px / H, centre_px / H],
                                  color="#666666", linewidth=0.8))

    if observed_only:
        step = max(1, math.ceil(n_t / (plot_w / 12)))
        ticks = list(range(0, n_t, step))
        ax.set_xticks(ticks)
        ax.set_xticklabels([dates[rows[i]].isoformat() for i in ticks], rotation=90, fontsize=7, color="#666666")
        ax.set_xlabel(f"Days with at least one observation ({n_t} of {len(dates)}; empty days omitted)",
                      fontsize=10, color="#666666")
    else:
        start = dates[0]
        major, labels, minor = [], [], []
        y, m = start.year, start.month
        while True:
            day = dt.date(y, m, 1)
            if day > dates[-1]:
                break
            if day >= start:
                pos = (day - start).days
                if m in (1, 4, 7, 10):
                    major.append(pos)
                    labels.append(str(y) if m == 1 else day.strftime("%b"))
                else:
                    minor.append(pos)
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        ax.set_xticks(major)
        ax.set_xticklabels(labels, fontsize=9, color="#666666")
        ax.set_xticks(minor, minor=True)
        ax.set_xlabel(f"Calendar day (row_index of X and M), {dates[0].isoformat()} → {dates[-1].isoformat()}",
                      fontsize=10, color="#666666")
    ax.tick_params(colors="#c2c2c2", labelcolor="#666666")

    title = "Observation mask M — where X holds an observed, usable numerical value"
    subtitle = (f"D = {len(dates)} days × S = {n_f} signals · coloured = observed (M = True) · "
                f"white = padding (M = False) · lines separate the groups")
    fig.text(left / W, (H - 38) / H, title, fontsize=14, fontweight="bold", color="#191919", va="center")
    fig.text(left / W, (H - 66) / H, subtitle, fontsize=10, color="#666666", va="center")
    if observed_only:
        fig.text(left / W, (H - 88) / H, f"Only the {n_t} days with at least one observation are shown; "
                 f"columns are not evenly spaced in time.", fontsize=10, color="#666666", va="center")
    fig.savefig(path, dpi=dpi, metadata={"Software": None})
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- report


def md_escape(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def pct(x: float) -> str:
    return f"{100 * x:.3f}%"


def pct1(n: int, d: int) -> str:
    return f"{100 * n / d:.1f}%" if d else "—"


def build_report(result: Result, extra: dict, refs, final_dir: str, checks: list, manifest_sha: str) -> str:
    X, M, dates, features = result.X, result.M, result.dates, result.features
    D, S = M.shape
    stats, spans = extra["stats"], extra["spans"]
    recon = {r["group_id"]: r for r in extra["reconciliation"]}
    total = recon["ALL"]
    observed = int(M.sum())
    padded = D * S - observed
    days_observed = int(M.any(axis=1).sum())
    without = [ft for ft, st in zip(features, stats) if st["n_observed"] == 0]
    conflicts = [i for i in result.review_items if i["severity"] == "conflict"]
    infos = [i for i in result.review_items if i["severity"] == "info"]
    consolidated = [c for c in result.collisions if c["outcome"] == "duplicates_consolidated"]
    quarantined = [c for c in result.collisions if c["outcome"] == "conflict_quarantined"]
    no_value = [c for c in result.collisions if c["outcome"] == "no_numerical_value"]
    excluded_total = sum(v for k, v in total.items() if k.startswith("excluded_"))
    renderer = extra["renderer"]
    if renderer == "matplotlib":
        drawn = f"heatmaps: matplotlib {sys.modules['matplotlib'].__version__}"
    else:
        drawn = "heatmaps: built-in renderer" if renderer == "builtin" else "heatmaps: not drawn"
    n_checks, n_passed = len(checks), sum(ok for _, ok, _ in checks)
    L = []
    w = L.append

    w(f"# PatternMash — data preparation report ({SCHEMA_VERSION})\n")
    w(f"Script `baseline/reorganize.py` v{SCRIPT_VERSION} · Python {platform.python_version()} · "
      f"NumPy {np.__version__} · {drawn} · CSV export of X and M: {'yes' if extra['export_csv'] else 'no'}  ")
    w(f"Dataset directory: `{final_dir}`  ")
    w(f"`manifest.json` SHA-256: `{manifest_sha}`  ")
    w("This report contains statistics and identities only. Raw values are only in the arrays, "
      "`provenance.csv` and the audit lists of collisions and of quarantined, non-numeric and undated "
      "observations.\n")

    w("## 1. Result\n")
    w("| Item | Value |\n|---|---|")
    w(f"| Schema | `{SCHEMA_VERSION}`; axes `[calendar_day, signal]`; time step `calendar_day`; normalization "
      f"`none` (raw values) |")
    w(f"| Shape `[D, S]` | `[{D}, {S}]` — `X` float64 (`observations.npy`), `M` bool (`mask.npy`) |")
    w(f"| Calendar days `D` | {D} ({dates[0].isoformat()} → {dates[-1].isoformat()}, one row per day) |")
    w(f"| Days with at least one observed value | {days_observed} |")
    w(f"| Empty days (every `M` False) | {D - days_observed} |")
    w(f"| Signals `S` | {S} ({len(without)} without any accepted observation: all of their cells quarantined) |")
    w(f"| Observed elements (`M` True) | {observed:,} |")
    w(f"| Padded elements (`M` False) | {padded:,} |")
    w(f"| Sparsity (padded share) | {pct(padded / (D * S))} |")
    w(f"| Genuine zero-valued observations (`X` = 0, `M` True) | {int(np.sum((X == 0) & M))} |")
    w(f"| Source observations | {total['observations']:,} = accepted {total['accepted']:,} + consolidated "
      f"duplicates {total['consolidated']} + quarantined {total['quarantined']} + excluded {excluded_total} + "
      f"undated {total['undated']} ({'balanced' if total['balanced'] else 'NOT BALANCED'}); plus "
      f"{total['records_without_any_value']} records without any value |")
    w(f"| Same-day collisions | {len(result.collisions)} signal-days: {len(consolidated)} consolidated "
      f"(identical values), {len(quarantined)} quarantined (conflicting values, masked), {len(no_value)} without "
      f"a numerical value |")
    if refs is not None:
        a = {r["group_id"]: r for r in extra["coverage_groups"]}["ALL"]
        w(f"| Reference coverage (observed cells) | clinical reference interval {a['clinical_reference_cells']:,} "
          f"({pct1(a['clinical_reference_cells'], a['observed_cells'])}); unconfirmed type "
          f"{a['unconfirmed_type_cells']}; detection limit {a['detection_limit_cells']}; none "
          f"{a['status_none']:,}; invalid {a['status_invalid']} |")
    else:
        w(f"| Reference coverage | not produced in this run ({extra['reference_error']}); section 10 |")
    w(f"| Contract validation | {n_passed} of {n_checks} checks passed (section 13) |")
    w("| Input files unchanged | yes: SHA-256 identical before reading and before publication |\n")

    w("## 2. Inputs\n")
    w("| Group | File | Data records | Blank lines | Comment rows | SHA-256 |\n|---|---|---|---|---|---|")
    for code in GROUP_ORDER:
        t = result.tables[code]
        w(f"| {t.spec.display} | `{md_escape(t.path)}` | {len(t.records)} | {len(t.blank_lines)} | "
          f"{len(t.comment_rows)} | `{result.input_hashes[code]}` |")
    w("\nThe accepted selection is unchanged: groups B, C, D, F and F′ with the same files and column roles as the "
      "previous generation. Group A (MRI/PET volume arrays) and group E (vaccine T-cell tensors) stay excluded. "
      "The dataset and earlier generations were not modified; this generation is a new directory.\n")

    w("## 3. Calendar-day axis\n")
    w("- One row per calendar day from the earliest to the latest accepted observation (one that set `M` True), "
      "every day in between included, ascending.")
    w("- Dates are the observation, collection or acquisition dates of each file: `date` (B), `Date` (C, D) and "
      "`collection_date` (F, F′). Report and file dates are never used.")
    w("- Only full calendar dates (`YYYY-MM-DD`) are placed; the original string and its precision are kept in "
      "`provenance.csv` (`original_timestamp`, `timestamp_precision`). Unresolved dates are listed in "
      "`undated_observations.csv` (section 8), never approximated.")
    w("- No interpolation, imputation or alignment across dates.\n")

    w("## 4. Signal axis\n")
    w("Each column is one measurement identity, stable across dates: its group and every identity field the "
      "source provides (unit, lab/assay, assay version, site/device, ECG lead, LOINC, variant fields). Variables "
      "are never combined because their names or dimensions match. `feature_id` is `<group_id>-<first 12 hex of "
      "SHA-256(canonical identity)>`, so it does not depend on the date span, the column order or other "
      "features; it equals `base_feature_id` of the previous generation, whose `-rN` repeat columns no longer "
      "exist. Columns are ordered by group (B, C, D, F, Fp), then by identity. Same-day repeats are consolidated "
      "or quarantined (section 9). A column exists for every identity with at least one dated numerical "
      "observation, even if all of its cells end up masked.\n")
    w("| Contract column (`features.csv`) | Source |\n|---|---|")
    w("| `group_id` | group code: `B`, `C`, `D`, `F`, `Fp` (F′); `group_label` holds the display name |")
    w("| `variable_name` | lab `Test` (C); source column name (B, D, F, F′) |")
    w("| `unit` | lab `Unit` (C); documented unit of the source column (B, D, F, F′); blank when the source has none |")
    w("| `assay_id` | `Lab` (C); ECG `Type` (D); `assay` (F, F′); blank for B |")
    w("| `assay_version` | `assay_version` (F); blank elsewhere |")
    w("\nFurther identity fields are extra columns: `site_or_device`, `loinc`, `estimate_lead`, `gene`, "
      "`protein_change`, `dna_change`, `transcript`, `alteration_type`; `identity_json` is the canonical key.\n")
    w("A value is numerical only when it is a plain decimal number (optional sign and exponent). Censored "
      "values such as `<0.5`, text and categorical values get no numerical encoding; they stay padding and are "
      "listed with their reason. Blank cells in wide tables mean *not measured*.\n")

    w("## 5. Signals and missingness by group\n")
    w("| Group | Signals | Without accepted observation | Observed elements | Padded elements | Missingness |"
      "\n|---|---|---|---|---|---|")
    for code, a_, b_ in spans:
        n = b_ - a_
        obs = int(M[:, a_:b_].sum()) if n else 0
        none = sum(1 for st in stats[a_:b_] if st["n_observed"] == 0)
        w(f"| {SPECS[code].display} · {SPECS[code].title} | {n} | {none} | {obs:,} | {D * n - obs:,} | "
          f"{pct(1 - obs / (D * n)) if n else '—'} |")
    counts = np.array([st["n_observed"] for st in stats])
    if len(counts):
        w(f"\nObserved elements per signal: min {counts.min()}, median {int(np.median(counts))}, max {counts.max()}; "
          f"{int(np.sum(counts == 1))} signals are observed on exactly one day. Per-signal values are in Appendix A "
          f"and `features.csv`.\n")
    if without:
        w("Signals without any accepted observation (every one of their cells was quarantined):\n")
        for ft in without:
            w(f"- `{ft.feature_id}` {md_escape(ft.label)}")
        w("")

    w("## 6. Record reconciliation\n")
    w("Every observation (record × observation column) has exactly one disposition: accepted (the only record of "
      "its cell), consolidated (identical same-day duplicate sharing one cell), quarantined (conflicting same-day "
      "values), excluded (not representable as a number) or undated. The table is `record_reconciliation.csv`.\n")
    w("| Group | Records | Observations | Accepted | Consolidated (cells) | Quarantined (cells) | Censored | Text | "
      "Categorical | Empty result | Undated | Observed cells | Balanced |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for code in GROUP_ORDER + ("ALL",):
        r = recon[code]
        name = SPECS[code].display if code in SPECS else "all"
        w(f"| {name} | {r['data_records']} | {r['observations']} | {r['accepted']} | {r['consolidated']} "
          f"({r['consolidated_cells']}) | {r['quarantined']} ({r['quarantined_cells']}) | {r['excluded_censored']} | "
          f"{r['excluded_text']} | {r['excluded_categorical']} | {r['excluded_empty_result']} | {r['undated']} | "
          f"{r['observed_cells']} | {'yes' if r['balanced'] else 'NO'} |")
    w(f"\nNon-finite numbers: {total['excluded_non_finite']}. Records without any observation value: "
      f"{total['records_without_any_value']}; comment rows: {total['comment_rows']}; blank lines: "
      f"{total['blank_lines']}. Records contributing at least one accepted value: "
      f"{total['records_with_accepted_value']} of {total['data_records']}.\n")

    w("## 7. Excluded and unrepresentable observations\n")
    w("None of these enters `X` (they stay padding, `M` False); each is listed with its source locator in "
      "`non_numeric_observations.csv` (dated) or `undated_observations.csv`.\n")
    reasons = Counter((o.spec.display, o.reason) for o in result.having(EXCLUDED))
    reasons.update((s.display, R_NO_VALUE) for s, *_ in result.empty_records)
    w("| Group | Reason | Count |\n|---|---|---|")
    for (g, r), n in sorted(reasons.items()):
        w(f"| {g} | {md_escape(r)} | {n} |")
    if not reasons:
        w("| — | none | 0 |")
    censored = [o for o in result.observations if o.reason == R_CENSORED]
    comp = Counter((o.spec.display, censored_parts(o.raw_value)[0]) for o in censored)
    w(f"\n**Censored values: {len(censored)}** ({sum(1 for o in censored if o.disposition == EXCLUDED)} dated, "
      f"{sum(1 for o in censored if o.disposition == UNDATED)} undated). A censored value is never read as an exact "
      "measurement of its limit; the expression, comparator and limit are kept in the audit lists (`raw_value`, "
      "`censor_comparator`, `censor_limit`). By group and comparator: " +
      (", ".join(f"{g} `{c}` {n}" for (g, c), n in sorted(comp.items())) or "none") +
      f". Censored values of a signal that has a column: {sum(1 for o in censored if o.key in result.col_of)}.\n")

    w("## 8. Unresolved dates\n")
    undated = result.having(UNDATED)
    if undated:
        w(f"{len(undated)} observations could not be placed on a calendar day; see `undated_observations.csv`.\n")
        w("| Group | Date problem | Count |\n|---|---|---|")
        for (g, r), n in sorted(Counter((o.spec.display, o.date_reason) for o in undated).items()):
            w(f"| {g} | {md_escape(r)} | {n} |")
        w("")
    else:
        w("None: every record in the five input files carries a full calendar date.\n")

    w("## 9. Same-day collisions\n")
    w("No same-day aggregation policy has been accepted, so none is applied. When one signal has several records "
      "with a value on the same day: identical numerical values share one cell and every record is kept in "
      "`provenance.csv` (consolidated); differing values, or a numerical value together with a censored or text "
      "value, make the cell ambiguous: it stays masked (`X` = 0, `M` False) and its numerical records are listed "
      "in `quarantined_observations.csv` (quarantined). Nothing is averaged, overwritten or dropped, and no "
      "replicate columns are created. Empty result records do not conflict. Every collision is in "
      "`collisions.csv`.\n")
    if result.collisions:
        w("| Group | Signal | Date | Outcome | Records | Distinct numbers | Identical records |"
          "\n|---|---|---|---|---|---|---|")
        for c in result.collisions:
            w(f"| {c['spec'].display} | {md_escape(c['label'])} | {c['date'].isoformat()} | {c['outcome']} | "
              f"{c['n_records']} ({c['n_non_numeric']} non-numeric) | {c['distinct_numeric_values']} | "
              f"{c['n_duplicate_records']}{' (all identical)' if c['exact_duplicates'] else ''} |")
        days = Counter(c["date"].isoformat() for c in quarantined)
        if days:
            top = ", ".join(f"{d} ({n})" for d, n in sorted(days.items(), key=lambda kv: (-kv[1], kv[0]))[:3])
            w(f"\nQuarantined cells by date, most frequent: {top}.\n")
        else:
            w("")
    else:
        w("None.\n")

    w("## 10. Reference metadata and coverage (no normalization)\n")
    if refs is None:
        w(f"The reference sidecars were not produced in this run ({extra['reference_error']}). They are audit "
          "files only: the dataset itself is complete and valid without them.\n")
    else:
        build_reference_section(w, refs, extra)

    w("## 11. Identity review items\n")
    w(f"Nothing here changes the arrays; these are identity questions for a human (`review_items.csv`). "
      f"**Conflicts ({len(conflicts)})**, in addition to the {len(quarantined)} quarantined cells of section 9.\n")
    if conflicts:
        w("| Type | Group | Description | Features |\n|---|---|---|---|")
        for i in conflicts:
            w(f"| `{i['item_type']}` | {SPECS[i['group']].display} | {md_escape(i['description'])} | "
              f"{md_escape('; '.join(i['labels']))} |")
        w("")
    w(f"**Informational ({len(infos)})**\n")
    w("| Type | Group | Items |\n|---|---|---|")
    for (t, g), n in sorted(Counter((i["item_type"], i["group"]) for i in infos).items()):
        w(f"| `{t}` | {SPECS[g].display} | {n} |")
    w("")

    w("## 12. Non-observation rows\n")
    any_rows = False
    for code in GROUP_ORDER:
        t = result.tables[code]
        for line, text in t.comment_rows:
            any_rows = True
            w(f"- {t.spec.display} `{md_escape(t.path)}` line {line} (comment, kept out of the data): "
              f"{md_escape(text)}")
        if t.blank_lines:
            any_rows = True
            w(f"- {t.spec.display} `{md_escape(t.path)}`: blank line(s) {', '.join(map(str, t.blank_lines))}")
    if not any_rows:
        w("None.")
    w("")

    w("## 13. Contract validation\n")
    w(f"The staged payload files were checked against `{SCHEMA_VERSION}`, then the manifest content against the "
      f"payloads; `manifest.json` was written last and the whole directory validated again from disk before the "
      f"atomic rename. A generation is published only if every check passes: {n_passed} of {n_checks}. Run "
      f"`python baseline/reorganize.py --validate <dataset directory>` to repeat the checks.\n")
    w("| Check | Result |\n|---|---|")
    for name, ok, detail in checks:
        w(f"| {md_escape(name)} | {'pass' if ok else 'FAIL: ' + md_escape(detail)} |")
    w("")

    w("## 14. Limitations\n")
    w("- Structure only: raw values, no normalization (`normalization = none`), no unit conversion, "
      "interpolation, imputation, aggregation or medical assessment. Units differ between columns.")
    w("- Padding and genuine zeros both store 0 in `X`; only `M` tells them apart.")
    w("- Quarantined cells carry no value in `X` until a human resolves the conflict; their records are kept.")
    w("- Lab signals are keyed by lab, test name, LOINC and unit exactly as written; equivalent tests under "
      "different names or labs stay separate (`shared_loinc`, `differs_only_by_assay`).")
    w("- Reference metadata uses only fields of the accepted tables. Possible decision thresholds are unconfirmed "
      "because the original lab reports are not in the dataset.")
    w("- `days_since_baseline`, `test_number`, QC flags and assay limits are metadata (in `record_context`), not "
      "observations.\n")

    w("## 15. Privacy\n")
    w("All inputs and outputs stay in the local environment, in a git-ignored directory; nothing is uploaded or "
      "published. Terminal output carries counts only.\n")

    w("## 16. Files\n")
    files = [("observations.npy", "contract: X, float64, [D, S]"), ("mask.npy", "contract: M, bool, [D, S]"),
             ("timestamps.csv", "contract: row_index → date; plus observed count and groups per day"),
             ("features.csv", "contract: column_index → signal identity; plus identity fields and missingness"),
             ("provenance.csv", "contract: every record behind every M = True cell; plus value, raw value, "
                                "disposition and record metadata"),
             (MANIFEST_FILE, "contract: schema, shape, dtypes, normalization, SHA-256 of the five payload files"),
             (REPORT_FILE, "this report"),
             (GENERATION_INFO_FILE, "generator version and hash, environment, input hashes, validation results"),
             ("collisions.csv", "every signal-day with several value records, and its outcome"),
             ("quarantined_observations.csv", "numerical records of masked, conflicting cells"),
             ("non_numeric_observations.csv", "dated observations not representable as numbers, with reasons; "
                                              "records without a value"),
             ("undated_observations.csv", "observations with ambiguous or unidentified dates"),
             ("record_reconciliation.csv", "dispositions per group; the accounting balance"),
             ("review_items.csv", "identity conflicts and merge candidates for human review")]
    if refs is not None:
        files += [("reference_metadata.csv", "reference kind, status and bounds per observed cell"),
                  ("reference_coverage_observations.csv", "reference coverage per group (observed cells)"),
                  ("reference_coverage_features.csv", "reference coverage per signal"),
                  ("reference_inventory.csv", "every distinct reference per signal with its date range")]
    heatmap_desc = {"mask_heatmap.png": "availability heatmap from M, every calendar day",
                    "mask_heatmap_observed_days.png": "the same, days with observations only"}
    files += [(name, heatmap_desc[name]) for name in extra["heatmaps"]]
    if extra["export_csv"]:
        files += [("observations.csv", "X as CSV (optional export)"), ("mask.csv", "M as CSV, 0/1 (optional export)")]
    w("| File | Content |\n|---|---|")
    for name, desc in files:
        w(f"| `{name}` | {desc} |")
    w("")
    if extra["heatmaps"]:
        w("### Heatmap legend\n")
        how = "matplotlib" if renderer == "matplotlib" else \
            "the built-in renderer (matplotlib not used), so the images carry no text"
        w(f"Drawn with {how}. Rows are signals, `column_index` 0 at the top; columns are days, `row_index` 0 at "
          "the left. A coloured cell is an observed element (`M` True) in its group's colour; white is padding "
          "(`M` False, quarantined cells included); dark horizontal lines separate the groups and the bar at the "
          "left repeats the group colour.")
        if renderer == "builtin":
            w("Each cell is 2 × 4 px in `mask_heatmap.png` (every calendar day) and 8 × 4 px in "
              "`mask_heatmap_observed_days.png` (observed days only, not evenly spaced in time). Tick marks under "
              "the image mark the first shown day of a new quarter; long ticks mark a new year.")
        w("\n| Group | Colour | Signal rows (`column_index`) |\n|---|---|---|")
        for code, a_, b_ in spans:
            f_rows = f"{a_}–{b_ - 1}" if b_ > a_ else "none"
            w(f"| {SPECS[code].display} · {SPECS[code].title} | `{SPECS[code].color}` | {f_rows} |")
        w("")

    w("## Appendix A. Signals\n")
    w("| column_index | feature_id | Label | Observed | Missingness | Quarantined cells | First | Last |"
      "\n|---|---|---|---|---|---|---|---|")
    for j, (ft, st) in enumerate(zip(features, stats)):
        w(f"| {j} | `{ft.feature_id}` | {md_escape(ft.label)} | {st['n_observed']} | {pct(st['missingness'])} | "
          f"{st['n_quarantined_cells']} | {st['first']} | {st['last']} |")
    w("")
    return "\n".join(L)


def build_reference_section(w, refs: list, extra: dict) -> None:
    cov = {r["group_id"]: r for r in extra["coverage_groups"]}
    a = cov["ALL"]
    w("`reference_metadata.csv` has one row per observed cell (`M` True), keyed by `row_index` and "
      "`column_index`, with `reference_kind`, `reference_status` (BOTH, UPPER_ONLY, LOWER_ONLY, NONE, INVALID), "
      "bounds, inclusivity where the source states it, unit, source locator, reason and flags. Unavailable "
      "bounds are blank; a one-sided reference leaves the other side undefined; `reference_kind` is blank when "
      "the status is NONE. Reference information never changes `M`, and no value is scaled, clipped or "
      "transformed.\n")
    w("**Reused investigation.** The parsing rules, unit check, boundary types and flags come from the completed "
      "reference investigation (`reference/investigate_references.py` v1.0.0, commit `94e0c71`, outputs in "
      "`outputs/reference_coverage/`), applied here to this generation's observed cells. Two deliberate "
      "differences: the inclusivity of `a-b` ranges is left blank because the source does not state it (the "
      "investigation assumed inclusive), and labelled ranges whose form matches a clinical decision threshold "
      "(lipids, HbA1c, eGFR, CRP, ApoB, Lp(a) …) get `reference_kind` `unknown` with flag "
      "`possible_decision_threshold`, so they are not counted as clinical reference intervals. Report-level "
      "limits that the investigation found in documents outside the accepted tables (ctDNA report PDFs, the "
      "scanned Tg reports, the physician lab-history sheet) are not attached to cells; see its report.\n")
    w("**Observation level** (observed cells only; padding is not counted)\n")
    w("| Group | Observed cells | Clinical reference interval | Both | Upper only | Lower only | Clinical, invalid | "
      "Unconfirmed type | Detection limit | None | Invalid (all kinds) |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for code in GROUP_ORDER + ("ALL",):
        r = cov[code]
        w(f"| {r['group_label']} | {r['observed_cells']:,} | {r['clinical_reference_cells']:,} "
          f"({pct1(r['clinical_reference_cells'], r['observed_cells'])}) | {r['clinical_both']:,} | "
          f"{r['clinical_upper_only']} | {r['clinical_lower_only']} | {r['clinical_invalid']} | "
          f"{r['unconfirmed_type_cells']} | {r['detection_limit_cells']} | {r['status_none']:,} | "
          f"{r['status_invalid']} |")
    labelled = a["clinical_reference_cells"] + a["unconfirmed_type_cells"]
    w(f"\nAny labelled lab range (clinical or unconfirmed type), comparable with the investigation's coverage: "
      f"{labelled:,} of {a['observed_cells']:,} observed cells ({pct1(labelled, a['observed_cells'])}). A detection "
      "limit (F′ `assay_stated_LOD_pct`) is recorded as `detection_limit` and never counts as a clinical reference "
      "interval.\n")
    fcov = extra["coverage_features"]
    w("**Feature level**\n")
    w("| Group | Signals | Complete clinical coverage | Partial | None | No observed cells | Reference changes "
      "over time |\n|---|---|---|---|---|---|---|")
    for code in GROUP_ORDER + ("ALL",):
        rs = [r for r in fcov if code == "ALL" or r["group_id"] == code]
        cls = Counter(r["clinical_coverage"] for r in rs)
        name = SPECS[code].display if code in SPECS else "all"
        w(f"| {name} | {len(rs)} | {cls['complete']} | {cls['partial']} | {cls['none']} | "
          f"{cls['no observed cells']} | {sum(r['reference_changes_over_time'] == 'yes' for r in rs)} |")
    kinds = Counter((r["kind"] or "(blank)", r["status"]) for r in refs)
    w("\n**Boundary kinds and statuses (observed cells)**\n")
    w("| Kind | Status | Cells |\n|---|---|---|")
    for (k, s), n in sorted(kinds.items()):
        w(f"| `{k}` | {s} | {n:,} |")
    flags = Counter(f for r in refs for f in r["flags"])
    if flags:
        w("\n**Flags (observed cells; review prompts that change nothing)**\n")
        w("| Flag | Cells |\n|---|---|")
        for k, n in sorted(flags.items()):
            w(f"| `{k}` | {n} |")
    invalid = Counter((r["reason"], r["text"]) for r in refs if r["status"] == "INVALID")
    if invalid:
        w("\n**INVALID references**\n")
        w("| Reason | Reference text | Cells |\n|---|---|---|")
        for (why, text), n in sorted(invalid.items()):
            w(f"| {md_escape(why)} | `{md_escape(text)}` | {n} |")
    changing = sum(1 for r in fcov if r["reference_changes_over_time"] == "yes")
    w(f"\n{changing} signals carry more than one distinct reference over time (kept per observation, never "
      "merged); `reference_inventory.csv` lists every distinct reference of every signal with its first and last "
      "date. Coverage per signal is in `reference_coverage_features.csv`, per group in "
      "`reference_coverage_observations.csv`.\n")


# --------------------------------------------------------------------------- publication


def generation_hash(directory: str, pending: dict | None = None) -> str:
    """Content identity of a staged generation: SHA-256 over (name, SHA-256) of its files except the report,
    plus `pending` files not written yet. generation.json carries the generator hash and environment, so a
    different script or environment gives a different identity even for identical payloads."""
    entries = {name: sha256_file(os.path.join(directory, name)) for name in os.listdir(directory)
               if name != REPORT_FILE}
    entries.update(pending or {})
    digest = hashlib.sha256()
    for name in sorted(entries):
        digest.update(f"{name}\t{entries[name]}\n".encode("utf-8"))
    return digest.hexdigest()


def same_files(a: str, b: str) -> bool:
    names = sorted(os.listdir(a))
    return names == sorted(os.listdir(b)) and all(
        sha256_file(os.path.join(a, n)) == sha256_file(os.path.join(b, n)) for n in names)


def set_latest(datasets_dir: str, name: str) -> None:
    """Point <datasets-dir>/LATEST at a generation (atomic replace; left alone when it already does)."""
    path = os.path.join(datasets_dir, LATEST_FILE)
    try:
        with open(path, encoding="utf-8", newline="") as fh:
            if fh.read() == name + "\n":
                return
    except OSError:
        pass
    tmp = os.path.join(datasets_dir, f".{LATEST_FILE}.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(name + "\n")
    os.replace(tmp, path)


def publish(result: Result, datasets_dir: str, export_csv: bool, renderer: str, auto: bool, inputs_unchanged) -> dict:
    """Stage, validate, write the manifest last, then rename atomically. Nothing is published on failure."""
    os.makedirs(datasets_dir, exist_ok=True)
    staging = os.path.join(datasets_dir, f".staging-{os.getpid()}-{uuid.uuid4().hex[:12]}")
    os.mkdir(staging)
    try:
        extra = write_payloads(result, staging)
        extra.update(write_audit(result, staging, export_csv))
        extra["export_csv"] = export_csv
        refs, extra["reference_error"] = None, ""
        try:
            refs = reference_rows(result)
            extra.update(write_reference_sidecars(result, staging, refs))
        except Exception as exc:                  # noqa: BLE001 - audit sidecars never block publication
            refs, extra["reference_error"] = None, type(exc).__name__
            for name in REFERENCE_FILES:
                if os.path.exists(os.path.join(staging, name)):
                    os.remove(os.path.join(staging, name))
            print(f"warning: the reference sidecars were not produced ({type(exc).__name__}); "
                  "the dataset is published without them", file=sys.stderr)
        extra["renderer"], extra["heatmaps"] = draw_heatmaps(result, extra["spans"], staging, renderer, auto)

        staged = validate_dataset(staging, expect_manifest=False)
        if not all_passed(staged):
            raise ValidationFailed(staged)
        manifest = build_manifest(staging, result.M.shape)
        content = manifest_bytes(manifest)
        manifest_sha = hashlib.sha256(content).hexdigest()
        checks = validate_dataset(staging, manifest=json.loads(content.decode("utf-8")))
        if not all_passed(checks):
            raise ValidationFailed(checks)
        if extra["renderer"] == "matplotlib":
            renderer_text = f"matplotlib {sys.modules['matplotlib'].__version__}"
        else:
            renderer_text = extra["renderer"]
        info = {
            "schema_version": SCHEMA_VERSION,
            "generator": {"script": "baseline/reorganize.py", "version": SCRIPT_VERSION,
                          "sha256": sha256_file(os.path.abspath(__file__))},
            "environment": {"python": platform.python_version(), "numpy": np.__version__,
                            "heatmap_renderer": renderer_text},
            "options": {"export_csv": export_csv, "heatmaps": extra["heatmaps"]},
            "inputs": [{"group_id": c, "path": SPECS[c].path, "sha256": result.input_hashes[c]} for c in GROUP_ORDER],
            "manifest_sha256": manifest_sha,
            "dataset": {"shape": [int(v) for v in result.M.shape], "first_date": result.dates[0].isoformat(),
                        "last_date": result.dates[-1].isoformat(), "observed_elements": int(result.M.sum()),
                        "days_with_observations": int(result.M.any(axis=1).sum())},
            "reference_sidecars": "complete" if refs is not None else f"not produced ({extra['reference_error']})",
            "validation": {"checks": len(checks), "passed": sum(ok for _, ok, _ in checks),
                           "results": [{"check": n, "passed": ok} for n, ok, _ in checks]},
        }
        with open(os.path.join(staging, GENERATION_INFO_FILE), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
        name = GENERATION_PREFIX + generation_hash(staging, {MANIFEST_FILE: manifest_sha})[:16]
        final = os.path.join(datasets_dir, name)
        with open(os.path.join(staging, REPORT_FILE), "w", encoding="utf-8", newline="\n") as fh:
            fh.write(build_report(result, extra, refs, final, checks, manifest_sha))
        with open(os.path.join(staging, MANIFEST_FILE), "wb") as fh:      # the completion marker, written last
            fh.write(content)
        on_disk = validate_dataset(staging)
        if not all_passed(on_disk):
            raise ValidationFailed(on_disk)
        if not inputs_unchanged():
            raise StructureError("an input file changed during the run; nothing was published")
        status = "published"
        if os.path.exists(final):
            if not same_files(staging, final):
                raise StructureError(f"{final} exists with different content; published generations are never "
                                     "rewritten")
            shutil.rmtree(staging)
            status = "already published with identical content (not rewritten)"
        else:
            try:
                os.rename(staging, final)          # atomic on the same filesystem
            except OSError:
                if not (os.path.isdir(final) and same_files(staging, final)):
                    raise
                shutil.rmtree(staging)            # a concurrent identical run published it first
                status = "already published with identical content (not rewritten)"
        set_latest(datasets_dir, name)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"name": name, "path": final, "status": status, "manifest_sha256": manifest_sha, "checks": checks,
            "post_checks": validate_dataset(final), "extra": extra, "refs": refs}


# --------------------------------------------------------------------------- main


def run(data_dir: str, datasets_dir: str, export_csv: bool = False, plots: bool = True, renderer: str = "auto"):
    data_real = os.path.realpath(data_dir)
    datasets_real = os.path.realpath(datasets_dir)
    if not os.path.isdir(data_real):
        raise StructureError(f"dataset directory not found: {data_dir}")
    if datasets_real == data_real or datasets_real.startswith(data_real + os.sep):
        raise StructureError("the datasets directory must be outside the dataset directory")
    if os.path.exists(datasets_real) and not os.path.isdir(datasets_real):
        raise StructureError(f"datasets path exists and is not a directory: {datasets_dir}")
    if any(os.path.exists(os.path.join(datasets_real, n)) for n in ("observations.npy", MANIFEST_FILE)):
        raise StructureError("the datasets directory holds a dataset itself; give the parent directory of the "
                             "generations instead (published generations are never modified)")
    chosen = resolve_renderer(plots, renderer)    # e.g. matplotlib requested but missing: fail before any write
    for code in GROUP_ORDER:                      # fail early on missing files, before hashing
        if not os.path.isfile(os.path.join(data_real, SPECS[code].path)):
            raise StructureError(f"group {SPECS[code].display}: expected file not found: {SPECS[code].path}")

    def hashes():
        return {code: sha256_file(os.path.join(data_real, SPECS[code].path)) for code in GROUP_ORDER}

    before = hashes()
    result = reorganize(data_real)                # reads and validates everything before any write
    result.input_hashes = before
    pub = publish(result, datasets_real, export_csv, chosen, renderer == "auto", lambda: hashes() == before)
    return result, pub


def summarize(result: Result, pub: dict) -> str:
    D, S = result.M.shape
    observed = int(result.M.sum())
    per_group = Counter(ft.spec.code for ft in result.features)
    records = sum(len(t.records) for t in result.tables.values())
    comments = sum(len(t.comment_rows) for t in result.tables.values())
    blanks = sum(len(t.blank_lines) for t in result.tables.values())
    recon = {r["group_id"]: r for r in pub["extra"]["reconciliation"]}["ALL"]
    without = sum(1 for st in pub["extra"]["stats"] if st["n_observed"] == 0)
    outcomes = Counter(c["outcome"] for c in result.collisions)
    days = int(result.M.any(axis=1).sum())
    checks, post = pub["checks"], pub["post_checks"]
    if pub["refs"] is not None:
        cov = {r["group_id"]: r for r in pub["extra"]["coverage_groups"]}["ALL"]
        reference = (f"reference coverage of observed cells: clinical reference interval "
                     f"{cov['clinical_reference_cells']} ({pct1(cov['clinical_reference_cells'], cov['observed_cells'])})"
                     f", unconfirmed type {cov['unconfirmed_type_cells']}, detection limit "
                     f"{cov['detection_limit_cells']}, none {cov['status_none']}, invalid {cov['status_invalid']}")
    else:
        reference = f"reference sidecars: not produced ({pub['extra']['reference_error']})"
    lines = [
        f"PatternMash data preparation v{SCRIPT_VERSION} ({SCHEMA_VERSION})",
        f"validated {len(result.tables)} input files: {records} data records, {comments} comment rows, "
        f"{blanks} blank line{'' if blanks == 1 else 's'}",
        f"shape [D, S] = [{D}, {S}] ({result.dates[0].isoformat()} to {result.dates[-1].isoformat()}); "
        f"days with observations {days}, empty days {D - days}",
        "signals per group: " + ", ".join(f"{SPECS[c].display} {per_group.get(c, 0)}" for c in GROUP_ORDER) +
        f" ({without} without any accepted observation)",
        f"observed elements {observed}; padded {D * S - observed}; sparsity {100 * (1 - observed / (D * S)):.3f}%",
        f"observations {recon['observations']}: accepted {recon['accepted']}, consolidated {recon['consolidated']} "
        f"({recon['consolidated_cells']} cells), quarantined {recon['quarantined']} ({recon['quarantined_cells']} "
        f"cells), excluded {sum(v for k, v in recon.items() if k.startswith('excluded_'))} (censored "
        f"{recon['excluded_censored']}), undated {recon['undated']}; records without value "
        f"{recon['records_without_any_value']}; balanced: {'yes' if recon['balanced'] else 'NO'}",
        f"same-day collisions {len(result.collisions)}: consolidated {outcomes['duplicates_consolidated']}, "
        f"quarantined {outcomes['conflict_quarantined']}, without numerical value {outcomes['no_numerical_value']}",
        reference,
        f"contract validation: {sum(ok for _, ok, _ in checks)}/{len(checks)} before publication, "
        f"{sum(ok for _, ok, _ in post)}/{len(post)} after",
        "input files unchanged: yes",
        f"{pub['status']}: {pub['path']}",
        f"manifest.json sha256 {pub['manifest_sha256']}",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PatternMash data preparation: publish a validated "
                                                 f"{SCHEMA_VERSION} generation.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                        help="dataset directory, read-only (default: <repository>/data)")
    parser.add_argument("--datasets-dir", default=DEFAULT_DATASETS_DIR,
                        help="parent directory of the published generations; must be outside the dataset "
                             "(default: <repository>/outputs/datasets)")
    parser.add_argument("--export-csv", action="store_true", help="also write observations.csv and mask.csv")
    parser.add_argument("--no-plots", action="store_true", help="skip the availability heatmaps")
    parser.add_argument("--plot-renderer", choices=RENDERERS, default="auto",
                        help="heatmap renderer; auto uses matplotlib when it is installed, otherwise the "
                             "built-in PNG writer (default: auto)")
    parser.add_argument("--validate", metavar="GENERATION_DIR",
                        help="validate an existing dataset directory against the contract, then exit")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.validate:
        checks = validate_dataset(args.validate)
        for name, ok, detail in checks:
            print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
        print(f"{sum(ok for _, ok, _ in checks)} of {len(checks)} checks passed")
        return 0 if all_passed(checks) else EXIT_INVALID
    try:
        result, pub = run(args.data_dir, args.datasets_dir, args.export_csv, not args.no_plots, args.plot_renderer)
    except StructureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_STRUCTURE
    except ValidationFailed as exc:
        print("error: contract validation failed; nothing was published", file=sys.stderr)
        for name, ok, detail in exc.checks:
            if not ok:
                print(f"FAIL  {name}  ({detail})", file=sys.stderr)
        return EXIT_INVALID
    print(summarize(result, pub))
    return 0


if __name__ == "__main__":
    sys.exit(main())
