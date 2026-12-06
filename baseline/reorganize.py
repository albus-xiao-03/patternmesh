#!/usr/bin/env python3
"""PatternMash — baseline data reorganization (stage 1: structure only, no modelling).

Reorganizes the selected temporal data groups of the case dataset into two
tensors of identical shape (T, F):

    X   observations.npy   float64   the numerical observation; 0 where nothing was observed
    M   mask.npy           bool      True only where X holds a genuine numerical observation

T is every calendar day from the earliest to the latest dated observation of the
included groups. F is every numerical observation variable; variables are split
by source, unit, assay and assay version, so no column mixes incompatible values.

Included groups: B (per-scan volumes), C (lab results), D (ECG), F (ctDNA tests),
F′ (ctDNA variants). Excluded: A (MRI/PET volumes), E (vaccine T-cell responses).

Usage (from any directory; by default the repository's data/ is read and
outputs/baseline/ is written, both located relative to this file):
    python baseline/reorganize.py [--data-dir DATA] [--out-dir OUT] [--export-csv] [--force]
                                  [--no-plots] [--plot-renderer {auto,matplotlib,builtin}]

Requirements: Python 3.8+ and NumPy; everything else is the standard library.
matplotlib is optional: without it the two heatmaps are drawn by a built-in PNG
writer (no text in the image; the report carries the legend). pandas and PyTorch
are not needed; the tensors load into PyTorch with torch.from_numpy(np.load(path)).

Guarantees:
  * The dataset is opened read-only and its input files are hashed before and
    after the run; the run fails if any of them changed.
  * No normalization, standardization, interpolation, imputation, smoothing,
    feature extraction, outlier removal or merging of variables.
  * Every non-empty observation cell ends up in exactly one place: the tensor
    (with a provenance row), the non-numeric report or the undated report.
  * Terminal output carries counts only, never raw values.
  * Outputs carry no wall-clock timestamps: repeated runs on unchanged inputs
    are byte-identical. No network access is needed.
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
import struct
import sys
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

SCRIPT_VERSION = "1.1.0"
EXIT_STRUCTURE = 2

# Default locations, relative to the repository that contains baseline/reorganize.py.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_DIR = os.path.join(REPO_ROOT, "data")
DEFAULT_OUT_DIR = os.path.join(REPO_ROOT, "outputs", "baseline")

# Order in which identity fields enter a feature's canonical key.
IDENTITY_FIELDS = (
    "assay", "assay_version", "site_or_device", "variable", "unit", "loinc",
    "estimate_lead", "gene", "protein_change", "dna_change", "transcript", "alteration_type",
)

R_CENSORED = "censored value (comparison qualifier, not a single number)"
R_TEXT = "non-numeric text in a numeric column"
R_NONFINITE = "non-finite number"
R_EMPTY_RESULT = "empty result value in a result record"
R_CATEGORICAL = "categorical observation column (no numerical encoding applied)"
R_NO_VALUE = "record without any observation value"


class StructureError(Exception):
    """An unsupported structural inconsistency in the inputs or the arguments."""


# --------------------------------------------------------------------------- group specifications


@dataclass(frozen=True)
class GroupSpec:
    code: str                       # ASCII code used in feature ids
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
        color="#ee7fac",
    ),
}


def _check_specs() -> None:
    """Every header column must have exactly one role, so no column is ignored silently."""
    for spec in SPECS.values():
        roles = [spec.date_column, *(c for c, _ in spec.key_fields), *(c for c, _ in spec.numeric_columns),
                 *spec.categorical_columns, *spec.metadata_columns]
        if spec.long_value_column:
            roles.append(spec.long_value_column)
        if len(roles) != len(set(roles)) or set(roles) != set(spec.columns):
            raise AssertionError(f"group spec {spec.code}: every column must have exactly one role")


_check_specs()

# --------------------------------------------------------------------------- parsing helpers

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
NUMERIC_RE = re.compile(_NUMBER)
CENSORED_RE = re.compile(r"(?:<=|>=|<|>|≤|≥)\s*" + _NUMBER + r"\s*%?")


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


def base_feature_id(key: tuple) -> str:
    return f"{key[0][1]}-{hashlib.sha256(canonical_json(key).encode('utf-8')).hexdigest()[:12]}"


def slot_feature_id(base_id: str, slot: int) -> str:
    return base_id if slot == 1 else f"{base_id}-r{slot}"


def feature_label(spec: GroupSpec, identity: dict, slot: int = 1) -> str:
    variable = identity.get("variable", "")
    unit = identity.get("unit", "") or "no unit"
    if spec.code == "C":
        text = f"{spec.display} · {variable} [{unit}] · {identity['assay']} · LOINC {identity['loinc'] or '—'}"
    elif spec.code == "Fp":
        variant = " ".join(x for x in (identity["gene"], identity["protein_change"], identity["dna_change"],
                                       identity["transcript"]) if x)
        text = (f"{spec.display} · {variant} ({identity['alteration_type'] or 'type n/a'}) · "
                f"{variable} [{unit}] · {identity['assay']}")
    else:
        parts = [f"{spec.display} · {variable} [{unit}]"]
        parts += [identity[k] for k in ("assay", "assay_version", "site_or_device") if identity.get(k)]
        if identity.get("estimate_lead"):
            parts.append(f"lead {identity['estimate_lead']}")
        text = " · ".join(parts)
    return text + (f" · repeat {slot}" if slot > 1 else "")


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
    slot: int = 0


@dataclass
class Feature:
    spec: GroupSpec
    key: tuple
    identity: dict
    column: str
    col_index: int
    slot: int
    base_id: str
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
    placed: list
    non_numeric: list
    undated: list
    empty_records: list
    collisions: list
    review_items: list
    input_hashes: dict = field(default_factory=dict)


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

    undated = [o for o in all_obs if o.date is None]
    dated = [o for o in all_obs if o.date is not None]
    numeric = [o for o in dated if o.kind == "numeric"]
    non_numeric = [o for o in dated if o.kind == "non_numeric"]
    if not dated:
        raise StructureError("no observation with a full calendar date was found")

    # ---- chronological index: every calendar day from the first to the last dated observation
    start = min(o.date for o in dated)
    end = max(o.date for o in dated)
    dates = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]

    # ---- repeat slots: k-th numeric observation of a feature on one date, in source order
    by_key_date = defaultdict(list)
    for o in numeric:
        by_key_date[(o.key, o.date)].append(o)
    max_slot, first_obs = defaultdict(int), {}
    for (key, _), lst in by_key_date.items():
        lst.sort(key=lambda o: (o.record.record_no, o.col_index))
        for slot, o in enumerate(lst, 1):
            o.slot = slot
        max_slot[key] = max(max_slot[key], len(lst))
        first_obs.setdefault(key, lst[0])

    features = []
    for key, n_slots in max_slot.items():
        o = first_obs[key]
        base_id = base_feature_id(key)
        for slot in range(1, n_slots + 1):
            features.append(Feature(o.spec, key, o.identity, o.column, o.col_index, slot, base_id,
                                    slot_feature_id(base_id, slot), feature_label(o.spec, o.identity, slot),
                                    sort_key(o.spec, o.identity, o.col_index)))
    features.sort(key=lambda ft: (GROUP_ORDER.index(ft.spec.code), ft.sort, ft.slot))
    ids = [ft.feature_id for ft in features]
    if len(ids) != len(set(ids)):
        raise StructureError("feature identifier collision (hash prefix clash); identifiers would not be unique")
    base_ids = {}
    for o in all_obs:
        if base_ids.setdefault(base_feature_id(o.key), o.key) != o.key:
            raise StructureError("base feature identifier collision (hash prefix clash)")

    # ---- tensors
    T, F = len(dates), len(features)
    t_index = {d: i for i, d in enumerate(dates)}
    f_index = {(ft.key, ft.slot): j for j, ft in enumerate(features)}
    X = np.zeros((T, F), dtype=np.float64)
    M = np.zeros((T, F), dtype=bool)
    for o in numeric:
        t, j = t_index[o.date], f_index[(o.key, o.slot)]
        if M[t, j]:
            raise StructureError("internal error: two observations mapped to one tensor element")
        X[t, j] = o.value
        M[t, j] = True

    # ---- self-checks (spec §5–§6, §8)
    assert X.shape == M.shape and X.ndim == 2
    assert int(M.sum()) == len(numeric)
    assert not np.any(X[~M])
    assert len(numeric) + len(non_numeric) + len(undated) == len(all_obs)

    collisions = find_collisions(dated, t_index)
    review_items = find_review_items(tables, all_obs, features)
    placed = sorted(numeric, key=lambda o: (t_index[o.date], f_index[(o.key, o.slot)]))
    return Result(tables, dates, features, X, M, placed, non_numeric, undated, empty_records, collisions, review_items)


def find_collisions(dated: list, t_index: dict) -> list:
    groups = defaultdict(list)
    for o in dated:
        groups[(o.key, o.date)].append(o)
    out = []
    for (key, date), lst in groups.items():
        if len(lst) < 2:
            continue
        lst = sorted(lst, key=lambda o: (o.record.record_no, o.col_index))
        nums = [o for o in lst if o.kind == "numeric"]
        out.append({
            "spec": lst[0].spec, "key": key, "base_id": base_feature_id(key),
            "label": feature_label(lst[0].spec, lst[0].identity), "date": date, "t_index": t_index[date],
            "n_records": len(lst), "n_numeric": len(nums), "n_non_numeric": len(lst) - len(nums),
            "feature_ids": [slot_feature_id(base_feature_id(key), o.slot) for o in nums],
            "lines": [o.record.line_no for o in lst],
            "values_identical": (len({o.value for o in nums}) == 1) if len(nums) > 1 else None,
            "exact_duplicates": len({o.record.raw for o in lst}) == 1,
            "n_duplicate_records": len(lst) - len({o.record.raw for o in lst}),
        })
    out.sort(key=lambda c: (GROUP_ORDER.index(c["spec"].code), c["date"], c["label"]))
    return out


def find_review_items(tables: dict, all_obs: list, features: list) -> list:
    """Identity questions a human should decide; nothing here changes the tensors."""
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
        items.append({"severity": severity, "item_type": item_type, "group": SPECS[code].display,
                      "description": description, "base_ids": [base_feature_id(k) for k in keys],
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
                "Variable has no dated numerical observation, so it has no tensor column; "
                "its values are in non_numeric_observations.csv or undated_observations.csv.", [k])
    return items


# --------------------------------------------------------------------------- output


ARTIFACTS = ("observations.npy", "mask.npy", "timestamps.csv", "features.csv", "provenance.csv",
             "preprocessing_report.md", "non_numeric_observations.csv", "undated_observations.csv",
             "collisions.csv", "review_items.csv", "mask_heatmap.png", "mask_heatmap_observed_days.png",
             "observations.csv", "mask.csv")


def fmt_float(x: float) -> str:
    return repr(float(x))


def ctx_json(spec: GroupSpec, rec: Record) -> str:
    return json.dumps({c: rec.fields[c] for c in spec.metadata_columns}, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def write_table(path: str, columns: list, rows: list) -> None:
    """UTF-8 CSV with a header row, minimal quoting and '\\n' line ends."""
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(list(columns))
        writer.writerows(["" if v is None else str(v) for v in row] for row in rows)


def feature_stats(result: Result) -> list:
    T = len(result.dates)
    stats = []
    for j, ft in enumerate(result.features):
        col = result.M[:, j]
        n = int(col.sum())
        idx = np.flatnonzero(col)
        stats.append({"n_observed": n, "n_padded": T - n, "sparsity": 1 - n / T,
                      "first": result.dates[idx[0]].isoformat() if n else "",
                      "last": result.dates[idx[-1]].isoformat() if n else ""})
    return stats


def group_spans(features: list) -> list:
    spans, start = [], 0
    for code in GROUP_ORDER:
        n = sum(1 for ft in features if ft.spec.code == code)
        spans.append((code, start, start + n))
        start += n
    return spans


def write_outputs(result: Result, out_dir: str, export_csv: bool) -> dict:
    X, M, dates, features = result.X, result.M, result.dates, result.features
    np.save(os.path.join(out_dir, "observations.npy"), X, allow_pickle=False)
    np.save(os.path.join(out_dir, "mask.npy"), M, allow_pickle=False)

    spans = group_spans(features)
    row_groups = []
    for t in range(len(dates)):
        row_groups.append(";".join(SPECS[c].display for c, a, b in spans if b > a and M[t, a:b].any()))
    write_table(os.path.join(out_dir, "timestamps.csv"),
                ["t_index", "date", "date_precision", "n_observed", "groups_observed"],
                [[t, d.isoformat(), "day", int(M[t].sum()), row_groups[t]] for t, d in enumerate(dates)])

    stats = feature_stats(result)
    fcols = ["f_index", "feature_id", "base_feature_id", "repeat_slot", "group", "label", *IDENTITY_FIELDS,
             "source_file", "source_column", "n_observed", "n_padded", "sparsity", "first_observed",
             "last_observed", "identity_json"]
    frows = []
    for j, (ft, st) in enumerate(zip(features, stats)):
        frows.append([j, ft.feature_id, ft.base_id, ft.slot, ft.spec.display, ft.label,
                      *(ft.identity.get(k, "") for k in IDENTITY_FIELDS), ft.spec.path, ft.column,
                      st["n_observed"], st["n_padded"], f"{st['sparsity']:.6f}", st["first"], st["last"],
                      canonical_json(ft.key)])
    write_table(os.path.join(out_dir, "features.csv"), fcols, frows)

    t_index = {d: i for i, d in enumerate(dates)}
    f_index = {(ft.key, ft.slot): j for j, ft in enumerate(features)}
    prow = []
    for o in result.placed:
        t, j = t_index[o.date], f_index[(o.key, o.slot)]
        prow.append([t, j, features[j].feature_id, o.spec.display, o.date.isoformat(), o.raw_date, o.precision,
                     fmt_float(o.value), o.raw_value, o.spec.path, o.record.record_no, o.record.line_no, o.column,
                     o.slot, ctx_json(o.spec, o.record)])
    write_table(os.path.join(out_dir, "provenance.csv"),
                ["t_index", "f_index", "feature_id", "group", "date", "original_date", "date_precision", "value",
                 "raw_value", "source_file", "source_record", "source_line", "source_column", "repeat_slot",
                 "record_context"], prow)

    base_col = {}
    for j, ft in enumerate(features):
        if ft.slot == 1:
            base_col[ft.key] = j
    nrows = []
    for o in sorted(result.non_numeric, key=lambda o: (GROUP_ORDER.index(o.spec.code), o.record.record_no,
                                                       o.col_index)):
        nrows.append([o.spec.display, base_feature_id(o.key), o.key in base_col, base_col.get(o.key, ""),
                      t_index[o.date], o.date.isoformat(), o.raw_date, o.precision, feature_label(o.spec, o.identity),
                      o.raw_value, o.reason, o.spec.path, o.record.record_no, o.record.line_no, o.column,
                      ctx_json(o.spec, o.record)])
    for spec, rec, date, precision, _ in result.empty_records:
        nrows.append([spec.display, "", False, "", t_index.get(date, "") if date else "",
                      date.isoformat() if date else "", rec.fields[spec.date_column], precision,
                      "", "", R_NO_VALUE, spec.path, rec.record_no, rec.line_no, "", ctx_json(spec, rec)])
    write_table(os.path.join(out_dir, "non_numeric_observations.csv"),
                ["group", "base_feature_id", "has_tensor_column", "f_index_slot1", "t_index", "date",
                 "original_date", "date_precision", "variable_label", "raw_value", "reason", "source_file",
                 "source_record", "source_line", "source_column", "record_context"], nrows)

    urows = [[o.spec.display, base_feature_id(o.key), feature_label(o.spec, o.identity), o.raw_date, o.precision,
              o.date_reason, o.kind, o.raw_value, o.reason or "", o.spec.path, o.record.record_no, o.record.line_no,
              o.column, ctx_json(o.spec, o.record)]
             for o in sorted(result.undated, key=lambda o: (GROUP_ORDER.index(o.spec.code), o.record.record_no,
                                                           o.col_index))]
    write_table(os.path.join(out_dir, "undated_observations.csv"),
                ["group", "base_feature_id", "variable_label", "original_date", "date_precision", "date_reason",
                 "value_kind", "raw_value", "value_reason", "source_file", "source_record", "source_line",
                 "source_column", "record_context"], urows)

    write_table(os.path.join(out_dir, "collisions.csv"),
                ["group", "base_feature_id", "variable_label", "date", "t_index", "n_records", "n_numeric",
                 "n_non_numeric", "assigned_feature_ids", "source_lines", "numeric_values_identical",
                 "n_duplicate_records", "exact_duplicate_records"],
                [[c["spec"].display, c["base_id"], c["label"], c["date"].isoformat(), c["t_index"], c["n_records"],
                  c["n_numeric"], c["n_non_numeric"], ";".join(c["feature_ids"]),
                  ";".join(str(x) for x in c["lines"]),
                  "" if c["values_identical"] is None else c["values_identical"], c["n_duplicate_records"],
                  c["exact_duplicates"]]
                 for c in result.collisions])

    write_table(os.path.join(out_dir, "review_items.csv"),
                ["severity", "item_type", "group", "description", "n_features", "base_feature_ids", "labels"],
                [[i["severity"], i["item_type"], i["group"], i["description"], len(i["base_ids"]),
                  ";".join(i["base_ids"]), " ;; ".join(i["labels"])] for i in result.review_items])

    if export_csv:
        header = ["t_index", "date", *(ft.feature_id for ft in features)]
        with open(os.path.join(out_dir, "observations.csv"), "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(header)
            for t, d in enumerate(dates):
                w.writerow([t, d.isoformat(), *(fmt_float(x) for x in X[t])])
        with open(os.path.join(out_dir, "mask.csv"), "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(header)
            for t, d in enumerate(dates):
                w.writerow([t, d.isoformat(), *(int(x) for x in M[t])])
    return {"stats": stats, "spans": spans}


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
    """Pixel layout of the built-in heatmap. Cell (feature f, shown day i) covers rows row_top[f] to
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
    sub = M[rows].T                                       # features × shown days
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
    sub = M[rows].T                                       # features × time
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
        fig.text((left - 30) / W, label_px / H, f"{spec.display} · {spec.title}\n{n} feature{'s' if n != 1 else ''}",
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
        ax.set_xlabel(f"Calendar day (row index t of X and M), {dates[0].isoformat()} → {dates[-1].isoformat()}",
                      fontsize=10, color="#666666")
    ax.tick_params(colors="#c2c2c2", labelcolor="#666666")

    title = "Observation mask M — where X holds a genuine numerical observation"
    subtitle = (f"T = {len(dates)} days × F = {n_f} features · coloured = observed (M = 1) · "
                f"white = padding (M = 0) · lines separate the groups")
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


def build_report(result: Result, extra: dict, inputs_unchanged: bool, args_summary: str) -> str:
    X, M, dates, features = result.X, result.M, result.dates, result.features
    T, F = M.shape
    stats, spans = extra["stats"], extra["spans"]
    observed = int(M.sum())
    padded = T * F - observed
    rows_with_obs = int(M.any(axis=1).sum())
    n_slot = sum(1 for ft in features if ft.slot > 1)
    excluded = len(result.non_numeric) + len(result.undated) + len(result.empty_records)
    conflicts = [i for i in result.review_items if i["severity"] == "conflict"]
    infos = [i for i in result.review_items if i["severity"] == "info"]
    collision_obs = sum(c["n_records"] for c in result.collisions)
    exact_dup_records = sum(c["n_duplicate_records"] for c in result.collisions)
    L = []
    w = L.append

    w("# PatternMash — baseline data reorganization report\n")
    renderer = extra["renderer"]
    if renderer == "matplotlib":
        drawn = f"heatmaps: matplotlib {sys.modules['matplotlib'].__version__}"
    else:
        drawn = "heatmaps: built-in renderer" if renderer == "builtin" else "heatmaps: not drawn"
    w(f"Script `baseline/reorganize.py` v{SCRIPT_VERSION} · Python {platform.python_version()} · "
      f"NumPy {np.__version__} · {drawn}  ")
    w(f"Invocation: `{args_summary}`  ")
    w("This report contains statistics and identities only. Raw values are only in the tensors, "
      "`provenance.csv`, `non_numeric_observations.csv` and `undated_observations.csv`.\n")

    w("## 1. Result\n")
    w("| Item | Value |\n|---|---|")
    w(f"| Tensor shape `(T, F)` | `({T}, {F})` — `X` float64 (`observations.npy`), `M` bool (`mask.npy`) |")
    w(f"| Calendar days `T` | {T} ({dates[0].isoformat()} → {dates[-1].isoformat()}, one row per day) |")
    w(f"| Days containing genuine observations | {rows_with_obs} |")
    w(f"| Entirely empty rows | {T - rows_with_obs} |")
    w(f"| Features `F` | {F} ({F - n_slot} variables + {n_slot} repeat-slot columns) |")
    w(f"| Observed elements (`M = 1`) | {observed:,} |")
    w(f"| Padded elements (`M = 0`) | {padded:,} |")
    w(f"| Overall sparsity (padded share) | {pct(padded / (T * F))} |")
    w(f"| Genuine zero-valued observations (`X = 0`, `M = 1`) | {int(np.sum((X == 0) & M))} |")
    w(f"| Excluded or unrepresentable observations | {excluded} (non-numeric {len(result.non_numeric)}, "
      f"undated {len(result.undated)}, records without a value {len(result.empty_records)}) |")
    w(f"| Same-day collisions | {len(result.collisions)} feature-days, {collision_obs} observations "
      f"({exact_dup_records} exact duplicate record{'' if exact_dup_records == 1 else 's'}) |")
    w(f"| Review items | {len(conflicts)} conflicts, {len(infos)} informational |")
    w(f"| Input files unchanged after the run | {'yes (SHA-256 identical)' if inputs_unchanged else 'NO'} |\n")

    w("## 2. Inputs\n")
    w("| Group | File | Data records | Blank lines | Comment rows | SHA-256 |\n|---|---|---|---|---|---|")
    for code in GROUP_ORDER:
        t = result.tables[code]
        w(f"| {t.spec.display} | `{md_escape(t.path)}` | {len(t.records)} | {len(t.blank_lines)} | "
          f"{len(t.comment_rows)} | `{result.input_hashes[code]}` |")
    w("\nExcluded by scope: group A (MRI/PET volumes) and group E (vaccine T-cell responses). "
      "The dataset and the earlier grouping report were not modified.\n")

    w("## 3. Temporal dimension\n")
    w("- One row per calendar day from the earliest to the latest dated observation of the included groups "
      "(numerical and non-numerical observations both count), with every day in between, sorted ascending.")
    w("- Dates are the observation dates in each file: `date` (B), `Date` (C, D) and `collection_date` "
      "(F, F′). Report and file dates are never used.")
    w("- Only full calendar dates (`YYYY-MM-DD`) are placed. All dates in the inputs have day precision; the "
      "original string and its precision are kept per observation in `provenance.csv`.")
    w("- No interpolation, imputation or alignment across dates.\n")

    w("## 4. Feature dimension\n")
    w("Each column is one variable, defined by its group and every identity field the source provides. "
      "Where it is unclear whether two variables are the same, they are kept apart: merging later is an explicit "
      "decision, splitting later is impossible once merged. Feature ids are `<group>-<first 12 hex of "
      "SHA-256(canonical identity)>`, plus `-r<k>` for repeat slot k ≥ 2, so an id does not depend on column "
      "order or on other features. Columns are ordered by group (B, C, D, F, F′), then by identity, then by "
      "repeat slot.\n")
    w("| Group | Identity fields (in the key) | Numerical observation columns [unit] | Categorical "
      "observation columns (reported, not encoded) | Metadata (provenance only) |\n|---|---|---|---|---|")
    for code in GROUP_ORDER:
        s = SPECS[code]
        if s.layout == "long":
            ident = ", ".join(f"`{c}`" for c, _ in s.key_fields)
            nums = f"`{s.long_value_column}` [from `Unit`]"
        else:
            extra_src = defaultdict(list)
            for col, pairs in s.column_extra_keys:
                for src, _ in pairs:
                    extra_src[src].append(col)
            ident = ", ".join([f"`{c}`" for c, _ in s.key_fields] + ["column name", "unit"]
                              + [f"`{src}` ({', '.join(cols)} only)" for src, cols in extra_src.items()])
            nums = ", ".join(f"`{c}` [{u}]" for c, u in s.numeric_columns)
        w(f"| {s.display} | {ident} | {nums} | {', '.join(f'`{c}`' for c in s.categorical_columns) or '—'} | "
          f"{', '.join(f'`{c}`' for c in s.metadata_columns) or '—'} |")
    w("\nValues are numerical only when they are a plain decimal number (optional sign and exponent). Censored "
      "values such as `<0.5`, text and numbers carrying text are not interpreted; they are listed in "
      "`non_numeric_observations.csv` and left as padding. Blank cells in wide tables mean *not measured* and "
      "are not observations. Categorical values get no numerical encoding.\n")

    w("### Features and sparsity per group\n")
    w("| Group | Variables | Repeat-slot columns | Features | Observed elements | Padded elements | "
      "Group sparsity |\n|---|---|---|---|---|---|---|")
    for code, a, b in spans:
        n = b - a
        obs = int(M[:, a:b].sum()) if n else 0
        slots = sum(1 for ft in features[a:b] if ft.slot > 1)
        w(f"| {SPECS[code].display} · {SPECS[code].title} | {n - slots} | {slots} | {n} | {obs:,} | "
          f"{T * n - obs:,} | {pct(1 - obs / (T * n)) if n else '—'} |")
    counts = np.array([s["n_observed"] for s in stats])
    if len(counts):
        w(f"\nPer-feature observed elements: min {counts.min()}, median {int(np.median(counts))}, "
          f"max {counts.max()}; {int(np.sum(counts == 1))} features are observed on exactly one day. "
          f"Per-feature sparsity ranges from {pct(1 - counts.max() / T)} to {pct(1 - counts.min() / T)}. "
          f"The full per-feature table is in Appendix A and `features.csv`.\n")

    w("## 5. Excluded and unrepresentable observations\n")
    w("None of these enters `X` (they stay padding, `M = 0`); each is listed with its source line.\n")
    reasons = Counter((o.spec.display, o.reason) for o in result.non_numeric)
    reasons.update((s.display, R_NO_VALUE) for s, *_ in result.empty_records)
    reasons.update((o.spec.display, o.date_reason) for o in result.undated)
    w("| Group | Reason | Count | File |\n|---|---|---|---|")
    for (g, r), n in sorted(reasons.items()):
        file = "undated_observations.csv" if r.startswith(("ambiguous", "unidentified")) else \
            "non_numeric_observations.csv"
        w(f"| {g} | {md_escape(r)} | {n} | `{file}` |")
    if not reasons:
        w("| — | none | 0 | — |")
    by_column = Counter((o.spec.display, o.column) for o in result.non_numeric)
    w("\nBy source column: " + ", ".join(f"{g} `{c}` {n}" for (g, c), n in sorted(by_column.items())) + ".\n")

    w("## 6. Observations with ambiguous or unidentified dates\n")
    if result.undated:
        w(f"{len(result.undated)} observations could not be placed on a calendar day; see "
          "`undated_observations.csv`.\n")
        w("| Group | Date problem | Count |\n|---|---|---|")
        for (g, r), n in sorted(Counter((o.spec.display, o.date_reason) for o in result.undated).items()):
            w(f"| {g} | {md_escape(r)} | {n} |")
        w("")
    else:
        w("None: every record in the five input files carries a full calendar date.\n")

    w("## 7. Same-day collisions (repeated observations)\n")
    w("When one variable has several observations on the same day, nothing is overwritten, averaged or "
      "dropped. The k-th numerical observation of that day, in source-file order, goes to repeat slot k "
      "(feature id suffix `-r<k>`). Slot order follows the file, not the time of day, which the data does not "
      "record. Exact duplicate records (all fields identical) are kept as well and flagged, for a human to "
      "decide. Details are in `collisions.csv`.\n")
    if result.collisions:
        w("| Group | Variable | Date | Observations | Slots used | Values identical | Duplicate records |"
          "\n|---|---|---|---|---|---|---|")
        for c in result.collisions:
            same = "—" if c["values_identical"] is None else ("yes" if c["values_identical"] else "no")
            w(f"| {c['spec'].display} | {md_escape(c['label'])} | {c['date'].isoformat()} | {c['n_records']} "
              f"({c['n_non_numeric']} non-numeric) | {c['n_numeric']} | {same} | "
              f"{c['n_duplicate_records']}{' (all identical)' if c['exact_duplicates'] else ''} |")
        w("")
    else:
        w("None.\n")

    w("## 8. Unresolved structural conflicts and review items\n")
    w("Nothing below changes the tensors; these are identity questions for a human. All items are in "
      "`review_items.csv`.\n")
    w(f"**Conflicts ({len(conflicts)})** — plus the {len(result.collisions)} same-day collisions in section 7.\n")
    if conflicts:
        w("| Type | Group | Description | Features |\n|---|---|---|---|")
        for i in conflicts:
            w(f"| `{i['item_type']}` | {i['group']} | {md_escape(i['description'])} | "
              f"{md_escape('; '.join(i['labels']))} |")
        w("")
    info_counts = Counter((i["item_type"], i["group"]) for i in infos)
    w(f"**Informational ({len(infos)})**\n")
    w("| Type | Group | Items |\n|---|---|---|")
    for (t, g), n in sorted(info_counts.items()):
        w(f"| `{t}` | {g} | {n} |")
    w("\nGroup F′ has no assay-version column; its matching F records give no version for those assays either.\n")

    w("## 9. Non-observation rows\n")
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

    w("## 10. Limitations\n")
    w("- Structure only: no normalization, standardization, interpolation, imputation, smoothing, feature "
      "extraction, outlier removal or medical assessment. Units differ between columns and are not converted.")
    w("- Padding and genuine zeros both store `0` in `X`; only `M` tells them apart.")
    w("- Lab variables are keyed by lab, test name, LOINC and unit exactly as written. Equivalent tests under "
      "different names or labs stay separate (see `shared_loinc`, `differs_only_by_assay`).")
    w("- Reference ranges, flags and other metadata are not part of the identity; a changed reference range "
      "within one feature is flagged, not split.")
    w("- Repeat slots record order in the file, not time of day.")
    w("- `days_since_baseline`, `test_number`, QC flags (`low_sensitivity`, `below_stated_LOD`) and assay "
      "limits (`assay_stated_LOD_pct`) are treated as metadata, not observations; they are kept in "
      "`record_context` of `provenance.csv`.")
    w("- Groups A and E are out of scope for this stage.\n")

    w("## 11. Privacy\n")
    w("All inputs and outputs stay in the local environment. Outputs are written to a git-ignored directory; "
      "nothing is uploaded or published. Terminal logs carry counts only.\n")

    w("## 12. Output files\n")
    files = [("observations.npy", "X, float64, shape (T, F)"), ("mask.npy", "M, bool, shape (T, F)"),
             ("timestamps.csv", "row index → date, precision, observed count, groups observed"),
             ("features.csv", "column index → feature id, identity fields, source, per-feature sparsity"),
             ("provenance.csv", "every M = 1 element → source file, record, line, column, raw value, metadata"),
             ("non_numeric_observations.csv", "observations not representable as numbers, with reasons"),
             ("undated_observations.csv", "observations with ambiguous or unidentified dates"),
             ("collisions.csv", "same-day repeated observations and their repeat slots"),
             ("review_items.csv", "identity conflicts and merge candidates for human review")]
    heatmap_desc = {"mask_heatmap.png": "availability heatmap from M, every calendar day",
                    "mask_heatmap_observed_days.png": "the same, days with observations only"}
    files += [(name, heatmap_desc[name]) for name in extra["heatmaps"]]
    if extra.get("export_csv"):
        files += [("observations.csv", "X as CSV (optional export)"), ("mask.csv", "M as CSV, 0/1 (optional export)")]
    w("| File | Content |\n|---|---|")
    for name, desc in files:
        w(f"| `{name}` | {desc} |")
    w("")
    if extra["heatmaps"]:
        w("### Heatmap legend\n")
        how = "matplotlib" if renderer == "matplotlib" else \
            "the built-in renderer (matplotlib not used), so the images carry no text"
        w(f"Drawn with {how}. Rows are features, `f_index` 0 at the top; columns are days, `t_index` 0 at the "
          "left. A coloured cell is an observed element (`M = 1`) in its group's colour, white is padding "
          "(`M = 0`), dark horizontal lines separate the groups and the bar at the left repeats the group colour.")
        if renderer == "builtin":
            w("Each cell is 2 × 4 px in `mask_heatmap.png` (every calendar day) and 8 × 4 px in "
              "`mask_heatmap_observed_days.png` (observed days only, not evenly spaced in time). Tick marks under "
              "the image mark the first shown day of a new quarter; long ticks mark a new year.")
        w("\n| Group | Colour | Feature rows (`f_index`) |\n|---|---|---|")
        for code, a, b in spans:
            f_rows = f"{a}–{b - 1}" if b > a else "none"
            w(f"| {SPECS[code].display} · {SPECS[code].title} | `{SPECS[code].color}` | {f_rows} |")
        w("")

    w("## Appendix A. Per-feature sparsity\n")
    w("| f | Feature id | Label | Observed | Sparsity | First | Last |\n|---|---|---|---|---|---|---|")
    for j, (ft, st) in enumerate(zip(features, stats)):
        w(f"| {j} | `{ft.feature_id}` | {md_escape(ft.label)} | {st['n_observed']} | {pct(st['sparsity'])} | "
          f"{st['first']} | {st['last']} |")
    w("")
    return "\n".join(L)


# --------------------------------------------------------------------------- main


def run(data_dir: str, out_dir: str, export_csv: bool = False, force: bool = False, plots: bool = True,
        renderer: str = "auto") -> Result:
    data_real = os.path.realpath(data_dir)
    out_real = os.path.realpath(out_dir)
    if not os.path.isdir(data_real):
        raise StructureError(f"dataset directory not found: {data_dir}")
    if out_real == data_real or out_real.startswith(data_real + os.sep):
        raise StructureError("the output directory must be outside the dataset directory")
    if os.path.isdir(out_real) and os.listdir(out_real):
        if not force:
            raise StructureError(f"output directory is not empty: {out_dir} (use --force to overwrite artifacts)")
    elif os.path.exists(out_real) and not os.path.isdir(out_real):
        raise StructureError(f"output path exists and is not a directory: {out_dir}")
    chosen = resolve_renderer(plots, renderer)    # e.g. matplotlib requested but missing: fail before any write

    for code in GROUP_ORDER:                     # fail early on missing files, before hashing
        if not os.path.isfile(os.path.join(data_real, SPECS[code].path)):
            raise StructureError(f"group {SPECS[code].display}: expected file not found: {SPECS[code].path}")
    before = {code: sha256_file(os.path.join(data_real, SPECS[code].path)) for code in GROUP_ORDER}

    result = reorganize(data_real)                # reads and validates everything before any write
    result.input_hashes = before

    os.makedirs(out_real, exist_ok=True)
    for name in ARTIFACTS:                        # --force: remove only this script's own artifacts
        p = os.path.join(out_real, name)
        if os.path.isfile(p):
            os.remove(p)
    extra = write_outputs(result, out_real, export_csv)
    extra["export_csv"] = export_csv
    extra["renderer"], extra["heatmaps"] = draw_heatmaps(result, extra["spans"], out_real, chosen,
                                                         auto=renderer == "auto")

    after = {code: sha256_file(os.path.join(data_real, SPECS[code].path)) for code in GROUP_ORDER}
    unchanged = after == before
    args_summary = "python baseline/reorganize.py --data-dir <dataset> --out-dir <output>" + \
        (" --export-csv" if export_csv else "") + ("" if plots else " --no-plots") + \
        (f" --plot-renderer {renderer}" if plots and renderer != "auto" else "")
    with open(os.path.join(out_real, "preprocessing_report.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(build_report(result, extra, unchanged, args_summary))
    if not unchanged:
        raise RuntimeError("an input file changed during the run")
    return result


def summarize(result: Result) -> str:
    T, F = result.M.shape
    observed = int(result.M.sum())
    per_group = Counter(ft.spec.display for ft in result.features)
    n_slot = sum(1 for ft in result.features if ft.slot > 1)
    records = sum(len(t.records) for t in result.tables.values())
    comments = sum(len(t.comment_rows) for t in result.tables.values())
    blanks = sum(len(t.blank_lines) for t in result.tables.values())
    conflicts = sum(1 for i in result.review_items if i["severity"] == "conflict")
    lines = [
        f"PatternMash baseline reorganization v{SCRIPT_VERSION}",
        f"validated {len(result.tables)} input files: {records} data records, {comments} comment rows, "
        f"{blanks} blank line{'' if blanks == 1 else 's'}",
        f"tensor shape (T, F) = ({T}, {F}); days with observations {int(result.M.any(axis=1).sum())}; "
        f"empty rows {T - int(result.M.any(axis=1).sum())}",
        "features per group: " + ", ".join(f"{SPECS[c].display} {per_group.get(SPECS[c].display, 0)}"
                                           for c in GROUP_ORDER) + f" (of which repeat slots {n_slot})",
        f"observed elements {observed}; padded {T * F - observed}; sparsity {100 * (1 - observed / (T * F)):.3f}%",
        f"excluded/unrepresentable observations {len(result.non_numeric) + len(result.undated) + len(result.empty_records)}"
        f" (non-numeric {len(result.non_numeric)}, undated {len(result.undated)}, "
        f"records without value {len(result.empty_records)})",
        f"same-day collisions {len(result.collisions)}; review items: {conflicts} conflicts, "
        f"{len(result.review_items) - conflicts} informational",
        "input files unchanged: yes",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PatternMash baseline data reorganization into (T, F) tensors.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                        help="dataset directory, read-only (default: <repository>/data)")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR,
                        help="output directory, created; must be outside the dataset "
                             "(default: <repository>/outputs/baseline)")
    parser.add_argument("--export-csv", action="store_true", help="also write observations.csv and mask.csv")
    parser.add_argument("--force", action="store_true", help="overwrite this script's artifacts in a non-empty out-dir")
    parser.add_argument("--no-plots", action="store_true", help="skip the availability heatmaps")
    parser.add_argument("--plot-renderer", choices=RENDERERS, default="auto",
                        help="heatmap renderer; auto uses matplotlib when it is installed, otherwise the "
                             "built-in PNG writer (default: auto)")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run(args.data_dir, args.out_dir, args.export_csv, args.force, not args.no_plots,
                     args.plot_renderer)
    except StructureError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_STRUCTURE
    print(summarize(result))
    print(f"outputs written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
