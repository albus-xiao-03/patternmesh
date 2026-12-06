"""Automated tests for baseline/reorganize.py (dataset contract patternmash.dataset.v1), run on synthetic
datasets only (fabricated values).

Needs only NumPy and the standard library (unittest); PyTorch is exercised when it is installed.
From the repository root, run either of:

    python baseline/test_reorganize.py
    python -m pytest baseline -q
"""
import contextlib
import csv
import datetime as dt
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from collections import Counter
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "reorganize.py")
_spec = importlib.util.spec_from_file_location("reorganize", SCRIPT)
reorganize = importlib.util.module_from_spec(_spec)
sys.modules["reorganize"] = reorganize          # dataclasses resolve annotations through sys.modules
_spec.loader.exec_module(reorganize)

SENTINEL_NUMBER = "4242.4242"      # must never appear in terminal output or the report
SENTINEL_TEXT = "SENTINELTEXT"

PATHS = {code: reorganize.SPECS[code].path for code in reorganize.GROUP_ORDER}

# The shared contract, written out independently of the script.
SCHEMA = "patternmash.dataset.v1"
PAYLOADS = ["observations.npy", "mask.npy", "timestamps.csv", "features.csv", "provenance.csv"]
TIMESTAMP_HEADER = ["row_index", "date"]
FEATURE_HEADER = ["column_index", "feature_id", "group_id", "variable_name", "unit", "assay_id", "assay_version"]
PROVENANCE_HEADER = ["row_index", "column_index", "source_file", "source_locator", "original_timestamp",
                     "timestamp_precision"]
MANIFEST_KEYS = {"schema_version", "axes", "shape", "observations_dtype", "mask_dtype", "time_step", "normalization",
                 "sha256"}
REFERENCE_HEADER = ["row_index", "column_index", "reference_kind", "reference_status", "lower_bound", "upper_bound",
                    "lower_inclusive", "upper_inclusive", "reference_unit", "source_file", "source_locator", "reason"]
REFERENCE_STATUSES = {"BOTH", "UPPER_ONLY", "LOWER_ONLY", "NONE", "INVALID"}
REFERENCE_KINDS = {"clinical_reference_interval", "clinical_decision_threshold", "detection_limit",
                   "quantification_limit", "instrument_limit", "observed_statistical_range", "unknown"}
REFERENCE_FILES = ["reference_metadata.csv", "reference_coverage_observations.csv", "reference_coverage_features.csv",
                   "reference_inventory.csv"]

# Observation columns, defined independently of the script, for the accounting test.
OBS_COLUMNS = {
    "B": ["flair_signal_ml_broad_96th", "flair_signal_ml_strict_99_5th", "cavity_ml"],
    "C": ["Value"],
    "D": ["Heart_rate_bpm", "Atrial_rate_bpm", "PR_ms", "QRS_ms", "QT_ms", "QTc_on_record_ms", "Est_QTcF_ms",
          "Est_QTcB_ms", "P_axis_deg", "R_axis_deg", "T_axis_deg", "Rhythm_or_interpretation"],
    "F": ["TMS", "tumor_fraction", "TMB_mut_per_Mb", "ctDNA_PPM", "n_informative", "n_vus", "result_call", "MSI"],
    "Fp": ["vaf_pct", "copy_number"],
}

B_HEADER = ["date", "flair_signal_ml_broad_96th", "flair_signal_ml_strict_99_5th", "cavity_ml"]
B_ROWS = [
    B_HEADER,
    ["2024-01-01", "10.5", "8.25", "0.0"],                       # genuine zero (cavity)
    ["2024-01-05", "11.0", "9.0", "1.5"],
]
C_HEADER = ["Date", "Lab", "Test", "LOINC", "Value", "Unit", "Reference_range", "Flag", "Lab_attribution"]
C_ROWS = [
    C_HEADER,
    ["2024-01-02", "LabA", "Glucose", "2345-7", "95", "mg/dL", "70-99", "", "attrA"],
    ["2024-01-02", "LabA", "Glucose", "2345-7", SENTINEL_NUMBER, "mg/dL", "70-99", "H", "attrA"],  # conflict
    ["2024-01-03", "LabA", "Glucose", "2345-7", "0", "mg/dL", "70-99", "L", "attrA"],    # genuine zero
    ["2024-01-03", "LabB", "Glucose", "2345-7", "5.2", "mmol/L", "3.9-5.5", "", "attrB"],  # other lab and unit
    ["2024-01-04", "LabA", "Glucose", "2345-7", "5.0", "mmol/L", "3.9-5.5", "", "attrA"],  # same lab, other unit
    ["2024-01-04", "LabA", "CRP", "1988-5", "<0.5", "mg/L", "<1.0", "", "attrA"],          # censored
    ["2024-01-04", "LabA", "Culture", "", SENTINEL_TEXT, "", "", "", "attrA"],             # text-only variable
    ["2024-01", "LabA", "Glucose", "2345-7", "99", "mg/dL", "70-99", "", "attrA"],          # ambiguous date
    ["2024-01-06", "LabA", "Potassium", "2823-3", "4.1", "mmol/L", "3.5-5.1", "", "attrA"],
    ["2024-01-06", "LabA", "Potassium", "2823-3", "4.1", "mmol/L", "3.5-5.1", "", "attrA"],  # exact duplicate
    ["2024-01-10", "LabA", "glucose", "2345-7", "90", "mg/dL", "70-99", "", "attrA"],       # case variant
    ["2024-01-15", "LabA", "CRP", "1988-5", "3.2", "mg/L", "<5.0", "", "attrA"],            # changed ref. range
    ["2024-02-30", "LabA", "Glucose", "2345-7", "97", "mg/dL", "70-99", "", "attrA"],       # invalid date
]
D_HEADER = ["Date", "Type", "Site_or_device", "Heart_rate_bpm", "Atrial_rate_bpm", "PR_ms", "QRS_ms", "QT_ms",
            "QTc_on_record_ms", "Est_QTcF_ms", "Est_QTcB_ms", "Estimate_lead", "P_axis_deg", "R_axis_deg",
            "T_axis_deg", "Rhythm_or_interpretation", "Source"]
D_ROWS = [
    D_HEADER,
    ["2024-01-02", "Clinical 12-lead", "SiteA", "60", "60", "160", "90", "400", "410", "", "", "", "45", "0", "-10",
     "Sinus rhythm", "report"],                                   # R axis genuine zero, negative T axis
    ["2024-01-02", "Home 6L", "DeviceK", "62", "", "", "", "", "", "405", "410", "II", "", "", "", "Normal", "app"],
    ["2024-01-08", "Home 6L", "DeviceK", "64", "", "", "", "", "", "", "", "II", "", "", "", "Normal", "app"],
    ["2024-01-09", "Home 6L", "DeviceK", "63", "", "", "", "", "", "400", "404", "I (II noisy)", "", "", "",
     "Normal", "app"],                                            # different estimate lead
    ["2024-01-11", "Clinical 12-lead", "SiteA", "58", "58", "150", "88", "390", "Not reported (x)", "", "", "",
     "40", "10", "20", "Sinus", "report"],                        # text in a numeric column
    ["2024-01-11", "Clinical 12-lead", "SiteB", "59", "", "", "", "", "", "", "", "", "", "", "", "Sinus", "report"],
]
D_TRAILER = ["", "# comment one", "# comment two, with a comma"]
F_HEADER = ["table_version", "collection_date", "assay", "assay_version", "test_number", "report_date", "result_call",
            "TMS", "days_since_baseline", "tumor_fraction", "TMB_mut_per_Mb", "MSI", "ctDNA_PPM", "n_informative",
            "n_vus", "low_sensitivity", "primary_report_available", "source_file", "reported_in", "note"]
F_ROWS = [
    F_HEADER,
    ["v1.0", "2024-01-02", "AssayR", "v1 (>500 loci)", "1.0", "2024-01-20", "baseline", "below quantifiable range",
     "", "", "", "", "", "", "", "", "True", "r1.pdf", "r1.pdf", "n1"],
    ["v1.0", "2024-01-07", "AssayR", "v2 (>2000 loci)", "2.0", "2024-01-25", "not detected", "0", "5.0", "", "", "",
     "", "", "", "", "True", "r2.pdf", "r2.pdf", ""],             # genuine zero TMS
    ["v1.0", "2024-01-07", "AssayR", "v1 (>500 loci)", "3.0", "2024-01-26", "detected", "12", "", "", "", "", "",
     "", "", "", "True", "r3.pdf", "r3.pdf", ""],
    ["v1.0", "2024-01-07", "AssayS", "", "1.0", "2024-01-21", "no alterations", "", "", "", "", "", "", "0.0", "0.0",
     "", "True", "s1.pdf", "s1.pdf", ""],                         # genuine zeros
    ["v1.0", "2024-01-09", "AssayG", "", "", "2024-01-30", "detected", "", "", "<0.1%", "1.5", "MSS", "", "2.0",
     "1.0", "False", "True", "g1.pdf", "g1.pdf", ""],             # censored fraction, categorical MSI
]
FP_HEADER = ["table_version", "collection_date", "assay", "gene", "protein_change", "dna_change", "transcript",
             "alteration_type", "vaf_pct", "copy_number", "assay_stated_LOD_pct", "below_stated_LOD",
             "lab_classification", "origin_note", "source_file"]
FP_ROWS = [
    FP_HEADER,
    ["v1.0", "2024-01-09", "AssayG", "GENE1", "p.A1B", "c.1A>B", "", "SNV", "0.5", "", "0.1", "False", "VUS", "note",
     "g1.pdf"],                                                   # VAF with an assay-stated detection limit
    ["v1.0", "2024-01-09", "AssayG", "GENE2", "p.C2D", "", "", "Amplification", "", "3.1", "", "", "VUS", "note",
     "g1.pdf"],
    ["v1.0", "2024-01-07", "AssayS", "GENE3", "p.E3F", "", "", "SNV", "", "", "", "", "VUS", "note", "s1.pdf"],
]

EXPECTED_D = 15                                                  # 2024-01-01 … 2024-01-15
EXPECTED_EMPTY_DAYS = ["2024-01-12", "2024-01-13", "2024-01-14"]
EXPECTED_SIGNALS = {"B": 3, "C": 6, "D": 15, "F": 7, "Fp": 2}
EXPECTED_OBSERVED = {"B": 6, "C": 6, "D": 25, "F": 7, "Fp": 2}
EXPECTED_S = sum(EXPECTED_SIGNALS.values())
EXPECTED_M = sum(EXPECTED_OBSERVED.values())
EXPECTED_PROVENANCE_ROWS = EXPECTED_M + 1                       # two records share the consolidated cell


def write_csv(path, rows, trailer=(), crlf=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\r\n" if crlf else "\n")
        w.writerows(rows)
        for line in trailer:
            fh.write(line + ("\r\n" if crlf else "\n"))


def build_dataset(root, c_rows=None, fp_rows=None, extra_files=True):
    write_csv(os.path.join(root, PATHS["B"]), B_ROWS, crlf=True)
    write_csv(os.path.join(root, PATHS["C"]), c_rows or C_ROWS, crlf=True)
    write_csv(os.path.join(root, PATHS["D"]), D_ROWS, D_TRAILER, crlf=True)
    write_csv(os.path.join(root, PATHS["F"]), F_ROWS)
    write_csv(os.path.join(root, PATHS["Fp"]), fp_rows or FP_ROWS)
    if extra_files:                                    # unrelated files that must stay untouched
        with open(os.path.join(root, "README.md"), "w") as fh:
            fh.write("synthetic dataset\n")
    return root


def snapshot(root):
    out = {}
    for base, _, files in os.walk(root):
        for name in files:
            p = os.path.join(base, name)
            with open(p, "rb") as fh:
                out[os.path.relpath(p, root)] = (hashlib.sha256(fh.read()).hexdigest(), os.path.getmtime(p))
    return out


def sha256_of(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def run_script(data, datasets, *extra):
    return subprocess.run([sys.executable, SCRIPT, "--data-dir", str(data), "--datasets-dir", str(datasets), *extra],
                          capture_output=True, text=True)


def run_validate(gen):
    return subprocess.run([sys.executable, SCRIPT, "--validate", str(gen)], capture_output=True, text=True)


def run_script_with_fake_matplotlib(data, datasets, broken, *extra):
    """Run the script in a child process in which matplotlib is missing (`import matplotlib` fails) or,
    with broken=True, imports but cannot draw (an empty stand-in module)."""
    fake = "types.ModuleType('matplotlib')" if broken else "None"
    code = (f"import runpy, sys, types; sys.modules['matplotlib'] = {fake}; sys.argv = sys.argv[1:]; "
            "runpy.run_path(sys.argv[0], run_name='__main__')")
    return subprocess.run([sys.executable, "-c", code, SCRIPT, "--data-dir", str(data), "--datasets-dir",
                           str(datasets), *extra], capture_output=True, text=True)


def published(datasets):
    """The generation named by <datasets>/LATEST."""
    with open(os.path.join(datasets, "LATEST"), encoding="utf-8") as fh:
        return os.path.join(datasets, fh.read().strip())


def generations(datasets):
    return sorted(n for n in os.listdir(datasets) if n.startswith("dataset-v1-"))


def leftovers(datasets):
    return sorted(n for n in os.listdir(datasets) if n.startswith("."))


def read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def read_rows(path):
    """A CSV output as a list of dicts of strings (no type inference)."""
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def read_header(path):
    with open(path, encoding="utf-8", newline="") as fh:
        return next(csv.reader(fh))


def where(rows, **conditions):
    return [r for r in rows if all(r[k] == v for k, v in conditions.items())]


def column(rows, name):
    return [r[name] for r in rows]


def load(gen):
    X = np.load(os.path.join(gen, "observations.npy"), allow_pickle=False)
    M = np.load(os.path.join(gen, "mask.npy"), allow_pickle=False)

    def rd(name):
        return read_rows(os.path.join(gen, name))
    return X, M, rd("timestamps.csv"), rd("features.csv"), rd("provenance.csv"), rd


def find_cell(features, timestamps, date, **identity):
    sel = where(features, **identity)
    assert sel, identity
    t = [int(r["row_index"]) for r in timestamps if r["date"] == date][0]
    return t, [int(r["column_index"]) for r in sel]


def group_spans(features):
    spans, start = [], 0
    for code in reorganize.GROUP_ORDER:
        n = len(where(features, group_id=code))
        spans.append((code, start, start + n))
        start += n
    return spans


def read_png(path):
    """Decode an 8-bit RGB, non-interlaced PNG whose rows all use filter type 0, as the built-in renderer writes."""
    with open(path, "rb") as fh:
        data = fh.read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError(f"{path}: not a PNG file")
    chunks, pos = [], 8
    while pos < len(data):
        length, tag = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + length]
        (crc,) = struct.unpack(">I", data[pos + 8 + length:pos + 12 + length])
        if zlib.crc32(tag + body) & 0xFFFFFFFF != crc:
            raise AssertionError(f"{path}: chunk CRC mismatch")
        chunks.append((tag, body))
        pos += 12 + length
    if chunks[0][0] != b"IHDR" or chunks[-1][0] != b"IEND":
        raise AssertionError(f"{path}: unexpected chunk order")
    w, h, depth, colour_type, compression, filtering, interlace = struct.unpack(">IIBBBBB", chunks[0][1])
    if (depth, colour_type, compression, filtering, interlace) != (8, 2, 0, 0, 0):
        raise AssertionError(f"{path}: not the built-in renderer's PNG format")
    raw = np.frombuffer(zlib.decompress(b"".join(body for tag, body in chunks if tag == b"IDAT")), dtype=np.uint8)
    rows = raw.reshape(h, 1 + 3 * w)
    if rows[:, 0].any():
        raise AssertionError(f"{path}: unexpected row filter")
    return rows[:, 1:].reshape(h, w, 3)


def _records_by_line(path):
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rd = csv.reader(fh)
        header = next(rd)
        prev = rd.line_num
        for row in rd:
            start, prev = prev + 1, rd.line_num
            if row and not row[0].startswith("#") and len(row) == len(header):
                out[start] = dict(zip(header, row))
    return out


class TempDirTestCase(unittest.TestCase):
    """Gives every test its own temporary directory, removed afterwards."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="reorganize-test-")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def path(self, *parts):
        return os.path.join(self.tmp, *parts)

    def copy_generation(self, gen, name="copy"):
        dst = self.path(name)
        shutil.copytree(gen, dst)
        return dst


class SyntheticRunTest(TempDirTestCase):
    """Checks on one run of the script over the synthetic dataset (with --export-csv), shared by the tests."""

    @classmethod
    def setUpClass(cls):
        cls.base = tempfile.mkdtemp(prefix="reorganize-synthetic-")
        cls.root = build_dataset(os.path.join(cls.base, "dataset"))
        cls.before = snapshot(cls.root)
        cls.datasets = os.path.join(cls.base, "datasets")
        cls.proc = run_script(cls.root, cls.datasets, "--export-csv")
        cls.after = snapshot(cls.root)
        if cls.proc.returncode != 0:
            shutil.rmtree(cls.base, ignore_errors=True)
            raise RuntimeError("the synthetic run failed:\n" + cls.proc.stderr)
        cls.gen = published(cls.datasets)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.base, ignore_errors=True)

    # contract: files, shapes, dtypes, manifest ----------------------------------------------------------------------

    def test_contract_files_shapes_and_dtypes(self):
        for name in PAYLOADS + ["manifest.json"]:
            self.assertTrue(os.path.isfile(os.path.join(self.gen, name)), name)
        X, M, *_ = load(self.gen)                       # allow_pickle=False
        self.assertEqual((X.ndim, M.ndim), (2, 2))
        self.assertEqual(X.shape, M.shape)
        self.assertEqual((X.dtype, M.dtype), (np.dtype(np.float64), np.dtype(np.bool_)))
        self.assertEqual(X.shape, (EXPECTED_D, EXPECTED_S))
        self.assertTrue(np.all(np.isfinite(X)))
        self.assertEqual(int(M.sum()), EXPECTED_M)

    def test_manifest_fields_and_hashes(self):
        with open(os.path.join(self.gen, "manifest.json"), encoding="utf-8") as fh:
            manifest = json.load(fh)
        self.assertEqual(set(manifest), MANIFEST_KEYS)  # nothing else, e.g. no model hyperparameters
        self.assertEqual(manifest["schema_version"], SCHEMA)
        self.assertEqual(manifest["axes"], ["calendar_day", "signal"])
        self.assertEqual(manifest["shape"], [EXPECTED_D, EXPECTED_S])
        self.assertEqual((manifest["observations_dtype"], manifest["mask_dtype"]), ("float64", "bool"))
        self.assertEqual((manifest["time_step"], manifest["normalization"]), ("calendar_day", "none"))
        self.assertEqual(set(manifest["sha256"]), set(PAYLOADS))
        for name in PAYLOADS:
            with self.subTest(file=name):
                self.assertRegex(manifest["sha256"][name], r"^[0-9a-f]{64}$")
                self.assertEqual(manifest["sha256"][name], sha256_of(os.path.join(self.gen, name)))

    def test_generation_name_latest_pointer_and_no_leftovers(self):
        name = os.path.basename(self.gen)
        entries = sorted(n for n in os.listdir(self.gen) if n != "preprocessing_report.md")
        digest = hashlib.sha256("".join(f"{n}\t{sha256_of(os.path.join(self.gen, n))}\n" for n in entries)
                                .encode("utf-8")).hexdigest()
        self.assertEqual(name, "dataset-v1-" + digest[:16])
        self.assertEqual(read_text(os.path.join(self.datasets, "LATEST")), name + "\n")
        self.assertEqual(generations(self.datasets), [name])
        self.assertEqual(leftovers(self.datasets), [], "no staging directory may remain")

    def test_validate_command_accepts_the_generation(self):
        proc = run_validate(self.gen)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertNotIn("FAIL", proc.stdout)
        self.assertRegex(proc.stdout, r"(\d+) of \1 checks passed")
        info = json.loads(read_text(os.path.join(self.gen, "generation.json")))
        self.assertEqual(info["validation"]["checks"], info["validation"]["passed"])
        self.assertEqual(info["manifest_sha256"], sha256_of(os.path.join(self.gen, "manifest.json")))

    # calendar-day axis ----------------------------------------------------------------------------------------------

    def test_timestamps_consecutive_with_empty_days(self):
        X, M, ts, *_ = load(self.gen)
        self.assertEqual(read_header(os.path.join(self.gen, "timestamps.csv"))[:2], TIMESTAMP_HEADER)
        self.assertEqual(column(ts, "row_index"), [str(i) for i in range(EXPECTED_D)])
        days = [dt.date.fromisoformat(d) for d in column(ts, "date")]
        self.assertEqual((days[0], days[-1]), (dt.date(2024, 1, 1), dt.date(2024, 1, 15)))
        self.assertTrue(all((b - a).days == 1 for a, b in zip(days, days[1:])))
        self.assertTrue(all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", d) for d in column(ts, "date")))
        observed_rows = M.any(axis=1)
        self.assertEqual([d for d, any_ in zip(column(ts, "date"), observed_rows) if not any_], EXPECTED_EMPTY_DAYS)
        self.assertFalse(X[~observed_rows].any())

    # signal axis ----------------------------------------------------------------------------------------------------

    def test_features_contract_columns_and_order(self):
        _, _, _, feats, _, _ = load(self.gen)
        self.assertEqual(read_header(os.path.join(self.gen, "features.csv"))[:7], FEATURE_HEADER)
        self.assertEqual(column(feats, "column_index"), [str(j) for j in range(EXPECTED_S)])
        ids = column(feats, "feature_id")
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(i.split("-")[0] == g for i, g in zip(ids, column(feats, "group_id"))))
        self.assertEqual(dict(Counter(column(feats, "group_id"))), EXPECTED_SIGNALS)
        groups = column(feats, "group_id")              # contiguous, in the documented group order
        self.assertEqual(groups, sorted(groups, key=reorganize.GROUP_ORDER.index))
        self.assertFalse([i for i in ids if re.search(r"-r\d+$", i)], "no replicate columns")

    def test_columns_follow_the_documented_order(self):
        """By group, then by identity (labs by test name case-insensitively; ECG by type, site, source column,
        lead; ctDNA by assay, version, source column; variants by assay and variant)."""
        _, _, _, feats, _, _ = load(self.gen)
        fields = ("group_id", "variable_name", "unit", "assay_id", "assay_version", "site_or_device", "estimate_lead",
                  "gene")
        clinical, home = ("Clinical 12-lead", "SiteA"), ("Home 6L", "DeviceK")
        expected = [
            ("B", "flair_signal_ml_broad_96th", "mL", "", "", "", "", ""),
            ("B", "flair_signal_ml_strict_99_5th", "mL", "", "", "", "", ""),
            ("B", "cavity_ml", "mL", "", "", "", "", ""),
            ("C", "CRP", "mg/L", "LabA", "", "", "", ""),
            ("C", "Glucose", "mg/dL", "LabA", "", "", "", ""),
            ("C", "Glucose", "mmol/L", "LabA", "", "", "", ""),
            ("C", "Glucose", "mmol/L", "LabB", "", "", "", ""),
            ("C", "glucose", "mg/dL", "LabA", "", "", "", ""),
            ("C", "Potassium", "mmol/L", "LabA", "", "", "", ""),
        ] + [("D", v, u, clinical[0], "", clinical[1], "", "") for v, u in (
            ("Heart_rate_bpm", "bpm"), ("Atrial_rate_bpm", "bpm"), ("PR_ms", "ms"), ("QRS_ms", "ms"), ("QT_ms", "ms"),
            ("QTc_on_record_ms", "ms"), ("P_axis_deg", "deg"), ("R_axis_deg", "deg"), ("T_axis_deg", "deg"))] + [
            ("D", "Heart_rate_bpm", "bpm", "Clinical 12-lead", "", "SiteB", "", ""),
            ("D", "Heart_rate_bpm", "bpm", home[0], "", home[1], "", ""),
            ("D", "Est_QTcF_ms", "ms", home[0], "", home[1], "I (II noisy)", ""),
            ("D", "Est_QTcF_ms", "ms", home[0], "", home[1], "II", ""),
            ("D", "Est_QTcB_ms", "ms", home[0], "", home[1], "I (II noisy)", ""),
            ("D", "Est_QTcB_ms", "ms", home[0], "", home[1], "II", ""),
            ("F", "TMB_mut_per_Mb", "mut/Mb", "AssayG", "", "", "", ""),
            ("F", "n_informative", "count", "AssayG", "", "", "", ""),
            ("F", "n_vus", "count", "AssayG", "", "", "", ""),
            ("F", "TMS", "score", "AssayR", "v1 (>500 loci)", "", "", ""),
            ("F", "TMS", "score", "AssayR", "v2 (>2000 loci)", "", "", ""),
            ("F", "n_informative", "count", "AssayS", "", "", "", ""),
            ("F", "n_vus", "count", "AssayS", "", "", "", ""),
            ("Fp", "vaf_pct", "%", "AssayG", "", "", "", "GENE1"),
            ("Fp", "copy_number", "copies", "AssayG", "", "", "", "GENE2"),
        ]
        self.assertEqual([tuple(r[k] for k in fields) for r in feats], expected)

    def test_feature_ids_stable_when_data_is_added(self):
        _, _, _, feats, _, _ = load(self.gen)
        root = self.path("dataset_plus")
        rows = C_ROWS + [["2024-01-05", "LabZ", "Sodium", "2951-2", "140", "mmol/L", "135-145", "", "attrZ"]]
        build_dataset(root, c_rows=rows)
        proc = run_script(root, self.path("datasets_plus"), "--no-plots")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        feats2 = read_rows(os.path.join(published(self.path("datasets_plus")), "features.csv"))
        old = {r["identity_json"]: r["feature_id"] for r in feats}
        new = {r["identity_json"]: r["feature_id"] for r in feats2}
        self.assertTrue(all(new[k] == v for k, v in old.items()))
        self.assertEqual(len(new), len(old) + 1)
        kept = [i for i in column(feats2, "feature_id") if i in set(old.values())]
        self.assertEqual(kept, column(feats, "feature_id"), "existing columns keep their relative order")

    def test_units_assays_versions_and_leads_kept_apart(self):
        _, _, _, feats, _, rd = load(self.gen)
        glucose_a = where(feats, assay_id="LabA", variable_name="Glucose")
        self.assertEqual(sorted(column(glucose_a, "unit")), ["mg/dL", "mmol/L"])
        tms = where(feats, group_id="F", variable_name="TMS")
        self.assertEqual(sorted(column(tms, "assay_version")), ["v1 (>500 loci)", "v2 (>2000 loci)"])
        est = where(feats, variable_name="Est_QTcF_ms")
        self.assertEqual(sorted(column(est, "estimate_lead")), ["I (II noisy)", "II"])
        hr = where(feats, variable_name="Heart_rate_bpm")
        self.assertEqual(sorted(column(hr, "site_or_device")), ["DeviceK", "SiteA", "SiteB"])
        items = rd("review_items.csv")
        conflicts = set(column(where(items, severity="conflict"), "item_type"))
        self.assertTrue({"case_or_whitespace_variants", "differs_only_by_unit", "multiple_reference_range"}
                        <= conflicts, conflicts)
        infos = set(column(where(items, severity="info"), "item_type"))
        self.assertTrue({"differs_only_by_assay_version", "differs_only_by_estimate_lead", "shared_loinc",
                         "no_numeric_observation", "blank_assay_version"} <= infos, infos)

    # values and mask ------------------------------------------------------------------------------------------------

    def test_genuine_zero_distinguished_from_padding(self):
        X, M, ts, feats, _, _ = load(self.gen)
        self.assertFalse(np.any(X[~M]), "padding must be exactly 0")
        cases = [
            ("2024-01-01", dict(group_id="B", variable_name="cavity_ml")),
            ("2024-01-03", dict(group_id="C", assay_id="LabA", variable_name="Glucose", unit="mg/dL")),
            ("2024-01-02", dict(group_id="D", variable_name="R_axis_deg", site_or_device="SiteA")),
            ("2024-01-07", dict(group_id="F", variable_name="TMS", assay_version="v2 (>2000 loci)")),
            ("2024-01-07", dict(group_id="F", variable_name="n_informative", assay_id="AssayS")),
            ("2024-01-07", dict(group_id="F", variable_name="n_vus", assay_id="AssayS")),
        ]
        for date, ident in cases:
            with self.subTest(date=date, **ident):
                t, fs = find_cell(feats, ts, date, **ident)
                self.assertEqual(len(fs), 1)
                self.assertEqual(X[t, fs[0]], 0.0)
                self.assertTrue(M[t, fs[0]])
        self.assertEqual(int(np.sum((X == 0) & M)), 6)
        t, fs = find_cell(feats, ts, "2024-01-02", group_id="B", variable_name="cavity_ml")
        self.assertEqual((X[t, fs[0]], M[t, fs[0]]), (0.0, False))      # an unobserved neighbour is padding

    # provenance -----------------------------------------------------------------------------------------------------

    def test_provenance_complete_and_traceable(self):
        X, M, ts, feats, prov, _ = load(self.gen)
        self.assertEqual(read_header(os.path.join(self.gen, "provenance.csv"))[:6], PROVENANCE_HEADER)
        self.assertEqual(len(prov), EXPECTED_PROVENANCE_ROWS)
        cells = Counter((int(r["row_index"]), int(r["column_index"])) for r in prov)
        self.assertEqual(set(cells), {(int(t), int(f)) for t, f in zip(*np.nonzero(M))},
                         "every observed cell has provenance, and provenance only points to observed cells")
        self.assertEqual(sorted(cells.values()), [1] * (EXPECTED_M - 1) + [2])
        cache = {}
        for r in prov:
            path = os.path.join(self.root, r["source_file"])
            recs = cache.setdefault(path, _records_by_line(path))
            rec = recs[int(r["source_line"])]
            t, f = int(r["row_index"]), int(r["column_index"])
            self.assertEqual(rec[r["source_column"]], r["raw_value"])
            self.assertEqual(X[t, f], float(rec[r["source_column"]]))
            self.assertEqual(r["source_locator"],
                             f"line={r['source_line']};record={r['source_record']};column={r['source_column']}")
            date_column = reorganize.SPECS[feats[f]["group_id"]].date_column
            self.assertEqual(r["original_timestamp"], rec[date_column])
            self.assertEqual((r["timestamp_precision"], ts[t]["date"]), ("day", rec[date_column].strip()))
            feat = feats[f]
            self.assertEqual((feat["feature_id"], feat["source_file"]), (r["feature_id"], r["source_file"]))
            if feat["group_id"] == "C":
                self.assertEqual((rec["Lab"], rec["Test"], rec["LOINC"], rec["Unit"]),
                                 (feat["assay_id"], feat["variable_name"], feat["loinc"], feat["unit"]))
            else:
                self.assertEqual(feat["variable_name"], r["source_column"])

    def test_every_non_empty_observation_cell_accounted_for(self):
        """Never silently omit: each non-empty observation cell is in exactly one output list."""
        _, _, _, _, prov, rd = load(self.gen)
        lists = (prov, rd("quarantined_observations.csv"), rd("non_numeric_observations.csv"),
                 rd("undated_observations.csv"))
        expected = set()
        for code, path in PATHS.items():
            for line, rec in _records_by_line(os.path.join(self.root, path)).items():
                cells = [c for c in OBS_COLUMNS[code] if rec[c].strip() or code == "C"]
                expected |= {(path, line, c) for c in cells} if cells else {(path, line, "")}
        seen = [(r["source_file"], int(r["source_line"]), r["source_column"]) for rows in lists for r in rows]
        self.assertEqual(len(seen), len(set(seen)), "an observation appears in more than one output")
        self.assertEqual(set(seen), expected)

    def test_record_reconciliation_balanced(self):
        _, M, _, feats, _, rd = load(self.gen)
        recon = {r["group_id"]: r for r in rd("record_reconciliation.csv")}
        total = recon["ALL"]
        self.assertEqual({k: total[k] for k in ("observations", "accepted", "consolidated", "consolidated_cells",
                                                "quarantined", "quarantined_cells", "excluded_censored",
                                                "excluded_text", "excluded_categorical", "undated",
                                                "records_without_any_value", "observed_cells")},
                         {"observations": "68", "accepted": "45", "consolidated": "2", "consolidated_cells": "1",
                          "quarantined": "2", "quarantined_cells": "1", "excluded_censored": "2", "excluded_text": "3",
                          "excluded_categorical": "12", "undated": "2", "records_without_any_value": "1",
                          "observed_cells": str(EXPECTED_M)})
        self.assertTrue(all(r["balanced"] == "True" for r in recon.values()))
        for code, a, b in group_spans(feats):
            self.assertEqual(int(recon[code]["observed_cells"]), int(M[:, a:b].sum()), code)
            self.assertEqual(int(M[:, a:b].sum()), EXPECTED_OBSERVED[code], code)

    # same-day collisions --------------------------------------------------------------------------------------------

    def test_exact_duplicates_consolidated_into_one_cell(self):
        X, M, ts, feats, prov, rd = load(self.gen)
        t, fs = find_cell(feats, ts, "2024-01-06", group_id="C", variable_name="Potassium")
        self.assertEqual(len(fs), 1, "no replicate column")
        self.assertTrue(M[t, fs[0]])
        self.assertEqual(X[t, fs[0]], 4.1)
        records = where(prov, row_index=str(t), column_index=str(fs[0]))
        self.assertEqual(column(records, "disposition"), ["consolidated", "consolidated"])
        self.assertEqual(len({r["source_line"] for r in records}), 2)
        coll = where(rd("collisions.csv"), date="2024-01-06")[0]
        self.assertEqual((coll["outcome"], coll["exact_duplicate_records"], coll["n_duplicate_records"]),
                         ("duplicates_consolidated", "True", "1"))

    def test_conflicting_same_day_values_quarantined(self):
        X, M, ts, feats, prov, rd = load(self.gen)
        t, fs = find_cell(feats, ts, "2024-01-02", group_id="C", assay_id="LabA", variable_name="Glucose",
                          unit="mg/dL")
        self.assertEqual(len(fs), 1, "no replicate column")
        self.assertEqual((M[t, fs[0]], X[t, fs[0]]), (False, 0.0))
        self.assertFalse(where(prov, row_index=str(t), column_index=str(fs[0])))
        quarantined = rd("quarantined_observations.csv")
        self.assertEqual(sorted(column(quarantined, "raw_value")), sorted(["95", SENTINEL_NUMBER]))
        self.assertTrue(all(r["row_index"] == str(t) and r["column_index"] == str(fs[0]) for r in quarantined))
        self.assertEqual(set(column(quarantined, "conflict")), {reorganize.R_CONFLICT_VALUES})
        coll = where(rd("collisions.csv"), date="2024-01-02")[0]
        self.assertEqual((coll["outcome"], coll["distinct_numeric_values"]), ("conflict_quarantined", "2"))
        self.assertEqual(where(feats, column_index=str(fs[0]))[0]["n_quarantined_cells"], "1")

    # excluded values ------------------------------------------------------------------------------------------------

    def test_censored_values_accounted_separately(self):
        _, _, _, _, prov, rd = load(self.gen)
        nonnum = rd("non_numeric_observations.csv")
        censored = where(nonnum, reason=reorganize.R_CENSORED)
        self.assertEqual(sorted((r["raw_value"], r["censor_comparator"], r["censor_limit"]) for r in censored),
                         [("<0.1%", "<", "0.1%"), ("<0.5", "<", "0.5")])
        self.assertFalse(set(column(prov, "raw_value")) & {"<0.1%", "<0.5"}, "censored values are never exact")
        report = read_text(os.path.join(self.gen, "preprocessing_report.md"))
        self.assertIn("**Censored values: 2**", report)

    def test_non_numeric_undated_and_valueless_records_reported(self):
        _, _, _, feats, _, rd = load(self.gen)
        nonnum, undated = rd("non_numeric_observations.csv"), rd("undated_observations.csv")
        reasons = Counter(column(nonnum, "reason"))
        self.assertEqual(reasons[reorganize.R_CENSORED], 2)               # CRP <0.5, tumor_fraction <0.1%
        self.assertEqual(reasons[reorganize.R_TEXT], 3)                   # culture text, QTc text, TMS text
        self.assertEqual(reasons[reorganize.R_CATEGORICAL], 6 + 5 + 1)    # rhythm, result_call, MSI
        self.assertEqual(reasons[reorganize.R_NO_VALUE], 1)               # variant record without VAF/copy number
        culture = where(nonnum, raw_value=SENTINEL_TEXT)[0]
        self.assertEqual(culture["has_column"], "False")
        self.assertNotIn("Culture", column(feats, "variable_name"))
        self.assertNotIn("Rhythm_or_interpretation", column(feats, "variable_name"))
        self.assertEqual(sorted(column(undated, "date_reason")),
                         ["ambiguous date (month precision only)", "unidentified date (invalid calendar date)"])
        self.assertEqual(sorted(column(undated, "timestamp_precision")), ["invalid", "month"])

    # reference metadata ---------------------------------------------------------------------------------------------

    def test_reference_metadata_one_row_per_observed_cell(self):
        _, M, ts, feats, _, rd = load(self.gen)
        refs = rd("reference_metadata.csv")
        self.assertEqual(read_header(os.path.join(self.gen, "reference_metadata.csv"))[:2], REFERENCE_HEADER[:2])
        self.assertTrue(set(REFERENCE_HEADER) <= set(refs[0]))
        self.assertEqual(len(refs), EXPECTED_M)
        self.assertEqual({(int(r["row_index"]), int(r["column_index"])) for r in refs},
                         {(int(t), int(f)) for t, f in zip(*np.nonzero(M))})
        self.assertTrue(set(column(refs, "reference_status")) <= REFERENCE_STATUSES)
        self.assertTrue(set(column(refs, "reference_kind")) <= REFERENCE_KINDS | {""})
        for r in refs:
            with self.subTest(cell=(r["row_index"], r["column_index"])):
                if r["reference_status"] in ("NONE", "INVALID"):
                    self.assertEqual((r["lower_bound"], r["upper_bound"], r["lower_inclusive"], r["upper_inclusive"]),
                                     ("", "", "", ""))
                if r["reference_status"] == "UPPER_ONLY":
                    self.assertEqual((r["lower_bound"], r["lower_inclusive"]), ("", ""))
                if r["reference_status"] == "LOWER_ONLY":
                    self.assertEqual((r["upper_bound"], r["upper_inclusive"]), ("", ""))
                if r["reference_status"] == "NONE":
                    self.assertEqual(r["reference_kind"], "")
                    self.assertTrue(r["reason"])

        def ref_at(date, **identity):
            t, fs = find_cell(feats, ts, date, **identity)
            return where(refs, row_index=str(t), column_index=str(fs[0]))[0]

        potassium = ref_at("2024-01-06", group_id="C", variable_name="Potassium")
        self.assertEqual((potassium["reference_kind"], potassium["reference_status"], potassium["lower_bound"],
                          potassium["upper_bound"], potassium["lower_inclusive"], potassium["upper_inclusive"],
                          potassium["reference_unit"]),
                         ("clinical_reference_interval", "BOTH", "3.5", "5.1", "", "", "mmol/L"))
        self.assertEqual(potassium["source_locator"].count("line="), 2)     # both consolidated records
        crp = ref_at("2024-01-15", group_id="C", variable_name="CRP")
        self.assertEqual((crp["reference_kind"], crp["reference_status"], crp["lower_bound"], crp["upper_bound"],
                          crp["upper_inclusive"]), ("unknown", "UPPER_ONLY", "", "5.0", "false"))
        self.assertIn("possible_decision_threshold", crp["flags"])
        vaf = ref_at("2024-01-09", group_id="Fp", variable_name="vaf_pct")
        self.assertEqual((vaf["reference_kind"], vaf["reference_status"], vaf["lower_bound"], vaf["upper_bound"],
                          vaf["reference_unit"]), ("detection_limit", "LOWER_ONLY", "0.1", "", "%"))
        copies = ref_at("2024-01-09", group_id="Fp", variable_name="copy_number")
        self.assertEqual((copies["reference_kind"], copies["reference_status"]), ("", "NONE"))
        for code in ("B", "D", "F"):
            group_refs = where(refs, group_id=code)
            self.assertEqual(set(column(group_refs, "reference_status")), {"NONE"}, code)

    def test_reference_coverage_counts_observed_cells_only(self):
        _, M, _, feats, _, rd = load(self.gen)
        cov = {r["group_id"]: r for r in rd("reference_coverage_observations.csv")}
        for code, a, b in group_spans(feats):
            self.assertEqual(int(cov[code]["observed_cells"]), int(M[:, a:b].sum()), code)
        self.assertEqual(cov["ALL"]["observed_cells"], str(EXPECTED_M))
        self.assertEqual((cov["C"]["clinical_reference_cells"], cov["C"]["clinical_both"],
                          cov["C"]["unconfirmed_type_cells"]), ("5", "5", "1"))
        self.assertEqual((cov["Fp"]["detection_limit_cells"], cov["Fp"]["clinical_reference_cells"]), ("1", "0"))
        self.assertEqual(cov["ALL"]["status_none"], str(EXPECTED_M - 7))
        fcov = rd("reference_coverage_features.csv")
        self.assertEqual(len(fcov), EXPECTED_S)
        by_name = {(r["group_id"], r["label"].split(" · ")[1]): r for r in fcov}
        self.assertEqual(by_name[("C", "Potassium [mmol/L]")]["clinical_coverage"], "complete")
        self.assertEqual(by_name[("C", "CRP [mg/L]")]["clinical_coverage"], "none")      # type unconfirmed
        inventory = rd("reference_inventory.csv")
        self.assertTrue(where(inventory, reference_status="BOTH", lower_bound="3.5", upper_bound="5.1"))

    def test_missing_references_do_not_change_availability(self):
        c_rows = [C_HEADER] + [r[:6] + [""] + r[7:] for r in C_ROWS[1:]]       # every Reference_range blank
        fp_rows = [FP_HEADER] + [r[:10] + [""] + r[11:] for r in FP_ROWS[1:]]  # every detection limit blank
        root = build_dataset(self.path("no_refs"), c_rows=c_rows, fp_rows=fp_rows)
        proc = run_script(root, self.path("datasets"), "--no-plots")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        gen = published(self.path("datasets"))
        for name in ("observations.npy", "mask.npy", "timestamps.csv", "features.csv"):
            self.assertEqual(sha256_of(os.path.join(gen, name)), sha256_of(os.path.join(self.gen, name)), name)
        refs = read_rows(os.path.join(gen, "reference_metadata.csv"))
        self.assertEqual(len(refs), EXPECTED_M)
        self.assertEqual(set(column(refs, "reference_status")), {"NONE"})

    # report, determinism, privacy -----------------------------------------------------------------------------------

    def test_report_states_the_required_figures(self):
        report = read_text(os.path.join(self.gen, "preprocessing_report.md"))
        for text in (f"| Shape `[D, S]` | `[{EXPECTED_D}, {EXPECTED_S}]`",
                     "| Calendar days `D` | 15 (2024-01-01 → 2024-01-15",
                     "| Days with at least one observed value | 12 |", "| Empty days (every `M` False) | 3 |",
                     f"| Observed elements (`M` True) | {EXPECTED_M} |",
                     f"| Padded elements (`M` False) | {EXPECTED_D * EXPECTED_S - EXPECTED_M} |",
                     "## 5. Signals and missingness by group", "## 6. Record reconciliation",
                     "## 9. Same-day collisions", "1 consolidated (identical values), 1 quarantined",
                     "## 10. Reference metadata and coverage", "**Observation level**", "**Feature level**",
                     f"Dataset directory: `{os.path.realpath(self.gen)}`", "## 13. Contract validation",
                     "| Input files unchanged | yes"):
            with self.subTest(text=text):
                self.assertIn(text, report)
        self.assertRegex(report, r"\| Contract validation \| (\d+) of \1 checks passed")
        self.assertNotIn("FAIL", report)

    def test_terminal_output_and_report_have_no_raw_values(self):
        report = read_text(os.path.join(self.gen, "preprocessing_report.md"))
        for text in (self.proc.stdout + self.proc.stderr, report):
            self.assertNotIn(SENTINEL_NUMBER, text)
            self.assertNotIn(SENTINEL_TEXT, text)
        self.assertIn(f"shape [D, S] = [{EXPECTED_D}, {EXPECTED_S}]", self.proc.stdout)
        self.assertIn("published: ", self.proc.stdout)

    def test_dataset_unchanged(self):
        self.assertEqual(self.before, self.after)

    def test_identical_rerun_reuses_the_generation_without_rewriting(self):
        before = snapshot(self.datasets)
        proc = run_script(self.root, self.datasets, "--export-csv")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("already published with identical content", proc.stdout)
        self.assertEqual(published(self.datasets), self.gen)
        self.assertEqual(snapshot(self.datasets), before)
        self.assertEqual(leftovers(self.datasets), [])

    def test_rerun_elsewhere_is_byte_identical(self):
        other = self.path("datasets_again")
        proc = run_script(self.root, other, "--export-csv")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        gen = published(other)
        self.assertEqual(os.path.basename(gen), os.path.basename(self.gen))
        names = sorted(os.listdir(self.gen))
        self.assertEqual(names, sorted(os.listdir(gen)))
        self.assertTrue({"mask_heatmap.png", "observations.csv", "mask.csv", "generation.json"} <= set(names))
        for name in names:
            with open(os.path.join(self.gen, name), "rb") as a, open(os.path.join(gen, name), "rb") as b:
                first, second = a.read(), b.read()
            if name == "preprocessing_report.md":       # names its own directory
                first = first.replace(os.path.realpath(self.datasets).encode("utf-8"), b"<datasets>")
                second = second.replace(os.path.realpath(other).encode("utf-8"), b"<datasets>")
            self.assertTrue(first == second, name)
        today = dt.date.today().isoformat()
        for name in names:
            if not name.endswith((".npy", ".png")):
                self.assertNotIn(today, read_text(os.path.join(gen, name)), f"run timestamp in {name}")

    def test_csv_export_matches_arrays(self):
        X, M, ts, feats, *_ = load(self.gen)
        for name, array, parse in (("observations.csv", X, float), ("mask.csv", M, lambda v: bool(int(v)))):
            with self.subTest(file=name):
                with open(os.path.join(self.gen, name), encoding="utf-8", newline="") as fh:
                    rows = list(csv.reader(fh))
                self.assertEqual(rows[0], ["row_index", "date"] + column(feats, "feature_id"))
                self.assertEqual([r[:2] for r in rows[1:]], [[r["row_index"], r["date"]] for r in ts])
                values = np.array([[parse(v) for v in r[2:]] for r in rows[1:]], dtype=array.dtype)
                self.assertTrue(np.array_equal(values, array))

    def test_comment_rows_reported_not_treated_as_data(self):
        report = read_text(os.path.join(self.gen, "preprocessing_report.md"))
        self.assertIn("# comment one", report)
        self.assertIn("blank line(s)", report)

    # contract validator ---------------------------------------------------------------------------------------------

    def failed_checks(self, gen):
        return [name for name, ok, _ in reorganize.validate_dataset(gen) if not ok]

    def test_validator_rejects_contract_violations(self):
        X, M, *_ = load(self.gen)
        padded = tuple(int(i) for i in np.argwhere(~M)[0])
        single = None
        for r in read_rows(os.path.join(self.gen, "provenance.csv")):
            if r["disposition"] == "accepted":
                single = r
                break

        def nonzero_padding(gen):
            X2 = X.copy()
            X2[padded] = 1.0
            np.save(os.path.join(gen, "observations.npy"), X2, allow_pickle=False)

        def drop_provenance(gen):
            path = os.path.join(gen, "provenance.csv")
            with open(path, encoding="utf-8", newline="") as fh:
                rows = list(csv.reader(fh))
            keep = [rows[0]] + [r for r in rows[1:] if r[:4] != [single["row_index"], single["column_index"],
                                                                 single["source_file"], single["source_locator"]]]
            with open(path, "w", encoding="utf-8", newline="") as fh:
                csv.writer(fh, lineterminator="\n").writerows(keep)

        def swap_dates(gen):
            path = os.path.join(gen, "timestamps.csv")
            lines = read_text(path).split("\n")
            lines[1], lines[2] = lines[1].replace("2024-01-01", "2024-01-02"), lines[2].replace("2024-01-02",
                                                                                                "2024-01-01")
            with open(path, "w", encoding="utf-8", newline="") as fh:
                fh.write("\n".join(lines))

        def edit_manifest(gen):
            path = os.path.join(gen, "manifest.json")
            manifest = json.loads(read_text(path))
            manifest["normalization"] = "zscore"
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(manifest, fh)

        def pickled_array(gen):
            np.save(os.path.join(gen, "mask.npy"), np.array([{"a": 1}], dtype=object), allow_pickle=True)

        def remove_file(gen):
            os.remove(os.path.join(gen, "features.csv"))

        cases = [
            (nonzero_padding, {"X is exactly 0 wherever M is False", "manifest.json sha256 matches the five payload "
                                                                     "files"}),
            (drop_provenance, {"every M = True cell has a provenance record",
                               "manifest.json sha256 matches the five payload files"}),
            (swap_dates, {"timestamps.csv dates are YYYY-MM-DD, ascending and consecutive",
                          "manifest.json sha256 matches the five payload files"}),
            (edit_manifest, {"manifest.json schema, axes, dtypes, time step and normalization"}),
            (pickled_array, {"arrays load with allow_pickle=False"}),
            (remove_file, {"required files present"}),
        ]
        self.assertEqual(self.failed_checks(self.gen), [])
        for mutate, expected in cases:
            with self.subTest(mutation=mutate.__name__):
                gen = self.copy_generation(self.gen, mutate.__name__)
                mutate(gen)
                self.assertEqual(set(self.failed_checks(gen)), expected)
        proc = run_validate(self.path("nonzero_padding"))
        self.assertEqual(proc.returncode, reorganize.EXIT_INVALID)
        self.assertIn("FAIL  X is exactly 0 wherever M is False", proc.stdout)
        self.assertNotIn("1.0", proc.stdout)             # counts only, no values

    # heatmaps and portability ---------------------------------------------------------------------------------------

    def test_builtin_heatmaps_match_the_mask(self):
        datasets = self.path("builtin")
        proc = run_script(self.root, datasets, "--plot-renderer", "builtin")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        gen = published(datasets)
        _, M, _, feats, *_ = load(gen)
        spans = group_spans(feats)
        white = (255, 255, 255)
        for name, observed_only in reorganize.HEATMAP_FILES:
            with self.subTest(heatmap=name):
                img = read_png(os.path.join(gen, name))
                shown = np.flatnonzero(M.any(axis=1)) if observed_only else np.arange(M.shape[0])
                g = reorganize.heatmap_geometry(len(shown), M.shape[1], spans, observed_only)
                self.assertEqual(img.shape, (g["height"], g["width"], 3))
                for code, a, b in spans:
                    colour = reorganize.hex_rgb(reorganize.SPECS[code].color)
                    for f in range(a, b):
                        top = g["row_top"][f]
                        gutter = img[top:top + g["px_f"], g["gutter_x"]:g["gutter_x"] + g["gutter_w"]]
                        self.assertTrue((gutter == colour).all(), (name, f))
                        for i, t in enumerate(shown):
                            x = g["x0"] + i * g["px_t"]
                            cell = img[top:top + g["px_f"], x:x + g["px_t"]]
                            self.assertTrue((cell == (colour if M[t, f] else white)).all(), (name, f, int(t)))
                self.assertEqual(len(g["separators"]), sum(1 for _, a, b in spans if b > a) - 1)
                for y in g["separators"]:
                    self.assertTrue((img[y, g["x0"]:g["x0"] + g["plot_w"]] == reorganize.INK).all())
        report = read_text(os.path.join(gen, "preprocessing_report.md"))
        self.assertIn("heatmaps: built-in renderer", report)
        self.assertIn("### Heatmap legend", report)
        again = self.path("builtin_again")
        self.assertEqual(run_script(self.root, again, "--plot-renderer", "builtin").returncode, 0)
        for name, _ in reorganize.HEATMAP_FILES:
            self.assertEqual(sha256_of(os.path.join(gen, name)), sha256_of(os.path.join(published(again), name)))

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is not installed")
    def test_auto_renderer_uses_matplotlib_when_installed(self):
        self.assertNotIn("warning:", self.proc.stderr)  # the matplotlib path drew without falling back
        report = read_text(os.path.join(self.gen, "preprocessing_report.md"))
        self.assertIn("heatmaps: matplotlib", report)
        with open(os.path.join(self.gen, "mask_heatmap.png"), "rb") as fh:
            self.assertEqual(fh.read(8), b"\x89PNG\r\n\x1a\n")

    def test_auto_renderer_without_matplotlib_uses_builtin(self):
        datasets = self.path("no_matplotlib")
        proc = run_script_with_fake_matplotlib(self.root, datasets, False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("warning:", proc.stderr)       # a missing matplotlib is the normal case, not a failure
        gen = published(datasets)
        for name, _ in reorganize.HEATMAP_FILES:
            read_png(os.path.join(gen, name))           # decodes only the built-in renderer's format
        self.assertIn("heatmaps: built-in renderer", read_text(os.path.join(gen, "preprocessing_report.md")))

    def test_auto_renderer_falls_back_when_matplotlib_cannot_draw(self):
        datasets = self.path("broken_matplotlib")
        proc = run_script_with_fake_matplotlib(self.root, datasets, True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("warning: matplotlib could not draw the heatmaps", proc.stderr)
        gen = published(datasets)
        for name, _ in reorganize.HEATMAP_FILES:
            read_png(os.path.join(gen, name))
        self.assertIn("heatmaps: built-in renderer", read_text(os.path.join(gen, "preprocessing_report.md")))

    def test_matplotlib_renderer_required_but_missing_fails_before_writing(self):
        datasets = self.path("no_matplotlib_required")
        proc = run_script_with_fake_matplotlib(self.root, datasets, False, "--plot-renderer", "matplotlib")
        self.assertEqual(proc.returncode, reorganize.EXIT_STRUCTURE, proc.stderr)
        self.assertIn("matplotlib is not available", proc.stderr)
        self.assertFalse(os.path.exists(datasets), "nothing may be written when validation fails")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_arrays_load_into_pytorch(self):
        import torch
        X = torch.from_numpy(np.load(os.path.join(self.gen, "observations.npy"), allow_pickle=False))
        M = torch.from_numpy(np.load(os.path.join(self.gen, "mask.npy"), allow_pickle=False))
        self.assertEqual((X.dtype, M.dtype), (torch.float64, torch.bool))
        self.assertEqual(tuple(X.shape), (EXPECTED_D, EXPECTED_S))
        self.assertEqual(int(M.sum()), EXPECTED_M)
        self.assertEqual(float(X[~M].abs().sum()), 0.0)


# ---------------------------------------------------------------------------------------------------- golden fixture
#
# A tiny dataset whose complete expected output is written out by hand below, independently of the script:
# which day each value lands on, which column it lands in, and which cells stay padding.

GOLDEN = {
    "B": [B_HEADER, ["2024-03-01", "1.0", "", "0.0"]],
    "C": [C_HEADER,
          ["2024-03-03", "LabG", "Sodium", "2951-2", "140", "mmol/L", "135-145", "", "attrG"],
          ["2024-03-03", "LabG", "Sodium", "2951-2", "140", "mmol/L", "135-145", "", "attrG"],   # exact duplicate
          ["2024-03-04", "LabG", "Sodium", "2951-2", "139", "mmol/L", "135-145", "", "attrG"],
          ["2024-03-04", "LabG", "Sodium", "2951-2", "141", "mmol/L", "135-145", "", "attrG"],   # conflict
          ["2024-03-05", "LabG", "Albumin", "1751-7", "4.0", "g/dL", "", "", "attrG"]],         # no reference
    "D": [D_HEADER, ["2024-03-02", "Clinical 12-lead", "SiteA", "61", "", "", "", "", "", "", "", "", "", "", "",
                     "Sinus", "report"]],
    "F": [F_HEADER, ["v1.0", "2024-03-06", "AssayR", "v1", "1.0", "2024-03-20", "detected", "7.5", "", "", "", "",
                     "", "", "", "", "True", "r.pdf", "r.pdf", ""]],
    "Fp": [FP_HEADER, ["v1.0", "2024-03-06", "AssayG", "GENE9", "p.X9Y", "", "", "SNV", "0.8", "", "0.1", "False",
                       "VUS", "", "g.pdf"]],
}
GOLDEN_DATES = ["2024-03-01", "2024-03-02", "2024-03-03", "2024-03-04", "2024-03-05", "2024-03-06"]
GOLDEN_FEATURES = [            # group_id, variable_name, unit, assay_id, assay_version — in array order
    ("B", "flair_signal_ml_broad_96th", "mL", "", ""),
    ("B", "cavity_ml", "mL", "", ""),
    ("C", "Albumin", "g/dL", "LabG", ""),
    ("C", "Sodium", "mmol/L", "LabG", ""),
    ("D", "Heart_rate_bpm", "bpm", "Clinical 12-lead", ""),
    ("F", "TMS", "score", "AssayR", "v1"),
    ("Fp", "vaf_pct", "%", "AssayG", ""),
]
GOLDEN_CELLS = {(0, 0): 1.0, (0, 1): 0.0, (1, 4): 61.0, (2, 3): 140.0, (4, 2): 4.0, (5, 5): 7.5, (5, 6): 0.8}
GOLDEN_IDENTITIES = {          # canonical identity JSON, as documented: group first, then the identity fields
    0: '[["group","B"],["variable","flair_signal_ml_broad_96th"],["unit","mL"]]',
    3: '[["group","C"],["assay","LabG"],["variable","Sodium"],["unit","mmol/L"],["loinc","2951-2"]]',
}


class GoldenFixtureTest(TempDirTestCase):

    def test_alignment_matches_the_hand_written_expectation(self):
        root = self.path("golden")
        for code, rows in GOLDEN.items():
            write_csv(os.path.join(root, PATHS[code]), rows)
        proc = run_script(root, self.path("datasets"), "--no-plots")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        gen = published(self.path("datasets"))
        X, M, ts, feats, prov, rd = load(gen)

        self.assertEqual(column(ts, "date"), GOLDEN_DATES)          # 2024-03-04 stays as an empty day
        self.assertEqual([tuple(r[k] for k in FEATURE_HEADER[2:]) for r in feats], GOLDEN_FEATURES)
        expected_X = np.zeros((len(GOLDEN_DATES), len(GOLDEN_FEATURES)))
        expected_M = np.zeros(expected_X.shape, dtype=bool)
        for cell, value in GOLDEN_CELLS.items():
            expected_X[cell], expected_M[cell] = value, True
        self.assertTrue(np.array_equal(M, expected_M))
        self.assertTrue(np.array_equal(X, expected_X))
        for j, identity in GOLDEN_IDENTITIES.items():
            expected_id = f"{GOLDEN_FEATURES[j][0]}-{hashlib.sha256(identity.encode('utf-8')).hexdigest()[:12]}"
            self.assertEqual(feats[j]["feature_id"], expected_id)

        per_cell = Counter((int(r["row_index"]), int(r["column_index"])) for r in prov)
        self.assertEqual(dict(per_cell), {cell: (2 if cell == (2, 3) else 1) for cell in GOLDEN_CELLS})
        self.assertEqual(sorted(r["source_line"] for r in prov if (r["row_index"], r["column_index"]) == ("2", "3")),
                         ["2", "3"])
        quarantined = rd("quarantined_observations.csv")
        self.assertEqual(sorted((r["date"], r["row_index"], r["column_index"], r["source_line"]) for r in quarantined),
                         [("2024-03-04", "3", "3", "4"), ("2024-03-04", "3", "3", "5")])

        refs = {(int(r["row_index"]), int(r["column_index"])): r for r in rd("reference_metadata.csv")}
        self.assertEqual(set(refs), set(GOLDEN_CELLS))
        self.assertEqual(tuple(refs[(2, 3)][k] for k in ("reference_kind", "reference_status", "lower_bound",
                                                         "upper_bound", "reference_unit")),
                         ("clinical_reference_interval", "BOTH", "135.0", "145.0", "mmol/L"))
        self.assertEqual((refs[(4, 2)]["reference_status"], refs[(4, 2)]["lower_bound"]), ("NONE", ""))
        self.assertTrue(M[4, 2], "an observation without a reference stays observed")
        self.assertEqual(tuple(refs[(5, 6)][k] for k in ("reference_kind", "reference_status", "lower_bound")),
                         ("detection_limit", "LOWER_ONLY", "0.1"))
        self.assertTrue(all(refs[c]["reference_status"] == "NONE" for c in ((0, 0), (0, 1), (1, 4), (5, 5))))


# ---------------------------------------------------------------------------------------------------- publication


class PublicationTest(TempDirTestCase):

    def run_quietly(self, root, datasets, **kwargs):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            result, pub = reorganize.run(root, datasets, plots=False, **kwargs)
        return result, pub, err.getvalue()

    def test_new_data_gives_a_new_generation_and_never_rewrites_the_old_one(self):
        root = build_dataset(self.path("ds"))
        datasets = self.path("datasets")
        self.assertEqual(run_script(root, datasets, "--no-plots").returncode, 0)
        first = published(datasets)
        frozen = snapshot(first)
        rows = C_ROWS + [["2024-01-05", "LabZ", "Sodium", "2951-2", "140", "mmol/L", "135-145", "", "attrZ"]]
        build_dataset(root, c_rows=rows)
        proc = run_script(root, datasets, "--no-plots")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        second = published(datasets)
        self.assertNotEqual(second, first)
        self.assertEqual(generations(datasets), sorted([os.path.basename(first), os.path.basename(second)]))
        self.assertEqual(snapshot(first), frozen, "a published generation is never modified")
        for gen in (first, second):
            self.assertEqual(run_validate(gen).returncode, 0)

    def test_existing_generation_with_different_content_is_not_overwritten(self):
        root = build_dataset(self.path("ds"))
        datasets = self.path("datasets")
        self.assertEqual(run_script(root, datasets, "--no-plots").returncode, 0)
        gen = published(datasets)
        with open(os.path.join(gen, "features.csv"), "a", encoding="utf-8") as fh:
            fh.write("tampered\n")
        frozen = snapshot(gen)
        proc = run_script(root, datasets, "--no-plots")
        self.assertEqual(proc.returncode, reorganize.EXIT_STRUCTURE)
        self.assertIn("never rewritten", proc.stderr)
        self.assertEqual(snapshot(gen), frozen)
        self.assertEqual(leftovers(datasets), [])

    def test_failed_validation_publishes_nothing(self):
        root = build_dataset(self.path("ds"))
        datasets = self.path("datasets")
        failing = [("synthetic check", False, "forced failure")]
        with mock.patch.object(reorganize, "validate_dataset", return_value=failing):
            with self.assertRaises(reorganize.ValidationFailed):
                self.run_quietly(root, datasets)
        self.assertEqual(os.listdir(datasets), [], "no generation, staging directory or LATEST pointer")

    def test_input_changed_during_the_run_publishes_nothing(self):
        root = build_dataset(self.path("ds"))
        datasets = self.path("datasets")
        original = reorganize.reorganize

        def reorganize_then_edit(data_dir):
            result = original(data_dir)
            with open(os.path.join(data_dir, PATHS["B"]), "a", encoding="utf-8", newline="") as fh:
                fh.write("2024-01-20,1.0,1.0,1.0\r\n")
            return result

        with mock.patch.object(reorganize, "reorganize", side_effect=reorganize_then_edit):
            with self.assertRaises(reorganize.StructureError) as ctx:
                self.run_quietly(root, datasets)
        self.assertIn("input file changed", str(ctx.exception))
        self.assertEqual(os.listdir(datasets), [])

    def test_reference_sidecar_failure_does_not_block_publication(self):
        root = build_dataset(self.path("ds"))
        _, normal, _ = self.run_quietly(root, self.path("normal"))
        with mock.patch.object(reorganize, "reference_inventory", side_effect=RuntimeError("synthetic failure")):
            _, pub, err = self.run_quietly(root, self.path("failing"))
        gen = pub["path"]
        self.assertEqual(pub["status"], "published")
        self.assertIn("warning: the reference sidecars were not produced (RuntimeError)", err)
        self.assertEqual([n for n, ok, _ in reorganize.validate_dataset(gen) if not ok], [])
        for name in REFERENCE_FILES:
            self.assertFalse(os.path.exists(os.path.join(gen, name)), name)
        info = json.loads(read_text(os.path.join(gen, "generation.json")))
        self.assertEqual(info["reference_sidecars"], "not produced (RuntimeError)")
        self.assertIn("not produced in this run", read_text(os.path.join(gen, "preprocessing_report.md")))
        for name in PAYLOADS + ["manifest.json"]:   # the dataset itself is unaffected
            self.assertEqual(sha256_of(os.path.join(gen, name)), sha256_of(os.path.join(normal["path"], name)), name)

    def test_same_day_numeric_and_censored_values_quarantined_and_empty_columns_kept(self):
        rows = C_ROWS + [["2024-01-15", "LabA", "CRP", "1988-5", "<0.5", "mg/L", "<5.0", "", "attrA"]]
        root = build_dataset(self.path("ds"), c_rows=rows)
        datasets = self.path("datasets")
        proc = run_script(root, datasets, "--no-plots")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        X, M, ts, feats, prov, rd = load(published(datasets))
        crp = where(feats, group_id="C", variable_name="CRP")
        self.assertEqual(len(crp), 1, "the signal keeps its column")
        j = int(crp[0]["column_index"])
        self.assertEqual(int(M[:, j].sum()), 0, "every CRP cell is masked")
        self.assertEqual(crp[0]["n_observed"], "0")
        # the last accepted observation is now 2024-01-11, so the calendar ends there
        self.assertEqual((ts[0]["date"], ts[-1]["date"], len(ts)), ("2024-01-01", "2024-01-11", 11))
        q = where(rd("quarantined_observations.csv"), feature_id=crp[0]["feature_id"])
        self.assertEqual(len(q), 1)
        self.assertEqual((q[0]["conflict"], q[0]["row_index"], q[0]["date"]),
                         (reorganize.R_CONFLICT_MIXED, "", "2024-01-15"))
        censored = where(rd("non_numeric_observations.csv"), feature_id=crp[0]["feature_id"], date="2024-01-15")
        self.assertEqual(column(censored, "in_quarantined_cell"), ["True"])
        self.assertIn("Signals without any accepted observation", read_text(
            os.path.join(published(datasets), "preprocessing_report.md")))


class StructuralFailureTest(TempDirTestCase):

    def test_structural_inconsistencies_fail_explicitly(self):
        cases = [
            ("extra_column", "unexpected"),
            ("missing_column", "missing"),
            ("ragged_row", "fields, expected"),
            ("comment_in_labs", "comment rows are not supported"),
            ("empty_test_name", "required identity field"),
        ]
        for mutation, message in cases:
            with self.subTest(mutation=mutation):
                rows = [list(r) for r in C_ROWS]
                if mutation == "extra_column":
                    rows = [r + (["Extra"] if i == 0 else ["x"]) for i, r in enumerate(rows)]
                elif mutation == "missing_column":
                    rows = [r[:-1] for r in rows]
                elif mutation == "ragged_row":
                    rows[3] = rows[3][:-2]
                elif mutation == "comment_in_labs":
                    rows.insert(2, ["# a note"])
                elif mutation == "empty_test_name":
                    rows[1][2] = ""
                root = build_dataset(self.path(mutation, "ds"), c_rows=rows)
                datasets = self.path(mutation, "datasets")
                proc = run_script(root, datasets)
                self.assertEqual(proc.returncode, reorganize.EXIT_STRUCTURE, proc.stderr)
                self.assertIn(message, proc.stderr)
                self.assertFalse(os.path.exists(datasets), "nothing may be written when validation fails")

    def test_missing_input_file_fails(self):
        root = build_dataset(self.path("ds"))
        os.remove(os.path.join(root, PATHS["Fp"]))
        proc = run_script(root, self.path("datasets"))
        self.assertEqual(proc.returncode, reorganize.EXIT_STRUCTURE)
        self.assertIn("expected file not found", proc.stderr)

    def test_datasets_dir_inside_dataset_refused_and_dataset_untouched(self):
        root = build_dataset(self.path("ds"))
        before = snapshot(root)
        proc = run_script(root, os.path.join(root, "derived"))
        self.assertEqual(proc.returncode, reorganize.EXIT_STRUCTURE)
        self.assertIn("outside the dataset", proc.stderr)
        self.assertEqual(snapshot(root), before)

    def test_datasets_dir_that_is_a_generation_refused(self):
        root = build_dataset(self.path("ds"))
        datasets = self.path("datasets")
        self.assertEqual(run_script(root, datasets, "--no-plots").returncode, 0)
        gen = published(datasets)
        frozen = snapshot(gen)
        proc = run_script(root, gen, "--no-plots")
        self.assertEqual(proc.returncode, reorganize.EXIT_STRUCTURE)
        self.assertIn("holds a dataset itself", proc.stderr)
        self.assertEqual(snapshot(gen), frozen)


class HelperTest(unittest.TestCase):

    def test_value_classification(self):
        cases = [
            ("4.2", "numeric"), ("-10", "numeric"), ("0", "numeric"), ("0.0", "numeric"), (" 7 ", "numeric"),
            ("1e3", "numeric"), (".5", "numeric"), ("<0.5", "non_numeric"), (">=60", "non_numeric"),
            ("<0.1%", "non_numeric"), ("Negative", "non_numeric"), ("1:40", "non_numeric"), ("5-10", "non_numeric"),
            ("nan", "non_numeric"), ("inf", "non_numeric"), ("1e999", "non_numeric"), ("", "empty"), ("  ", "empty"),
        ]
        for raw, kind in cases:
            with self.subTest(raw=raw):
                self.assertEqual(reorganize.classify_value(raw)[0], kind)

    def test_censored_parts(self):
        self.assertEqual(reorganize.censored_parts("<0.5"), ("<", "0.5"))
        self.assertEqual(reorganize.censored_parts(" >= 60 "), (">=", "60"))
        self.assertEqual(reorganize.censored_parts("<0.1 %"), ("<", "0.1%"))
        self.assertEqual(reorganize.censored_parts("4.2"), ("", ""))

    def test_date_parsing(self):
        cases = [
            ("2024-01-02", "day"), (" 2024-01-02 ", "day"), ("2024-01", "month"), ("2024", "year"),
            ("2024-02-30", "invalid"), ("01/02/2024", "unrecognised"), ("", "missing"),
        ]
        for raw, precision in cases:
            with self.subTest(raw=raw):
                date, prec, _ = reorganize.parse_date(raw)
                self.assertEqual(prec, precision)
                self.assertEqual(date is not None, precision == "day")

    def test_reference_parsing(self):
        cases = [   # text, observation unit -> status, lower, upper, lower_inclusive, upper_inclusive
            ("3.5-5.1", "mmol/L", ("BOTH", 3.5, 5.1, "", "")),
            ("-1.5-2.5", "", ("BOTH", -1.5, 2.5, "", "")),
            ("<1.0", "mg/L", ("UPPER_ONLY", None, 1.0, "", "false")),
            ("<=200", "mg/dL", ("UPPER_ONLY", None, 200.0, "", "true")),
            ("≤0.5", "", ("UPPER_ONLY", None, 0.5, "", "true")),
            (">=60 mL/min", "mL/min", ("LOWER_ONLY", 60.0, None, "true", "")),
            ("> 39", "ng/mL", ("LOWER_ONLY", 39.0, None, "false", "")),
            (">=60 mL/min", "mg/dL", ("INVALID", None, None, "", "")),
            ("5-3", "", ("INVALID", None, None, "", "")),
            ("5-5", "", ("INVALID", None, None, "", "")),
            ("Negative", "", ("INVALID", None, None, "", "")),
            ("see table", "", ("INVALID", None, None, "", "")),
            ("", "mg/dL", ("NONE", None, None, "", "")),
        ]
        for text, unit, expected in cases:
            with self.subTest(text=text, unit=unit):
                ref = reorganize.parse_reference_text(text, unit)
                self.assertEqual((ref["status"], ref["lower"], ref["upper"], ref["lower_inclusive"],
                                  ref["upper_inclusive"]), expected)

    def test_default_paths_are_relative_to_the_repository(self):
        args = reorganize.build_parser().parse_args([])
        repo = os.path.dirname(HERE)
        self.assertEqual(args.data_dir, os.path.join(repo, "data"))
        self.assertEqual(args.datasets_dir, os.path.join(repo, "outputs", "datasets"))
        self.assertEqual((args.plot_renderer, args.validate), ("auto", None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
