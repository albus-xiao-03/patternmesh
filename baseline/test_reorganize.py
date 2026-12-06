"""Automated tests for baseline/reorganize.py, run on a synthetic dataset only (fabricated values).

Needs only NumPy and the standard library (unittest); PyTorch is exercised when it is installed.
From the repository root, run either of:

    python baseline/test_reorganize.py
    python -m pytest baseline -q
"""
import csv
import datetime as dt
import hashlib
import importlib.util
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "reorganize.py")
_spec = importlib.util.spec_from_file_location("reorganize", SCRIPT)
reorganize = importlib.util.module_from_spec(_spec)
sys.modules["reorganize"] = reorganize          # dataclasses resolve annotations through sys.modules
_spec.loader.exec_module(reorganize)

SENTINEL_NUMBER = "4242.4242"      # must never appear in terminal output
SENTINEL_TEXT = "SENTINELTEXT"

PATHS = {code: reorganize.SPECS[code].path for code in reorganize.GROUP_ORDER}

# Observation columns, defined independently of the script, for the accounting test.
OBS_COLUMNS = {
    "B": ["flair_signal_ml_broad_96th", "flair_signal_ml_strict_99_5th", "cavity_ml"],
    "C": ["Value"],
    "D": ["Heart_rate_bpm", "Atrial_rate_bpm", "PR_ms", "QRS_ms", "QT_ms", "QTc_on_record_ms", "Est_QTcF_ms",
          "Est_QTcB_ms", "P_axis_deg", "R_axis_deg", "T_axis_deg", "Rhythm_or_interpretation"],
    "F": ["TMS", "tumor_fraction", "TMB_mut_per_Mb", "ctDNA_PPM", "n_informative", "n_vus", "result_call", "MSI"],
    "Fp": ["vaf_pct", "copy_number"],
}

B_ROWS = [
    ["date", "flair_signal_ml_broad_96th", "flair_signal_ml_strict_99_5th", "cavity_ml"],
    ["2024-01-01", "10.5", "8.25", "0.0"],                       # genuine zero (cavity)
    ["2024-01-05", "11.0", "9.0", "1.5"],
]
C_ROWS = [
    ["Date", "Lab", "Test", "LOINC", "Value", "Unit", "Reference_range", "Flag", "Lab_attribution"],
    ["2024-01-02", "LabA", "Glucose", "2345-7", "95", "mg/dL", "70-99", "", "attrA"],
    ["2024-01-02", "LabA", "Glucose", "2345-7", SENTINEL_NUMBER, "mg/dL", "70-99", "H", "attrA"],  # same-day repeat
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
     "g1.pdf"],
    ["v1.0", "2024-01-09", "AssayG", "GENE2", "p.C2D", "", "", "Amplification", "", "3.1", "", "", "VUS", "note",
     "g1.pdf"],
    ["v1.0", "2024-01-07", "AssayS", "GENE3", "p.E3F", "", "", "SNV", "", "", "", "", "VUS", "note", "s1.pdf"],
]

EXPECTED_T = 15                    # 2024-01-01 … 2024-01-15
EXPECTED_EMPTY_ROWS = 3            # 2024-01-12, 13, 14
EXPECTED_NUMERIC = 6 + 9 + 25 + 7 + 2
EXPECTED_FEATURES = {"B": 3, "C": 8, "D": 15, "F": 7, "F′": 2}


def write_csv(path, rows, trailer=(), crlf=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\r\n" if crlf else "\n")
        w.writerows(rows)
        for line in trailer:
            fh.write(line + ("\r\n" if crlf else "\n"))


def build_dataset(root, c_rows=None, extra_files=True):
    write_csv(os.path.join(root, PATHS["B"]), B_ROWS, crlf=True)
    write_csv(os.path.join(root, PATHS["C"]), c_rows or C_ROWS, crlf=True)
    write_csv(os.path.join(root, PATHS["D"]), D_ROWS, D_TRAILER, crlf=True)
    write_csv(os.path.join(root, PATHS["F"]), F_ROWS)
    write_csv(os.path.join(root, PATHS["Fp"]), FP_ROWS)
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


def run_script(data, out, *extra):
    return subprocess.run([sys.executable, SCRIPT, "--data-dir", str(data), "--out-dir", str(out), *extra],
                          capture_output=True, text=True)


def run_script_with_fake_matplotlib(data, out, broken, *extra):
    """Run the script in a child process in which matplotlib is missing (`import matplotlib` fails) or,
    with broken=True, imports but cannot draw (an empty stand-in module)."""
    fake = "types.ModuleType('matplotlib')" if broken else "None"
    code = (f"import runpy, sys, types; sys.modules['matplotlib'] = {fake}; sys.argv = sys.argv[1:]; "
            "runpy.run_path(sys.argv[0], run_name='__main__')")
    return subprocess.run([sys.executable, "-c", code, SCRIPT, "--data-dir", str(data), "--out-dir", str(out),
                           *extra], capture_output=True, text=True)


def read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def read_rows(path):
    """A CSV output as a list of dicts of strings (no type inference)."""
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def where(rows, **conditions):
    return [r for r in rows if all(r[k] == v for k, v in conditions.items())]


def column(rows, name):
    return [r[name] for r in rows]


def load(out):
    X = np.load(os.path.join(out, "observations.npy"))
    M = np.load(os.path.join(out, "mask.npy"))
    rd = lambda name: read_rows(os.path.join(out, name))
    return X, M, rd("timestamps.csv"), rd("features.csv"), rd("provenance.csv"), rd


def find_cell(features, timestamps, date, **identity):
    sel = where(features, **identity)
    assert sel, identity
    t = [int(r["t_index"]) for r in timestamps if r["date"] == date][0]
    return t, [int(r["f_index"]) for r in sel]


def group_spans(features):
    spans, start = [], 0
    for code in reorganize.GROUP_ORDER:
        n = len(where(features, group=reorganize.SPECS[code].display))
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


class SyntheticRunTest(TempDirTestCase):
    """Checks on one run of the script over the synthetic dataset (with --export-csv), shared by the tests."""

    @classmethod
    def setUpClass(cls):
        cls.base = tempfile.mkdtemp(prefix="reorganize-synthetic-")
        cls.root = build_dataset(os.path.join(cls.base, "dataset"))
        cls.before = snapshot(cls.root)
        cls.out = os.path.join(cls.base, "run1", "out")
        cls.proc = run_script(cls.root, cls.out, "--export-csv")
        cls.after = snapshot(cls.root)
        if cls.proc.returncode != 0:
            shutil.rmtree(cls.base, ignore_errors=True)
            raise RuntimeError("the synthetic run failed:\n" + cls.proc.stderr)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.base, ignore_errors=True)

    # 1–2 -------------------------------------------------------------------------------------------------------

    def test_shapes_identical_and_two_dimensional(self):
        X, M, *_ = load(self.out)
        self.assertEqual(X.shape, M.shape)
        self.assertEqual((X.ndim, M.ndim), (2, 2))
        self.assertEqual((X.dtype, M.dtype), (np.dtype(np.float64), np.dtype(np.bool_)))
        self.assertEqual(X.shape, (EXPECTED_T, sum(EXPECTED_FEATURES.values())))

    # 3 -----------------------------------------------------------------------------------------------------------

    def test_chronological_index_contains_every_day(self):
        X, M, ts, *_ = load(self.out)
        days = [dt.date.fromisoformat(d) for d in column(ts, "date")]
        self.assertEqual((days[0], days[-1]), (dt.date(2024, 1, 1), dt.date(2024, 1, 15)))
        self.assertTrue(all((b - a).days == 1 for a, b in zip(days, days[1:])))
        self.assertEqual([int(i) for i in column(ts, "t_index")], list(range(len(days))))
        self.assertEqual(len(days), X.shape[0])
        observed_rows = M.any(axis=1)
        self.assertEqual(int((~observed_rows).sum()), EXPECTED_EMPTY_ROWS)
        self.assertEqual([d for d, any_ in zip(column(ts, "date"), observed_rows) if not any_],
                         ["2024-01-12", "2024-01-13", "2024-01-14"])
        self.assertFalse(X[~observed_rows].any())

    # 4–6 ---------------------------------------------------------------------------------------------------------

    def test_padding_has_mask_zero(self):
        X, M, _, _, prov, _ = load(self.out)
        self.assertFalse(np.any(X[~M]), "padding must be 0")
        self.assertEqual(int(M.sum()), len(prov))
        self.assertEqual(len(prov), EXPECTED_NUMERIC)
        observed = {(int(r["t_index"]), int(r["f_index"])) for r in prov}
        self.assertEqual(len(observed), len(prov))
        self.assertEqual(observed, {(int(t), int(f)) for t, f in zip(*np.nonzero(M))})

    def test_genuine_observations_have_mask_one(self):
        X, M, _, _, prov, _ = load(self.out)
        for r in prov:
            t, f = int(r["t_index"]), int(r["f_index"])
            self.assertTrue(M[t, f])
            self.assertEqual(X[t, f], float(r["raw_value"]))
            self.assertEqual(X[t, f], float(r["value"]))

    def test_zero_valued_observations_distinguished_from_padding(self):
        X, M, ts, feats, _, _ = load(self.out)
        cases = [
            ("2024-01-01", dict(group="B", variable="cavity_ml")),
            ("2024-01-03", dict(group="C", assay="LabA", variable="Glucose", unit="mg/dL", repeat_slot="1")),
            ("2024-01-02", dict(group="D", variable="R_axis_deg", site_or_device="SiteA")),
            ("2024-01-07", dict(group="F", variable="TMS", assay_version="v2 (>2000 loci)")),
            ("2024-01-07", dict(group="F", variable="n_informative", assay="AssayS")),
            ("2024-01-07", dict(group="F", variable="n_vus", assay="AssayS")),
        ]
        for date, ident in cases:
            with self.subTest(date=date, **ident):
                t, fs = find_cell(feats, ts, date, **ident)
                self.assertEqual(len(fs), 1)
                self.assertEqual(X[t, fs[0]], 0.0)
                self.assertTrue(M[t, fs[0]])
        self.assertEqual(int(np.sum((X == 0) & M)), 6)
        # an unobserved neighbour of a zero is padding
        t, fs = find_cell(feats, ts, "2024-01-02", group="B", variable="cavity_ml")
        self.assertEqual(X[t, fs[0]], 0.0)
        self.assertFalse(M[t, fs[0]])

    # 7 -----------------------------------------------------------------------------------------------------------

    def test_feature_ids_unique_and_stable(self):
        _, _, _, feats, _, _ = load(self.out)
        ids = column(feats, "feature_id")
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual([int(i) for i in column(feats, "f_index")], list(range(len(ids))))
        self.assertTrue(all(i.split("-")[0] in {"B", "C", "D", "F", "Fp"} for i in ids))
        self.assertEqual(dict(Counter(column(feats, "group"))), EXPECTED_FEATURES)
        # stable when unrelated data is added: existing variables keep their ids
        root = self.path("dataset_plus")
        rows = C_ROWS + [["2024-01-05", "LabZ", "Sodium", "2951-2", "140", "mmol/L", "135-145", "", "attrZ"]]
        build_dataset(root, c_rows=rows)
        proc = run_script(root, self.path("out_plus"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        feats2 = read_rows(self.path("out_plus", "features.csv"))
        old = {r["identity_json"] + "#" + r["repeat_slot"]: r["feature_id"] for r in feats}
        new = {r["identity_json"] + "#" + r["repeat_slot"]: r["feature_id"] for r in feats2}
        self.assertTrue(all(new[k] == v for k, v in old.items()))
        self.assertEqual(len(new), len(old) + 1)

    # 8 -----------------------------------------------------------------------------------------------------------

    def test_every_observation_traceable_to_source(self):
        X, M, ts, feats, prov, _ = load(self.out)
        cache = {}
        for r in prov:
            path = os.path.join(self.root, r["source_file"])
            recs = cache.setdefault(path, _records_by_line(path))
            rec = recs[int(r["source_line"])]
            self.assertEqual(rec[r["source_column"]], r["raw_value"])
            t, f = int(r["t_index"]), int(r["f_index"])
            self.assertEqual(ts[t]["date"], r["date"])
            self.assertEqual(r["date"], r["original_date"].strip())
            self.assertEqual(X[t, f], float(rec[r["source_column"]]))
            feat = feats[f]
            self.assertEqual((feat["feature_id"], feat["source_file"]), (r["feature_id"], r["source_file"]))
            if feat["group"] == "C":
                self.assertEqual((rec["Lab"], rec["Test"], rec["LOINC"], rec["Unit"]),
                                 (feat["assay"], feat["variable"], feat["loinc"], feat["unit"]))
            else:
                self.assertEqual(feat["variable"], r["source_column"])

    def test_every_non_empty_observation_cell_accounted_for(self):
        """Never silently omit: each non-empty observation cell is in exactly one output list."""
        _, _, _, _, prov, rd = load(self.out)
        nonnum, undated = rd("non_numeric_observations.csv"), rd("undated_observations.csv")
        expected = set()
        for code, path in PATHS.items():
            recs = _records_by_line(os.path.join(self.root, path))
            for line, rec in recs.items():
                cells = [c for c in OBS_COLUMNS[code] if rec[c].strip() or code == "C"]
                expected |= {(path, line, c) for c in cells} if cells else {(path, line, "")}
        seen = [(r["source_file"], int(r["source_line"]), r["source_column"])
                for rows in (prov, nonnum, undated) for r in rows]
        self.assertEqual(len(seen), len(set(seen)), "an observation appears in more than one output")
        self.assertEqual(set(seen), expected)

    # 9 -----------------------------------------------------------------------------------------------------------

    def test_same_day_repeats_not_lost(self):
        X, M, ts, feats, prov, rd = load(self.out)
        t, fs = find_cell(feats, ts, "2024-01-02", group="C", assay="LabA", variable="Glucose", unit="mg/dL")
        self.assertEqual(len(fs), 2)
        self.assertTrue(all(M[t, f] for f in fs))
        self.assertEqual(sorted(X[t, f] for f in fs), [95.0, float(SENTINEL_NUMBER)])
        slots = [feats[f]["feature_id"] for f in fs]
        self.assertEqual(slots[1], slots[0] + "-r2")
        coll = rd("collisions.csv")
        self.assertEqual(len(coll), 2)
        glucose = where(coll, date="2024-01-02")[0]
        self.assertEqual((glucose["numeric_values_identical"], glucose["exact_duplicate_records"]), ("False", "False"))
        potassium = where(coll, date="2024-01-06")[0]
        self.assertEqual(potassium["exact_duplicate_records"], "True")
        self.assertEqual((potassium["n_duplicate_records"], glucose["n_duplicate_records"]), ("1", "0"))
        t, fs = find_cell(feats, ts, "2024-01-06", group="C", variable="Potassium")
        self.assertEqual(len(fs), 2)
        self.assertTrue(all(M[t, f] and X[t, f] == 4.1 for f in fs))

    # 10 ----------------------------------------------------------------------------------------------------------

    def test_repeated_runs_are_byte_identical(self):
        again = self.path("again")
        proc = run_script(self.root, again, "--export-csv")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        names = sorted(os.listdir(self.out))
        self.assertEqual(names, sorted(os.listdir(again)))
        self.assertTrue({"mask_heatmap.png", "observations.csv", "mask.csv", "preprocessing_report.md"} <= set(names))
        for name in names:
            with open(os.path.join(self.out, name), "rb") as a, open(os.path.join(again, name), "rb") as b:
                self.assertTrue(a.read() == b.read(), name)

    # 11 ----------------------------------------------------------------------------------------------------------

    def test_dataset_unchanged(self):
        self.assertEqual(self.before, self.after)
        report = read_text(os.path.join(self.out, "preprocessing_report.md"))
        self.assertIn("| Input files unchanged after the run | yes (SHA-256 identical) |", report)

    # additional behaviour ----------------------------------------------------------------------------------------

    def test_non_numeric_undated_and_valueless_records_reported(self):
        _, _, _, feats, _, rd = load(self.out)
        nonnum, undated = rd("non_numeric_observations.csv"), rd("undated_observations.csv")
        reasons = Counter(column(nonnum, "reason"))
        self.assertEqual(reasons[reorganize.R_CENSORED], 2)               # CRP <0.5, tumor_fraction <0.1%
        self.assertEqual(reasons[reorganize.R_TEXT], 3)                   # culture text, QTc text, TMS text
        self.assertEqual(reasons[reorganize.R_CATEGORICAL], 6 + 5 + 1)    # rhythm, result_call, MSI
        self.assertEqual(reasons[reorganize.R_NO_VALUE], 1)               # variant record without VAF/copy number
        culture = where(nonnum, raw_value=SENTINEL_TEXT)[0]
        self.assertEqual(culture["has_tensor_column"], "False")
        self.assertNotIn("Culture", column(feats, "variable"))
        self.assertEqual(sorted(column(undated, "date_reason")),
                         ["ambiguous date (month precision only)", "unidentified date (invalid calendar date)"])
        self.assertNotIn("Rhythm_or_interpretation", column(feats, "variable"))

    def test_units_assays_versions_and_leads_kept_apart(self):
        _, _, _, feats, _, rd = load(self.out)
        glucose_a = where(feats, assay="LabA", variable="Glucose", repeat_slot="1")
        self.assertEqual(sorted(column(glucose_a, "unit")), ["mg/dL", "mmol/L"])
        tms = where(feats, group="F", variable="TMS")
        self.assertEqual(sorted(column(tms, "assay_version")), ["v1 (>500 loci)", "v2 (>2000 loci)"])
        est = where(feats, variable="Est_QTcF_ms")
        self.assertEqual(sorted(column(est, "estimate_lead")), ["I (II noisy)", "II"])
        hr = where(feats, variable="Heart_rate_bpm")
        self.assertEqual(sorted(column(hr, "site_or_device")), ["DeviceK", "SiteA", "SiteB"])
        items = rd("review_items.csv")
        conflicts = set(column(where(items, severity="conflict"), "item_type"))
        self.assertTrue({"case_or_whitespace_variants", "differs_only_by_unit", "multiple_reference_range"}
                        <= conflicts, conflicts)
        infos = set(column(where(items, severity="info"), "item_type"))
        self.assertTrue({"differs_only_by_assay_version", "differs_only_by_estimate_lead", "shared_loinc",
                         "no_numeric_observation", "blank_assay_version"} <= infos, infos)

    def test_terminal_output_has_no_raw_values(self):
        text = self.proc.stdout + self.proc.stderr
        self.assertNotIn(SENTINEL_NUMBER, text)
        self.assertNotIn(SENTINEL_TEXT, text)
        self.assertIn("tensor shape (T, F) = (15, 35)", text)

    def test_csv_export_matches_tensors(self):
        X, M, ts, feats, *_ = load(self.out)
        for name, tensor, parse in (("observations.csv", X, float), ("mask.csv", M, lambda v: bool(int(v)))):
            with self.subTest(file=name):
                with open(os.path.join(self.out, name), encoding="utf-8", newline="") as fh:
                    rows = list(csv.reader(fh))
                self.assertEqual(rows[0], ["t_index", "date"] + column(feats, "feature_id"))
                self.assertEqual([r[:2] for r in rows[1:]], [[r["t_index"], r["date"]] for r in ts])
                values = np.array([[parse(v) for v in r[2:]] for r in rows[1:]], dtype=tensor.dtype)
                self.assertTrue(np.array_equal(values, tensor))

    def test_comment_rows_reported_not_treated_as_data(self):
        report = read_text(os.path.join(self.out, "preprocessing_report.md"))
        self.assertIn("# comment one", report)
        self.assertIn("blank line(s)", report)

    def test_non_empty_output_requires_force(self):
        out = self.path("out")
        self.assertEqual(run_script(self.root, out, "--no-plots").returncode, 0)
        proc = run_script(self.root, out, "--no-plots")
        self.assertEqual(proc.returncode, reorganize.EXIT_STRUCTURE)
        self.assertIn("--force", proc.stderr)
        with open(os.path.join(out, "notes.txt"), "w") as fh:
            fh.write("keep me")
        self.assertEqual(run_script(self.root, out, "--no-plots", "--force").returncode, 0)
        self.assertEqual(read_text(os.path.join(out, "notes.txt")), "keep me")

    # portability ---------------------------------------------------------------------------------------------------

    def test_builtin_heatmaps_match_the_mask(self):
        out = self.path("builtin")
        proc = run_script(self.root, out, "--plot-renderer", "builtin")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        _, M, _, feats, *_ = load(out)
        spans = group_spans(feats)
        white = (255, 255, 255)
        for name, observed_only in reorganize.HEATMAP_FILES:
            with self.subTest(heatmap=name):
                img = read_png(os.path.join(out, name))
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
        report = read_text(os.path.join(out, "preprocessing_report.md"))
        self.assertIn("heatmaps: built-in renderer", report)
        self.assertIn("### Heatmap legend", report)
        again = self.path("builtin_again")
        self.assertEqual(run_script(self.root, again, "--plot-renderer", "builtin").returncode, 0)
        for name, _ in reorganize.HEATMAP_FILES:
            with open(os.path.join(out, name), "rb") as a, open(os.path.join(again, name), "rb") as b:
                self.assertTrue(a.read() == b.read(), name)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "matplotlib is not installed")
    def test_auto_renderer_uses_matplotlib_when_installed(self):
        self.assertNotIn("warning:", self.proc.stderr)  # the matplotlib path drew without falling back
        report = read_text(os.path.join(self.out, "preprocessing_report.md"))
        self.assertIn("heatmaps: matplotlib", report)
        with open(os.path.join(self.out, "mask_heatmap.png"), "rb") as fh:
            self.assertEqual(fh.read(8), b"\x89PNG\r\n\x1a\n")

    def test_auto_renderer_without_matplotlib_uses_builtin(self):
        out = self.path("no_matplotlib")
        proc = run_script_with_fake_matplotlib(self.root, out, False)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("warning:", proc.stderr)       # a missing matplotlib is the normal case, not a failure
        for name, _ in reorganize.HEATMAP_FILES:
            read_png(os.path.join(out, name))           # decodes only the built-in renderer's format
        self.assertIn("heatmaps: built-in renderer", read_text(os.path.join(out, "preprocessing_report.md")))

    def test_auto_renderer_falls_back_when_matplotlib_cannot_draw(self):
        out = self.path("broken_matplotlib")
        proc = run_script_with_fake_matplotlib(self.root, out, True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("warning: matplotlib could not draw the heatmaps", proc.stderr)
        for name, _ in reorganize.HEATMAP_FILES:
            read_png(os.path.join(out, name))
        self.assertIn("heatmaps: built-in renderer", read_text(os.path.join(out, "preprocessing_report.md")))

    def test_matplotlib_renderer_required_but_missing_fails_before_writing(self):
        out = self.path("no_matplotlib_required")
        proc = run_script_with_fake_matplotlib(self.root, out, False, "--plot-renderer", "matplotlib")
        self.assertEqual(proc.returncode, reorganize.EXIT_STRUCTURE, proc.stderr)
        self.assertIn("matplotlib is not available", proc.stderr)
        self.assertFalse(os.path.exists(out), "nothing may be written when validation fails")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is not installed")
    def test_tensors_load_into_pytorch(self):
        import torch
        X = torch.from_numpy(np.load(os.path.join(self.out, "observations.npy")))
        M = torch.from_numpy(np.load(os.path.join(self.out, "mask.npy")))
        self.assertEqual((X.dtype, M.dtype), (torch.float64, torch.bool))
        self.assertEqual(tuple(X.shape), (EXPECTED_T, sum(EXPECTED_FEATURES.values())))
        self.assertEqual(int(M.sum()), EXPECTED_NUMERIC)
        self.assertEqual(float(X[~M].abs().sum()), 0.0)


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
                out = self.path(mutation, "out")
                proc = run_script(root, out)
                self.assertEqual(proc.returncode, reorganize.EXIT_STRUCTURE, proc.stderr)
                self.assertIn(message, proc.stderr)
                self.assertFalse(os.path.exists(out), "nothing may be written when validation fails")

    def test_missing_input_file_fails(self):
        root = build_dataset(self.path("ds"))
        os.remove(os.path.join(root, PATHS["Fp"]))
        proc = run_script(root, self.path("out"))
        self.assertEqual(proc.returncode, reorganize.EXIT_STRUCTURE)
        self.assertIn("expected file not found", proc.stderr)

    def test_output_inside_dataset_refused_and_dataset_untouched(self):
        root = build_dataset(self.path("ds"))
        before = snapshot(root)
        proc = run_script(root, os.path.join(root, "derived"))
        self.assertEqual(proc.returncode, reorganize.EXIT_STRUCTURE)
        self.assertIn("outside the dataset", proc.stderr)
        self.assertEqual(snapshot(root), before)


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

    def test_default_paths_are_relative_to_the_repository(self):
        args = reorganize.build_parser().parse_args([])
        repo = os.path.dirname(HERE)
        self.assertEqual(args.data_dir, os.path.join(repo, "data"))
        self.assertEqual(args.out_dir, os.path.join(repo, "outputs", "baseline"))
        self.assertEqual(args.plot_renderer, "auto")


if __name__ == "__main__":
    unittest.main(verbosity=2)
