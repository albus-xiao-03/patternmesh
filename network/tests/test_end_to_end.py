"""Acceptance items 1 and 12: the ACTUAL preparation entry point feeds the network.

``baseline/reorganize.py`` runs as a subprocess on fabricated raw source tables
(EXPLICITLY SYNTHETIC values, written with the preparation tests' own raw-table
fixtures and extended to a longer series with a calendar hole). Its published
generation is validated by the preparation validator and by the network reader;
then versions are generated, a bounded optimisation runs, the checkpoint is
reloaded and evaluated, and features are exported and extracted.
"""

from __future__ import annotations

import csv
import datetime as dt
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import REPO_DIR, example_config_dict

from patternmash_network.checkpoint import export_feature, load_checkpoint, model_from_checkpoint
from patternmash_network.dataset import load_dataset
from patternmash_network.extract import extract_features
from patternmash_network.runconfig import run_config_from_dict
from patternmash_network.training import build_timeline, evaluate_checkpoint, run_training
from patternmash_network.versions import SCHEDULE_RULE, VersionBatch

SCRIPT = REPO_DIR / "baseline" / "reorganize.py"
RAW_FIXTURES = REPO_DIR / "baseline" / "test_reorganize.py"
HOLE = [dt.date(2024, 2, 10) + dt.timedelta(days=i) for i in range(7)]  # a week without any record
LAST_DAY = dt.date(2024, 3, 20)


def _raw_fixture_module():
    spec = importlib.util.spec_from_file_location("baseline_raw_fixtures", RAW_FIXTURES)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_raw_tables(fx, root: Path) -> None:
    """The preparation tests' 15-day raw tables plus longer imaging and laboratory series."""
    fx.build_dataset(str(root), extra_files=False)
    b_rows = list(fx.B_ROWS)
    c_rows = list(fx.C_ROWS)
    first = dt.date(2024, 1, 7)
    for i in range((LAST_DAY - first).days + 1):
        day = first + dt.timedelta(days=i)
        if day in HOLE or (i % 2 and day != LAST_DAY):  # every second day, and the final day
            continue
        broad = 10.0 + 2.0 * math.sin(i / 9.0)
        b_rows.append([day.isoformat(), f"{broad:.3f}", f"{0.8 * broad:.3f}", f"{1.0 + 0.05 * (i % 13):.3f}"])
        if i % 6 == 0 and day > dt.date(2024, 1, 15):
            c_rows.append([day.isoformat(), "LabA", "Glucose", "2345-7", f"{90 + (i % 11)}", "mg/dL", "70-99", "", "attrA"])
    fx.write_csv(str(root / fx.PATHS["B"]), b_rows, crlf=True)
    fx.write_csv(str(root / fx.PATHS["C"]), c_rows, crlf=True)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    fx = _raw_fixture_module()
    work = tmp_path_factory.mktemp("e2e")
    raw, published_dir = work / "raw", work / "datasets"
    _write_raw_tables(fx, raw)
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--data-dir", str(raw), "--datasets-dir", str(published_dir), "--no-plots"],
        capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    generation = Path(fx.published(str(published_dir)))
    check = subprocess.run([sys.executable, str(SCRIPT), "--validate", str(generation)], capture_output=True, text=True, timeout=600)
    assert check.returncode == 0, check.stdout[-2000:] + check.stderr[-2000:]
    return work, generation


def test_actual_preparation_output_satisfies_the_contract(prepared):
    """Item 1: canonical contract, calendar holes, genuine zeros, no signal/date reordering."""
    _, generation = prepared
    data = load_dataset(generation)  # the network reader validates hashes, dtypes, dates, order, provenance
    assert data.manifest["schema_version"] == "patternmash.dataset.v1"
    assert data.dates[0] == dt.date(2024, 1, 1) and data.dates[-1] == LAST_DAY and data.D == 80
    ordinals = [d.toordinal() for d in data.dates]
    assert ordinals == list(range(ordinals[0], ordinals[0] + data.D))  # consecutive calendar days
    hole_rows = [data.dates.index(d) for d in HOLE]
    assert not data.mask[hole_rows].any()  # the empty week is kept as empty rows
    with open(generation / "timestamps.csv", newline="") as handle:
        assert [r["date"] for r in csv.DictReader(handle)] == [d.isoformat() for d in data.dates]
    with open(generation / "features.csv", newline="") as handle:
        features = list(csv.DictReader(handle))
    assert [r["feature_id"] for r in features] == list(data.feature_ids)
    assert [int(r["column_index"]) for r in features] == list(range(data.S))
    cavity = [int(r["column_index"]) for r in features if r["variable_name"] == "cavity_ml"]
    assert len(cavity) == 1
    first_day = data.dates.index(dt.date(2024, 1, 1))
    assert data.mask[first_day, cavity[0]] and data.observations[first_day, cavity[0]] == 0.0  # genuine zero
    assert (data.observations[~data.mask] == 0).all() and np.isfinite(data.observations).all()


def test_prepared_data_trains_reloads_and_extracts(prepared):
    """Item 12: versions -> bounded optimisation -> checkpoint reload -> feature extraction."""
    work, generation = prepared
    data = load_dataset(generation)
    config_dict = example_config_dict()
    config_dict.pop("synthetic_data")
    config_dict["dataset"]["path"] = str(generation)
    config_dict["model"].update(signal="infer", d_model=7)
    config_dict["splits"] = {
        "train": {"first_target_date": "2024-01-01", "last_target_date": "2024-02-29"},
        "validation": {"first_target_date": "2024-03-01", "last_target_date": "2024-03-10"},
        "test": {"first_target_date": "2024-03-11", "last_target_date": "2024-03-20"},
    }
    config_dict["training"].update(epochs=30, max_steps=None, eval_interval=10)
    config_dict["training"]["optimizer"]["lr"] = 0.05
    config_dict["execution"]["version_chunk_size"] = 16
    config = run_config_from_dict(config_dict)

    summary = run_training(config, work / "run", log=lambda m: None)
    plan = summary["version_plan"]
    assert plan["V_derived"] == data.D - 2 == 78  # V = max(0, D - P) under the confirmed rule (P = 2)
    assert plan["empty_history_versions"] >= 0 and plan["partitions"]["train"]["eligible_versions"] > 0
    history = summary["metrics_history"]
    assert summary["global_step"] == 30
    assert history[-1]["evaluation"]["train"]["mse"] < history[0]["evaluation"]["train"]["mse"]

    checkpoint = work / "run" / "checkpoint_last.pt"
    reloaded = model_from_checkpoint(load_checkpoint(checkpoint)).eval()
    evaluation = evaluate_checkpoint(checkpoint, partitions=["train"])
    final_train = summary["final_evaluation"]["train"]["aggregate"]
    assert evaluation["results"]["train"]["aggregate"]["observed_targets"] == final_train["observed_targets"]
    assert evaluation["results"]["train"]["aggregate"]["mse"] == pytest.approx(final_train["mse"], rel=1e-6)

    export_path = work / "feature.pt"
    export_feature(checkpoint, export_path)
    manifest = extract_features(export_path=export_path, dataset_path=generation, output_dir=work / "features",
                                version_chunk_size=20)
    features = np.load(work / "features" / "features.npy", allow_pickle=False)
    n_tokens = 7 * data.S
    assert features.shape == (1, 78, n_tokens, 6) and manifest["N_tokens"] == n_tokens
    timeline = build_timeline(data, reloaded.config, None, torch.float32)
    tensors = VersionBatch([timeline]).materialize()
    with torch.no_grad():
        expected = reloaded.feature(tensors["x"], tensors["x_mask"]).numpy()
    np.testing.assert_allclose(features, expected, rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(np.load(work / "features" / "version_id.npy", allow_pickle=False)[0], np.arange(78))
    hole_versions = [v for v in range(78) if not tensors["x_mask"][0, v].any()]
    assert all(np.all(features[0, v] == 0.0) for v in hole_versions)  # empty contexts give exact zeros
    extraction = json.loads((work / "features" / "extraction_manifest.json").read_text())
    assert extraction["dataset_identity"]["manifest_sha256"] == data.manifest_sha256
    assert extraction["version_policy"]["confirmed"] is True and extraction["version_policy"]["rule"] == SCHEDULE_RULE
