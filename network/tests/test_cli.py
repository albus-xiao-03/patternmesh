"""End-to-end command-line workflow on EXPLICITLY SYNTHETIC data."""

from __future__ import annotations

import csv
import json
import subprocess
import sys

import numpy as np
import pytest
import torch
from conftest import EXAMPLE_CONFIG, NETWORK_DIR, example_config_dict

from patternmash_network.checkpoint import load_feature_export
from patternmash_network.cli import main
from patternmash_network.dataset import load_dataset, sha256_file
from patternmash_network.layout import tokens_to_signal_time
from patternmash_network.windows import to_model_tensors


@pytest.fixture
def workflow(tmp_path):
    gen = tmp_path / "gen"
    assert main(["synthetic-data", "--config", str(EXAMPLE_CONFIG), "--output", str(gen)]) == 0
    config = example_config_dict()
    config["dataset"]["path"] = str(gen)
    config["training"].update(epochs=2, max_steps=5)
    config_path = tmp_path / "tiny.json"
    config_path.write_text(json.dumps(config))
    return tmp_path, gen, config_path


def test_full_command_workflow(workflow, capsys):
    tmp, gen, config_path = workflow
    assert main(["validate-data", "--dataset", str(gen)]) == 0
    assert "VALID patternmash.dataset.v1" in capsys.readouterr().out

    report_path = tmp / "validate.json"
    code = main([
        "validate-data", "--dataset", str(gen), "--config", str(config_path),
        "--dry-run", "--max-batches", "1", "--backward-check", "--report", str(report_path),
    ])
    assert code == 0
    report = json.loads(report_path.read_text())
    assert report["windows"]["partitions"]["train"]["usable_windows"] == 93
    assert report["dry_run"]["batches"][0]["Z_shape"] == [16, 1, 15, 6]
    assert report["dry_run"]["batches"][0]["all_gradients_finite"] is True

    run = tmp / "run"
    assert main(["train", "--config", str(config_path), "--output-dir", str(run)]) == 0
    for name in ("checkpoint_last.pt", "checkpoint_best.pt", "metrics.jsonl", "summary.json", "run_config.resolved.json", "window_report.json"):
        assert (run / name).exists(), name

    eval_path = tmp / "eval.json"
    assert main(["evaluate", "--checkpoint", str(run / "checkpoint_last.pt"), "--partition", "test", "--report", str(eval_path)]) == 0
    evaluation = json.loads(eval_path.read_text())
    assert set(evaluation["results"]) == {"test"}
    assert evaluation["results"]["test"]["aggregate"]["observed_targets"] == 135
    assert len(evaluation["results"]["test"]["per_signal"]) == 3
    assert main([
        "evaluate", "--checkpoint", str(run / "checkpoint_last.pt"),
        "--first-target-date", "2024-05-10", "--last-target-date", "2024-06-08",
    ]) == 0

    export = tmp / "feature.pt"
    assert main(["export-feature", "--checkpoint", str(run / "checkpoint_last.pt"), "--output", str(export)]) == 0

    out = tmp / "features"
    assert main(["extract", "--export", str(export), "--dataset", str(gen), "--output-dir", str(out)]) == 0
    manifest = json.loads((out / "extraction_manifest.json").read_text())
    for name, digest in manifest["sha256"].items():
        assert sha256_file(out / name) == digest
    features = np.load(out / "features.npy", allow_pickle=False)
    history_mask = np.load(out / "history_mask.npy", allow_pickle=False)
    token_mask = np.load(out / "token_mask.npy", allow_pickle=False)
    with open(out / "windows.csv", newline="") as handle:
        windows = list(csv.DictReader(handle))
    assert features.shape == (156, 1, 15, 6) == tuple(manifest["features_shape"])
    assert history_mask.shape == (156, 1, 3, 5) and token_mask.shape == (156, 1, 15)
    assert int(windows[0]["origin_index"]) == 5 and windows[-1]["origin_date"] == "2024-06-09"  # o = D allowed
    assert manifest["compatibility"]["same_dataset_generation_as_training"] is True
    assert "window-context" in manifest["semantics"].lower()

    module, _ = load_feature_export(export)
    data = load_dataset(gen)
    values, flags = to_model_tensors(data.observations, data.mask, torch.float32)
    o = int(windows[10]["origin_index"])
    with torch.no_grad():
        z = module(values[o - 5 : o].T[None, None], flags[o - 5 : o].T[None, None])
    # Batched (16 windows) vs single-window float32 forward: equal up to summation-order rounding.
    np.testing.assert_allclose(features[10], z[0].numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(history_mask[10, 0], data.mask[o - 5 : o].T)
    assert np.all(features[~token_mask] == 0)

    with open(out / "tokens.csv", newline="") as handle:
        tokens = list(csv.DictReader(handle))
    assert [(int(r["history_offset_t"]), int(r["signal_index"])) for r in tokens[:4]] == [(0, 0), (0, 1), (0, 2), (1, 0)]
    with open(out / "signals.csv", newline="") as handle:
        assert [r["feature_id"] for r in csv.DictReader(handle)] == list(data.feature_ids)

    out2 = tmp / "features_st"
    assert main([
        "extract", "--export", str(export), "--dataset", str(gen), "--output-dir", str(out2),
        "--layout", "signal_time", "--stride", "7", "--first-origin-date", "2024-02-01", "--skip-empty-histories",
    ]) == 0
    st = np.load(out2 / "features.npy", allow_pickle=False)
    with open(out2 / "windows.csv", newline="") as handle:
        windows2 = list(csv.DictReader(handle))
    assert st.shape[1:] == (1, 3, 5, 6) and st.shape[0] == len(windows2)
    assert all(r["origin_date"] >= "2024-02-01" and r["empty_history"] == "0" for r in windows2)
    o2 = int(windows2[0]["origin_index"])
    idx = [int(w["origin_index"]) for w in windows].index(o2)
    np.testing.assert_allclose(
        st[0], tokens_to_signal_time(torch.from_numpy(features[idx : idx + 1]), 3, 5)[0].numpy(), rtol=1e-5, atol=1e-6
    )

    assert main(["resources", "--config", str(config_path), "--history-values", "5", "30"]) == 0
    assert "attention" in capsys.readouterr().out


def test_cli_errors_are_reported_cleanly(workflow, tmp_path, capsys):
    tmp, gen, config_path = workflow
    empty = tmp / "not_a_generation"
    empty.mkdir()
    assert main(["validate-data", "--dataset", str(empty)]) == 2
    assert "manifest.json" in capsys.readouterr().err
    assert main(["validate-data", "--dataset", str(gen), "--dry-run"]) == 2
    assert "--config" in capsys.readouterr().err
    run = tmp / "run"
    assert main(["train", "--config", str(config_path), "--output-dir", str(run)]) == 0
    assert main(["train", "--config", str(config_path), "--output-dir", str(run)]) == 2  # never overwrite a run
    assert main(["evaluate", "--checkpoint", str(run / "checkpoint_last.pt"), "--first-target-date", "2024-05-10"]) == 2
    export = tmp / "f.pt"
    assert main(["export-feature", "--checkpoint", str(run / "checkpoint_last.pt"), "--output", str(export)]) == 0
    assert main(["extract", "--export", str(run / "checkpoint_last.pt"), "--dataset", str(gen), "--output-dir", str(tmp / "x")]) == 2
    assert main(["extract", "--export", str(export), "--dataset", str(gen), "--output-dir", str(run)]) == 2


def test_smoke_test_command(tmp_path, capsys):
    workdir = tmp_path / "smoke"
    assert main(["smoke-test", "--workdir", str(workdir)]) == 0
    report = json.loads((workdir / "smoke_report.json").read_text())
    assert report["checks"] and all(check["passed"] for check in report["checks"])
    assert "EXPLICITLY SYNTHETIC" in capsys.readouterr().out


def test_module_entry_point(workflow):
    _, gen, _ = workflow
    result = subprocess.run(
        [sys.executable, "-m", "patternmash_network", "validate-data", "--dataset", str(gen)],
        cwd=NETWORK_DIR, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "D=160 days" in result.stdout
