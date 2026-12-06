"""End-to-end command-line workflow on EXPLICITLY SYNTHETIC data."""

from __future__ import annotations

import csv
import json
import subprocess
import sys

import numpy as np
import pytest
import torch
from conftest import EXAMPLE_CONFIG, NETWORK_DIR, example_config_dict, fixture_net

from patternmash_network.checkpoint import load_feature_export
from patternmash_network.cli import main
from patternmash_network.dataset import load_dataset, sha256_file
from patternmash_network.layout import tokens_to_signal_time
from patternmash_network.training import build_timeline
from patternmash_network.versions import SCHEDULE_RULE, schedule_metadata


@pytest.fixture
def workflow(tmp_path):
    gen = tmp_path / "gen"
    assert main(["synthetic-data", "--config", str(EXAMPLE_CONFIG), "--output", str(gen)]) == 0
    config = example_config_dict()
    config["dataset"]["path"] = str(gen)
    config["training"].update(epochs=4, max_steps=None, eval_interval=2)
    config_path = tmp_path / "tiny.json"
    config_path.write_text(json.dumps(config))
    return tmp_path, gen, config_path


def test_full_command_workflow(workflow, capsys):
    tmp, gen, config_path = workflow
    assert main(["validate-data", "--dataset", str(gen), "--counts-only"]) == 0
    out = capsys.readouterr().out
    assert "VALID patternmash.dataset.v1" in out and "2024-01-01" not in out  # counts only: no dates

    report_path = tmp / "validate.json"
    code = main([
        "validate-data", "--dataset", str(gen), "--config", str(config_path), "--dry-run", "--max-versions", "3",
        "--version-chunk-size", "2", "--backward-check", "--report", str(report_path),
    ])
    assert code == 0
    out = capsys.readouterr().out
    assert "[confirmed rule]" in out and "V = max(0, D - P) = 158 versions" in out and "of V=158 versions" in out
    report = json.loads(report_path.read_text())
    plan = report["version_plan"]
    # D = 160, P = 2: origins 2024-01-03..2024-06-08; one interval straddles each of the two inner boundaries,
    # and the final (padded) interval belongs to the test range through its one valid target day.
    assert plan["V_derived"] == 158 and plan["versions_crossing_partition_boundary"] == 2
    assert plan["first_prediction_origin_date"] == "2024-01-03" and plan["last_prediction_origin_date"] == "2024-06-08"
    assert [plan["partitions"][name]["versions"] for name in ("train", "validation", "test")] == [97, 29, 30]
    assert plan["versions_with_boundary_padded_targets"] == 1 and plan["versions_with_context_padding"] == 3
    assert report["pairs_per_training_update"] == plan["partitions"]["train"]["eligible_versions_with_targets"]
    dry = report["dry_run"]
    assert dry["versions_executed"] == 3 and [c["Z_shape"] for c in dry["chunks"]] == [[1, 2, 15, 6], [1, 1, 15, 6]]
    assert all(c["all_gradients_finite"] for c in dry["chunks"])
    assert dry["version_plan"]["V_derived"] == 158  # the plan is never capped by the dry run

    csv_path = tmp / "versions.csv"
    inspect_path = tmp / "inspect.json"
    assert main([
        "inspect-versions", "--dataset", str(gen), "--config", str(config_path), "--show", "2", "--csv", str(csv_path),
        "--counts-only", "--report", str(inspect_path),
    ]) == 0
    out = capsys.readouterr().out
    assert "first and last 2 of 158" in out and "2024-" not in out and "candidate" not in out
    with open(csv_path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 158 and rows[0]["cutoff_date"] == "2024-01-02" and rows[0]["prediction_origin_date"] == "2024-01-03"
    assert (rows[0]["context_valid_slots"], rows[0]["context_padding_slots"]) == ("2", "3")  # left-aligned first P days
    assert rows[-1]["target_padding_slots"] == "1" and rows[-1]["partition"] == "test"
    inspection = json.loads(inspect_path.read_text())
    assert inspection["version_plan"]["version_policy"] == schedule_metadata(5, 2) and "candidate_schedules" not in inspection

    run = tmp / "run"
    assert main(["train", "--config", str(config_path), "--output-dir", str(run)]) == 0
    for name in (
        "checkpoint_last.pt", "checkpoint_best.pt", "metrics.jsonl", "summary.json", "run_config.resolved.json",
        "version_plan.json", "versions.csv",
    ):
        assert (run / name).exists(), name
    summary = json.loads((run / "summary.json").read_text())
    assert summary["global_step"] == 4 and [h["epoch"] for h in summary["metrics_history"]] == [0, 2, 4]

    eval_path = tmp / "eval.json"
    assert main([
        "evaluate", "--checkpoint", str(run / "checkpoint_last.pt"), "--partition", "test", "--version-chunk-size", "5",
        "--report", str(eval_path),
    ]) == 0
    evaluation = json.loads(eval_path.read_text())
    assert set(evaluation["results"]) == {"test"}
    assert evaluation["results"]["test"]["aggregate"]["observed_targets"] == 137
    assert evaluation["results"]["test"]["aggregate"]["versions"] == 30
    assert len(evaluation["results"]["test"]["per_signal"]) == 3
    assert sum(s["observed_targets"] for s in evaluation["results"]["test"]["per_signal"]) == 137
    assert main([
        "evaluate", "--checkpoint", str(run / "checkpoint_last.pt"),
        "--first-target-date", "2024-05-10", "--last-target-date", "2024-06-08",
    ]) == 0

    export = tmp / "feature.pt"
    assert main(["export-feature", "--checkpoint", str(run / "checkpoint_last.pt"), "--output", str(export)]) == 0

    out_dir = tmp / "features"
    assert main(["extract", "--export", str(export), "--dataset", str(gen), "--output-dir", str(out_dir),
                 "--version-chunk-size", "50"]) == 0
    manifest = json.loads((out_dir / "extraction_manifest.json").read_text())
    for name, digest in manifest["sha256"].items():
        assert sha256_file(out_dir / name) == digest
    features = np.load(out_dir / "features.npy", allow_pickle=False)
    input_mask = np.load(out_dir / "input_mask.npy", allow_pickle=False)
    token_mask = np.load(out_dir / "token_mask.npy", allow_pickle=False)
    origins = np.load(out_dir / "prediction_origin.npy", allow_pickle=False)
    with open(out_dir / "versions.csv", newline="") as handle:
        versions = list(csv.DictReader(handle))
    assert features.shape == (1, 158, 15, 6) == tuple(manifest["features_shape"])
    assert input_mask.shape == (1, 158, 3, 5) and token_mask.shape == (1, 158, 15) and origins.shape == (1, 158)
    assert versions[0]["prediction_origin_date"] == "2024-01-03" and versions[-1]["prediction_origin_date"] == "2024-06-08"
    assert manifest["compatibility"]["same_dataset_generation_as_training"] is True
    assert manifest["semantics"].startswith("Version-context features")
    assert manifest["version_policy"] == schedule_metadata(5, 2)

    module, _ = load_feature_export(export)
    data = load_dataset(gen)
    timeline = build_timeline(data, fixture_net(), None, torch.float32)
    single = timeline.tensors([10])
    with torch.no_grad():
        z = module(single["x"][None], single["x_mask"][None])
    np.testing.assert_allclose(features[0, 10], z[0, 0].numpy(), rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(input_mask[0, 10], single["x_mask"][0].numpy())
    assert np.all(features[~token_mask] == 0)

    with open(out_dir / "tokens.csv", newline="") as handle:
        tokens = list(csv.DictReader(handle))
    assert [(int(r["slot_t"]), int(r["signal_index"])) for r in tokens[:4]] == [(0, 0), (0, 1), (0, 2), (1, 0)]
    with open(out_dir / "signals.csv", newline="") as handle:
        assert [r["feature_id"] for r in csv.DictReader(handle)] == list(data.feature_ids)

    out2 = tmp / "features_st"
    assert main([
        "extract", "--export", str(export), "--dataset", str(gen), "--output-dir", str(out2),
        "--layout", "signal_time", "--first-origin-date", "2024-02-01", "--last-origin-date", "2024-02-10",
    ]) == 0
    st = np.load(out2 / "features.npy", allow_pickle=False)
    ids = np.load(out2 / "version_id.npy", allow_pickle=False)[0]
    assert st.shape == (1, 10, 3, 5, 6) and ids.tolist() == list(range(29, 39))  # origin rows 31..40 = id + P
    np.testing.assert_allclose(
        st[0], tokens_to_signal_time(torch.from_numpy(features[:, 29:39]), 3, 5)[0].numpy(), rtol=1e-5, atol=1e-6
    )

    assert main(["resources", "--config", str(config_path), "--pairs", "4", "--history-values", "5", "30"]) == 0
    out = capsys.readouterr().out
    assert "attention" in out and "execution chunk of 4 pair(s)" in out


def test_cli_errors_are_reported_cleanly(workflow, capsys):
    tmp, gen, config_path = workflow
    empty = tmp / "not_a_generation"
    empty.mkdir()
    assert main(["validate-data", "--dataset", str(empty)]) == 2
    assert "manifest.json" in capsys.readouterr().err
    assert main(["validate-data", "--dataset", str(gen), "--dry-run"]) == 2
    assert "--config" in capsys.readouterr().err
    old = example_config_dict()
    old["format"] = "patternmash_network.run_config.v1"
    old_path = tmp / "old.json"
    old_path.write_text(json.dumps(old))
    assert main(["inspect-versions", "--dataset", str(gen), "--config", str(old_path)]) == 2
    assert "superseded window loader" in capsys.readouterr().err
    old["format"] = "patternmash_network.run_config.v2"
    old_path.write_text(json.dumps(old))
    assert main(["inspect-versions", "--dataset", str(gen), "--config", str(old_path)]) == 2
    assert "unconfirmed candidate version schedule" in capsys.readouterr().err
    with pytest.raises(SystemExit):  # there are no candidate schedules left to compare
        main(["inspect-versions", "--dataset", str(gen), "--config", str(config_path), "--compare-candidates"])
    run = tmp / "run"
    assert main(["train", "--config", str(config_path), "--output-dir", str(run)]) == 0
    assert main(["train", "--config", str(config_path), "--output-dir", str(run)]) == 2  # never overwrite a run
    assert main(["evaluate", "--checkpoint", str(run / "checkpoint_last.pt"), "--first-target-date", "2024-05-10"]) == 2
    export = tmp / "f.pt"
    assert main(["export-feature", "--checkpoint", str(run / "checkpoint_last.pt"), "--output", str(export)]) == 0
    assert main(["extract", "--export", str(run / "checkpoint_last.pt"), "--dataset", str(gen), "--output-dir", str(tmp / "x")]) == 2
    assert main(["extract", "--export", str(export), "--dataset", str(gen), "--output-dir", str(run)]) == 2
    with pytest.raises(SystemExit):
        main(["validate-data", "--dataset", str(gen), "--max-versions", "0"])


def test_smoke_test_command(tmp_path, capsys):
    workdir = tmp_path / "smoke"
    assert main(["smoke-test", "--workdir", str(workdir)]) == 0
    report = json.loads((workdir / "smoke_report.json").read_text())
    assert report["checks"] and all(check["passed"] for check in report["checks"])
    assert report["version_rule"] == SCHEDULE_RULE
    assert any(check["check"].startswith("V = max(0, D - P)") for check in report["checks"])
    assert "EXPLICITLY SYNTHETIC" in capsys.readouterr().out


def test_module_entry_point(workflow):
    _, gen, _ = workflow
    result = subprocess.run(
        [sys.executable, "-m", "patternmash_network", "validate-data", "--dataset", str(gen)],
        cwd=NETWORK_DIR, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "D=160 days" in result.stdout
