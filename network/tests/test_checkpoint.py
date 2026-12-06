"""Acceptance item 11 (feature-only export/reload reproduces features and mappings
without a predictor) plus checkpoint contents, legacy rejection and
inference-compatibility rules."""

from __future__ import annotations

import csv
import dataclasses

import numpy as np
import pytest
import torch
from conftest import FIXTURE_SPEC, small_run_config, write_payload

import patternmash_network.prediction as prediction_module
from patternmash_network.checkpoint import (
    check_inference_compatibility,
    export_feature,
    load_checkpoint,
    load_feature_export,
    model_from_checkpoint,
)
from patternmash_network.dataset import load_dataset
from patternmash_network.extract import extract_features
from patternmash_network.synthetic import SyntheticSpec, synthetic_payload
from patternmash_network.training import build_timeline, run_training
from patternmash_network.versions import SCHEDULE_RULE, VersionBatch, plan_versions, schedule_metadata


@pytest.fixture
def trained(synthetic_dataset, tmp_path):
    config = small_run_config(synthetic_dataset, epochs=4, max_steps=4)  # one logical update per epoch
    run_training(config, tmp_path / "run", log=lambda m: None)
    return tmp_path / "run" / "checkpoint_last.pt"


def test_checkpoint_contents(trained, synthetic_dataset):
    ckpt = load_checkpoint(trained)
    data = load_dataset(synthetic_dataset)
    assert set(ckpt["feature_state_dict"]) == {
        "conv.weight", "conv.bias", "W_q.weight", "W_q.bias", "W_k.weight", "W_k.bias",
        "W_v.weight", "W_v.bias", "W_o.weight", "W_o.bias",
    }
    assert set(ckpt["prediction_state_dict"]) == {"P_channel", "B_channel", "P_combine", "B_combine"}
    assert ckpt["optimizer"]["state_dict"]["state"]  # optimizer state saved
    assert ckpt["run_state"]["seed"] == 20261206 and ckpt["run_state"]["global_step"] == 4
    assert ckpt["network_config"]["feature"]["conv_activation"] == {"name": "gelu", "args": {"approximate": "none"}}
    assert ckpt["network_config"]["prediction"]["fc_combine_activation"] == {"name": "identity", "args": {}}
    assert ckpt["feature_schema"]["feature_ids"] == list(data.feature_ids)
    assert ckpt["feature_schema"]["sha256"] == data.feature_schema_sha256
    assert ckpt["dataset_identity"]["manifest_sha256"] == data.manifest_sha256
    assert ckpt["preprocessing"]["dataset_normalization"] == "none"
    policy = ckpt["version_policy"]
    assert policy == schedule_metadata(5, 2) and policy["confirmed"] is True and policy["rule"] == SCHEDULE_RULE
    assert policy["T"] == 5 and policy["P"] == 2 and "empty_history" in policy and "partition_boundary" in policy
    assert ckpt["execution"] == {"version_chunk_size": 64}
    assert ckpt["training"]["eval_interval"] == 1 and ckpt["splits"]["train"]["first_target_date"] == "2024-01-01"
    assert ckpt["version_plan_run_metadata"]["V_derived_for_training_timeline"] == 158
    assert "window_spec" not in ckpt and "V" not in ckpt["network_config"]  # V is not a model parameter


def test_feature_only_export_reproduces_outputs_without_predictor(trained, tmp_path, monkeypatch):
    export_path = tmp_path / "feature.pt"
    export_feature(trained, export_path)
    full = model_from_checkpoint(load_checkpoint(trained)).eval()
    x = torch.randn(2, 3, 3, 5)
    x_mask = torch.rand(2, 3, 3, 5) > 0.4
    x_mask[1, 2] = False
    with torch.no_grad():
        expected = full.feature(x, x_mask)

    def forbidden(*args, **kwargs):
        raise AssertionError("the predictor must not be constructed when loading a feature-only export")

    monkeypatch.setattr(prediction_module.ACHGatePrediction, "__init__", forbidden)
    module, info = load_feature_export(export_path)
    assert type(module).__name__ == "ACHGateFeature"
    assert not any(type(m).__name__ == "ACHGatePrediction" for m in module.modules())
    with torch.no_grad():
        assert torch.equal(module(x, x_mask), expected)
    payload = torch.load(export_path, weights_only=True)
    assert "prediction_state_dict" not in payload
    assert all(not k.startswith(("P_", "B_")) for k in payload["feature_state_dict"])
    assert info["token_order"].startswith("time-major")
    assert info["semantics"].startswith("Version-context features")
    assert "not information available at each token's own timestamp" in info["semantics"]
    assert info["version_policy"]["rule"] == SCHEDULE_RULE and info["prediction_P"] == 2
    assert "placed chronologically from slot 0" in info["semantics"]


def test_exports_are_never_overwritten(trained, tmp_path):
    export_path = tmp_path / "feature.pt"
    export_feature(trained, export_path)
    with pytest.raises(FileExistsError):
        export_feature(trained, export_path)


def test_wrong_file_type_rejected(trained, tmp_path):
    with pytest.raises(ValueError, match="feature_export"):
        load_feature_export(trained)
    export_path = tmp_path / "feature.pt"
    export_feature(trained, export_path)
    with pytest.raises(ValueError, match="checkpoint"):
        load_checkpoint(export_path)


def test_new_dates_and_values_are_compatible_and_fingerprinted(trained, tmp_path):
    spec = dataclasses.replace(FIXTURE_SPEC, days=90, seed=99, start_date=FIXTURE_SPEC.start_date.replace(year=2025))
    newer = write_payload(tmp_path / "newer", synthetic_payload(spec))
    report = check_inference_compatibility(load_checkpoint(trained), load_dataset(newer))
    assert report["feature_ids_match"] and report["preprocessing_match"]
    assert report["same_dataset_generation_as_training"] is False
    assert report["dataset_fingerprint"]["first_date"] == "2025-01-01"


def test_matching_signal_count_alone_is_insufficient(trained, tmp_path, payload):
    ckpt = load_checkpoint(trained)
    reordered = [payload.features[i] for i in (1, 0, 2)]
    reordered = [dict(rec, column_index=i) for i, rec in enumerate(reordered)]
    other = write_payload(tmp_path / "reordered", dataclasses.replace(payload, features=reordered))
    with pytest.raises(ValueError, match="identifiers/order"):
        check_inference_compatibility(ckpt, load_dataset(other))
    renamed = [dict(rec, feature_id=rec["feature_id"] + "-v2") for rec in payload.features]
    other2 = write_payload(tmp_path / "renamed", dataclasses.replace(payload, features=renamed))
    with pytest.raises(ValueError, match="identifiers/order"):
        check_inference_compatibility(ckpt, load_dataset(other2))


def test_schema_metadata_change_is_rejected(trained, tmp_path, payload):
    changed = [dict(rec, unit="mmol/L") if i == 0 else rec for i, rec in enumerate(payload.features)]
    other = write_payload(tmp_path / "unit", dataclasses.replace(payload, features=changed))
    with pytest.raises(ValueError, match="unit"):
        check_inference_compatibility(load_checkpoint(trained), load_dataset(other))


def test_different_signal_count_rejected(trained, tmp_path):
    other = write_payload(tmp_path / "s4", synthetic_payload(SyntheticSpec(days=60, signals=4, seed=1)))
    with pytest.raises(ValueError, match="S differs"):
        check_inference_compatibility(load_checkpoint(trained), load_dataset(other))


def test_preprocessing_mismatch_rejected(trained, synthetic_dataset):
    ckpt = load_checkpoint(trained)
    ckpt["preprocessing"] = dict(ckpt["preprocessing"], dataset_normalization="log1p")
    with pytest.raises(ValueError, match="preprocessing"):
        check_inference_compatibility(ckpt, load_dataset(synthetic_dataset))


def test_checkpoint_round_trip_restores_both_subnets(trained):
    ckpt = load_checkpoint(trained)
    model = model_from_checkpoint(ckpt)
    for name, value in ckpt["feature_state_dict"].items():
        assert torch.equal(model.feature.state_dict()[name], value)
    for name, value in ckpt["prediction_state_dict"].items():
        assert torch.equal(model.prediction.state_dict()[name], value)
    assert np.isclose(
        float(model.prediction.P_combine.detach().abs().max()), float(ckpt["prediction_state_dict"]["P_combine"].abs().max())
    )


def test_extraction_reproduces_features_and_mappings_without_predictor(trained, synthetic_dataset, tmp_path, monkeypatch):
    export_path = tmp_path / "feature.pt"
    export_feature(trained, export_path)
    full = model_from_checkpoint(load_checkpoint(trained)).eval()
    data = load_dataset(synthetic_dataset)
    timeline = build_timeline(data, full.config, None, torch.float32)
    plan = timeline.plan

    def forbidden(*args, **kwargs):
        raise AssertionError("the predictor must not be constructed during extraction")

    monkeypatch.setattr(prediction_module.ACHGatePrediction, "__init__", forbidden)
    manifest = extract_features(
        export_path=export_path, dataset_path=synthetic_dataset, output_dir=tmp_path / "out", version_chunk_size=13
    )
    out = tmp_path / "out"
    features = np.load(out / "features.npy", allow_pickle=False)
    assert features.shape == (1, plan.V, 15, 6) == tuple(manifest["features_shape"])
    np.testing.assert_array_equal(np.load(out / "version_id.npy", allow_pickle=False)[0], plan.version_ids)
    np.testing.assert_array_equal(np.load(out / "prediction_origin.npy", allow_pickle=False)[0], plan.prediction_origin)
    np.testing.assert_array_equal(np.load(out / "input_rows.npy", allow_pickle=False)[0], plan.input_rows)
    np.testing.assert_array_equal(np.load(out / "input_visible.npy", allow_pickle=False)[0], plan.input_visible)
    tensors = VersionBatch([timeline]).materialize()
    np.testing.assert_array_equal(np.load(out / "input_mask.npy", allow_pickle=False), tensors["x_mask"].numpy())
    with torch.no_grad():
        expected = full.feature(tensors["x"], tensors["x_mask"]).numpy()
    np.testing.assert_allclose(features, expected, rtol=1e-5, atol=1e-6)  # chunked float32 vs one pass
    token_mask = np.load(out / "token_mask.npy", allow_pickle=False)
    assert np.all(features[~token_mask] == 0)
    empty = np.nonzero(timeline.stats.empty_history)[0]
    assert np.all(features[0, empty] == 0.0)  # retained empty versions: exact-zero features
    with open(out / "versions.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [int(r["version_id"]) for r in rows] == plan.version_ids.tolist()
    assert rows[0]["cutoff_date"] == plan.cutoff_date(0).isoformat()
    assert rows[0]["prediction_origin_date"] == plan.origin_date(0).isoformat()
    assert manifest["version_plan"]["plan_fingerprint"] == plan.fingerprint()
    assert manifest["version_policy"] == schedule_metadata(5, 2)
    assert plan.V == 158 and plan.prediction_origin[0] == 2 and plan.target_rows[-1].tolist() == [159, -1]
    assert rows[-1]["target_padding_slots"] == "1"  # the incomplete final interval is extracted too

    first = plan.origin_date(40)
    sub = extract_features(
        export_path=export_path, dataset_path=synthetic_dataset, output_dir=tmp_path / "sub", first_origin_date=first,
        layout="signal_time",
    )
    ids = np.load(tmp_path / "sub" / "version_id.npy", allow_pickle=False)[0]
    assert ids[0] == 40 and ids.tolist() == list(range(40, plan.V))  # filters never renumber versions
    st = np.load(tmp_path / "sub" / "features.npy", allow_pickle=False)
    assert st.shape == (1, plan.V - 40, 3, 5, 6) and sub["features_axes"][3] == "slot"
    np.testing.assert_allclose(st[0, 0], features[0, 40].reshape(5, 3, 6).transpose(1, 0, 2), rtol=1e-5, atol=1e-6)


def test_extraction_replans_new_timelines_with_the_recorded_policy(trained, tmp_path):
    export_path = tmp_path / "feature.pt"
    export_feature(trained, export_path)
    spec = dataclasses.replace(FIXTURE_SPEC, days=45, seed=3, empty_day_indices=(10, 11))
    newer = write_payload(tmp_path / "newer", synthetic_payload(spec))
    manifest = extract_features(export_path=export_path, dataset_path=newer, output_dir=tmp_path / "out")
    expected = plan_versions(load_dataset(newer).dates, T=5, P=2)
    assert manifest["version_plan"]["V_derived"] == expected.V == 45 - 2  # re-derived, not the training V (158)
    assert manifest["compatibility"]["same_dataset_generation_as_training"] is False


@pytest.mark.parametrize("fmt, loader", [
    ("patternmash_network.checkpoint.v1", load_checkpoint),
    ("patternmash_network.feature_export.v1", load_feature_export),
])
def test_superseded_window_loader_files_are_rejected_with_an_explanation(tmp_path, fmt, loader):
    path = tmp_path / "old.pt"
    torch.save({"format": fmt, "window_spec": {"history_T": 5, "horizon_P": 2, "stride": 1}}, path)
    with pytest.raises(ValueError, match="superseded") as info:
        loader(path)
    message = str(info.value)
    assert "V=1" in message and "stride=1" in message and "not reinterpreted" in message and "Retrain" in message


@pytest.mark.parametrize("fmt, loader", [
    ("patternmash_network.checkpoint.v2", load_checkpoint),
    ("patternmash_network.feature_export.v2", load_feature_export),
])
def test_candidate_schedule_files_are_rejected_with_an_explanation(tmp_path, fmt, loader):
    path = tmp_path / "candidate.pt"
    torch.save({"format": fmt, "version_policy": {"schedule": {"origin_step": "daily"}, "confirmed": False}}, path)
    with pytest.raises(ValueError, match="superseded") as info:
        loader(path)
    message = str(info.value)
    assert "unconfirmed candidate schedule" in message and "not reinterpreted" in message
    assert "Retrain with the confirmed version rule" in message


@pytest.mark.parametrize("kind", ["checkpoint", "export"])
def test_files_recording_another_version_policy_are_rejected(trained, tmp_path, kind):
    path = trained
    if kind == "export":
        path = tmp_path / "feature.pt"
        export_feature(trained, path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    load = load_checkpoint if kind == "checkpoint" else (lambda p: load_feature_export(p)[1])
    cases = {
        "different version schedule": dict(payload["version_policy"], rule="origins_1_to_D-P.daily"),
        "disagree": dict(payload["version_policy"], P=3),
    }
    for i, (message, policy) in enumerate(cases.items()):
        tampered = tmp_path / f"tampered-{kind}-{i}.pt"
        torch.save(dict(payload, version_policy=policy), tampered)
        with pytest.raises(ValueError, match=message):
            load(tampered)
