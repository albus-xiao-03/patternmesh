"""Specification section 8, item 14 (feature-only save/load without a predictor)
plus checkpoint contents and inference-compatibility rules."""

from __future__ import annotations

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
from patternmash_network.synthetic import SyntheticSpec, synthetic_payload
from patternmash_network.training import run_training


@pytest.fixture
def trained(synthetic_dataset, tmp_path):
    config = small_run_config(synthetic_dataset, epochs=1, max_steps=4)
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
    assert ckpt["window_spec"] == {"history_T": 5, "horizon_P": 2, "stride": 1}


def test_feature_only_export_reproduces_outputs_without_predictor(trained, tmp_path, monkeypatch):
    export_path = tmp_path / "feature.pt"
    export_feature(trained, export_path)
    full = model_from_checkpoint(load_checkpoint(trained)).eval()
    x = torch.randn(5, 1, 3, 5)
    x_mask = torch.rand(5, 1, 3, 5) > 0.4
    x_mask[2] = False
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
    assert "window-context" in info["semantics"].lower() or "Window-context" in info["semantics"]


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
