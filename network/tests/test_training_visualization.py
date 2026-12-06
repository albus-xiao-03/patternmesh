"""Focused checks for train.py / plot_training.py / hotspot.py on EXPLICITLY SYNTHETIC data."""

from __future__ import annotations

import copy
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("matplotlib")
os.environ["PATTERNMASH_HEADLESS"] = "1"

NETWORK_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = NETWORK_DIR.parent  # train.py, plot_training.py and hotspot.py live in the repository root
sys.path.insert(0, str(NETWORK_DIR))
sys.path.insert(0, str(REPO_DIR))

import hotspot
import plot_training
import train
from patternmash_network.checkpoint import load_feature_export
from patternmash_network.config import NetworkConfig
from patternmash_network.dataset import load_dataset
from patternmash_network.model import PatternMashNetwork
from patternmash_network.synthetic import SyntheticSpec, write_synthetic_dataset
from patternmash_network.training import masked_mse
from patternmash_network.versions import plan_versions

CONFIG = json.loads((NETWORK_DIR / "configs" / "train_synthetic.json").read_text())


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("syn") / "dataset"
    write_synthetic_dataset(path, SyntheticSpec(days=160, signals=3, empty_day_indices=(10, 11, 50), seed=7,
                                                observe_probability=0.75))
    return path


def config(epochs: int = 3, chunk: int | None = 40, interval: int = 1, dtype: str = "float32") -> dict:
    raw = copy.deepcopy(CONFIG)
    raw["dataset"]["path"] = None
    raw["training"].update({"epochs": epochs, "eval_interval": interval})
    raw["execution"]["version_chunk_size"] = chunk
    raw["runtime"]["dtype"] = dtype
    return raw


def run(dataset_dir: Path, out: Path, **kw) -> dict:
    return train.train(config(**kw), out, dataset_paths=[dataset_dir], show_plot=False)


def history(out: Path) -> list[dict]:
    with (out / "training_history.csv").open() as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def trained(dataset_dir, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("run") / "exp"
    run(dataset_dir, out, epochs=4)
    return out


# 1, 2 ---------------------------------------------------------------- data and version plan
def test_dataset_and_confirmed_version_policy(dataset_dir):
    ds = load_dataset(dataset_dir)
    assert ds.observations.shape == ds.mask.shape == (160, 3)
    T, P = 5, 2
    plan = plan_versions(ds.dates, T=T, P=P)
    assert plan.V == max(0, ds.D - P)
    assert plan.prediction_origin.tolist() == list(range(P, ds.D))
    for v, o in enumerate(plan.prediction_origin):
        hist = list(range(max(0, o - T), o))
        assert plan.input_rows[v, : len(hist)].tolist() == hist  # left-aligned history
        assert (plan.input_rows[v, len(hist):] == -1).all()
        expect = [r if r < ds.D else -1 for r in range(o, o + P)]
        assert plan.target_rows[v].tolist() == expect  # final intervals retained, padded past the end


# 3 ----------------------------------------------------------------- both subnets learn
def test_both_subnets_receive_updates(trained):
    payload = torch.load(trained / "training_checkpoint.pt", weights_only=True)
    net = NetworkConfig.from_dict(payload["network_config"])
    torch.manual_seed(CONFIG["runtime"]["seed"])
    init = PatternMashNetwork(net)
    for name, sub in (("feature_state_dict", init.feature), ("prediction_state_dict", init.prediction)):
        changed = [k for k, v in sub.state_dict().items() if not torch.equal(v, payload[name][k])]
        assert changed, f"{name}: no parameter was updated"


# 4 ----------------------------------------------------------------- missing targets
def test_missing_targets_contribute_nothing():
    y_hat = torch.randn(1, 4, 3, 2, requires_grad=True)
    y = torch.randn(1, 4, 3, 2)
    valid = torch.rand(1, 4, 3, 2) > 0.5
    garbage = y.clone()
    garbage[~valid] = 1e6
    a, n = masked_mse(y_hat, y, valid)
    (ga,) = torch.autograd.grad(a, y_hat)
    b, _ = masked_mse(y_hat, garbage, valid)
    (gb,) = torch.autograd.grad(b, y_hat)
    assert torch.equal(a, b) and torch.equal(ga, gb) and n == int(valid.sum())
    assert (ga[~valid] == 0).all()


# 5 ----------------------------------------------------------------- chunking equivalence
def test_chunking_preserves_logical_objective(dataset_dir, tmp_path):
    run(dataset_dir, tmp_path / "whole", epochs=3, chunk=None, dtype="float64")  # float64: Adam amplifies fp32 summation-order noise
    run(dataset_dir, tmp_path / "chunked", epochs=3, chunk=7, dtype="float64")
    a, b = history(tmp_path / "whole"), history(tmp_path / "chunked")
    assert [r["optimizer_step"] for r in a] == [r["optimizer_step"] for r in b] == ["0", "1", "2", "3"]
    for ra, rb in zip(a, b, strict=True):
        assert float(ra["train_loss"]) == pytest.approx(float(rb["train_loss"]), rel=1e-5)
        assert ra["train_targets"] == rb["train_targets"]
    sa = torch.load(tmp_path / "whole" / "feature.pt", weights_only=True)["feature_state_dict"]
    sb = torch.load(tmp_path / "chunked" / "feature.pt", weights_only=True)["feature_state_dict"]
    for k in sa:
        torch.testing.assert_close(sa[k], sb[k], rtol=1e-9, atol=1e-11)


# 6 ----------------------------------------------------------------- artifacts, resume, no overwrite
def test_history_checkpoints_resume_and_no_overwrite(dataset_dir, trained, tmp_path):
    for name in ("training_checkpoint.pt", "feature.pt", "training_history.csv", "run_config.json", "training_loss.png"):
        assert (trained / name).is_file(), name
    rows = history(trained)
    assert [int(r["epoch"]) for r in rows] == [0, 1, 2, 3, 4]
    assert all(r["validation_loss"] for r in rows) and int(rows[-1]["train_targets"]) > 0
    run_file = json.loads((trained / "run_config.json").read_text())
    assert run_file["preprocessing"]["policy"] == "raw" and run_file["derived"]["V_per_sequence"] == [158]
    with pytest.raises(train.TrainingError, match="already holds an experiment"):
        run(dataset_dir, trained, epochs=1)

    run(dataset_dir, tmp_path / "split", epochs=2)
    resumed = config(epochs=4)
    train.train(resumed, tmp_path / "split", dataset_paths=[dataset_dir], resume=True, show_plot=False)
    for ra, rb in zip(history(trained), history(tmp_path / "split"), strict=True):
        assert float(ra["train_loss"]) == pytest.approx(float(rb["train_loss"]), rel=1e-5)
        assert ra["optimizer_step"] == rb["optimizer_step"]


# 7 ----------------------------------------------------------------- feature-only checkpoint
def test_feature_checkpoint_loads_without_predictor(trained, dataset_dir, monkeypatch):
    payload = torch.load(trained / "feature.pt", weights_only=True)
    assert "prediction_state_dict" not in payload and payload["preprocessing_policy"]["policy"] == "raw"

    def forbidden(*_a, **_k):
        raise AssertionError("the Prediction Subnet must not be constructed")

    monkeypatch.setattr("patternmash_network.prediction.ACHGatePrediction.__init__", forbidden)
    module, info = load_feature_export(trained / "feature.pt")
    assert module.latent_width == 6 and module.d_model == 5
    assert info["signal_ids"] == list(load_dataset(dataset_dir).feature_ids)
    assert info["training_epoch"] == 4 and info["optimizer_step"] == 4


# 8 ----------------------------------------------------------------- version index -> context
def test_version_index_resolves_exact_context(dataset_dir):
    ds = load_dataset(dataset_dir)
    T, P, v = 5, 2, 100
    plan, x, x_mask = hotspot.version_inputs(ds, T, P, v, torch.float32, {"policy": "raw"})
    o = P + v
    assert x.shape == x_mask.shape == (1, 1, 3, T)
    rows = list(range(o - T, o))
    expect_mask = ds.mask[rows].T
    np.testing.assert_array_equal(x_mask[0, 0].numpy(), expect_mask)
    np.testing.assert_allclose(x[0, 0].numpy(), np.where(expect_mask, ds.observations[rows].T, 0), rtol=1e-6)
    early = hotspot.version_inputs(ds, T, P, 0, torch.float32, {"policy": "raw"})[2]
    assert not early[0, 0, :, P:].any()  # only P days of history, padding after them
    with pytest.raises(hotspot.HotspotError, match="outside the logical version plan"):
        hotspot.version_inputs(ds, T, P, plan.V, torch.float32, {"policy": "raw"})


# 9, 10 ------------------------------------------------------------- reshape and aggregation
def test_token_reshape_and_hotspot_norm():
    S, T, C = 4, 6, 3
    tokens = torch.zeros(T * S, C)
    for t in range(T):
        for s in range(S):
            tokens[t * S + s] = torch.tensor([s, t, s * 100 + t], dtype=torch.float32)
    structured = hotspot.tokens_to_structured(tokens, S, T)
    assert structured.shape == (S, T, C)
    for s in range(S):
        for t in range(T):
            assert structured[s, t].tolist() == [s, t, s * 100 + t]
    heat = hotspot.hotspot_values(structured)
    np.testing.assert_allclose(heat.numpy(), np.sqrt((structured.numpy() ** 2).sum(-1)), rtol=1e-6)
    assert not torch.equal(tokens.reshape(S, T, C), structured)  # the naive reshape would scramble axes


# 11, 12 ----------------------------------------------------------- generated maps
def test_hotspot_outputs_and_masked_distinction(trained, dataset_dir, tmp_path):
    result = hotspot.generate(checkpoint=trained / "feature.pt", dataset_paths=[dataset_dir], version_index=100,
                              output=tmp_path, show=False)
    out = Path(result["output"])
    assert out.name == "version_100"
    for name in ("hotspot.png", "raw_features.png", "features.npy", "hotspot_values.npy", "observation_mask.npy",
                 "metadata.json"):
        assert (out / name).stat().st_size > 0
    assert (out / "hotspot.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    meta = json.loads((out / "metadata.json").read_text())
    feats, heat, mask = (np.load(out / n) for n in ("features.npy", "hotspot_values.npy", "observation_mask.npy"))
    assert feats.shape == (15, 6) and heat.shape == mask.shape == (3, 5)
    np.testing.assert_allclose(heat, np.linalg.norm(feats.reshape(5, 3, 6).transpose(1, 0, 2), axis=-1), rtol=1e-5)
    assert meta["version_index"] == 100 and meta["prediction_origin"]["day_index"] == 102
    assert [s["feature_id"] for s in meta["signals"]] == list(load_dataset(dataset_dir).feature_ids)
    assert len(meta["timestamps"]) == 5 and meta["colour_scale"]["mode"] == "local"
    assert (~mask).any() and (heat[~mask] == 0).all()  # masked tokens are exact zeros ...

    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt

    gray = np.array(mcolors.to_rgb(hotspot.MASKED_GRAY))
    inferno = plt.get_cmap("inferno")(np.linspace(0, 1, 256))[:, :3]
    assert np.abs(inferno - gray).sum(axis=1).min() > 0.25  # ... but drawn in a colour no activation can take
    rdbu = plt.get_cmap("RdBu_r")(np.linspace(0, 1, 256))[:, :3]
    assert np.abs(rdbu - gray).sum(axis=1).min() > 0.25

    with pytest.raises(hotspot.HotspotError, match="already exists"):
        hotspot.generate(checkpoint=trained / "feature.pt", dataset_paths=[dataset_dir], version_index=100,
                         output=tmp_path, show=False)
    with pytest.raises(hotspot.HotspotError, match="feature-only"):
        hotspot.generate(checkpoint=trained / "training_checkpoint.pt", dataset_paths=[dataset_dir], version_index=1,
                         output=tmp_path, show=False)


def test_unavailable_device_is_an_error_not_a_fallback(dataset_dir, tmp_path):
    raw = config(epochs=1)
    raw["runtime"]["device"] = "cuda:7" if torch.cuda.is_available() else "cuda"
    with pytest.raises(train.TrainingError, match="CUDA"):
        train.train(raw, tmp_path / "exp", dataset_paths=[dataset_dir], show_plot=False)
    assert not (tmp_path / "exp").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available on this machine")
def test_cuda_train_resume_and_hotspot(dataset_dir, tmp_path):
    raw = config(epochs=2)
    raw["runtime"]["device"] = "cuda"
    train.train(raw, tmp_path / "gpu", dataset_paths=[dataset_dir], show_plot=False)
    raw["training"]["epochs"] = 3
    train.train(raw, tmp_path / "gpu", dataset_paths=[dataset_dir], resume=True, show_plot=False)
    rows = history(tmp_path / "gpu")
    assert [r["optimizer_step"] for r in rows] == ["0", "1", "2", "3"]
    cpu_raw = config(epochs=3)
    train.train(cpu_raw, tmp_path / "cpu", dataset_paths=[dataset_dir], show_plot=False)
    for ra, rb in zip(rows, history(tmp_path / "cpu"), strict=True):  # same objective on both devices
        assert float(ra["train_loss"]) == pytest.approx(float(rb["train_loss"]), rel=1e-3)
    result = hotspot.generate(checkpoint=tmp_path / "gpu" / "feature.pt", dataset_paths=[dataset_dir],
                              version_index=100, output=tmp_path / "hot", device="cuda", show=False)
    assert (Path(result["output"]) / "hotspot.png").is_file()


def test_plot_training_standalone(trained, tmp_path):
    assert "torch" not in plot_training.__dict__
    path = plot_training.plot_history(trained / "training_history.csv", output=tmp_path / "loss.png", show=False)
    assert path.read_bytes()[:4] == b"\x89PNG"
