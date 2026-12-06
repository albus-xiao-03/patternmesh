"""Configuration objects, activation registry and run-configuration files."""

from __future__ import annotations

import json
import math

import pytest
import torch
import torch.nn.functional as F
from conftest import example_config_dict, fixture_net
from torch import nn

from patternmash_network import (
    ACHGateFeature,
    ACHGatePrediction,
    FeatureConfig,
    NetworkConfig,
    PredictionConfig,
)
from patternmash_network.activations import (
    ACTIVATION_NAMES,
    NamedActivation,
    activation_output_range,
    output_range_compatibility,
    resolve_activation,
)
from patternmash_network.runconfig import load_run_config, run_config_from_dict

FEATURE = dict(k=3, f=4, conv_activation="gelu", d_k=2, d_v=3, h=2, atte_activation="gelu")
PREDICTION = dict(d_p=2, fc_channel_activation="identity", fc_combine_activation="identity")


@pytest.mark.parametrize("field", ["k", "f", "d_k", "d_v", "h"])
def test_feature_dimensions_reject_bool(field):
    with pytest.raises(TypeError, match="bool"):
        FeatureConfig(**{**FEATURE, field: True})


@pytest.mark.parametrize("field, value, error", [("k", 0, ValueError), ("f", -4, ValueError), ("h", 2.0, TypeError), ("d_v", "3", TypeError)])
def test_feature_dimensions_must_be_positive_ints(field, value, error):
    with pytest.raises(error):
        FeatureConfig(**{**FEATURE, field: value})


def test_odd_kernel_and_divisible_heads():
    with pytest.raises(ValueError, match="odd"):
        FeatureConfig(**{**FEATURE, "k": 4})
    with pytest.raises(ValueError, match="divisible"):
        FeatureConfig(**{**FEATURE, "f": 5})


def test_d_p_belongs_only_to_prediction():
    with pytest.raises(TypeError):
        FeatureConfig(**FEATURE, d_p=2)
    with pytest.raises(ValueError, match="PredictionConfig"):
        FeatureConfig.from_dict({**FEATURE, "d_p": 2})
    assert not hasattr(FeatureConfig(**FEATURE), "d_p")


def test_configs_are_keyword_only():
    with pytest.raises(TypeError):
        FeatureConfig(3, 4, "gelu", 2, 3, 2, "gelu")
    with pytest.raises(TypeError):
        PredictionConfig(2, "identity", "identity")
    with pytest.raises(TypeError):
        NetworkConfig(3, 5, FeatureConfig(**FEATURE), PredictionConfig(**PREDICTION))


def test_network_dimensions_and_types():
    with pytest.raises(TypeError, match="bool"):
        NetworkConfig(signal=False, d_model=5, feature=FeatureConfig(**FEATURE), prediction=PredictionConfig(**PREDICTION))
    with pytest.raises(TypeError, match="FeatureConfig"):
        NetworkConfig(signal=3, d_model=5, feature=FEATURE, prediction=PredictionConfig(**PREDICTION))
    with pytest.raises(TypeError, match="bool"):
        PredictionConfig(**{**PREDICTION, "d_p": True})


def test_config_round_trip_and_equality():
    net = fixture_net()
    data = net.to_dict()
    assert json.loads(json.dumps(data)) == data
    again = NetworkConfig.from_dict(data)
    assert again == net and hash(again) == hash(net)
    assert again.to_dict() == data
    assert NetworkConfig.from_dict({**data, "d_model": 6}) != net


def test_subnets_require_consistent_configs():
    net = fixture_net()
    other_feature = FeatureConfig(**{**FEATURE, "f": 6})
    with pytest.raises(ValueError, match="net.feature"):
        ACHGateFeature(other_feature, net)
    with pytest.raises(ValueError, match="net.prediction"):
        ACHGatePrediction(PredictionConfig(**{**PREDICTION, "d_p": 3}), net)


def test_strict_file_keys():
    with pytest.raises(ValueError, match="missing"):
        FeatureConfig.from_dict({k: v for k, v in FEATURE.items() if k != "h"})
    with pytest.raises(ValueError, match="unknown"):
        PredictionConfig.from_dict({**PREDICTION, "dropout": 0.1})


# --------------------------------------------------------------------------- activations
@pytest.mark.parametrize("name", ACTIVATION_NAMES)
def test_registry_activations_are_shape_preserving_and_parameter_free(name):
    act = NamedActivation(name)
    x = torch.randn(2, 3, 4, 5, 6)
    assert act(x).shape == x.shape
    assert sum(p.numel() for p in act.parameters()) == 0
    assert NamedActivation(**act.to_config()).to_config() == act.to_config()


@pytest.mark.parametrize("text", ["lambda x: x", "__import__('os').system('true')", "torch.relu", "relu6", "GELU()"])
def test_expressions_are_never_evaluated(text):
    with pytest.raises(ValueError, match="unknown activation"):
        NamedActivation(text)


def test_activation_arguments_are_validated():
    assert NamedActivation("leaky_relu", {"negative_slope": 0.2}).fn.negative_slope == 0.2
    assert NamedActivation("GELU", {"approximate": "tanh"}).to_config() == {"name": "gelu", "args": {"approximate": "tanh"}}
    with pytest.raises(ValueError, match="one of"):
        NamedActivation("gelu", {"approximate": "fast"})
    with pytest.raises(TypeError):
        NamedActivation("leaky_relu", {"negative_slope": True})
    with pytest.raises(ValueError, match="does not accept"):
        NamedActivation("relu", {"inplace": True})
    with pytest.raises(ValueError, match="> 0"):
        NamedActivation("elu", {"alpha": 0})


def test_torch_activations_map_to_named_registry_entries():
    assert resolve_activation(nn.GELU(approximate="tanh"), field="x").to_config() == {"name": "gelu", "args": {"approximate": "tanh"}}
    assert resolve_activation(nn.LeakyReLU(0.3), field="x").to_config()["args"] == {"negative_slope": 0.3}
    assert resolve_activation(F.silu, field="x").name == "silu"
    assert resolve_activation(torch.tanh, field="x").name == "tanh"
    assert resolve_activation({"name": "softplus", "args": {"beta": 2}}, field="x").args == {"beta": 2.0, "threshold": 20.0}


def test_custom_callables_are_rejected():
    # A shape-preserving callable can still couple independent (b, v) items, e.g. a
    # softmax over the batch axis; only element-wise registry activations are allowed.
    coupling = lambda x: torch.softmax(x, dim=0)  # noqa: E731
    for value in (lambda x: x * 2, coupling, nn.PReLU(), nn.Softmax(dim=0)):
        with pytest.raises(ValueError, match="registry activation"):
            FeatureConfig(**{**FEATURE, "atte_activation": value})
        with pytest.raises(ValueError, match="registry activation"):
            PredictionConfig(**{**PREDICTION, "fc_channel_activation": value})


@pytest.mark.parametrize("name", ACTIVATION_NAMES)
def test_registry_activations_never_couple_batch_or_version_items(name):
    act = NamedActivation(name)
    x = torch.randn(2, 3, 4, 5, dtype=torch.float64)
    out = act(x)
    changed = x.clone()
    changed[1, 2] += 10.0
    out2 = act(changed)
    mask = torch.ones(2, 3, dtype=torch.bool)
    mask[1, 2] = False
    assert torch.equal(out[mask], out2[mask])


def test_non_monotone_activation_minima():
    x = torch.linspace(-6, 0, 600001, dtype=torch.float64)
    assert activation_output_range(NamedActivation("gelu"))[0] == pytest.approx(float(F.gelu(x).min()), abs=1e-9)
    assert activation_output_range(NamedActivation("gelu", {"approximate": "tanh"}))[0] == pytest.approx(
        float(F.gelu(x, approximate="tanh").min()), abs=1e-9
    )
    assert activation_output_range(NamedActivation("silu"))[0] == pytest.approx(float(F.silu(x).min()), abs=1e-9)


def test_output_range_compatibility_reports_only():
    report = output_range_compatibility(NamedActivation("sigmoid"), [-1.0, 0.0, 0.5, 2.0])
    assert report["compatible"] is False and report["n_unreachable"] == 3  # -1, 0 (open bound), 2
    assert "INCOMPATIBLE" in report["message"]
    assert output_range_compatibility(NamedActivation("identity"), [-1e9, 1e9])["compatible"] is True
    assert output_range_compatibility(NamedActivation("relu"), [0.0, 3.0])["compatible"] is True
    assert output_range_compatibility(lambda x: x, [1.0])["known_range"] is False
    assert math.isinf(activation_output_range(NamedActivation("leaky_relu"))[0])


# --------------------------------------------------------------------------- run configuration
def test_example_config_is_the_specified_fixture():
    config = load_run_config(__import__("conftest").EXAMPLE_CONFIG)
    net = config.resolve_network(3)
    assert net == fixture_net()
    assert config.runtime.seed == 20261206 and config.runtime.device == "cpu"
    assert config.synthetic_data is not None


def test_run_config_requires_every_parameter():
    data = example_config_dict()
    del data["runtime"]["seed"]
    with pytest.raises(ValueError, match="seed"):
        run_config_from_dict(data)
    data = example_config_dict()
    del data["splits"]["test"]
    with pytest.raises(ValueError, match="exactly"):
        run_config_from_dict(data)
    data = example_config_dict()
    data["training"]["optimizer"].pop("weight_decay")
    with pytest.raises(ValueError, match="weight_decay"):
        run_config_from_dict(data)


def test_signal_inference_and_validation():
    data = example_config_dict()
    data["model"]["signal"] = "infer"
    config = run_config_from_dict(data)
    assert config.resolve_network(454).signal == 454
    data["model"]["signal"] = 4
    config = run_config_from_dict(data)
    with pytest.raises(ValueError, match="S=3"):
        config.resolve_network(3)


def test_toml_configs_are_supported(tmp_path):
    toml = """
format = "patternmash_network.run_config.v2"
description = "toml example"
[dataset]
path = "data"
[model]
signal = 3
d_model = 5
[model.feature]
k = 3
f = 4
conv_activation = {name = "leaky_relu", args = {negative_slope = 0.1}}
d_k = 2
d_v = 3
h = 2
atte_activation = "gelu"
[model.prediction]
d_p = 2
fc_channel_activation = "identity"
fc_combine_activation = "identity"
[versions]
acknowledge_unconfirmed_schedule = true
[versions.schedule]
first_prediction_origin = "day_P"
origin_step = "P_days"
context_placement = "ending_at_interval_end"
incomplete_final_interval = "pad"
[splits]
train = {first_target_date = "2024-01-01", last_target_date = "2024-03-01"}
validation = {first_target_date = "2024-03-02", last_target_date = "2024-04-01"}
test = {first_target_date = "2024-04-02", last_target_date = "2024-05-01"}
[training]
epochs = 1
max_steps = 3
eval_interval = 1
grad_clip_norm = 1.0
[training.optimizer]
name = "sgd"
lr = 0.1
weight_decay = 0.0
momentum = 0.9
[execution]
version_chunk_size = 16
[runtime]
device = "cpu"
dtype = "float64"
seed = 1
deterministic = false
"""
    path = tmp_path / "run.toml"
    path.write_text(toml)
    config = load_run_config(path)
    assert config.dataset_path == (tmp_path / "data").resolve()
    assert config.resolve_network(3).feature.conv_activation.args == {"negative_slope": 0.1}
    assert config.training.optimizer.momentum == 0.9 and config.runtime.dtype == "float64"
    assert config.schedule.origin_step == "P_days" and config.execution.version_chunk_size == 16
    assert config.to_dict()["versions"]["schedule"]["incomplete_final_interval"] == "pad"


# --------------------------------------------------------------------------- versions in run configs
def test_v1_window_configs_are_rejected_with_a_conversion_hint():
    data = example_config_dict()
    data["format"] = "patternmash_network.run_config.v1"
    with pytest.raises(ValueError, match="superseded window loader") as info:
        run_config_from_dict(data)
    assert "versions" in str(info.value) and "version_chunk_size" in str(info.value)


def test_unconfirmed_schedule_requires_explicit_acknowledgement():
    data = example_config_dict()
    data["versions"]["acknowledge_unconfirmed_schedule"] = False
    with pytest.raises(ValueError, match="has not been confirmed"):
        run_config_from_dict(data)
    data["versions"]["acknowledge_unconfirmed_schedule"] = "yes"
    with pytest.raises(TypeError):
        run_config_from_dict(data)
    data = example_config_dict()
    del data["versions"]["acknowledge_unconfirmed_schedule"]
    with pytest.raises(ValueError, match="acknowledge_unconfirmed_schedule"):
        run_config_from_dict(data)


@pytest.mark.parametrize("key", ["stride", "V", "num_versions"])
def test_version_count_and_stride_are_not_configurable(key):
    data = example_config_dict()
    data["versions"]["schedule"][key] = 1
    with pytest.raises(ValueError, match="derived from the timeline"):
        run_config_from_dict(data)
    data = example_config_dict()
    data["versions"][key] = 3
    with pytest.raises(ValueError, match="unknown"):
        run_config_from_dict(data)


def test_every_scheduling_choice_is_mandatory():
    for key in ("first_prediction_origin", "origin_step", "context_placement", "incomplete_final_interval"):
        data = example_config_dict()
        del data["versions"]["schedule"][key]
        with pytest.raises(ValueError, match="missing"):
            run_config_from_dict(data)


@pytest.mark.parametrize("key", ["batch_size", "eval_batch_size", "shuffle"])
def test_window_batch_keys_are_rejected(key):
    data = example_config_dict()
    data["training"][key] = 4
    with pytest.raises(ValueError, match="superseded window loader"):
        run_config_from_dict(data)


def test_execution_chunk_size_is_validated_and_only_controls_memory():
    data = example_config_dict()
    data["execution"]["version_chunk_size"] = 0
    with pytest.raises(ValueError):
        run_config_from_dict(data)
    data["execution"]["version_chunk_size"] = True
    with pytest.raises(TypeError):
        run_config_from_dict(data)
    data["execution"]["version_chunk_size"] = None
    assert run_config_from_dict(data).execution.version_chunk_size is None
    data = example_config_dict()
    del data["execution"]
    with pytest.raises(ValueError, match="execution"):
        run_config_from_dict(data)
