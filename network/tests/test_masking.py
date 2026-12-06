"""Specification section 8, items 7-9: masked-input invariance, key exclusion,
query masking order, empty histories and mixed-batch gradients."""

from __future__ import annotations

import numpy as np
import pytest
import reference as ref
import torch
from conftest import fixture_net

from patternmash_network import ACHGateFeature, PatternMashNetwork
from patternmash_network.dataset import load_dataset


def _dense(module, rng):
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.as_tensor(rng.uniform(0.2, 1.0, p.shape) * rng.choice([-1.0, 1.0], p.shape), dtype=p.dtype))


def _np(t):
    return t.detach().cpu().numpy().astype(np.float64)


# --------------------------------------------------------------------------- item 7
@pytest.mark.parametrize("garbage", [float("nan"), float("inf"), -float("inf"), 1e30, -7.25])
def test_masked_storage_does_not_change_outputs(garbage, rng):
    net = fixture_net()
    torch.manual_seed(0)
    model = PatternMashNetwork(net)
    x = torch.randn(4, 2, 3, 5)
    x_mask = torch.rand(4, 2, 3, 5) > 0.4
    x_mask[2, 1] = False  # include an empty slice
    clean = torch.where(x_mask, x, torch.zeros_like(x))
    dirty = torch.where(x_mask, x, torch.full_like(x, garbage))
    z_clean, z_dirty = model.feature(clean, x_mask), model.feature(dirty, x_mask)
    assert torch.equal(z_clean, z_dirty)
    assert torch.equal(model.prediction(z_clean), model.prediction(z_dirty))
    assert bool(torch.isfinite(z_dirty).all())


def test_random_masked_values_do_not_change_outputs(rng):
    net = fixture_net()
    model = PatternMashNetwork(net)
    x = torch.randn(3, 1, 3, 5)
    x_mask = torch.rand(3, 1, 3, 5) > 0.5
    reference_out = model(torch.where(x_mask, x, 0.0), x_mask)
    for _ in range(5):
        noise = torch.randn_like(x) * 1e6
        assert torch.equal(model(torch.where(x_mask, x, noise), x_mask), reference_out)


def test_observed_nonfinite_values_are_rejected():
    net = fixture_net()
    feature = ACHGateFeature(net.feature, net)
    x = torch.randn(1, 1, 3, 5)
    x_mask = torch.ones(1, 1, 3, 5, dtype=torch.bool)
    x[0, 0, 1, 2] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        feature(x, x_mask)


def test_serialised_fixtures_obey_finite_zero_contract(synthetic_dataset):
    data = load_dataset(synthetic_dataset)
    assert np.isfinite(data.observations).all()
    assert (data.observations[~data.mask] == 0).all()


# --------------------------------------------------------------------------- item 8
def test_invalid_keys_are_excluded(rng):
    s, t, f, h, d_k, d_v = 2, 3, 4, 2, 2, 3
    net = fixture_net(signal=s, d_model=t, feature=dict(f=f, h=h, d_k=d_k, d_v=d_v, atte_activation="identity"))
    feature = ACHGateFeature(net.feature, net).double()
    _dense(feature, rng)
    x = rng.normal(size=(1, 1, s, t))
    x_mask = np.array([[[[True, False, True], [False, True, False]]]])
    z = _np(feature(torch.tensor(x), torch.tensor(x_mask)))
    tokens = ref.conv_tokens(x, x_mask, _np(feature.conv.weight), _np(feature.conv.bias), f, "gelu")
    params = [_np(p) for p in (feature.W_q.weight, feature.W_q.bias, feature.W_k.weight, feature.W_k.bias,
                               feature.W_v.weight, feature.W_v.bias, feature.W_o.weight, feature.W_o.bias)]
    with_key_mask = ref.attention(tokens, ref.token_mask(x_mask), *params, h, d_k, d_v, "identity")
    without_key_mask = ref.attention(tokens, ref.token_mask(x_mask), *params, h, d_k, d_v, "identity", mask_keys=False)
    np.testing.assert_allclose(z, with_key_mask, rtol=1e-10, atol=1e-12)
    # Masked tokens still carry nonzero conv/bias values, so ignoring the key mask would be detectable.
    assert np.abs(tokens[0, 0][~ref.token_mask(x_mask)[0, 0]]).max() > 0
    assert not np.allclose(z, without_key_mask, atol=1e-6)


def test_masked_queries_are_exact_zero_after_activation(rng):
    # sigmoid(0) = 0.5 and nonzero W_o bias: masking before projection/activation would leave nonzeros.
    net = fixture_net(feature=dict(atte_activation="sigmoid"))
    feature = ACHGateFeature(net.feature, net)
    _dense(feature, rng)
    x = torch.randn(2, 1, 3, 5)
    x_mask = torch.rand(2, 1, 3, 5) > 0.5
    x_mask[:, :, 0, 0] = True
    z = feature(x, x_mask)
    tmask = ACHGateFeature.token_mask(x_mask)
    assert torch.equal(z[~tmask], torch.zeros_like(z[~tmask]))
    assert bool((z[tmask] != 0).all())  # sigmoid output is strictly positive for observed queries
    params = [_np(p) for p in (feature.W_q.weight, feature.W_q.bias, feature.W_k.weight, feature.W_k.bias,
                               feature.W_v.weight, feature.W_v.bias, feature.W_o.weight, feature.W_o.bias)]
    tokens = ref.conv_tokens(_np(x), x_mask.numpy(), _np(feature.conv.weight), _np(feature.conv.bias), 4, "gelu")
    unmasked_queries = ref.attention(tokens, tmask.numpy(), *params, 2, 2, 3, "sigmoid", mask_queries=False)
    assert np.abs(unmasked_queries[~tmask.numpy()]).min() > 0  # the masking step is what makes them zero


def test_masking_order_with_nonzero_activation_at_zero(rng):
    """Masking before W_o or before the activation would leave sigmoid(bias) / sigmoid(0)."""
    net = fixture_net(feature=dict(atte_activation="sigmoid"))
    feature = ACHGateFeature(net.feature, net)
    with torch.no_grad():
        feature.W_o.weight.zero_()
        feature.W_o.bias.fill_(2.0)
    x = torch.randn(1, 1, 3, 5)
    x_mask = torch.ones(1, 1, 3, 5, dtype=torch.bool)
    x_mask[0, 0, 1, 3] = False
    z = feature(x, x_mask)
    n_masked = 3 * 3 + 1  # signal s=1 at time t=3 with S=3 -> n = t*S + s = 10
    assert torch.equal(z[0, 0, n_masked], torch.zeros(6))
    others = [n for n in range(15) if n != n_masked]
    assert torch.allclose(z[0, 0, others], torch.sigmoid(torch.tensor(2.0)).expand(14, 6))


def test_empty_history_slices_are_finite_zeros_and_independent(rng):
    net = fixture_net()
    torch.manual_seed(1)
    feature = ACHGateFeature(net.feature, net)
    x = torch.randn(3, 2, 3, 5)
    x_mask = torch.rand(3, 2, 3, 5) > 0.4
    x_mask[0, 1] = False
    x_mask[2, 0] = False
    x_mask[1, 0, 0, 0] = True
    z = feature(x, x_mask)
    assert bool(torch.isfinite(z).all())
    assert torch.equal(z[0, 1], torch.zeros(15, 6))
    assert torch.equal(z[2, 0], torch.zeros(15, 6))
    # Active slices are unaffected by the presence of empty slices in the batch.
    alone = feature(x[1:2, 0:1], x_mask[1:2, 0:1])
    torch.testing.assert_close(z[1:2, 0:1], alone, rtol=1e-6, atol=1e-6)


def test_all_empty_batch():
    net = fixture_net()
    model = PatternMashNetwork(net)
    x = torch.full((2, 1, 3, 5), float("nan"))
    x_mask = torch.zeros(2, 1, 3, 5, dtype=torch.bool)
    z = model.feature(x, x_mask)
    assert torch.equal(z, torch.zeros(2, 1, 15, 6))
    y_hat = model.prediction(z)  # predictor biases may give nonzero outputs; they are preserved
    assert bool(torch.isfinite(y_hat).all())


# --------------------------------------------------------------------------- item 9
def test_mixed_empty_nonempty_batch_forward_backward_is_finite():
    net = fixture_net()
    torch.manual_seed(2)
    model = PatternMashNetwork(net)
    x = torch.randn(4, 2, 3, 5)
    x_mask = torch.rand(4, 2, 3, 5) > 0.5
    x_mask[1] = False
    x_mask[3, 0] = False
    x = torch.where(x_mask, x, torch.full_like(x, float("nan")))  # masked storage NaN
    y_hat = model(x, x_mask)
    loss = y_hat.square().mean()
    loss.backward()
    assert bool(torch.isfinite(y_hat).all())
    for name, param in model.named_parameters():
        assert param.grad is not None, name
        assert bool(torch.isfinite(param.grad).all()), name
    assert float(model.feature.conv.weight.grad.abs().sum()) > 0
    assert float(model.feature.W_q.weight.grad.abs().sum()) > 0
