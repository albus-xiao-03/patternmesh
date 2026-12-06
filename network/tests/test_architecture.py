"""Specification section 8, items 2-6: shapes/counts, convolution, token order,
attention and predictor against independent NumPy references."""

from __future__ import annotations

import numpy as np
import pytest
import reference as ref
import torch
from conftest import fixture_net

from patternmash_network import (
    ACHGateFeature,
    ACHGatePrediction,
    PatternMashNetwork,
    count_trainable_parameters,
    expected_parameter_counts,
    signal_time_to_tokens,
    tokens_to_signal_time,
)
from patternmash_network.resources import expected_parameter_shapes


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.float64)


def _set_dense(module: torch.nn.Module, rng: np.random.Generator) -> None:
    """Dense, nonzero, asymmetric parameters (no accidental zeros or symmetry)."""
    with torch.no_grad():
        for param in module.parameters():
            values = rng.uniform(0.2, 1.0, size=param.shape) * rng.choice([-1.0, 1.0], size=param.shape)
            param.copy_(torch.as_tensor(values, dtype=param.dtype))


# --------------------------------------------------------------------------- item 2
def test_fixture_parameter_counts_and_dimensions():
    net = fixture_net()
    torch.manual_seed(0)
    model = PatternMashNetwork(net)
    assert (net.N, net.C) == (15, 6)
    assert count_trainable_parameters(model.feature) == 160
    assert count_trainable_parameters(model.prediction) == 108
    assert count_trainable_parameters(model) == 268
    assert expected_parameter_counts(net) == {"feature": 160, "predictor": 108, "total": 268}


def test_exact_parameter_shapes():
    net = fixture_net()
    model = PatternMashNetwork(net)
    shapes = {name: tuple(p.shape) for name, p in model.named_parameters()}
    assert shapes == expected_parameter_shapes(net)
    # Explicit table from the specification (S=3, f=4, k=3, h=2, d_k=2, d_v=3, T=5, P=2, C=6).
    assert shapes["feature.conv.weight"] == (12, 1, 3)
    assert shapes["feature.W_q.weight"] == (4, 4) and shapes["feature.W_k.weight"] == (4, 4)
    assert shapes["feature.W_v.weight"] == (6, 4) and shapes["feature.W_o.weight"] == (6, 6)
    assert shapes["prediction.P_channel"] == (5, 2, 6) and shapes["prediction.B_channel"] == (3, 2, 6)
    assert shapes["prediction.P_combine"] == (6,) and shapes["prediction.B_combine"] == (3, 2)
    conv = model.feature.conv
    assert conv.groups == 3 and conv.padding == "same" and conv.padding_mode == "zeros"
    assert conv.stride == (1,) and conv.dilation == (1,) and conv.bias is not None
    # No normalisation, dropout, residual or other trainable layers.
    kinds = {type(m).__name__ for m in model.modules()}
    assert not kinds & {"LayerNorm", "BatchNorm1d", "BatchNorm2d", "Dropout", "Embedding", "MultiheadAttention"}


@pytest.mark.parametrize(
    "dims",
    [
        dict(signal=4, d_model=7, feature=dict(k=5, f=6, h=3, d_k=5, d_v=2), prediction=dict(d_p=3)),
        dict(signal=1, d_model=1, feature=dict(k=1, f=1, h=1, d_k=1, d_v=1), prediction=dict(d_p=1)),
        dict(signal=6, d_model=4, feature=dict(k=7, f=8, h=4, d_k=3, d_v=5), prediction=dict(d_p=2)),
    ],
)
def test_general_parameter_formula(dims):
    net = fixture_net(**dims)
    model = PatternMashNetwork(net)
    s, t, p = net.signal, net.d_model, net.P
    fc = net.feature
    c = fc.h * fc.d_v
    feature = s * fc.f * (fc.k + 1) + 2 * fc.h * fc.d_k * (fc.f + 1) + c * (fc.f + 1) + c * (c + 1)
    predictor = t * p * c + s * p * c + c + s * p
    assert count_trainable_parameters(model.feature) == feature
    assert count_trainable_parameters(model.prediction) == predictor
    assert {name: tuple(p.shape) for name, p in model.named_parameters()} == expected_parameter_shapes(net)


def test_output_shapes_with_version_axis():
    net = fixture_net()
    model = PatternMashNetwork(net)
    x = torch.randn(3, 2, 3, 5)
    x_mask = torch.rand(3, 2, 3, 5) > 0.3
    z = model.feature(x, x_mask)
    assert z.shape == (3, 2, 15, 6)
    assert model.prediction(z).shape == (3, 2, 3, 2)


def test_vectorized_execution_matches_explicit_per_pair_execution(rng):
    """Acceptance item 5: B*V vectorisation never mixes (b, v) pairs."""
    torch.manual_seed(11)
    model = PatternMashNetwork(fixture_net()).double()
    _set_dense(model, rng)
    b_size, v_size = 2, 3
    x = torch.tensor(rng.normal(size=(b_size, v_size, 3, 5)))
    x_mask = torch.tensor(rng.random((b_size, v_size, 3, 5)) > 0.35)
    x_mask[0, 1] = False  # one empty pair inside the batch
    y_hat = model(x, x_mask)
    z = model.feature(x, x_mask)
    weights = torch.tensor(rng.normal(size=y_hat.shape))
    (y_hat * weights).sum().backward()
    vectorised_grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    summed = [torch.zeros_like(p) for p in model.parameters()]
    for b in range(b_size):
        for v in range(v_size):
            xs, ms = x[b : b + 1, v : v + 1], x_mask[b : b + 1, v : v + 1]
            out = model(xs, ms)
            torch.testing.assert_close(out[0, 0], y_hat[b, v], rtol=1e-12, atol=1e-12)
            torch.testing.assert_close(model.feature(xs, ms)[0, 0], z[b, v], rtol=1e-12, atol=1e-12)
            model.zero_grad(set_to_none=True)
            (out * weights[b : b + 1, v : v + 1]).sum().backward()
            for acc, p in zip(summed, model.parameters(), strict=True):
                if p.grad is not None:
                    acc += p.grad
    for a, b in zip(vectorised_grads, summed, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)
    # Perturbing one pair's input AND mask leaves every other pair's outputs unchanged.
    x2, m2 = x.clone(), x_mask.clone()
    x2[1, 2] = torch.tensor(rng.normal(size=(3, 5))) * 100
    m2[1, 2] = ~m2[1, 2]
    with torch.no_grad():
        z2 = model.feature(x2, m2)
        y2 = model(x2, m2)
    others = [(b, v) for b in range(b_size) for v in range(v_size) if (b, v) != (1, 2)]
    for b, v in others:
        torch.testing.assert_close(z2[b, v], z[b, v].detach(), rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(y2[b, v], y_hat[b, v].detach(), rtol=1e-12, atol=1e-12)
    assert not torch.allclose(z2[1, 2], z[1, 2].detach())


# --------------------------------------------------------------------------- item 3
@pytest.mark.parametrize("k", [3, 5])
def test_convolution_matches_explicit_loop(k, rng):
    net = fixture_net(signal=3, d_model=6, feature=dict(k=k, f=2, h=2, d_k=2, d_v=3, conv_activation="identity"))
    feature = ACHGateFeature(net.feature, net).double()
    _set_dense(feature, rng)
    w = _np(feature.conv.weight)
    assert not np.allclose(w[..., 0], w[..., -1])  # asymmetric kernels
    x = rng.normal(size=(2, 2, 3, 6)) * np.array([1.0, 10.0, 100.0])[None, None, :, None]  # distinct signal scales
    x_mask = rng.random((2, 2, 3, 6)) > 0.25
    tokens = _np(feature.tokens(torch.tensor(x), torch.tensor(x_mask)))
    expected = ref.conv_tokens(x, x_mask, w, _np(feature.conv.bias), 2, "identity")
    np.testing.assert_allclose(tokens, expected, rtol=1e-12, atol=1e-12)
    # A reversed kernel would not pass (sensitivity of the reference comparison).
    reversed_ref = ref.conv_tokens(x, x_mask, w[..., ::-1], _np(feature.conv.bias), 2, "identity")
    assert not np.allclose(tokens, reversed_ref)


def test_convolution_does_not_mix_signals(rng):
    net = fixture_net(signal=3, d_model=6, feature=dict(conv_activation="identity"))
    feature = ACHGateFeature(net.feature, net).double()
    _set_dense(feature, rng)
    x = torch.tensor(rng.normal(size=(1, 1, 3, 6)))
    x_mask = torch.ones(1, 1, 3, 6, dtype=torch.bool)
    base = feature.tokens(x, x_mask)
    x2 = x.clone()
    x2[0, 0, 1] += 50.0  # perturb signal 1 only
    changed = feature.tokens(x2, x_mask)
    s = 3
    for n in range(base.shape[2]):
        if n % s == 1:
            assert not torch.allclose(base[0, 0, n], changed[0, 0, n])
        else:
            assert torch.equal(base[0, 0, n], changed[0, 0, n])


def test_convolution_activation_applied_at_specified_layout(rng):
    net = fixture_net(signal=2, d_model=4, feature=dict(k=3, f=2, h=1, d_k=2, d_v=2, conv_activation="tanh"))
    feature = ACHGateFeature(net.feature, net).double()
    _set_dense(feature, rng)
    x = rng.normal(size=(1, 1, 2, 4))
    x_mask = np.ones_like(x, dtype=bool)
    tokens = _np(feature.tokens(torch.tensor(x), torch.tensor(x_mask)))
    expected = ref.conv_tokens(x, x_mask, _np(feature.conv.weight), _np(feature.conv.bias), 2, "tanh")
    np.testing.assert_allclose(tokens, expected, rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------- item 4
def test_token_order_time_major_signal_fastest():
    s, t, f = 3, 4, 2  # unequal S and T
    net = fixture_net(signal=s, d_model=t, feature=dict(k=3, f=f, h=1, d_k=1, d_v=1, conv_activation="identity"))
    feature = ACHGateFeature(net.feature, net).double()
    with torch.no_grad():
        feature.conv.weight.zero_()
        feature.conv.weight[:, 0, 1] = 1.0  # centre tap: q[s, a, t] = x[s, t] + bias
        feature.conv.bias.copy_(torch.tensor([0.1 * a for _ in range(s) for a in range(f)], dtype=torch.float64))
    x = torch.zeros(2, 1, s, t, dtype=torch.float64)
    for b in range(2):
        for si in range(s):
            for ti in range(t):
                x[b, 0, si, ti] = 1000 * b + 100 * ti + 10 * si
    x_mask = torch.ones_like(x, dtype=torch.bool)
    tokens = feature.tokens(x, x_mask)
    for b in range(2):
        for ti in range(t):
            for si in range(s):
                n = ti * s + si
                for a in range(f):
                    assert tokens[b, 0, n, a].item() == pytest.approx(1000 * b + 100 * ti + 10 * si + 0.1 * a)
    mask = torch.rand(2, 1, s, t) > 0.5
    flat = ACHGateFeature.token_mask(mask)
    for ti in range(t):
        for si in range(s):
            assert torch.equal(flat[:, :, ti * s + si], mask[:, :, si, ti])


def test_inverse_signal_time_view():
    s, t, c = 3, 4, 2
    z = torch.zeros(2, 1, s * t, c)
    for ti in range(t):
        for si in range(s):
            for ch in range(c):
                z[:, :, ti * s + si, ch] = 100 * ti + 10 * si + ch
    a = tokens_to_signal_time(z, s, t)
    assert a.shape == (2, 1, s, t, c)
    for si in range(s):
        for ti in range(t):
            for ch in range(c):
                assert a[0, 0, si, ti, ch].item() == 100 * ti + 10 * si + ch
    assert torch.equal(signal_time_to_tokens(a), z)
    # The naive direct reshape scrambles axes (and is therefore never used).
    assert not torch.equal(z.reshape(2, 1, s, t, c), a)


# --------------------------------------------------------------------------- item 5
@pytest.mark.parametrize("act", ["gelu", "tanh"])
def test_attention_matches_independent_calculation(act, rng):
    s, t, f, h, d_k, d_v = 2, 3, 4, 2, 2, 3  # d_k != d_v as in the fixture
    net = fixture_net(
        signal=s, d_model=t, feature=dict(k=3, f=f, h=h, d_k=d_k, d_v=d_v, conv_activation="gelu", atte_activation=act)
    )
    feature = ACHGateFeature(net.feature, net).double()
    _set_dense(feature, rng)
    x = rng.normal(size=(2, 2, s, t))
    x_mask = rng.random((2, 2, s, t)) > 0.3
    x_mask[0, 0, 0, 0] = True
    x_mask[1, 1] = False  # one empty slice
    x_mask[1, 0] = True
    z = _np(feature(torch.tensor(x), torch.tensor(x_mask)))
    tokens = ref.conv_tokens(x, x_mask, _np(feature.conv.weight), _np(feature.conv.bias), f, "gelu")
    tmask = ref.token_mask(x_mask)
    params = [_np(p) for p in (
        feature.W_q.weight, feature.W_q.bias, feature.W_k.weight, feature.W_k.bias,
        feature.W_v.weight, feature.W_v.bias, feature.W_o.weight, feature.W_o.bias,
    )]
    expected = ref.attention(tokens, tmask, *params, h, d_k, d_v, act)
    np.testing.assert_allclose(z, expected, rtol=1e-10, atol=1e-12)
    assert np.all(z[1, 1] == 0.0)


def test_attention_uses_full_width_projections(rng):
    """A split-before-projection implementation would give different outputs."""
    s, t, f, h, d_k, d_v = 2, 3, 4, 2, 2, 3
    net = fixture_net(signal=s, d_model=t, feature=dict(k=3, f=f, h=h, d_k=d_k, d_v=d_v, atte_activation="identity"))
    feature = ACHGateFeature(net.feature, net).double()
    _set_dense(feature, rng)
    x = rng.normal(size=(1, 1, s, t))
    x_mask = np.ones_like(x, dtype=bool)
    z = _np(feature(torch.tensor(x), torch.tensor(x_mask)))
    tokens = ref.conv_tokens(x, x_mask, _np(feature.conv.weight), _np(feature.conv.bias), f, "gelu")
    wq, bq, wk, bk, wv, bv, wo, bo = (_np(p) for p in (
        feature.W_q.weight, feature.W_q.bias, feature.W_k.weight, feature.W_k.bias,
        feature.W_v.weight, feature.W_v.bias, feature.W_o.weight, feature.W_o.bias,
    ))
    # Wrong variant: head j only sees token features [j*f/h, (j+1)*f/h) (block-diagonal projections).
    def block(w, rows_per_head):
        out = np.zeros_like(w)
        cols = f // h
        for j in range(h):
            out[j * rows_per_head : (j + 1) * rows_per_head, j * cols : (j + 1) * cols] = w[
                j * rows_per_head : (j + 1) * rows_per_head, j * cols : (j + 1) * cols
            ]
        return out
    wrong = ref.attention(tokens, ref.token_mask(x_mask), block(wq, d_k), bq, block(wk, d_k), bk, block(wv, d_v), bv, wo, bo, h, d_k, d_v, "identity")
    right = ref.attention(tokens, ref.token_mask(x_mask), wq, bq, wk, bk, wv, bv, wo, bo, h, d_k, d_v, "identity")
    np.testing.assert_allclose(z, right, rtol=1e-10, atol=1e-12)
    assert not np.allclose(z, wrong, atol=1e-6)


# --------------------------------------------------------------------------- item 6
@pytest.mark.parametrize("acts", [("tanh", "sigmoid"), ("identity", "identity"), ("gelu", "softplus")])
def test_predictor_matches_explicit_sums(acts, rng):
    act1, act2 = acts
    net = fixture_net(signal=3, d_model=4, prediction=dict(d_p=2, fc_channel_activation=act1, fc_combine_activation=act2))
    pred = ACHGatePrediction(net.prediction, net).double()
    _set_dense(pred, rng)
    z = rng.normal(size=(2, 2, net.N, net.C))
    y = _np(pred(torch.tensor(z)))
    expected = ref.predictor(
        z, _np(pred.P_channel), _np(pred.B_channel), _np(pred.P_combine), _np(pred.B_combine), net.signal, act1, act2
    )
    assert y.shape == (2, 2, 3, 2)
    np.testing.assert_allclose(y, expected, rtol=1e-12, atol=1e-12)


def test_predictor_activation_placement_is_distinguishable(rng):
    """Moving fc_channel_activation after the channel combination changes the output."""
    net = fixture_net(prediction=dict(fc_channel_activation="tanh", fc_combine_activation="identity"))
    pred = ACHGatePrediction(net.prediction, net).double()
    _set_dense(pred, rng)
    z = rng.normal(size=(1, 1, net.N, net.C)) * 3
    y = _np(pred(torch.tensor(z)))
    wrong = ref.predictor(z, _np(pred.P_channel), _np(pred.B_channel), _np(pred.P_combine), _np(pred.B_combine), 3, "identity", "tanh")
    assert not np.allclose(y, wrong)


def test_predictor_initialisation_bounds():
    net = fixture_net(signal=4, d_model=9, feature=dict(h=2, d_v=8))  # T=9, C=16
    torch.manual_seed(3)
    pred = ACHGatePrediction(net.prediction, net)
    bt, bc = 1 / 9**0.5, 1 / 16**0.5
    for name, bound in (("P_channel", bt), ("B_channel", bt), ("P_combine", bc), ("B_combine", bc)):
        values = getattr(pred, name).detach()
        assert values.abs().max() <= bound
        assert values.abs().max() > 0.5 * bound  # spread across the interval, not degenerate
    # Seeded construction is reproducible.
    torch.manual_seed(3)
    again = ACHGatePrediction(net.prediction, net)
    assert all(torch.equal(a, b) for a, b in zip(pred.parameters(), again.parameters(), strict=True))


def test_predictor_biases_give_nonzero_output_for_zero_features():
    net = fixture_net()
    pred = ACHGatePrediction(net.prediction, net)
    y = pred(torch.zeros(1, 1, net.N, net.C))
    assert torch.allclose(y, pred.B_combine.detach().expand_as(y) + torch.einsum("spc,c->sp", pred.B_channel, pred.P_combine).detach())
    assert bool((y != 0).any())
