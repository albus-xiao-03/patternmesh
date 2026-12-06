"""Independent NumPy reference calculations (float64).

These deliberately avoid the production torch forward path: explicit loops for
the convolution and predictor, per-head matrix algebra for attention, and a
calendar-day enumeration (dates and dictionary lookups, no row arithmetic) for
the candidate version schedules.
"""

from __future__ import annotations

import datetime as dt
import math

import numpy as np

_erf = np.vectorize(math.erf)


def activation(name: str, x: np.ndarray, **args: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if name == "identity":
        return x.copy()
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "gelu":
        return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))
    if name == "tanh":
        return np.tanh(x)
    if name == "sigmoid":
        return 1.0 / (1.0 + np.exp(-x))
    if name == "silu":
        return x / (1.0 + np.exp(-x))
    if name == "softplus":
        return np.log1p(np.exp(x))
    if name == "leaky_relu":
        slope = args.get("negative_slope", 0.01)
        return np.where(x >= 0, x, slope * x)
    if name == "elu":
        alpha = args.get("alpha", 1.0)
        return np.where(x > 0, x, alpha * (np.exp(x) - 1.0))
    raise KeyError(name)


def conv_tokens(x, x_mask, weight, bias, f, act_name):
    """Grouped temporal cross-correlation + activation at [B,V,f,T,S] + token flattening."""
    x = np.asarray(x, dtype=np.float64)
    b_, v_, s_, t_ = x.shape
    k = weight.shape[-1]
    p = (k - 1) // 2
    xs = np.where(x_mask, x, 0.0)
    q = np.zeros((b_, v_, f, t_, s_))
    for b in range(b_):
        for v in range(v_):
            for s in range(s_):
                for a in range(f):
                    for t in range(t_):
                        total = bias[s * f + a]
                        for r in range(k):
                            tt = t + r - p
                            if 0 <= tt < t_:
                                total += weight[s * f + a, 0, r] * xs[b, v, s, tt]
                        q[b, v, a, t, s] = total
    q = activation(act_name, q)
    tokens = np.zeros((b_, v_, t_ * s_, f))
    for t in range(t_):
        for s in range(s_):
            tokens[:, :, t * s_ + s, :] = q[:, :, :, t, s]
    return tokens


def token_mask(x_mask):
    b_, v_, s_, t_ = x_mask.shape
    out = np.zeros((b_, v_, t_ * s_), dtype=bool)
    for t in range(t_):
        for s in range(s_):
            out[:, :, t * s_ + s] = x_mask[:, :, s, t]
    return out


def attention(tokens, tmask, wq, bq, wk, bk, wv, bv, wo, bo, h, d_k, d_v, act_name, *, mask_keys=True, mask_queries=True):
    """Full-width projections, per-head scaled scores, valid-key softmax, output projection."""
    b_, v_, n, _ = tokens.shape
    c = h * d_v
    out = np.zeros((b_, v_, n, c))
    for b in range(b_):
        for v in range(v_):
            m = tmask[b, v]
            if not m.any():
                continue  # empty slice -> exact zeros
            xt = tokens[b, v]
            q_all = xt @ wq.T + bq
            k_all = xt @ wk.T + bk
            v_all = xt @ wv.T + bv
            heads = []
            for head in range(h):
                q = q_all[:, head * d_k : (head + 1) * d_k]
                kk = k_all[:, head * d_k : (head + 1) * d_k]
                vv = v_all[:, head * d_v : (head + 1) * d_v]
                scores = q @ kk.T / math.sqrt(d_k)
                if mask_keys:
                    scores = np.where(m[None, :], scores, -np.inf)
                scores = scores - scores.max(axis=1, keepdims=True)
                weights = np.exp(scores)
                weights = weights / weights.sum(axis=1, keepdims=True)
                heads.append(weights @ vv)
            joined = np.concatenate(heads, axis=1)
            z = activation(act_name, joined @ wo.T + bo)
            if mask_queries:
                z[~m] = 0.0
            out[b, v] = z
    return out


def predictor(z, p_channel, b_channel, p_combine, b_combine, signal, act1, act2):
    """Explicit sums over time (per latent channel) and then over latent channels."""
    b_, v_, n, c = z.shape
    t_ = n // signal
    p_ = p_channel.shape[1]
    y = np.zeros((b_, v_, signal, p_))
    for b in range(b_):
        for v in range(v_):
            for s in range(signal):
                for p in range(p_):
                    u = np.zeros(c)
                    for ch in range(c):
                        total = b_channel[s, p, ch]
                        for t in range(t_):
                            total += z[b, v, t * signal + s, ch] * p_channel[t, p, ch]
                        u[ch] = total
                    u = activation(act1, u)
                    y[b, v, s, p] = float(activation(act2, np.array(u @ p_combine + b_combine[s, p])))
    return y


def reference_plan(dates, T, P, schedule):  # noqa: N803
    """Enumerate versions of the documented candidate rules in calendar terms.

    ``schedule`` is the plain mapping of the four choices. Every calendar day of
    the timeline is a potential first predicted day; it starts a version when it
    satisfies the first-origin, step and final-interval predicates. Returns one
    dict per version with the origin and cutoff dates, the T input slots as
    ``(date, row or None, visible)`` and the P target slots as ``(date, row or None)``.
    """
    index = {day: i for i, day in enumerate(dates)}
    first_date, last_date = dates[0], dates[-1]
    first_offset = {"day_0": 0, "day_1": 1, "day_P": P}[schedule["first_prediction_origin"]]
    step = {"daily": 1, "P_days": P}[schedule["origin_step"]]
    versions = []
    for day in dates:
        offset = (day - first_date).days
        if offset < first_offset or (offset - first_offset) % step != 0:
            continue
        interval = [day + dt.timedelta(days=p) for p in range(P)]
        if schedule["incomplete_final_interval"] == "drop" and interval[-1] > last_date:
            continue
        cutoff = day - dt.timedelta(days=1)
        end = cutoff if schedule["context_placement"] == "ending_at_cutoff" else interval[-1]
        slots = [end - dt.timedelta(days=T - 1 - t) for t in range(T)]
        inputs = [(d, index.get(d), d in index and d <= cutoff) for d in slots]
        targets = [(d, index.get(d)) for d in interval]
        versions.append({"origin": day, "cutoff": cutoff, "inputs": inputs, "targets": targets})
    return versions
