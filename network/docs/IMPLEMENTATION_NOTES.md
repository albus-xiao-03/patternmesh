# Implementation notes

This library was implemented from the self-contained Session B specification.
The original Python sources and notebook pages were **not** available; nothing
here claims equivalence with them. No pretrained weights exist: all parameters
are freshly initialised from an externally set, recorded seed.

## 1. Provenance of each component

### 1.1 Feature Reveal Subnet — transcription of the later Python implementation

`patternmash_network/feature.py` transcribes the feature architecture as the
specification describes the later Python implementation:

| Stage | Implementation |
|---|---|
| Per-signal temporal filters | `nn.Conv1d(S, S*f, k, stride=1, padding="same", dilation=1, groups=S, bias=True, padding_mode="zeros")`, PyTorch default initialisation; cross-correlation (no kernel reversal); signals never mix |
| Layout and activation placement | `conv(x_safe.reshape(B*V,S,T))` → `reshape(B,V,S,f,T).permute(0,1,3,4,2)` (`[B,V,f,T,S]`) → `conv_activation` → `reshape(B,V,f,T*S).transpose(-1,-2)` → tokens `[B,V,N,f]`, `n = t*S + s` |
| Full-width projections | `W_q, W_k: Linear(f, h*d_k)`, `W_v: Linear(f, C)`, `W_o: Linear(C, C)`, all biased, default initialisation; every head sees the entire f-dimensional token (no split before projection) |
| Attention | `F.scaled_dot_product_attention(Q, K, V, attn_mask=key_mask, dropout_p=0.0, is_causal=False, scale=1/sqrt(d_k))` — the scale is passed explicitly and equals PyTorch's default for query width `d_k` |
| Merge/project/activate | `head_output.transpose(-3,-2).reshape(..., N, C)` → `W_o` → `atte_activation` |

Retained constraints: odd `k`; `f % h == 0` (kept as specified even though full-width
projections do not need it computationally).

Not present, by design: residual paths, LayerNorm/BatchNorm, positional
embeddings, dropout, pooling, mesh branches, extra encoders, mask feature
columns, learned missing tokens, partial convolutions, extra trainable layers.

### 1.2 Authorised element-wise mask adaptation

| Concern | Implementation |
|---|---|
| Input clearing | `x_safe = torch.where(x_mask, x, 0)` before the convolution; arbitrary masked storage (including NaN/Inf) cannot leak into outputs or gradients. NaN/Inf at *observed* positions is rejected. |
| Key exclusion | `token_mask = x_mask.transpose(-1,-2).reshape(B,V,N)` (same token order); Boolean `key_mask = token_mask[..., None, None, :]` broadcast as `[A,1,1,N]` (no dense pairwise mask is built); True = participates. |
| Query masking | `torch.where(token_mask[..., None], Z, 0)` **after** `W_o` and `atte_activation`, so biases and activation offsets (e.g. `sigmoid(0)=0.5`) cannot revive unavailable tokens. |
| Empty `[S,T]` slices | `(B,V)` is flattened; slices with ≥1 valid key are packed with `index_select`, attended, and restored with out-of-place `index_copy` into a zero tensor — autograd flows to active slices; empty slices are exact finite zeros. No reliance on all-masked softmax, `NaN*0` or global `nan_to_num`; no trainable parameters for this. When every slice is active the packing step is skipped (identical computation). |

### 1.3 Prediction Subnet — DECLARED RECONSTRUCTION

No later prediction implementation was supplied. `prediction.py` implements the
documented two-stage design directly and is *not* claimed to match unavailable
source:

```
A = Z.reshape(B,V,T,S,C).permute(0,1,3,2,4)          # [B,V,S,T,C]  (never a direct reshape)
U = fc_channel_activation(einsum("bvstc,tpc->bvspc", A, P_channel) + B_channel)   # [B,V,S,P,C]
y_hat = fc_combine_activation(einsum("bvspc,c->bvsp", U, P_combine) + B_combine)  # [B,V,S,P]
```

* `P_channel [T,P,C]` shared across signals (one T→P map per latent channel);
  `B_channel [S,P,C]` signal-specific; `P_combine [C]` shared across signals and
  positions; `B_combine [S,P]` signal/position-specific.
* **Reconstruction choices:** the placement of `fc_channel_activation` (after
  stage 1, before the channel combination) and the initialisation policy
  `P_channel, B_channel ~ U[±1/sqrt(T)]`, `P_combine, B_combine ~ U[±1/sqrt(C)]`.
* Predictor biases may yield nonzero predictions for zero features; this is
  preserved. Empty-history *training* windows are skipped instead of forcing
  predictions to zero.

## 2. Decisions taken where the specification left room

**Configuration and activations**
* Configuration dataclasses are frozen and keyword-only with exactly the
  specified fields. Equality compares canonical identities (activation name +
  arguments); the subnets require `feature == net.feature` /
  `prediction == net.prediction` and raise `ValueError` otherwise.
* Integers: any `numbers.Integral` except `bool`/numpy bool, and `> 0`.
* Activation whitelist: `identity, relu, gelu(approximate), silu,
  leaky_relu(negative_slope), tanh, sigmoid, elu(alpha), softplus(beta,
  threshold)`. Standard torch modules/functions passed in Python are mapped to
  their registry equivalents so they serialise; other parameter-free
  shape-preserving callables are allowed in memory but refuse to serialise;
  activations with trainable parameters are rejected (they would add layers).
* No default activation exists. Output-range incompatibilities (e.g. `sigmoid`
  vs targets outside (0, 1)) are **reported** in training/evaluation/validation
  output; nothing is changed or clipped.
* Inputs must already have the module's dtype/device (clear `TypeError`/
  `ValueError` instead of silent conversion).

**Dataset reader** (`dataset.py`)
* Each payload is hashed and parsed from the same in-memory bytes; the manifest
  is re-read at the end to detect concurrent rewrites.
* Strictness: rows of `timestamps.csv`/`features.csv` must already be in array
  order with `row_index`/`column_index` equal to their position (never sorted or
  re-mapped); integer index columns must match `^[0-9]+$`; dates must match
  `YYYY-MM-DD`; arrays must be exactly `[D,S]` (a transposed array is reported as
  such, never reinterpreted); duplicate CSV headers, ragged rows and duplicate
  JSON keys / NaN constants in the manifest are errors. A UTF-8 BOM is tolerated.
* Tolerated and reported as warnings: provenance records that point at
  `mask=False` cells, provenance with blank `source_file`, and manifest hash
  entries for additional audit files (not verified, not required).
* Directories whose name starts with `.`, contains `staging`, or ends in
  `.tmp/.partial/.incomplete` are refused (the network reads published
  generations only).
* Arrays are loaded with `allow_pickle=False`, converted to native-endian
  contiguous float64/bool and marked read-only.

**Identity recorded in checkpoints**
* Dataset fingerprint: SHA-256 of `manifest.json` (which itself hashes the five
  payloads), plus shape, date span, normalisation and path.
* Feature schema: ordered list of the seven contract columns per signal
  (`column_index, feature_id, group_id, variable_name, unit, assay_id,
  assay_version`); its hash is SHA-256 over canonical JSON. Extra CSV columns
  (e.g. data-dependent counts) are excluded so new data does not change it.
* Preprocessing mode: `{dataset_normalization: <manifest value>, network_transform: "none",
  missing_values: "zero-filled storage + Boolean mask"}`.
* Inference (evaluate/extract) requires identical ordered feature identifiers,
  identical schema hash and identical preprocessing; matching S alone is not
  enough. A different date span or manifest hash is allowed and reported as the
  new fingerprint.

**Windows and splits** (`windows.py`)
* Origin `o` = first target day; history `X[o-T:o].T`, targets `X[o:o+P].T`;
  only complete histories/target blocks; origins `T, T+stride, ...` (anchored at
  T). `P=1` is the next calendar day; empty days are kept.
* Partitions are inclusive *target-date* ranges, chronological and disjoint. A
  window belongs to a partition only if all target dates are inside it; blocks
  overlapping a partition without being contained are counted as
  boundary-crossing and excluded; windows outside every range are counted.
* Windows with no observed history or no observed target are skipped and
  counted in **every** partition (same eligibility rule for training and
  evaluation); the canonical arrays are never altered.
* Extraction origins run over `[T, D]` (history only; `o = D` uses the final T
  days); empty histories are kept (flagged) unless `--skip-empty-histories`.
* float64 storage is converted once at runtime to the model dtype; any observed
  value made non-finite by the conversion (e.g. > 3.4e38 in float32) raises.

**Training and evaluation** (`training.py`)
* Loss: `valid = y_mask.bool(); error = y_hat[valid] - y[valid]; error.square().mean()`.
  Predictions (all) and observed targets are checked for finiteness.
* A batch with no observed target returns before the forward pass: no
  `zero_grad`, no backward, no `optimizer.step()` (so no decoupled weight decay).
* Seeding: `torch.manual_seed(seed)` immediately before model construction
  (feature subnet first, then predictor) and a `torch.Generator` seeded with the
  same value for shuffling; `deterministic: true` enables
  `torch.use_deterministic_algorithms(True, warn_only=True)`. The seed is stored
  in checkpoints and exports.
* Each epoch: evaluation of train/validation aggregates, `checkpoint_last.pt`,
  and `checkpoint_best.pt` when the validation aggregate MSE improves. An
  epoch-0 evaluation records the initialisation baseline.
* Metrics: float64 per-signal squared/absolute error sums and observed counts,
  per horizon position too; aggregates are total SSE ÷ total observed targets.
* Checkpoints contain plain Python containers and tensors only and are loaded
  with `torch.load(weights_only=True)`.

## 3. Semantics of extracted features

The centred convolution and unrestricted attention operate over the whole
history window, so an earlier token may depend on later measurements inside the
same window (but never on anything at or after the forecast origin). Extracted
latent vectors are therefore labelled **window-context features**: they are not
information available at each token's own timestamp, and they are not corrected
clinical values. Original measurements are never modified.

## 4. Known limitations

* Raw-scale MSE is scale-dependent across signals with very different units;
  normalisation is deliberately deferred by the dataset contract.
* Attention memory grows with `(T*S)^2` when SDPA uses PyTorch's math backend
  (always the case on CPU when `d_k != d_v`); see `docs/CONFORMANCE.md` for
  measurements. The architecture is never altered to fit a resource budget.
