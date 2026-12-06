# Implementation notes

This library was implemented from the self-contained Session B specification
and repaired during the PatternMash integration (version semantics, see §3).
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

The reshape of `(B, V)` into one leading axis is vectorisation only: every
operation is per `(b, v)` item (grouped convolution over time, attention within a
slice, element-wise activations), which `test_vectorized_execution_matches_explicit_per_pair_execution`
checks against explicit per-pair execution, including gradients and perturbation isolation.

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
  preserved. Empty-history versions are retained but excluded from training and
  evaluation instead of forcing their predictions to zero (accepted policy).

## 2. Decisions taken where the specification left room

**Configuration and activations**
* Configuration dataclasses are frozen and keyword-only with exactly the
  specified fields. Equality compares canonical identities (activation name +
  arguments); the subnets require `feature == net.feature` /
  `prediction == net.prediction` and raise `ValueError` otherwise.
* Integers: any `numbers.Integral` except `bool`/numpy bool, and `> 0`.
* Activations are restricted to the named, parameter-free, element-wise registry
  `identity, relu, gelu(approximate), silu, leaky_relu(negative_slope), tanh,
  sigmoid, elu(alpha), softplus(beta, threshold)`. The equivalent standard torch
  modules/functions are mapped to their registry entries; **every other callable
  is rejected**, because an arbitrary callable could couple batch or version
  items, carry state or add parameters (`test_custom_callables_are_rejected`,
  `test_registry_activations_never_couple_batch_or_version_items`).
* No default activation exists. Output-range incompatibilities (e.g. `sigmoid`
  vs targets outside (0, 1)) are **reported** as counts in training, evaluation
  and validation output; nothing is changed or clipped.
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
* float64 storage is converted once at runtime to the model dtype
  (`to_model_tensors`); an observed value made non-finite by the conversion
  (e.g. > 3.4e38 in float32) raises.

**Versions and partitions** (`versions.py`, `splits.py`; full definition in
[`VERSIONS.md`](VERSIONS.md))
* One planner (`plan_versions`) derives every version from the calendar and `P`
  under the confirmed rule (origins `P..D-1` daily, `V = max(0, D - P)`,
  left-aligned rolling history, padded final targets); `verify_plan` re-checks
  every plan from calendar ordinals; tensors are built per version from the plan
  (`M_X = valid ∧ visible ∧ observed`, `M_Y` separately) and never broadcast.
* Partitions are inclusive *target-date* ranges, chronological and disjoint
  (`assign_partitions`). A version belongs to a partition only when all its valid
  target dates lie inside it (a padded final interval is judged by its valid
  days); crossing blocks and versions outside every range are counted and
  excluded.
* Empty-history versions keep their IDs and are reported but are not eligible.
  Versions without an observed target simply contribute no scored entries.
  The canonical arrays are never altered.

**Identity recorded in checkpoints and exports**
* Dataset fingerprint: SHA-256 of `manifest.json` (which itself hashes the five
  payloads), plus shape, date span, normalisation and path.
* Feature schema: ordered list of the seven contract columns per signal
  (`column_index, feature_id, group_id, variable_name, unit, assay_id,
  assay_version`); its hash is SHA-256 over canonical JSON. Extra CSV columns
  (e.g. data-dependent counts) are excluded so new data does not change it.
* Preprocessing mode: `{dataset_normalization: <manifest value>, network_transform: "none",
  missing_values: "zero-filled storage + Boolean mask"}`.
* Version policy (`schedule_metadata(T, P)`: the confirmed rule id, `confirmed:
  true`, `T`, `P`, definitions and the accepted empty-history/partition policies),
  the training timeline's plan fingerprint and derived V (run metadata only),
  execution, training and split configuration, output-range report, metrics
  history and token order.
* Inference (evaluate/extract) requires identical ordered feature identifiers,
  identical schema hash and identical preprocessing; matching S alone is not
  enough. A different date span or manifest hash is allowed and reported as the
  new fingerprint; versions are then re-planned under the confirmed rule
  (`V = max(0, D - P)` for that timeline). Loading requires the recorded version
  policy to be the confirmed rule with the network's `T` and `P`.
* Formats `checkpoint.v3` / `feature_export.v3`. Older files are rejected with an
  explanation instead of being reinterpreted, and retraining is required: `v1`
  files came from the superseded window loader (fixed `V = 1`, window stride),
  `v2` files were trained on versions from the unconfirmed candidate schedule
  (other origins, right-aligned context, dropped final intervals).
* Files contain plain Python containers and tensors only, are written atomically
  and are loaded with `torch.load(weights_only=True)`.

**Training and evaluation** (`training.py`)
* Training validity `valid = M_Y ∧ version eligible ∧ target slot in the training
  partition`; entries are selected before errors are computed;
  `loss = Σ(y_hat − y)²[valid] / count(valid)`. Selected predictions and targets
  are checked for finiteness.
* One logical update per epoch covers every training-eligible version: the
  global scorable count is computed first; with no scorable target the update
  returns before any `zero_grad`, backward or `optimizer.step()` (so no decoupled
  weight decay). Otherwise gradients are cleared once, each execution chunk of
  `execution.version_chunk_size` pairs backpropagates its squared-error sum
  divided by the **global** count, gradients are clipped once after
  accumulation (`grad_clip_norm`), and exactly one optimizer step is taken.
  Chunking therefore changes memory only
  (`test_chunked_and_unchunked_updates_agree_with_unequal_valid_counts`).
* Execution packs `(b, v)` pairs as `[1, n, S, T]`; pairs without scorable targets
  are not executed for training because they would contribute exactly zero.
* Seeding: `torch.manual_seed(seed)` immediately before model construction
  (feature subnet first, then predictor); `deterministic: true` enables
  `torch.use_deterministic_algorithms(True, warn_only=True)`. There is no
  shuffling. The seed is stored in checkpoints and exports.
* Every `eval_interval` epochs (and at the final epoch): train/validation
  aggregates, `checkpoint_last.pt`, and `checkpoint_best.pt` when the validation
  aggregate MSE improves. An epoch-0 evaluation records the initialisation
  baseline.
* Metrics: float64 per-signal squared/absolute error sums and observed counts,
  per prediction position too, accumulated across chunks; aggregates are total
  SSE ÷ total scored targets (never a mean of chunk means).

## 3. Integration repair: from windows to logical versions

The network branch originally fed one sliding history window per batch item
(origins `T, T+stride, …`, history `X[o-T:o]`, `V = 1` fixed, windows treated as
batch items). That interpretation of `V` was incorrect: `V` is the number of
logical observation versions generated from the timeline and the prediction
schedule. The integration replaced `windows.py` with the version planner and a
`[B, V]` data layer, made `V` a derived quantity with no configuration key or
stride, introduced execution chunking as a memory-only setting, rewrote training
as one logical update with global-count normalisation, moved run configurations,
checkpoints and exports to new formats (rejecting v1 clearly), and made extraction
write `[B, V, N, C]` features with version identities and slot mappings.

The exact scheduling rule could not be recovered from the repository, so the
integration first exposed the documented candidates as explicit configuration
without defaults (`confirmed: false`). The user then confirmed the rule on
2026-12-06 (`VERSIONS.md` §2): origins `P..D-1` one day apart (`V = max(0, D - P)`),
left-aligned rolling history, retained and padded final intervals, overlapping
targets never deduplicated. The planner now implements only that rule; the
candidate machinery, the acknowledgement flag and `inspect-versions
--compare-candidates` were removed, run configurations moved to `run_config.v3`
(no `versions` section), checkpoints/exports to v3, extraction manifests to
`extraction.v3`, and files from the candidate period (`v2`) are rejected.

## 4. Semantics of extracted features

The centred convolution and unrestricted attention operate over a version's
whole context, so an earlier token may depend on later measurements inside the
same version's visible context — but never on anything after that version's
cutoff (padded slots are masked). Because histories are left-aligned, slot `t` is
a position within the version's window, not a fixed calendar offset from the
cutoff. Extracted latent vectors are
therefore labelled **version-context features**: they are not information
available at each token's own timestamp, and they are not corrected clinical
values. Original measurements are never modified.

## 5. Known limitations

* Overlapping versions score a calendar day once per version that predicts it
  (by design: targets are never deduplicated), so aggregate counts exceed the
  number of distinct target days by up to a factor `P`.
* Raw-scale MSE is scale-dependent across signals with very different units;
  normalisation is deliberately deferred by the dataset contract.
* Attention runs over `N = T*S` tokens per version. When SDPA uses PyTorch's
  math backend (on CPU whenever `d_k != d_v`) memory grows with `N²`; with
  `d_k == d_v` the CPU flash kernel keeps it linear. See `CONFORMANCE.md` §4.
  The architecture is never altered to fit a resource budget.
* The CLI trains on one timeline (`B = 1`); `VersionBatch` and the model support
  `B > 1`, which the tests exercise.
