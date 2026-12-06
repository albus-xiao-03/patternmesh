"""Feature-only extraction over the logical version plan.

Only ``ACHGateFeature`` is constructed and called; the predictor is never built.
The version plan is re-derived on the given dataset with the confirmed rule
(which the export must record, with the same T and P), so new dates or values
are allowed while the feature schema stays compatible. Outputs (``B = 1``
timeline) are staged and atomically renamed:

* ``features.npy``          ``[1, V, N, C]`` tokens (``n = t*S + s``) or ``[1, V, S, T, C]``
* ``input_mask.npy``        ``[1, V, S, T]`` M_X of each version (visible and observed)
* ``token_mask.npy``        ``[1, V, N]``    M_X in token order
* ``version_id.npy``        ``[1, V]``       stable plan IDs (never renumbered by filters)
* ``prediction_origin.npy`` ``[1, V]``       row of each version's first predicted day
* ``input_rows.npy``        ``[1, V, T]``    canonical row of every input slot (history left-aligned; -1 = padding)
* ``input_visible.npy``     ``[1, V, T]``    slot visible at the version's cutoff
* ``versions.csv``          per-version origin/cutoff dates, context/target date ranges, counts
* ``signals.csv``           ordered signal mapping (contract feature columns)
* ``tokens.csv``            token index -> (slot t, signal s, feature_id)
* ``extraction_manifest.json`` policy, plan fingerprint, compatibility, semantics, hashes

These are version-context latent features (see ``VERSION_CONTEXT_NOTE``): they
are conditioned on the observations visible at each version's cutoff and are
not corrected clinical values. The canonical measurements are never modified.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ._version import __version__
from .checkpoint import (
    TOKEN_ORDER,
    VERSION_CONTEXT_NOTE,
    check_inference_compatibility,
    load_feature_export,
    utc_now,
)
from .dataset import FEATURE_COLUMNS, load_dataset, sha256_file
from .layout import tokens_to_signal_time
from .runconfig import resolve_device
from .versions import (
    VersionBatch,
    VersionedTimeline,
    plan_versions,
    schedule_metadata,
    to_model_tensors,
    version_rows,
)

__all__ = ["EXTRACTION_FORMAT", "extract_features"]

EXTRACTION_FORMAT = "patternmash_network.extraction.v3"
_NUMPY_DTYPES = {torch.float32: np.float32, torch.float64: np.float64}


def _write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    path.write_bytes(buffer.getvalue().encode("utf-8"))


def extract_features(
    *,
    export_path: str | Path,
    dataset_path: str | Path,
    output_dir: str | Path,
    version_chunk_size: int | None = None,
    layout: str = "tokens",
    first_origin_date: dt.date | None = None,
    last_origin_date: dt.date | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    if layout not in ("tokens", "signal_time"):
        raise ValueError("layout must be 'tokens' ([B,V,N,C]) or 'signal_time' ([B,V,S,T,C])")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} already exists; extraction outputs are never overwritten")
    torch_device = resolve_device(device)
    module, info = load_feature_export(export_path, torch_device)
    dataset = load_dataset(dataset_path)
    compatibility = check_inference_compatibility(info, dataset)

    s, t, n, c = module.signal, module.d_model, module.n_tokens, module.latent_width
    dtype = module.conv.weight.dtype
    prediction_p = int(info["version_policy"]["P"])  # load_feature_export verified the confirmed rule, T and P
    version_policy = schedule_metadata(t, prediction_p)
    plan = plan_versions(dataset.dates, T=t, P=prediction_p)
    if plan.V == 0:
        raise ValueError(
            f"the timeline has D={plan.D} day(s) and P={plan.P}: the confirmed rule generates V = max(0, D - P) = 0 "
            "versions, so there is nothing to extract"
        )
    values, mask = to_model_tensors(dataset.observations, dataset.mask, dtype)
    timeline = VersionedTimeline(values, mask, plan, name=str(dataset.root))
    batch = VersionBatch([timeline])

    selected = np.arange(plan.V)
    origin_dates = np.array([plan.origin_date(v) for v in range(plan.V)])
    if first_origin_date is not None:
        selected = selected[origin_dates[selected] >= first_origin_date]
    if last_origin_date is not None:
        selected = selected[origin_dates[selected] <= last_origin_date]
    if selected.size == 0:
        raise ValueError("no versions match the requested prediction-origin range")
    n_sel = int(selected.size)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.parent / f".{output_dir.name}.staging-{uuid.uuid4().hex}"
    staging.mkdir()
    try:
        shape = (1, n_sel, n, c) if layout == "tokens" else (1, n_sel, s, t, c)
        features = np.lib.format.open_memmap(staging / "features.npy", mode="w+", dtype=_NUMPY_DTYPES[dtype], shape=shape)
        input_mask = np.lib.format.open_memmap(staging / "input_mask.npy", mode="w+", dtype=bool, shape=(1, n_sel, s, t))
        token_mask = np.lib.format.open_memmap(staging / "token_mask.npy", mode="w+", dtype=bool, shape=(1, n_sel, n))
        step = n_sel if version_chunk_size is None else max(1, int(version_chunk_size))
        with torch.no_grad():
            for start in range(0, n_sel, step):
                stop = min(start + step, n_sel)
                pairs = np.stack([np.zeros(stop - start, dtype=np.int64), selected[start:stop]], axis=1)
                part = batch.gather_pairs(pairs, targets=False)
                x, x_mask = part["x"].to(torch_device), part["x_mask"].to(torch_device)
                z = module(x, x_mask)  # [1, chunk, N, C]
                if not bool(torch.isfinite(z).all()):
                    raise FloatingPointError("feature extraction produced non-finite values")
                if layout == "signal_time":
                    z = tokens_to_signal_time(z, s, t)
                features[:, start:stop] = z.cpu().numpy()
                input_mask[:, start:stop] = x_mask.cpu().numpy()
                token_mask[:, start:stop] = module.token_mask(x_mask).cpu().numpy()
        for array in (features, input_mask, token_mask):
            array.flush()
        del features, input_mask, token_mask
        np.save(staging / "version_id.npy", selected[None, :].astype(np.int64), allow_pickle=False)
        np.save(staging / "prediction_origin.npy", plan.prediction_origin[selected][None, :], allow_pickle=False)
        np.save(staging / "input_rows.npy", plan.input_rows[selected][None, :, :], allow_pickle=False)
        np.save(staging / "input_visible.npy", plan.input_visible[selected][None, :, :], allow_pickle=False)

        rows = version_rows(plan, timeline.stats)
        table = [rows[int(v)] for v in selected]
        _write_csv(staging / "versions.csv", ["output_position", *table[0].keys()],
                   [[i, *record.values()] for i, record in enumerate(table)])
        _write_csv(
            staging / "signals.csv",
            ["signal_index", *FEATURE_COLUMNS[1:]],
            [[rec.column_index, *[getattr(rec, col) for col in FEATURE_COLUMNS[1:]]] for rec in dataset.features],
        )
        _write_csv(
            staging / "tokens.csv",
            ["token_index", "slot_t", "signal_index", "feature_id"],
            [[ti * s + si, ti, si, dataset.features[si].feature_id] for ti in range(t) for si in range(s)],
        )
        payload_files = [
            "features.npy", "input_mask.npy", "token_mask.npy", "version_id.npy", "prediction_origin.npy",
            "input_rows.npy", "input_visible.npy", "versions.csv", "signals.csv", "tokens.csv",
        ]
        empty = int(timeline.stats.empty_history[selected].sum())
        manifest = {
            "format": EXTRACTION_FORMAT,
            "created_utc": utc_now(),
            "library_version": __version__,
            "semantics": VERSION_CONTEXT_NOTE,
            "layout": layout,
            "features_shape": list(shape),
            "features_axes": ["batch", "version", "token", "latent"]
            if layout == "tokens"
            else ["batch", "version", "signal", "slot", "latent"],
            "features_dtype": str(np.dtype(_NUMPY_DTYPES[dtype])),
            "token_order": TOKEN_ORDER,
            "T_context_slots": t,
            "S_signals": s,
            "N_tokens": n,
            "C_latent": c,
            "version_policy": version_policy,
            "version_plan": {
                "V_derived": plan.V,
                "versions_extracted": n_sel,
                "empty_history_versions_extracted": empty,
                "plan_fingerprint": plan.fingerprint(),
                "selection": {
                    "first_origin_date": None if first_origin_date is None else first_origin_date.isoformat(),
                    "last_origin_date": None if last_origin_date is None else last_origin_date.isoformat(),
                    "note": "filters select whole versions; version IDs are never renumbered",
                },
            },
            "version_chunk_size": version_chunk_size,
            "export": {
                "path": info["export_path"],
                "sha256": info["export_sha256"],
                "source_checkpoint": info.get("source_checkpoint"),
                "seed": info.get("seed"),
            },
            "training_dataset_identity": info.get("training_dataset_identity"),
            "dataset_identity": dataset.identity(),
            "compatibility": compatibility,
            "preprocessing": info["preprocessing"],
            "model_dtype": info["model_dtype"],
            "sha256": {name: sha256_file(staging / name) for name in payload_files},
        }
        (staging / "extraction_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if output_dir.exists():
            raise FileExistsError(f"{output_dir} appeared during extraction; refusing to replace it")
        os.rename(staging, output_dir)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return manifest
