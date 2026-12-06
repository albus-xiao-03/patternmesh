"""Feature-only extraction from a feature export.

Only ``ACHGateFeature`` is constructed and called; the predictor is never built.
Outputs are written to a staging directory and atomically renamed:

* ``features.npy``      — ``[W, 1, N, C]`` (token layout, ``n = t*S + s``) or
                           ``[W, 1, S, T, C]`` (``--layout signal_time``)
* ``history_mask.npy``  — ``[W, 1, S, T]`` availability of each history cell
* ``token_mask.npy``    — ``[W, 1, N]`` availability in token order
* ``windows.csv``       — origin index/date and history date span per window
* ``signals.csv``       — ordered signal mapping (contract feature columns)
* ``tokens.csv``        — token index -> (history offset t, signal s, feature_id)
* ``extraction_manifest.json`` — provenance, compatibility, semantics, hashes

Features are window-context latent features: they are not information available
at each token's own timestamp and are not corrected clinical values. The
canonical measurements are never modified.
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
from torch.utils.data import DataLoader

from ._version import __version__
from .checkpoint import (
    TOKEN_ORDER,
    WINDOW_CONTEXT_NOTE,
    check_inference_compatibility,
    load_feature_export,
    utc_now,
)
from .dataset import FEATURE_COLUMNS, load_dataset, sha256_file
from .layout import tokens_to_signal_time
from .runconfig import resolve_device
from .windows import HistoryWindowDataset, extraction_origins, to_model_tensors

__all__ = ["EXTRACTION_FORMAT", "extract_features"]

EXTRACTION_FORMAT = "patternmash_network.extraction.v1"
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
    stride: int = 1,
    batch_size: int = 16,
    layout: str = "tokens",
    first_origin_date: dt.date | None = None,
    last_origin_date: dt.date | None = None,
    skip_empty_histories: bool = False,
    device: str = "cpu",
) -> dict[str, Any]:
    if layout not in ("tokens", "signal_time"):
        raise ValueError("layout must be 'tokens' ([W,1,N,C]) or 'signal_time' ([W,1,S,T,C])")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} already exists; extraction outputs are never overwritten")
    torch_device = resolve_device(device)
    module, info = load_feature_export(export_path, torch_device)
    dataset = load_dataset(dataset_path)
    compatibility = check_inference_compatibility(info, dataset)

    s, t, n, c = module.signal, module.d_model, module.n_tokens, module.latent_width
    dtype = module.conv.weight.dtype
    origins = extraction_origins(
        dataset.D,
        dataset.dates,
        history=t,
        stride=stride,
        first_origin_date=first_origin_date,
        last_origin_date=last_origin_date,
    )
    values, mask = to_model_tensors(dataset.observations, dataset.mask, dtype)
    empty = {o: not bool(mask[o - t : o].any()) for o in origins}
    if skip_empty_histories:
        origins = [o for o in origins if not empty[o]]
    if not origins:
        raise ValueError("no extraction windows match the requested origin range")
    n_windows = len(origins)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.parent / f".{output_dir.name}.staging-{uuid.uuid4().hex}"
    staging.mkdir()
    try:
        shape = (n_windows, 1, n, c) if layout == "tokens" else (n_windows, 1, s, t, c)
        features = np.lib.format.open_memmap(staging / "features.npy", mode="w+", dtype=_NUMPY_DTYPES[dtype], shape=shape)
        history_mask = np.lib.format.open_memmap(staging / "history_mask.npy", mode="w+", dtype=bool, shape=(n_windows, 1, s, t))
        token_mask = np.lib.format.open_memmap(staging / "token_mask.npy", mode="w+", dtype=bool, shape=(n_windows, 1, n))
        loader = DataLoader(HistoryWindowDataset(values, mask, origins, history=t), batch_size=batch_size, shuffle=False)
        cursor = 0
        with torch.no_grad():
            for batch in loader:
                x, x_mask = batch["x"].to(torch_device), batch["x_mask"].to(torch_device)
                z = module(x, x_mask)  # [B, 1, N, C]
                if not bool(torch.isfinite(z).all()):
                    raise FloatingPointError("feature extraction produced non-finite values")
                if layout == "signal_time":
                    z = tokens_to_signal_time(z, s, t)
                stop = cursor + x.shape[0]
                features[cursor:stop] = z.cpu().numpy()
                history_mask[cursor:stop] = x_mask.cpu().numpy()
                token_mask[cursor:stop] = module.token_mask(x_mask).cpu().numpy()
                cursor = stop
        for array in (features, history_mask, token_mask):
            array.flush()
        del features, history_mask, token_mask

        _write_csv(
            staging / "windows.csv",
            [
                "window_index",
                "origin_index",
                "origin_date",
                "history_first_date",
                "history_last_date",
                "observed_history_elements",
                "empty_history",
            ],
            [
                [
                    i,
                    o,
                    dataset.date_of(o).isoformat(),
                    dataset.dates[o - t].isoformat(),
                    dataset.dates[o - 1].isoformat(),
                    int(mask[o - t : o].sum()),
                    int(empty[o]),
                ]
                for i, o in enumerate(origins)
            ],
        )
        _write_csv(
            staging / "signals.csv",
            ["signal_index", *FEATURE_COLUMNS[1:]],
            [[rec.column_index, *[getattr(rec, col) for col in FEATURE_COLUMNS[1:]]] for rec in dataset.features],
        )
        _write_csv(
            staging / "tokens.csv",
            ["token_index", "history_offset_t", "days_before_origin", "signal_index", "feature_id"],
            [[ti * s + si, ti, t - ti, si, dataset.features[si].feature_id] for ti in range(t) for si in range(s)],
        )
        payload_files = ["features.npy", "history_mask.npy", "token_mask.npy", "windows.csv", "signals.csv", "tokens.csv"]
        manifest = {
            "format": EXTRACTION_FORMAT,
            "created_utc": utc_now(),
            "library_version": __version__,
            "semantics": WINDOW_CONTEXT_NOTE,
            "layout": layout,
            "features_shape": list(shape),
            "features_axes": ["window", "version", "token", "latent"]
            if layout == "tokens"
            else ["window", "version", "signal", "history_offset", "latent"],
            "features_dtype": str(np.dtype(_NUMPY_DTYPES[dtype])),
            "token_order": TOKEN_ORDER,
            "history_T": t,
            "signal_S": s,
            "tokens_N": n,
            "latent_C": c,
            "windows": n_windows,
            "window_selection": {
                "stride": stride,
                "first_origin_date": None if first_origin_date is None else first_origin_date.isoformat(),
                "last_origin_date": None if last_origin_date is None else last_origin_date.isoformat(),
                "skip_empty_histories": skip_empty_histories,
                "empty_history_windows_included": sum(empty[o] for o in origins),
                "origin_definition": "origin o = first day after the history window; history = days [o-T, o)",
            },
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
