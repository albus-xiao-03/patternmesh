#!/usr/bin/env python
"""PatternMash feature-activation hotspot map for one logical version.

Loads ONLY the Feature Reveal Subnet from a feature-only export (``feature.pt``),
retrieves the selected version's observation context from the authoritative
version planner, runs that single version, and writes::

    <output>/version_<index>/
        hotspot.png          signals x calendar days, L2 norm over latent channels
        raw_features.png     signal-timestamp tokens x latent channels (signed)
        features.npy         [T*S, C] native token order (n = t*S + s)
        hotspot_values.npy   [S, T]
        observation_mask.npy [S, T] (True = genuine observation visible to the version)
        metadata.json

Colours show learned feature activation - not medical severity and not validated
clinical significance. The maps are meant to guide human investigation only.

Usage::

    python hotspot.py --checkpoint outputs/experiments/NAME/feature.pt --dataset DATASET_DIR --version-index 500 \
        --output outputs/experiments/NAME/hotspots [--batch-index 0] [--vmin 0 --vmax 5] [--headless]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent  # repository root
for _path in (HERE, HERE / "network"):  # sibling scripts + the patternmash_network library
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np
import torch

from patternmash_network.checkpoint import (
    TOKEN_ORDER,
    VERSION_CONTEXT_NOTE,
    check_inference_compatibility,
    load_feature_export,
    utc_now,
)
from patternmash_network.dataset import PreparedDataset, load_dataset
from patternmash_network.runconfig import resolve_device
from patternmash_network.versions import (
    VersionedTimeline,
    VersionPlan,
    plan_versions,
    to_model_tensors,
)
from plot_training import BACKGROUND, MUTED, TEXT, finish, gui_available, pyplot

MASKED_GRAY = "#6e7681"
SUPPORTED_PREPROCESSING = ("raw",)
DISCLAIMER = (
    "Colour = learned feature activation of the self-supervised Feature Reveal Subnet. It is NOT medical severity and "
    "NOT validated clinical significance; use it to guide human investigation, not for diagnosis."
)


class HotspotError(RuntimeError):
    """User-facing failure."""


# --------------------------------------------------------------------------- feature extraction
def preprocessing_policy(info: dict[str, Any]) -> dict[str, Any]:
    policy = info.get("preprocessing_policy")
    if policy is None:  # export written by the library CLI: no transform recorded = raw
        if info.get("preprocessing", {}).get("network_transform") != "none":
            raise HotspotError("the checkpoint records an unknown preprocessing; refusing to guess")
        policy = {"policy": "raw", "description": "raw observations (library export, network_transform=none)"}
    if policy.get("policy") not in SUPPORTED_PREPROCESSING:
        raise HotspotError(f"preprocessing policy {policy.get('policy')!r} is not supported by this script")
    return policy


def apply_preprocessing(values: np.ndarray, policy: dict[str, Any]) -> np.ndarray:
    """Same numerical preprocessing as training (only 'raw' exists: identity, data untouched)."""
    if policy["policy"] == "raw":
        return values
    raise HotspotError(f"unsupported preprocessing {policy['policy']!r}")


def version_inputs(
    dataset: PreparedDataset, T: int, P: int, version_index: int, dtype: torch.dtype, policy: dict[str, Any]
) -> tuple[VersionPlan, torch.Tensor, torch.Tensor]:
    """Planner-derived ``x, x_mask: [1, 1, S, T]`` for one logical version (no other version is built)."""
    plan = plan_versions(dataset.dates, T=T, P=P)
    if not 0 <= version_index < plan.V:
        raise HotspotError(
            f"--version-index {version_index} is outside the logical version plan: V = max(0, D - P) = "
            f"max(0, {plan.D} - {P}) = {plan.V}, valid indices 0..{plan.V - 1}"
        )
    values, mask = to_model_tensors(apply_preprocessing(dataset.observations, policy), dataset.mask, dtype)
    timeline = VersionedTimeline(values, mask, plan, name=str(dataset.root))
    part = timeline.tensors([version_index], targets=False)  # [1, S, T]; future targets are never built
    if int(part["version_id"][0]) != version_index:
        raise AssertionError("planner returned a different version than requested")
    return plan, part["x"].unsqueeze(0), part["x_mask"].unsqueeze(0)  # [B=1, V=1, S, T]


def tokens_to_structured(tokens: torch.Tensor, S: int, T: int) -> torch.Tensor:
    """``[T*S, C]`` time-major tokens (n = t*S + s) -> ``[S, T, C]``."""
    if tokens.ndim != 2 or tokens.shape[0] != S * T:
        raise ValueError(f"expected [T*S={T * S}, C], got {tuple(tokens.shape)}")
    return tokens.reshape(T, S, tokens.shape[1]).permute(1, 0, 2)


def hotspot_values(structured: torch.Tensor) -> torch.Tensor:
    """Visualisation-only aggregation: L2 norm over latent channels, ``[S, T, C] -> [S, T]``."""
    return torch.linalg.vector_norm(structured, ord=2, dim=-1)


# --------------------------------------------------------------------------- figures
def _labels(dataset: PreparedDataset) -> list[str]:
    out = []
    for record in dataset.features:
        name = record.variable_name or record.feature_id
        label = f"{name} ({record.unit})" if record.unit else name
        out.append(label if len(label) <= 48 else label[:47] + "…")
    return out


def _wrap(text: str, width: int = 110) -> str:
    import textwrap

    return "\n".join(textwrap.wrap(text, width))


def _date_ticks(slot_dates: list[str | None], max_ticks: int = 16) -> tuple[list[int], list[str]]:
    real = [t for t, d in enumerate(slot_dates) if d is not None]
    if not real:
        return [], []
    step = max(1, int(np.ceil(len(real) / max_ticks)))
    picks = real[::step]
    if real[-1] not in picks:
        picks.append(real[-1])
    return picks, [slot_dates[t] for t in picks]


def plot_hotspot(values: np.ndarray, mask: np.ndarray, rows: np.ndarray, labels: list[str], slot_dates: list[str | None],
                 meta: dict[str, Any], scale: dict[str, Any], path: Path, show: bool):
    plt = pyplot(show)
    from matplotlib.patches import Patch
    from matplotlib.transforms import offset_copy

    k, T = len(rows), values.shape[1]
    cell = min(0.16, 36.0 / max(k, 1), 18.0 / T)
    width, height = T * cell + 6.5, max(k * cell, 1.5) + 3.4
    data = np.ma.masked_array(values[rows], mask=~mask[rows])
    cmap = plt.get_cmap("inferno").copy()
    cmap = cmap.with_extremes(bad=MASKED_GRAY)

    fig, ax = plt.subplots(figsize=(width, height), facecolor=BACKGROUND)
    ax.set_facecolor(BACKGROUND)
    mesh = ax.pcolormesh(np.arange(T + 1), np.arange(k + 1), data, cmap=cmap, vmin=scale["vmin"], vmax=scale["vmax"],
                         edgecolors=BACKGROUND, linewidth=max(0.3, cell * 72 * 0.08))
    ax.set_aspect("equal")
    ax.invert_yaxis()
    font = max(3.5, min(8.0, cell * 72 * 0.75))
    ax.set_yticks(np.arange(k) + 0.5, [labels[s] for s in rows], fontsize=font, color=TEXT)
    ticks, tick_labels = _date_ticks(slot_dates)
    ax.set_xticks(np.asarray(ticks) + 0.5, tick_labels, rotation=60, ha="right", fontsize=7, color=TEXT)
    ax.tick_params(colors=MUTED, length=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("calendar day (history window of this version, oldest → newest)", color=TEXT, fontsize=9)
    ax.set_ylabel("medical signal", color=TEXT, fontsize=9)

    bar = fig.colorbar(mesh, ax=ax, fraction=0.025, pad=0.02, shrink=min(1.0, max(0.4, 6 / max(height - 3.4, 1))))
    bar.set_label(f"learned feature activation\n(L2 norm over C={meta['C']} latent channels)", color=TEXT, fontsize=8)
    bar.ax.tick_params(colors=TEXT, labelsize=7)
    bar.outline.set_edgecolor(MUTED)
    below = offset_copy(ax.transAxes, fig=fig, y=-88, units="points")
    ax.legend(handles=[Patch(facecolor=MASKED_GRAY, edgecolor=MASKED_GRAY, label="no observation / outside history (masked)")],
              loc="upper left", bbox_to_anchor=(0, 0), bbox_transform=below, frameon=False, labelcolor=TEXT, fontsize=8)
    ax.annotate(f"Colour scale: {scale['label']}.\n" + _wrap(DISCLAIMER), xy=(0, 0), xycoords="axes fraction",
                xytext=(0, -112), textcoords="offset points", color=MUTED, fontsize=7, va="top", ha="left")
    fig.suptitle("PatternMash — learned feature activation hotspots", color=TEXT, fontsize=13, fontweight="bold", y=0.995)
    ax.set_title(_subtitle(meta, rows_shown=k), color=MUTED, fontsize=7.5, loc="left")
    return finish(plt, fig, path, show, dpi=meta.get("dpi", 220))


def plot_raw_features(tokens: np.ndarray, token_mask: np.ndarray, rows: np.ndarray, S: int, T: int,
                      labels: list[str], slot_dates: list[str | None], meta: dict[str, Any], path: Path, show: bool):
    plt = pyplot(show)
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Patch
    from matplotlib.transforms import offset_copy

    order = np.array([t * S + s for t in range(T) for s in rows], dtype=np.int64)  # keep native time-major order
    data = tokens[order]
    valid = token_mask[order]
    shown = data[valid]
    C = data.shape[1]
    signed = shown.size > 0 and float(shown.min()) < 0
    if signed:
        bound = float(np.abs(shown).max()) or 1.0
        cmap, norm, kind = plt.get_cmap("RdBu_r").copy(), TwoSlopeNorm(vmin=-bound, vcenter=0.0, vmax=bound), "diverging"
    else:
        top = float(shown.max()) if shown.size else 1.0
        cmap, norm, kind = plt.get_cmap("inferno").copy(), plt.Normalize(0.0, top or 1.0), "sequential"
    cmap = cmap.with_extremes(bad=MASKED_GRAY)
    masked = np.ma.masked_array(data, mask=np.repeat(~valid[:, None], C, axis=1))

    height = min(30.0, max(6.0, len(order) * 0.012 + 3))
    fig, ax = plt.subplots(figsize=(max(7.0, C * 0.35 + 5), height), facecolor=BACKGROUND)
    ax.set_facecolor(BACKGROUND)
    image = ax.imshow(masked, aspect="auto", interpolation="nearest", cmap=cmap, norm=norm)
    k = len(rows)
    ticks, tick_labels = _date_ticks(slot_dates, max_ticks=24)
    ax.set_yticks([t * k for t in ticks], [f"{d} (slot {t})" for t, d in zip(ticks, tick_labels, strict=True)],
                  fontsize=6.5, color=TEXT)
    ax.set_xticks(range(C), [str(c) for c in range(C)], fontsize=6.5, color=TEXT)
    ax.tick_params(colors=MUTED, length=2)
    ax.set_xlabel("latent feature channel c (C = h·d_v)", color=TEXT, fontsize=9)
    ax.set_ylabel(f"signal–timestamp tokens (time-major, {k} signal(s) per day)", color=TEXT, fontsize=9)
    bar = fig.colorbar(image, ax=ax, fraction=0.05, pad=0.02)
    bar.set_label(f"feature activation (signed, {kind} scale)", color=TEXT, fontsize=8)
    bar.ax.tick_params(colors=TEXT, labelsize=7)
    for t in range(1, T):
        ax.axhline(t * k - 0.5, color=BACKGROUND, lw=0.4)
    below = offset_copy(ax.transAxes, fig=fig, y=-34, units="points")
    ax.legend(handles=[Patch(facecolor=MASKED_GRAY, label="masked token (no observation); white = genuine zero activation"
                             if kind == "diverging" else "masked token (no observation); black = genuine zero activation")],
              loc="upper left", bbox_to_anchor=(0, 0), bbox_transform=below, frameon=False, labelcolor=TEXT, fontsize=8)
    ax.annotate(_wrap(DISCLAIMER, 90), xy=(0, 0), xycoords="axes fraction", xytext=(0, -58), textcoords="offset points",
                color=MUTED, fontsize=6.5, va="top", ha="left")
    fig.suptitle("PatternMash — raw Feature Reveal output", color=TEXT, fontsize=12, fontweight="bold")
    ax.set_title(_subtitle(meta, rows_shown=k), color=MUTED, fontsize=7, loc="left")
    return finish(plt, fig, path, show, dpi=meta.get("dpi", 220))


def _subtitle(meta: dict[str, Any], rows_shown: int) -> str:
    h = meta["history"]
    ck = meta["checkpoint"]
    return (
        f"logical version {meta['version_index']} of V={meta['V']}  ·  batch {meta['batch_index']}  ·  prediction origin "
        f"{meta['prediction_origin']['date']}\n"
        f"history {h['first_date']} → {h['last_date']} ({h['days']} day(s), T={meta['T']})  ·  horizon "
        f"{meta['prediction_horizon']['first_date']} → {meta['prediction_horizon']['last_date']} (P={meta['P']})\n"
        f"checkpoint {ck['name']} sha256 {ck['sha256'][:12]}… (epoch {ck['epoch']}, step {ck['step']})  ·  preprocessing "
        f"{meta['preprocessing']['policy']}  ·  {rows_shown}/{meta['S']} signals shown ({meta['rows']})"
    )


# --------------------------------------------------------------------------- run
def generate(
    *,
    checkpoint: Path,
    dataset_paths: list[Path],
    version_index: int,
    output: Path,
    batch_index: int = 0,
    vmin: float | None = None,
    vmax: float | None = None,
    rows: str = "observed",
    device: str = "cpu",
    overwrite: bool = False,
    show: bool | None = None,
    dpi: int = 220,
) -> dict[str, Any]:
    if not 0 <= batch_index < len(dataset_paths):
        raise HotspotError(f"--batch-index {batch_index} is outside 0..{len(dataset_paths) - 1} (one per --dataset)")
    if (vmin is None) != (vmax is None) or (vmin is not None and vmin >= vmax):
        raise HotspotError("pass both --vmin and --vmax with vmin < vmax for a fixed colour scale")
    show = gui_available() if show is None else (show and gui_available())
    name = f"version_{version_index}" if batch_index == 0 else f"batch_{batch_index}_version_{version_index}"
    target = output / name
    if target.exists():
        if not overwrite:
            raise HotspotError(f"{target} already exists; pass --overwrite to replace it")
        shutil.rmtree(target)

    try:
        torch_device = resolve_device(device)
    except RuntimeError as exc:
        raise HotspotError(f"{exc}; the device is not switched automatically") from None
    if torch_device.type == "cuda" and torch_device.index is not None and torch_device.index >= torch.cuda.device_count():
        raise HotspotError(f"{device!r} requested but only {torch.cuda.device_count()} CUDA device(s) are visible")
    try:
        feature_network, info = load_feature_export(checkpoint, torch_device)  # ACHGateFeature only
    except ValueError as exc:
        raise HotspotError(f"{exc}. Pass the feature-only checkpoint (feature.pt) written by train.py") from None
    policy = preprocessing_policy(info)
    dataset = load_dataset(dataset_paths[batch_index])
    compatibility = check_inference_compatibility(info, dataset)  # ordered signal ids + schema + preprocessing
    S, T, C = feature_network.signal, feature_network.d_model, feature_network.latent_width
    P = int(info["version_policy"]["P"])
    dtype = feature_network.conv.weight.dtype
    plan, x, x_mask = version_inputs(dataset, T, P, version_index, dtype, policy)

    feature_network.eval()
    with torch.inference_mode():
        features = feature_network(x.to(torch_device), x_mask.to(torch_device))  # [B=1, V=1, T*S, C]
    if tuple(features.shape) != (1, 1, T * S, C):
        raise AssertionError(f"unexpected feature shape {tuple(features.shape)}")
    tokens = features[0, 0].float().cpu()  # [T*S, C]
    structured = tokens_to_structured(tokens, S, T)  # [S, T, C]
    hotspot = hotspot_values(structured).numpy()  # [S, T]
    obs_mask = x_mask[0, 0].cpu().numpy()  # [S, T]
    token_mask = feature_network.token_mask(x_mask)[0, 0].cpu().numpy()  # [T*S]

    origin = int(plan.prediction_origin[version_index])
    slot_rows = plan.input_rows[version_index]
    slot_dates = [plan.calendar_date(int(r)).isoformat() if r >= 0 else None for r in slot_rows]
    history_days = [d for d in slot_dates if d is not None]
    labels = _labels(dataset)
    observed_rows = np.nonzero(obs_mask.any(axis=1))[0]
    display_rows = np.arange(S) if rows == "all" or observed_rows.size == 0 else observed_rows
    rows_note = "all" if len(display_rows) == S else "signals with ≥1 observation in this window"

    valid_values = hotspot[obs_mask]
    if vmin is not None:
        scale = {"mode": "fixed", "vmin": float(vmin), "vmax": float(vmax), "label": "fixed colour scale (comparable across maps)"}
    else:
        lo = float(valid_values.min()) if valid_values.size else 0.0
        hi = float(valid_values.max()) if valid_values.size else 1.0
        if hi <= lo:
            hi = lo + 1.0
        scale = {"mode": "local", "vmin": lo, "vmax": hi,
                 "label": "LOCAL scale: this map only, masked cells excluded (not comparable across maps)"}

    meta: dict[str, Any] = {
        "format": "patternmash.hotspot.v1",
        "project": "PatternMash",
        "created_utc": utc_now(),
        "version_index": version_index,
        "batch_index": batch_index,
        "V": plan.V,
        "S": S,
        "T": T,
        "P": P,
        "C": C,
        "N": T * S,
        "prediction_origin": {"day_index": origin, "date": dataset.date_of(origin).isoformat()},
        "history": {
            "first_date": history_days[0] if history_days else None,
            "last_date": history_days[-1] if history_days else None,
            "days": len(history_days),
            "day_index_range": [max(0, origin - T), origin - 1],
        },
        "prediction_horizon": {
            "first_date": dataset.date_of(origin).isoformat(),
            "last_date": dataset.date_of(origin + P - 1).isoformat(),
            "day_index_range": [origin, origin + P - 1],
            "note": "targets are not loaded or used for feature extraction",
        },
        "checkpoint": {
            "path": info["export_path"],
            "name": Path(info["export_path"]).name,
            "sha256": info["export_sha256"],
            "epoch": info.get("training_epoch", (info.get("source_checkpoint") or {}).get("epoch")),
            "step": info.get("optimizer_step", (info.get("source_checkpoint") or {}).get("global_step")),
            "source_checkpoint": info.get("source_checkpoint"),
        },
        "preprocessing": policy,
        "library_preprocessing": info["preprocessing"],
        "compatibility": compatibility,
        "dataset": dataset.identity(),
        "version_policy": info["version_policy"],
        "colour_scale": scale,
        "rows": rows_note,
        "displayed_signal_indices": display_rows.tolist(),
        "signals": [
            {"index": r.column_index, "feature_id": r.feature_id, "variable_name": r.variable_name, "unit": r.unit,
             "group_id": r.group_id, "observed_in_window": bool(obs_mask[r.column_index].any())}
            for r in dataset.features
        ],
        "timestamps": [
            {"slot": t, "day_index": int(slot_rows[t]) if slot_rows[t] >= 0 else None, "date": slot_dates[t],
             "visible": bool(plan.input_visible[version_index, t])}
            for t in range(T)
        ],
        "arrays": {
            "features.npy": "[T*S, C] native Feature Reveal output for this (batch, version); token n = t*S + s",
            "hotspot_values.npy": "[S, T] L2 norm over C of features.reshape(T, S, C).permute(1, 0, 2)",
            "observation_mask.npy": "[S, T] True = genuine observation visible to this version",
        },
        "token_order": TOKEN_ORDER,
        "aggregation": "visualisation only: torch.linalg.vector_norm(structured, ord=2, dim=-1)",
        "semantics": VERSION_CONTEXT_NOTE,
        "disclaimer": DISCLAIMER,
        "dpi": dpi,
    }

    target.mkdir(parents=True)
    np.save(target / "features.npy", tokens.numpy(), allow_pickle=False)
    np.save(target / "hotspot_values.npy", hotspot, allow_pickle=False)
    np.save(target / "observation_mask.npy", obs_mask, allow_pickle=False)
    (target / "metadata.json").write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")
    # Save both figures first; open windows (blocking) only afterwards.
    plot_hotspot(hotspot, obs_mask, display_rows, labels, slot_dates, meta, scale, target / "hotspot.png", show=False)
    plot_raw_features(tokens.numpy(), token_mask, display_rows, S, T, labels, slot_dates, meta,
                      target / "raw_features.png", show=False)
    if show:
        plt = pyplot(True)
        for png in ("hotspot.png", "raw_features.png"):
            fig = plt.figure(facecolor=BACKGROUND)
            fig.figimage(plt.imread(target / png), resize=True)
            fig.canvas.manager.set_window_title(f"PatternMash {name} {png}")
        plt.show()
    return {"output": str(target), "metadata": meta}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Feature activation hotspot map for one logical version")
    p.add_argument("--checkpoint", type=Path, required=True, help="feature-only checkpoint (feature.pt)")
    p.add_argument("--dataset", type=Path, nargs="+", required=True, help="prepared dataset dir(s), one per sequence")
    p.add_argument("--version-index", type=int, required=True, help="zero-based logical version index (0..V-1)")
    p.add_argument("--batch-index", type=int, default=0, help="which --dataset sequence to use (default 0)")
    p.add_argument("--output", type=Path, required=True, help="directory receiving version_<index>/")
    p.add_argument("--vmin", type=float, help="fixed colour limit (use with --vmax to compare versions)")
    p.add_argument("--vmax", type=float)
    p.add_argument("--rows", choices=("observed", "all"), default="observed",
                   help="signals to draw: those observed in the window (default) or all S")
    p.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    p.add_argument("--dpi", type=int, default=220)
    p.add_argument("--overwrite", action="store_true", help="replace an existing version_<index> directory")
    p.add_argument("--headless", action="store_true", help="save figures without opening windows")
    args = p.parse_args(argv)
    try:
        result = generate(
            checkpoint=args.checkpoint, dataset_paths=args.dataset, version_index=args.version_index,
            output=args.output, batch_index=args.batch_index, vmin=args.vmin, vmax=args.vmax, rows=args.rows,
            device=args.device, overwrite=args.overwrite, show=False if args.headless else None, dpi=args.dpi,
        )
    except (HotspotError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    meta = result["metadata"]
    print(f"version {meta['version_index']} of V={meta['V']} | origin day index {meta['prediction_origin']['day_index']} | "
          f"{len(meta['displayed_signal_indices'])}/{meta['S']} signals shown | saved {result['output']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
