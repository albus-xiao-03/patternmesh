"""Training checkpoints, feature-only exports and inference compatibility.

Checkpoints hold both subnet states, optimizer/run state, the serialised
architecture (activation names/arguments included), the ordered feature schema,
the preprocessing mode, the dataset-manifest identity, the version-generation
policy and the execution/training configuration. Feature-only exports hold the
feature state plus enough configuration to build ``ACHGateFeature`` alone and to
re-derive version plans; loading one never constructs the predictor.

Older formats are rejected with an explanation instead of being silently
reinterpreted: v1 files came from the superseded loader that fed one sliding
window per batch item with a fixed ``V = 1`` axis, and v2 files were trained on
versions built by an unconfirmed candidate schedule. Their weights are
architecture-compatible but were fitted to a different input construction.
Loading also requires the recorded version policy to be the confirmed rule.

All files are written atomically and loaded with ``torch.load(weights_only=True)``.
"""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
from typing import Any

import torch

from ._version import __version__
from .config import FeatureConfig, NetworkConfig
from .dataset import PreparedDataset, sha256_file
from .feature import ACHGateFeature
from .model import PatternMashNetwork
from .versions import check_schedule_metadata

__all__ = [
    "CHECKPOINT_FORMAT",
    "FEATURE_EXPORT_FORMAT",
    "LEGACY_FORMATS",
    "TOKEN_ORDER",
    "VERSION_CONTEXT_NOTE",
    "atomic_torch_save",
    "check_inference_compatibility",
    "export_feature",
    "load_checkpoint",
    "load_feature_export",
    "model_from_checkpoint",
    "preprocessing_mode",
]

CHECKPOINT_FORMAT = "patternmash_network.checkpoint.v3"
FEATURE_EXPORT_FORMAT = "patternmash_network.feature_export.v3"
_V1_REASON = "by the earlier loader that fed one sliding history window per batch item with a fixed V=1 axis"
_V2_REASON = (
    "from versions built by an unconfirmed candidate schedule (before the scheduling rule was confirmed: other "
    "prediction origins, a right-aligned context and dropped final intervals)"
)
LEGACY_FORMATS = {
    "patternmash_network.checkpoint.v1": ("checkpoint", _V1_REASON),
    "patternmash_network.feature_export.v1": ("feature export", _V1_REASON),
    "patternmash_network.checkpoint.v2": ("checkpoint", _V2_REASON),
    "patternmash_network.feature_export.v2": ("feature export", _V2_REASON),
}
TOKEN_ORDER = "time-major tokens: n = t*S + s (signal index varies fastest); inverse view Z.reshape(B,V,T,S,C).permute(0,1,3,2,4)"
VERSION_CONTEXT_NOTE = (
    "Version-context features: each version's latent vectors are computed only from the observations of its own "
    "history window - the at most T calendar days before its prediction origin, placed chronologically from slot 0 "
    "(remaining slots are zero and masked). Measurements dated at or after the origin never enter, even when the "
    "source holds them. Within a version the centred temporal convolution and unrestricted attention mix all visible "
    "positions, so a token's latent vector may depend on observations dated after that token's own day (but before "
    "the version's prediction origin). Slot t is a position within the version's window, not a fixed calendar "
    "offset: early versions (shorter history) start at slot 0 like later ones. They are not information available "
    "at each token's own timestamp, and they are latent features - not corrected clinical values. Original "
    "measurements are never modified."
)
_DTYPES = {"float32": torch.float32, "float64": torch.float64}


def preprocessing_mode(dataset: PreparedDataset) -> dict[str, str]:
    """Preprocessing identity that must match between training and inference."""
    return {
        "format": "patternmash_network.preprocessing.v1",
        "dataset_normalization": str(dataset.manifest["normalization"]),
        "network_transform": "none",
        "missing_values": "zero-filled storage + Boolean mask; inputs cleared with where(mask, x, 0)",
    }


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()


def atomic_torch_save(payload: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def _load(path: str | Path, expected_format: str, required: tuple[str, ...]) -> dict[str, Any]:
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    found_format = payload.get("format") if isinstance(payload, dict) else None
    if found_format in LEGACY_FORMATS:
        kind, reason = LEGACY_FORMATS[found_format]
        stride = (payload.get("window_spec") or {}).get("stride")
        raise ValueError(
            f"{path} is a {kind} in the superseded format {found_format!r}: it was produced {reason}"
            + (f" (stride={stride})" if stride is not None else "")
            + ". Its weights are architecture-compatible but were fitted to a different input construction, so they "
            "are not reinterpreted and no equivalence of predictions is claimed. Retrain with the confirmed version "
            f"rule to obtain a {expected_format!r} file."
        )
    if not isinstance(payload, dict) or payload.get("format") != expected_format:
        found = payload.get("format") if isinstance(payload, dict) else type(payload).__name__
        raise ValueError(f"{path} is not a {expected_format} file (found {found!r})")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"{path} lacks required field(s) {missing}")
    return payload


_CHECKPOINT_KEYS = (
    "network_config",
    "feature_state_dict",
    "prediction_state_dict",
    "optimizer",
    "run_state",
    "run_config",
    "dataset_identity",
    "feature_schema",
    "preprocessing",
    "model_dtype",
    "version_policy",
    "execution",
    "training",
    "splits",
)
_EXPORT_KEYS = (
    "network_config",
    "feature_config",
    "feature_state_dict",
    "feature_schema",
    "preprocessing",
    "model_dtype",
    "history_T",
    "version_policy",
)


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    payload = _load(path, CHECKPOINT_FORMAT, _CHECKPOINT_KEYS)
    net = NetworkConfig.from_dict(payload["network_config"])
    check_schedule_metadata(payload["version_policy"], T=net.d_model, P=net.prediction.d_p, source=str(path))
    return payload


def model_from_checkpoint(payload: dict[str, Any], device: torch.device | str = "cpu") -> PatternMashNetwork:
    net = NetworkConfig.from_dict(payload["network_config"])
    model = PatternMashNetwork(net)
    model.feature.load_state_dict(payload["feature_state_dict"], strict=True)
    model.prediction.load_state_dict(payload["prediction_state_dict"], strict=True)
    return model.to(device=torch.device(device), dtype=_DTYPES[payload["model_dtype"]])


def export_feature(checkpoint_path: str | Path, output_path: str | Path) -> dict[str, Any]:
    """Write a feature-only export derived from a training checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"{output_path} already exists; exports are never overwritten")
    ckpt = load_checkpoint(checkpoint_path)
    net = NetworkConfig.from_dict(ckpt["network_config"])
    payload = {
        "format": FEATURE_EXPORT_FORMAT,
        "library_version": __version__,
        "torch_version": str(torch.__version__),
        "created_utc": utc_now(),
        # Shared configuration is retained (harmless); only ACHGateFeature is built from it.
        "network_config": net.to_dict(),
        "feature_config": net.feature.to_dict(),
        "feature_state_dict": ckpt["feature_state_dict"],
        "feature_schema": ckpt["feature_schema"],
        "preprocessing": ckpt["preprocessing"],
        "model_dtype": ckpt["model_dtype"],
        "history_T": net.d_model,
        "signal_S": net.signal,
        "tokens_N": net.N,
        "latent_C": net.C,
        "prediction_P": net.prediction.d_p,
        "token_order": TOKEN_ORDER,
        "semantics": VERSION_CONTEXT_NOTE,
        "version_policy": ckpt["version_policy"],
        "training_version_plan": ckpt.get("version_plan_run_metadata"),
        "seed": ckpt["run_state"].get("seed"),
        "source_checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
            "epoch": ckpt["run_state"].get("epoch"),
            "global_step": ckpt["run_state"].get("global_step"),
        },
        "training_dataset_identity": ckpt["dataset_identity"],
    }
    atomic_torch_save(payload, output_path)
    return {key: value for key, value in payload.items() if key != "feature_state_dict"}


def load_feature_export(
    path: str | Path, device: torch.device | str = "cpu"
) -> tuple[ACHGateFeature, dict[str, Any]]:
    """Instantiate ``ACHGateFeature`` from an export without constructing a predictor."""
    payload = _load(path, FEATURE_EXPORT_FORMAT, _EXPORT_KEYS)
    feature = FeatureConfig.from_dict(payload["feature_config"])
    net = NetworkConfig.from_dict(payload["network_config"])
    if net.feature != feature:
        raise ValueError(f"{path}: feature_config disagrees with network_config.feature")
    if net.d_model != payload["history_T"]:
        raise ValueError(f"{path}: history_T disagrees with network_config.d_model")
    check_schedule_metadata(payload["version_policy"], T=net.d_model, P=net.prediction.d_p, source=str(path))
    module = ACHGateFeature(feature, net)
    module.load_state_dict(payload["feature_state_dict"], strict=True)
    module = module.to(device=torch.device(device), dtype=_DTYPES[payload["model_dtype"]])
    module.eval()
    info = {key: value for key, value in payload.items() if key != "feature_state_dict"}
    info["export_path"] = str(Path(path).resolve())
    info["export_sha256"] = sha256_file(path)
    return module, info


def check_inference_compatibility(saved: dict[str, Any], dataset: PreparedDataset) -> dict[str, Any]:
    """Require identical ordered feature schema and preprocessing; allow new dates/values.

    Matching S alone is insufficient. A different date span or data fingerprint
    does not prohibit inference; the new fingerprint is reported.
    """
    schema = saved["feature_schema"]
    saved_ids = list(schema["feature_ids"])
    new_ids = list(dataset.feature_ids)
    if saved_ids != new_ids:
        if len(saved_ids) != len(new_ids):
            detail = f"S differs ({len(saved_ids)} saved vs {len(new_ids)} in dataset)"
        else:
            diffs = [(i, a, b) for i, (a, b) in enumerate(zip(saved_ids, new_ids, strict=True)) if a != b]
            detail = f"{len(diffs)} position(s) differ, first: column {diffs[0][0]} saved {diffs[0][1]!r} vs {diffs[0][2]!r}"
        raise ValueError(f"feature identifiers/order are incompatible with the saved model: {detail}")
    if schema["sha256"] != dataset.feature_schema_sha256:
        diffs = []
        for saved_col, new_col in zip(schema["columns"], dataset.feature_schema()["columns"], strict=True):
            for key in saved_col:
                if saved_col[key] != new_col.get(key):
                    diffs.append(f"{saved_col['feature_id']}.{key}: {saved_col[key]!r} -> {new_col.get(key)!r}")
        raise ValueError(
            "feature schema differs from the saved model (same identifiers, different contract metadata): "
            + "; ".join(diffs[:5])
            + (" ..." if len(diffs) > 5 else "")
        )
    expected = preprocessing_mode(dataset)
    if saved["preprocessing"] != expected:
        raise ValueError(f"preprocessing mode mismatch: saved {saved['preprocessing']} vs dataset {expected}")
    training_identity = saved.get("training_dataset_identity") or saved.get("dataset_identity") or {}
    return {
        "feature_schema_sha256": dataset.feature_schema_sha256,
        "feature_ids_match": True,
        "preprocessing_match": True,
        "dataset_fingerprint": dataset.identity(),
        "training_manifest_sha256": training_identity.get("manifest_sha256"),
        "same_dataset_generation_as_training": training_identity.get("manifest_sha256") == dataset.manifest_sha256,
    }
