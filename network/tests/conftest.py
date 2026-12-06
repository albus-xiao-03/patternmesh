from __future__ import annotations

import datetime as dt
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

TESTS_DIR = Path(__file__).resolve().parent
NETWORK_DIR = TESTS_DIR.parent
sys.path.insert(0, str(NETWORK_DIR))
sys.path.insert(0, str(TESTS_DIR))

from patternmash_network.config import FeatureConfig, NetworkConfig, PredictionConfig  # noqa: E402
from patternmash_network.dataset import PAYLOAD_FILES, sha256_file  # noqa: E402
from patternmash_network.runconfig import run_config_from_dict  # noqa: E402
from patternmash_network.synthetic import (  # noqa: E402
    SyntheticSpec,
    synthetic_payload,
    write_generation,
)
from patternmash_network.versions import (  # noqa: E402
    CONTEXT_PLACEMENTS,
    FINAL_INTERVAL_POLICIES,
    FIRST_ORIGINS,
    ORIGIN_STEPS,
    SchedulePolicy,
    VersionedTimeline,
    assign_partitions,
    plan_versions,
)

EXAMPLE_CONFIG = NETWORK_DIR / "configs" / "synthetic_example.json"
REPO_DIR = NETWORK_DIR.parent
FIXTURE_SPEC = SyntheticSpec(days=160, signals=3, empty_day_indices=(10, 11, 50), seed=7, observe_probability=0.75)
START = dt.date(2024, 1, 1)

# The exact scheduling rule is UNCONFIRMED. Tests whose subject does not depend on
# it use this one explicit candidate (the synthetic example's); planner tests run
# every candidate against an independent reference.
CANDIDATE = SchedulePolicy(
    first_prediction_origin="day_1",
    origin_step="daily",
    context_placement="ending_at_cutoff",
    incomplete_final_interval="drop",
)
ALL_POLICIES = [
    SchedulePolicy(*combo)
    for combo in itertools.product(FIRST_ORIGINS, ORIGIN_STEPS, CONTEXT_PLACEMENTS, FINAL_INTERVAL_POLICIES)
]


def policy_id(policy: SchedulePolicy) -> str:
    return "/".join(policy.to_dict().values())


def calendar(n: int, start: dt.date = START) -> tuple[dt.date, ...]:
    return tuple(start + dt.timedelta(days=i) for i in range(n))


def make_timeline(values, mask, *, T, P, policy=CANDIDATE, splits=None, start=START, dtype=torch.float64):  # noqa: N803
    """In-memory batch item (tensor boundary): no contract validation, so tests may poison storage."""
    values = torch.as_tensor(np.asarray(values), dtype=dtype)
    mask = torch.as_tensor(np.asarray(mask), dtype=torch.bool)
    plan = plan_versions(calendar(values.shape[0], start), T=T, P=P, policy=policy)
    assignment = None if splits is None else assign_partitions(plan, splits)
    return VersionedTimeline(values, mask, plan, assignment=assignment)


def random_series(rng: np.random.Generator, days: int, signals: int, observe: float = 0.7):
    """Contract-shaped random arrays: finite values, zero where unobserved."""
    mask = rng.random((days, signals)) < observe
    values = np.where(mask, rng.normal(3.0, 2.0, size=(days, signals)), 0.0)
    return values, mask


def fixture_net(**changes) -> NetworkConfig:
    """Specification section 6 fixture (test values, not original settings)."""
    feature = dict(k=3, f=4, conv_activation="gelu", d_k=2, d_v=3, h=2, atte_activation="gelu")
    prediction = dict(d_p=2, fc_channel_activation="identity", fc_combine_activation="identity")
    feature.update(changes.pop("feature", {}))
    prediction.update(changes.pop("prediction", {}))
    net = dict(signal=3, d_model=5)
    net.update(changes)
    return NetworkConfig(feature=FeatureConfig(**feature), prediction=PredictionConfig(**prediction), **net)


def write_payload(path: Path, payload, *, validate: bool = True, **extra) -> Path:
    return write_generation(
        path,
        observations=payload.observations,
        mask=payload.mask,
        dates=payload.dates,
        features=payload.features,
        provenance=payload.provenance,
        validate=validate,
        **extra,
    )


def rehash(path: Path) -> None:
    """Refresh manifest hashes after a deliberate payload edit (tests only)."""
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["sha256"] = {name: sha256_file(path / name) for name in PAYLOAD_FILES}
    manifest_path.write_text(json.dumps(manifest, indent=2))


def edit_manifest(path: Path, mutate) -> None:
    manifest_path = path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    mutate(manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2))


def example_config_dict() -> dict:
    return json.loads(EXAMPLE_CONFIG.read_text())


def small_run_config(
    dataset_path: Path, *, epochs: int = 2, max_steps: int | None = 8, eval_interval: int = 1, **runtime
):
    data = example_config_dict()
    data["dataset"]["path"] = str(dataset_path)
    data["training"]["epochs"] = epochs
    data["training"]["max_steps"] = max_steps
    data["training"]["eval_interval"] = eval_interval
    data["runtime"].update(runtime)
    return run_config_from_dict(data, base_dir=EXAMPLE_CONFIG.parent)


@pytest.fixture
def synthetic_dataset(tmp_path: Path) -> Path:
    return write_payload(tmp_path / "generation", synthetic_payload(FIXTURE_SPEC))


@pytest.fixture
def payload():
    return synthetic_payload(FIXTURE_SPEC)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)

