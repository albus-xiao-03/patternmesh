"""Specification section 8, item 1: contract validation, genuine zeros, missing
values, stable signal order, malformed manifests and item/batch shapes."""

from __future__ import annotations

import csv
import dataclasses
import io
import json

import numpy as np
import pytest
import torch
from conftest import FIXTURE_SPEC, edit_manifest, fixture_net, rehash, write_payload

from patternmash_network.dataset import DatasetContractError, load_dataset
from patternmash_network.synthetic import synthetic_payload
from patternmash_network.training import build_timeline
from patternmash_network.versions import VersionBatch, to_model_tensors


def _rewrite_csv(path, mutate_rows):
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8"), newline="")))
    rows = mutate_rows(rows)
    buffer = io.StringIO(newline="")
    csv.writer(buffer, lineterminator="\n").writerows(rows)
    path.write_text(buffer.getvalue(), encoding="utf-8")


# --------------------------------------------------------------------------- valid data
def test_valid_generation_loads_read_only(synthetic_dataset):
    data = load_dataset(synthetic_dataset)
    assert (data.D, data.S) == (160, 3)
    assert data.observations.dtype == np.float64 and data.mask.dtype == np.bool_
    assert not data.observations.flags.writeable and not data.mask.flags.writeable
    assert data.dates[0].isoformat() == "2024-01-01" and data.dates[-1].isoformat() == "2024-06-08"
    assert len(data.manifest_sha256) == 64
    assert data.provenance.n_duplicate_records == 1  # consolidated duplicate allowed
    assert data.summary()["days_without_observations"] >= 3  # empty days kept, never deleted
    assert data.warnings == ()


def test_reader_never_writes(synthetic_dataset):
    before = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in synthetic_dataset.iterdir()}
    load_dataset(synthetic_dataset)
    after = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in synthetic_dataset.iterdir()}
    assert before == after


def test_genuine_zero_and_missing_values(tmp_path, payload):
    observations = payload.observations.copy()
    mask = payload.mask.copy()
    mask[20, 1] = True
    observations[20, 1] = 0.0  # genuine observed zero
    mask[21, 2] = False
    observations[21, 2] = 0.0  # missing value
    provenance = [r for r in payload.provenance if (r["row_index"], r["column_index"]) != (21, 2)]
    if not any((r["row_index"], r["column_index"]) == (20, 1) for r in provenance):
        provenance.append({**provenance[0], "row_index": 20, "column_index": 1})
    path = write_payload(tmp_path / "g", dataclasses.replace(payload, observations=observations, mask=mask, provenance=provenance))
    data = load_dataset(path)
    assert data.mask[20, 1] and data.observations[20, 1] == 0.0
    assert not data.mask[21, 2] and data.observations[21, 2] == 0.0
    timeline = build_timeline(data, fixture_net(), None, torch.float32)
    v = int(np.nonzero(timeline.plan.prediction_origin == 22)[0][0])
    item = timeline.tensors([v])
    # the (rolling) history covers days 17..21 from slot 0 -> day 20 is slot 3, day 21 slot 4
    assert item["x"][0, 1, 3] == 0.0 and bool(item["x_mask"][0, 1, 3])
    assert item["x"][0, 2, 4] == 0.0 and not bool(item["x_mask"][0, 2, 4])


def test_signal_order_is_preserved(tmp_path, payload):
    ids = ["zeta.signal", "alpha.signal", "mu.signal"]  # deliberately unsorted
    features = [dict(rec, feature_id=fid) for rec, fid in zip(payload.features, ids, strict=True)]
    observations = payload.observations.copy()
    observations[payload.mask] = 0.0
    for j in range(3):
        observations[:, j] = np.where(payload.mask[:, j], 100.0 * (j + 1), 0.0)
    path = write_payload(tmp_path / "g", dataclasses.replace(payload, observations=observations, features=features))
    data = load_dataset(path)
    assert data.feature_ids == tuple(ids)
    for j in range(3):
        assert set(np.unique(data.observations[data.mask[:, j], j])) == {100.0 * (j + 1)}


def test_extra_columns_and_blank_metadata_are_allowed(tmp_path, payload):
    features = [dict(rec, unit="", assay_id="", assay_version="", notes="extra column") for rec in payload.features]
    provenance = [dict(rec, extra_audit="x") for rec in payload.provenance]
    path = write_payload(tmp_path / "g", dataclasses.replace(payload, features=features, provenance=provenance))
    assert load_dataset(path).S == 3


def test_additional_audit_files_and_hash_entries_are_tolerated(synthetic_dataset):
    (synthetic_dataset / "audit.csv").write_text("a\n1\n")
    edit_manifest(synthetic_dataset, lambda m: m["sha256"].__setitem__("audit.csv", "0" * 64))
    data = load_dataset(synthetic_dataset)
    assert data.unverified_manifest_hash_entries == ("audit.csv",)


# --------------------------------------------------------------------------- manifests
@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda m: m.pop("normalization"), "missing required"),
        (lambda m: m.__setitem__("schema_version", "patternmash.dataset.v0"), "schema_version"),
        (lambda m: m.__setitem__("axes", ["signal", "calendar_day"]), "axes"),
        (lambda m: m.__setitem__("shape", [161, 3]), r"require \(161, 3\)"),
        (lambda m: m.__setitem__("shape", [160, True]), "shape"),
        (lambda m: m.__setitem__("shape", [160]), "shape"),
        (lambda m: m.__setitem__("observations_dtype", "float32"), "observations_dtype"),
        (lambda m: m.__setitem__("mask_dtype", "uint8"), "mask_dtype"),
        (lambda m: m.__setitem__("time_step", "day"), "time_step"),
        (lambda m: m.__setitem__("normalization", "zscore"), "normalization"),
        (lambda m: m["sha256"].pop("provenance.csv"), "lacks an entry"),
        (lambda m: m["sha256"].__setitem__("mask.npy", m["sha256"]["mask.npy"].upper()), "lowercase"),
        (lambda m: m["sha256"].__setitem__("manifest.json", "0" * 64), "must not hash itself"),
        (lambda m: m.__setitem__("sha256", ["not", "a", "mapping"]), "mapping"),
    ],
)
def test_malformed_manifest_is_rejected(synthetic_dataset, mutate, message):
    edit_manifest(synthetic_dataset, mutate)
    with pytest.raises(DatasetContractError, match=message):
        load_dataset(synthetic_dataset)


@pytest.mark.parametrize(
    "text, message",
    [
        ("{not json", "not valid JSON"),
        ('{"a": 1, "a": 2}', "repeats the key"),
        ('{"x": NaN}', "non-standard JSON constant"),
        ("[1, 2]", "JSON object"),
    ],
)
def test_unparseable_manifest_is_rejected(synthetic_dataset, text, message):
    (synthetic_dataset / "manifest.json").write_text(text)
    with pytest.raises(DatasetContractError, match=message):
        load_dataset(synthetic_dataset)


def test_hash_mismatch_is_rejected(synthetic_dataset):
    path = synthetic_dataset / "features.csv"
    path.write_text(path.read_text().replace("synthetic_signal_0", "synthetic_signal_X"))
    with pytest.raises(DatasetContractError, match="SHA-256 mismatch"):
        load_dataset(synthetic_dataset)


def test_missing_manifest_or_payload(synthetic_dataset):
    (synthetic_dataset / "provenance.csv").unlink()
    with pytest.raises(DatasetContractError, match="missing"):
        load_dataset(synthetic_dataset)
    (synthetic_dataset / "manifest.json").unlink()
    with pytest.raises(DatasetContractError, match="not a completed"):
        load_dataset(synthetic_dataset)


def test_staging_like_directories_are_refused(tmp_path, payload):
    path = write_payload(tmp_path / "gen.staging-1", payload)
    with pytest.raises(DatasetContractError, match="staging"):
        load_dataset(path)
    assert load_dataset(path, allow_staging_name=True).S == 3


# --------------------------------------------------------------------------- arrays
def test_float32_observations_rejected(synthetic_dataset):
    data = np.load(synthetic_dataset / "observations.npy")
    np.save(synthetic_dataset / "observations.npy", data.astype(np.float32))
    rehash(synthetic_dataset)
    with pytest.raises(DatasetContractError, match="float64"):
        load_dataset(synthetic_dataset)


def test_non_bool_mask_rejected(synthetic_dataset):
    mask = np.load(synthetic_dataset / "mask.npy")
    np.save(synthetic_dataset / "mask.npy", mask.astype(np.uint8))
    rehash(synthetic_dataset)
    with pytest.raises(DatasetContractError, match="bool"):
        load_dataset(synthetic_dataset)


def test_transposed_arrays_are_not_reinterpreted(synthetic_dataset):
    np.save(synthetic_dataset / "observations.npy", np.load(synthetic_dataset / "observations.npy").T.copy())
    np.save(synthetic_dataset / "mask.npy", np.load(synthetic_dataset / "mask.npy").T.copy())
    rehash(synthetic_dataset)
    with pytest.raises(DatasetContractError, match="transposed"):
        load_dataset(synthetic_dataset)


def test_nonzero_unobserved_storage_rejected(synthetic_dataset):
    obs = np.load(synthetic_dataset / "observations.npy")
    mask = np.load(synthetic_dataset / "mask.npy")
    r, c = np.argwhere(~mask)[0]
    obs[r, c] = 1.5
    np.save(synthetic_dataset / "observations.npy", obs)
    rehash(synthetic_dataset)
    with pytest.raises(DatasetContractError, match="mask is False"):
        load_dataset(synthetic_dataset)


def test_nonfinite_values_rejected(synthetic_dataset):
    obs = np.load(synthetic_dataset / "observations.npy")
    mask = np.load(synthetic_dataset / "mask.npy")
    r, c = np.argwhere(mask)[0]
    obs[r, c] = np.inf
    np.save(synthetic_dataset / "observations.npy", obs)
    rehash(synthetic_dataset)
    with pytest.raises(DatasetContractError, match="non-finite"):
        load_dataset(synthetic_dataset)


def test_pickled_arrays_rejected(synthetic_dataset):
    np.save(synthetic_dataset / "observations.npy", np.array([object()] * 3, dtype=object), allow_pickle=True)
    rehash(synthetic_dataset)
    with pytest.raises(DatasetContractError, match="allow_pickle=False"):
        load_dataset(synthetic_dataset)


def test_float32_conversion_overflow_is_rejected(tmp_path, payload):
    observations = payload.observations.copy()
    r, c = np.argwhere(payload.mask)[0]
    observations[r, c] = 1e39  # finite float64, overflows float32
    path = write_payload(tmp_path / "g", dataclasses.replace(payload, observations=observations))
    data = load_dataset(path)
    with pytest.raises(ValueError, match="non-finite"):
        to_model_tensors(data.observations, data.mask, torch.float32)
    values, _ = to_model_tensors(data.observations, data.mask, torch.float64)
    assert values[r, c] == 1e39


# --------------------------------------------------------------------------- CSV payloads
@pytest.mark.parametrize(
    "mutate, message",
    [
        # gap: row 5 jumps two days ahead while the row count stays D
        (lambda rows: rows[:6] + [[rows[6][0], rows[7][1]] + rows[6][2:]] + rows[7:], "consecutive"),
        (lambda rows: [rows[0]] + [[r[0], r[1].replace("-", "/")] + r[2:] for r in rows[1:]], "YYYY-MM-DD"),
        (lambda rows: [rows[0], [rows[2][0]] + rows[1][1:]] + rows[2:], "row_index"),
        (lambda rows: rows[:-1], "rows"),
    ],
)
def test_malformed_timestamps(synthetic_dataset, mutate, message):
    def mutate_and_fix(rows):
        rows = mutate(rows)
        return rows

    _rewrite_csv(synthetic_dataset / "timestamps.csv", mutate_and_fix)
    rehash(synthetic_dataset)
    with pytest.raises(DatasetContractError, match=message):
        load_dataset(synthetic_dataset)


def test_descending_dates_rejected(synthetic_dataset):
    def reverse_dates(rows):
        header, body = rows[0], rows[1:]
        dates = [r[1] for r in body][::-1]
        return [header] + [[r[0], d] + r[2:] for r, d in zip(body, dates, strict=True)]

    _rewrite_csv(synthetic_dataset / "timestamps.csv", reverse_dates)
    rehash(synthetic_dataset)
    with pytest.raises(DatasetContractError, match="ascending consecutive"):
        load_dataset(synthetic_dataset)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda rows: [rows[0], rows[1], [rows[2][0], rows[1][1]] + rows[2][2:], rows[3]], "duplicates"),
        (lambda rows: [rows[0], [rows[1][0], " "] + rows[1][2:], rows[2], rows[3]], "non-empty"),
        (lambda rows: [rows[0], rows[2], rows[1], rows[3]], "array order"),
        (lambda rows: [[c for c in r if True][:1] + r[2:] for r in rows], "lacks required"),
        (lambda rows: [rows[0], [rows[1][0] + ".0"] + rows[1][1:], rows[2], rows[3]], "non-negative integer"),
    ],
)
def test_malformed_features(synthetic_dataset, mutate, message):
    _rewrite_csv(synthetic_dataset / "features.csv", mutate)
    rehash(synthetic_dataset)
    with pytest.raises(DatasetContractError, match=message):
        load_dataset(synthetic_dataset)


def test_observed_cell_without_provenance_rejected(synthetic_dataset):
    _rewrite_csv(synthetic_dataset / "provenance.csv", lambda rows: [rows[0]] + rows[3:])
    rehash(synthetic_dataset)
    with pytest.raises(DatasetContractError, match="no provenance record"):
        load_dataset(synthetic_dataset)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda rows: rows + [["999", "0"] + rows[1][2:]], "outside"),
        (lambda rows: rows + [["1", "x"] + rows[1][2:]], "non-negative integer"),
        (lambda rows: rows + [["1"]], "expected"),
    ],
)
def test_malformed_provenance(synthetic_dataset, mutate, message):
    _rewrite_csv(synthetic_dataset / "provenance.csv", mutate)
    rehash(synthetic_dataset)
    with pytest.raises(DatasetContractError, match=message):
        load_dataset(synthetic_dataset)


def test_provenance_for_unobserved_cell_is_reported(synthetic_dataset):
    mask = np.load(synthetic_dataset / "mask.npy")
    r, c = np.argwhere(~mask)[0]
    _rewrite_csv(synthetic_dataset / "provenance.csv", lambda rows: rows + [[str(r), str(c)] + rows[1][2:]])
    rehash(synthetic_dataset)
    data = load_dataset(synthetic_dataset)
    assert data.provenance.n_records_for_unobserved_cells == 1
    assert any("mask=False" in w for w in data.warnings)


# --------------------------------------------------------------------------- versions/batches
def test_version_tensor_and_batch_shapes(synthetic_dataset):
    data = load_dataset(synthetic_dataset)
    timeline = build_timeline(data, fixture_net(), None, torch.float32)
    batch = VersionBatch([timeline]).materialize(0, 8)
    assert batch["x"].shape == (1, 8, 3, 5) and batch["x_mask"].shape == (1, 8, 3, 5)
    assert batch["y"].shape == (1, 8, 3, 2) and batch["y_mask"].shape == (1, 8, 3, 2)
    assert batch["x"].dtype == torch.float32 and batch["x_mask"].dtype == torch.bool
    assert batch["y_mask"].dtype == torch.bool
    # Version v has prediction origin o = v + P; it sees rows max(0, o-5)..o-1 placed from slot 0
    # (zero-padded and masked after a shorter history) and predicts rows o, o+1.
    for v in (0, 4):  # a left-aligned partial history and a rolling one
        o = int(timeline.plan.prediction_origin[v])
        assert o == v + 2
        rows = np.arange(max(0, o - 5), o)
        x = np.zeros((3, 5), dtype=np.float32)
        x_mask = np.zeros((3, 5), dtype=bool)
        x[:, : rows.size] = data.observations[rows].T
        x_mask[:, : rows.size] = data.mask[rows].T
        np.testing.assert_array_equal(batch["x"][0, v].numpy(), x)
        np.testing.assert_array_equal(batch["x_mask"][0, v].numpy(), x_mask)
        np.testing.assert_array_equal(batch["y_mask"][0, v].numpy(), data.mask[o : o + 2].T)


def test_fixture_spec_matches_contract(tmp_path):
    payload = synthetic_payload(FIXTURE_SPEC)
    assert payload.observations.dtype == np.float64 and payload.mask.dtype == np.bool_
    assert np.isfinite(payload.observations).all() and (payload.observations[~payload.mask] == 0).all()
    manifest = json.loads((write_payload(tmp_path / "g", payload) / "manifest.json").read_text())
    assert manifest["normalization"] == "none" and manifest["shape"] == [160, 3]
    assert "d_model" not in json.dumps(manifest)  # no neural hyperparameters in the manifest
