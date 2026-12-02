"""Independent checks for the benchmark evidence audit."""
import csv
import json
import math
from pathlib import Path

import pytest

from scripts.benchmark_t036 import check_predictions, hash_ids, verify_manifest, expected_runs

PLAN = Path("benchmarks/t036_plan.json")


def test_registered_matrix():
    plan = json.loads(PLAN.read_text())
    runs = expected_runs(plan)
    assert len(runs) == len(set(runs)) == 10
    assert sum(s["epochs"] * len(s["seeds"]) for s in plan["neural"].values()) == 375


def tiny_manifest():
    ids = {"train": [5, 2], "val": [7], "test": [9]}
    hashes = {k: hash_ids(v) for k, v in ids.items()}
    plan = {"protocol": "t036", "split_seed": 420, "split_sha256": hashes,
            "train_n": 2, "val_n": 1, "test_n": 1, "smoke_processed_sha256": "a" * 64}
    manifest = {"protocol": "t036", "seed": 420, "split_sha256": hashes.copy(),
                "ids": ids, "processed_sha256": "a" * 64}
    return plan, manifest


def test_manifest_validation():
    plan, manifest = tiny_manifest()
    verify_manifest(plan, manifest)
    manifest["ids"]["test"] = [5]
    with pytest.raises(ValueError, match="ID hash"):
        verify_manifest(plan, manifest)


def test_manifest_overlap_even_if_hashes_match():
    plan, manifest = tiny_manifest()
    manifest["ids"]["test"] = [5]
    plan["split_sha256"]["test"] = manifest["split_sha256"]["test"] = hash_ids([5])
    with pytest.raises(ValueError, match="Overlapping"):
        verify_manifest(plan, manifest)


def test_manifest_dataset_hash():
    plan, manifest = tiny_manifest()
    manifest["processed_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="fingerprint"):
        verify_manifest(plan, manifest)


def test_prediction_audit(tmp_path):
    path = tmp_path / "predictions.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerows([["molecule_id", "prediction", "target"], [5, 1, 2], [9, 7, 4]])
    report = {"mae": 2., "mse": 5., "rmse": math.sqrt(5), "n": 2}
    assert check_predictions(path, [5, 9], report) == ([2., 4.], [1., 3.])
    with pytest.raises(ValueError, match="reordered"):
        check_predictions(path, [9, 5], report)
    with pytest.raises(ValueError, match="mae mismatch"):
        check_predictions(path, [5, 9], {**report, "mae": 1.})
