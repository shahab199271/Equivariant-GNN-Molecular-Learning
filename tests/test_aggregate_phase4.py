"""Audit contract tests using synthetic reports, not molecular benchmark data."""
import csv
import hashlib
import json
from pathlib import Path
import pytest
from scripts import aggregate_phase4 as audit


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(tmp, monkeypatch):
    plan = {"scope":"synthetic audit fixture", "epochs":1, "lr":.0002,
            "schedule":"cosine", "seeds":[42,420,2026],
            "reference_parameters":100, "parameter_tolerance":.05,
            "variants":{"a":{"prior":"none"}, "b":{"prior":"mass"}},
            "contrasts":[["a","b"]]}
    manifest = {"ids":{"train":[1,2], "val":[3,4], "test":[5]},
                "split_sha256":{"train":"train","val":"val","test":"test"},
                "processed_sha256":"processed"}
    plan_path = tmp/"plan.json"
    manifest_path = tmp/"manifest.json"
    plan_path.write_text(json.dumps(plan))
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr(audit, "verify_manifest", lambda reference, observed: None)
    root = tmp/"reports"
    for variant, spec in plan["variants"].items():
        for seed in plan["seeds"]:
            folder = root/f"{variant}-{seed}"
            folder.mkdir(parents=True)
            checkpoint = folder/"best.pt"
            checkpoint.write_bytes(b"synthetic-checkpoint")
            delta = 1. if variant=="a" else 2.
            metrics = {"mae":delta,"mse":delta**2,"rmse":delta,"n":2}
            with (folder/"val_predictions.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["molecule_id","prediction","target"])
                writer.writerows([[3,5+delta,5],[4,6+delta,6]])
            report = {"scope":plan["scope"],"variant":variant,"seed":seed,
                      "plan":plan,"plan_sha256":digest(plan_path),"commit":"fixture",
                      "versions":{"torch":"fixture"},"test":None,
                      "split_sha256":manifest["split_sha256"],
                      "processed_sha256":manifest["processed_sha256"],
                      "train_n":2,"val_n":2,"parameters":100,
                      "checkpoint_sha256":digest(checkpoint),"best_epoch":1,
                      "val":metrics,"prior_val":metrics if spec["prior"]=="mass" else None,
                      "history":[{"epoch":1,"lr":plan["lr"],"train":metrics,"val":metrics}],
                      "calibration_scale":1.,"train_seconds":1.,"peak_device_bytes":None,
                      "device":"cpu","accelerator":None,"cuda_version":None,"hip_version":None}
            (folder/"report.json").write_text(json.dumps(report))
    return plan_path, manifest_path, root


def test_complete_matrix(tmp_path, monkeypatch):
    result = audit.aggregate(*fixture(tmp_path, monkeypatch))
    assert result["test"] is None
    assert result["results"]["a"]["mae"]["mean"] == 1.
    assert result["contrasts"][0]["mean_delta"] == -1.
    assert result["contrasts"][0]["fraction_molecules_improved"] == 1.


@pytest.mark.parametrize("kind", ["missing", "hash", "holdout", "device", "prediction"])
def test_audit_rejects_bad_reports(tmp_path, monkeypatch, kind):
    args = fixture(tmp_path, monkeypatch)
    folder = args[2]/"a-42"
    path = folder/"report.json"
    if kind == "missing":
        path.unlink()
    elif kind == "hash":
        (folder/"best.pt").write_bytes(b"tampered")
    elif kind == "prediction":
        (folder/"val_predictions.csv").write_text("molecule_id,prediction,target\n3,6,5\n4,9,6\n")
    else:
        report = json.loads(path.read_text())
        if kind == "holdout":
            report["test"] = {"mae":1}
        else:
            report["device"] = "cuda"
        path.write_text(json.dumps(report))
    with pytest.raises((ValueError, AssertionError, RuntimeError)):
        audit.aggregate(*args)
