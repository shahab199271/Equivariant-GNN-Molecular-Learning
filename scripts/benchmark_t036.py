"""Frozen T036 experiment execution and evidence audit. Maintainer: Shahab Baloochi."""
import argparse
import csv
import hashlib
import json
import math
import statistics
import struct
import subprocess
import sys
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_ids(ids):
    digest = hashlib.sha256()
    for identifier in ids:
        digest.update(struct.pack("<q", identifier))
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_manifest(plan, manifest):
    require(manifest["protocol"] == plan["protocol"], "Wrong dataset protocol")
    require(manifest["seed"] == plan["split_seed"], "Wrong split seed")
    require(manifest["split_sha256"] == plan["split_sha256"], "Split differs from verified QM9 smoke")
    all_ids = []
    for split in ("train", "val", "test"):
        ids = manifest["ids"][split]
        require(len(ids) == plan[split + "_n"], f"Wrong {split} size")
        require(all(type(i) is int and i >= 0 for i in ids), f"Invalid {split} ID")
        require(hash_ids(ids) == plan["split_sha256"][split], f"Wrong {split} ID hash")
        all_ids.extend(ids)
    require(len(all_ids) == len(set(all_ids)), "Overlapping or duplicate molecule IDs")
    require(manifest["processed_sha256"] == plan["smoke_processed_sha256"],
            "Processed QM9 fingerprint differs from smoke; investigate before comparison")


def expected_runs(plan):
    return [(name, seed) for name, spec in plan["neural"].items() for seed in spec["seeds"]] + [
        (name, plan["classical"]["seed"]) for name in plan["classical"]["models"]]


def run_one(plan_path, manifest_path, root, output, model, seed):
    plan = read_json(plan_path)
    verify_manifest(plan, read_json(manifest_path))
    require((model, seed) in expected_runs(plan), "Run not registered in frozen plan")
    cmd = [sys.executable, "-m", "scripts.train_baseline",
           "--root", str(root), "--manifest", str(manifest_path), "--output", str(output),
           "--protocol", plan["protocol"], "--target", str(plan["target_index"]),
           "--model", model, "--seed", str(seed), "--device", plan["device"],
           "--width", str(plan["width"]), "--batch-size", str(plan["batch_size"]),
           "--weight-decay", str(plan["weight_decay"]), "--evaluate-test"]
    if plan["cache_samples"]:
        cmd.append("--cache-samples")
    if model in plan["neural"]:
        spec = plan["neural"][model]
        cmd.extend(["--epochs", str(spec["epochs"]), "--lr", str(spec["lr"]),
                    "--layers", str(spec["layers"])])
    subprocess.run(cmd, check=True)


def check_predictions(path, ids, reported):
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    actual_ids = [int(row["molecule_id"]) for row in rows]
    require(actual_ids == ids, f"Missing, duplicate, or reordered IDs in {path}")
    pred = [float(row["prediction"]) for row in rows]
    target = [float(row["target"]) for row in rows]
    require(all(math.isfinite(x) for x in pred + target), f"Nonfinite prediction in {path}")
    errors = [abs(p - y) for p, y in zip(pred, target)]
    mse = statistics.mean(e * e for e in errors)
    metrics = {"mae": statistics.mean(errors), "mse": mse, "rmse": math.sqrt(mse), "n": len(ids)}
    for key in ("mae", "mse", "rmse"):
        require(math.isclose(metrics[key], reported[key], rel_tol=1e-6, abs_tol=1e-7),
                f"{key} mismatch in {path}: {metrics[key]} != {reported[key]}")
    require(reported["n"] == len(ids), f"Wrong metric denominator in {path}")
    return target, errors


def aggregate(plan_path, manifest_path, inputs):
    plan = read_json(plan_path)
    manifest = read_json(manifest_path)
    verify_manifest(plan, manifest)
    found, targets, test_errors = {}, {}, {}
    commit = None
    versions = None
    for report_path in sorted(Path(inputs).rglob("report.json")):
        report = read_json(report_path)
        config = report["config"]
        key = (config["model"], report["seed"])
        require(key in expected_runs(plan) and key not in found, f"Unexpected or duplicate run {key}")
        require(report["scope"] == "real-QM9" and config["evaluate_test"] and not config["smoke"],
                f"Not a complete benchmark: {key}")
        require(report["target"] == plan["target"] and config["target"] == plan["target_index"],
                f"Target mismatch: {key}")
        require(report["split_sha256"] == plan["split_sha256"] and
                report["processed_sha256"] == manifest["processed_sha256"], f"Dataset mismatch: {key}")
        require(report["train_n"] == plan["train_n"] and report["val_n"] == plan["val_n"],
                f"Training/validation count mismatch: {key}")
        require(config["protocol"] == plan["protocol"] and config["device"] == plan["device"] and
                config["width"] == plan["width"] and config["weight_decay"] == plan["weight_decay"] and
                config["cache_samples"] == plan["cache_samples"] and config["seed"] == key[1] and
                report["resolved"]["batch_size"] == plan["batch_size"], f"Configuration mismatch: {key}")
        require(bool(report["commit"]), f"Missing source revision: {key}")
        if commit is None:
            commit, versions = report["commit"], report["versions"]
        require(report["commit"] == commit and report["versions"] == versions,
                f"Mixed code/software versions: {key}")
        require(sha256_file(report_path.parent / "best.pt") == report["checkpoint_sha256"],
                f"Checkpoint checksum mismatch: {key}")
        if key[0] in plan["neural"]:
            spec = plan["neural"][key[0]]
            history = report["history"]
            require(len(history) == spec["epochs"] == report["resolved"]["epochs"] and
                    config["layers"] == spec["layers"] and report["resolved"]["lr"] == spec["lr"],
                    f"Training budget mismatch: {key}")
            require([h["epoch"] for h in history] == list(range(1, spec["epochs"] + 1)),
                    f"Missing or reordered epochs: {key}")
            require(all(h["train"]["n"] == plan["train_n"] and h["val"]["n"] == plan["val_n"]
                        for h in history), f"Incomplete epoch: {key}")
            best = min(history, key=lambda row: row["val"]["mae"])
            require(report["best_epoch"] == best["epoch"] and math.isclose(
                    report["val"]["mae"], best["val"]["mae"], rel_tol=1e-6, abs_tol=1e-7),
                    f"Checkpoint not selected by validation MAE: {key}")
        else:
            require(report["history"] == [] and report["best_epoch"] is None,
                    f"Unexpected classical training history: {key}")
        for split in ("val", "test"):
            y, errors = check_predictions(report_path.parent / f"{split}_predictions.csv",
                                          manifest["ids"][split], report[split])
            if split not in targets:
                targets[split] = y
            require(y == targets[split], f"Target values differ between runs: {key}")
            if split == "test":
                test_errors[key] = errors
        found[key] = {"model": key[0], "seed": key[1], "best_epoch": report["best_epoch"],
                      "val": report["val"], "test": report["test"], "parameters": report["parameters"],
                      "training_seconds": report["training_seconds"], "hardware": report["hardware"],
                      "torch_threads": report["torch_threads"], "checkpoint_sha256": report["checkpoint_sha256"]}
    require(set(found) == set(expected_runs(plan)), "Incomplete experiment matrix")
    summary = {}
    for model in dict.fromkeys(k[0] for k in expected_runs(plan)):
        rows = [v for k, v in found.items() if k[0] == model]
        summary[model] = {"runs": len(rows)}
        for split in ("val", "test"):
            summary[model][split] = {}
            for metric in ("mae", "rmse"):
                values = [r[split][metric] for r in rows]
                summary[model][split][metric] = {"mean": statistics.mean(values),
                    "sample_std": statistics.stdev(values) if len(values) > 1 else None}
    paired = []
    for seed in plan["neural"]["t036-invariant"]["seeds"]:
        a, b = test_errors[("t036-invariant", seed)], test_errors[("t036-xyz-gin", seed)]
        paired.append({"seed": seed, "mean_paired_absolute_error_difference": statistics.mean(
            x - y for x, y in zip(a, b))})
    return {"scope": "T036 independent reference reproduction; not matched-budget or full QM9",
            "source_commit": commit, "versions": versions, "plan_sha256": sha256_file(plan_path),
            "split_sha256": plan["split_sha256"], "processed_sha256": manifest["processed_sha256"],
            "target": plan["target"], "runs": [found[k] for k in expected_runs(plan)],
            "summary": summary, "paired_test_differences_invariant_minus_xyz": paired,
            "reference_values": plan["reference_values"]}


def markdown(result):
    lines = ["# T036 reproduction benchmark", "", "Target: R² (bohr²), lower is better.",
             "Independent reproduction, not matched-budget or full QM9 benchmark.", "",
             "| Model | Runs | Validation MAE mean ± SD | Test MAE mean ± SD | Test RMSE mean ± SD |",
             "|---|---:|---:|---:|---:|"]
    def fmt(m):
        return f"{m['mean']:.4f}" + (f" ± {m['sample_std']:.4f}" if m["sample_std"] is not None else " (single fit)")
    for name, item in result["summary"].items():
        lines.append(f"| {name} | {item['runs']} | {fmt(item['val']['mae'])} | "
                     f"{fmt(item['test']['mae'])} | {fmt(item['test']['rmse'])} |")
    lines.extend(["", "SD is across initialization/training-order seeds, not independent data splits.",
                  "Classical fits are deterministic single runs; no artificial SD is reported.",
                  "Test-set paired differences are descriptive, not a significance claim."])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="benchmarks/t036_plan.json")
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("verify")
    check.add_argument("--manifest", required=True)
    run = sub.add_parser("run")
    for flag in ("root", "manifest", "output", "model"):
        run.add_argument("--" + flag, required=True)
    run.add_argument("--seed", type=int, required=True)
    agg = sub.add_parser("aggregate")
    agg.add_argument("--manifest", required=True)
    agg.add_argument("--inputs", required=True)
    agg.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.action == "verify":
        verify_manifest(read_json(args.plan), read_json(args.manifest))
        print("Frozen molecule-ID and dataset hashes verified.")
    elif args.action == "run":
        run_one(args.plan, args.manifest, args.root, args.output, args.model, args.seed)
    else:
        result = aggregate(args.plan, args.manifest, args.inputs)
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=False)
        (output / "benchmark.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        (output / "benchmark.md").write_text(markdown(result))
        print(markdown(result))

if __name__ == "__main__":
    main()
