"""Validate and summarize a complete validation-only ACMN pilot."""
import argparse
import json
import math
from pathlib import Path

from scripts.benchmark_t036 import read_json, verify_manifest, require, check_predictions, sha256_file


def aggregate(plan_path, manifest_path, inputs):
    plan = read_json(plan_path)
    manifest = read_json(manifest_path)
    verify_manifest(read_json("benchmarks/t036_plan.json"), manifest)
    reports = {}
    targets, commit, versions = None, None, None
    for path in sorted(Path(inputs).rglob("report.json")):
        r = read_json(path)
        v = r["variant"]
        require(v in plan["variants"] and v not in reports, "Unexpected or duplicate variant")
        require(r["plan"] == plan and r["plan_sha256"] == sha256_file(plan_path), "Plan mismatch")
        require(r["scope"] == plan["scope"] and r["test"] is None, "Holdout access forbidden")
        require(r["split_sha256"] == manifest["split_sha256"] and
                r["processed_sha256"] == manifest["processed_sha256"], "Dataset mismatch")
        require(r["train_n"] == len(manifest["ids"]["train"]) and
                r["val_n"] == len(manifest["ids"]["val"]), "Incomplete data")
        require(bool(r["commit"]), "Missing source revision")
        if commit is None:
            commit, versions = r["commit"], r["versions"]
        require(commit == r["commit"] and versions == r["versions"], "Mixed software versions")
        require(sha256_file(path.parent / "best.pt") == r["checkpoint_sha256"], "Checkpoint mismatch")
        history = r["history"]
        require([h["epoch"] for h in history] == list(range(1, plan["epochs"]+1)), "Incomplete epochs")
        require(all(h["train"]["n"] == r["train_n"] and h["val"]["n"] == r["val_n"] for h in history),
                "Incomplete epoch")
        best = min(history, key=lambda x: x["val"]["mae"])
        require(best["epoch"] == r["best_epoch"] and math.isclose(best["val"]["mae"], r["val"]["mae"],
                rel_tol=1e-6, abs_tol=1e-7), "Wrong checkpoint selection")
        y, _ = check_predictions(path.parent / "val_predictions.csv", manifest["ids"]["val"], r["val"])
        if targets is None:
            targets = y
        require(targets == y, "Validation targets differ")
        reports[v] = {k: r[k] for k in ("val", "parameters", "best_epoch", "train_seconds", "calibration_scale")}
    require(set(reports) == set(plan["variants"]), "Incomplete pilot")
    return {"scope": plan["scope"], "source_commit": commit, "versions": versions,
            "plan": plan, "split_sha256": manifest["split_sha256"], "test": None,
            "results": reports}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", default="benchmarks/acmn_pilot.json")
    for flag in ("manifest", "inputs", "output"):
        p.add_argument("--" + flag, required=True)
    args = p.parse_args()
    result = aggregate(args.plan, args.manifest, args.inputs)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "pilot.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = ["# ACMN validation-only single-seed pilot", "",
             "| Variant | Validation MAE | RMSE | Parameters | Best epoch | Train seconds |",
             "|---|---:|---:|---:|---:|---:|"]
    for variant, r in sorted(result["results"].items(), key=lambda x: x[1]["val"]["mae"]):
        lines.append(f"| {variant} | {r['val']['mae']:.5f} | {r['val']['rmse']:.5f} | "
                     f"{r['parameters']} | {r['best_epoch']} | {r['train_seconds']:.2f} |")
    lines += ["", "Exploratory validation results only. Test split not evaluated. Single seed; unequal parameter counts."]
    summary = "\n".join(lines) + "\n"
    (output / "pilot.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
