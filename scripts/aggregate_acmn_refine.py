"""Validate and summarize a complete multi-seed validation-only ACMN refinement."""
import argparse
import json
import math
import statistics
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
        v, seed = r["variant"], r["seed"]
        key = (v, seed)
        require(v in plan["variants"] and seed in plan["seeds"] and key not in reports,
                "Unexpected or duplicate experiment")
        spec = plan["variants"][v]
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
        require([h["epoch"] for h in history] == list(range(1, spec["epochs"]+1)), "Incomplete epochs")
        require(all(h["train"]["n"] == r["train_n"] and h["val"]["n"] == r["val_n"] for h in history),
                "Incomplete epoch")
        for h in history:
            progress = (h["epoch"] - 1) / max(spec["epochs"] - 1, 1)
            expected_lr = plan["lr"] if spec["schedule"] == "fixed" else plan["lr"] * (
                .05 + .95 * .5 * (1 + math.cos(math.pi * progress)))
            require(math.isclose(h["lr"], expected_lr, rel_tol=1e-12), "Wrong LR schedule")
        best = min(history, key=lambda x: x["val"]["mae"])
        require(best["epoch"] == r["best_epoch"] and math.isclose(best["val"]["mae"], r["val"]["mae"],
                rel_tol=1e-6, abs_tol=1e-7), "Wrong checkpoint selection")
        y, _ = check_predictions(path.parent / "val_predictions.csv", manifest["ids"]["val"], r["val"])
        if targets is None:
            targets = y
        require(targets == y, "Validation targets differ")
        reports[key] = {k: r[k] for k in ("val", "prior_val", "parameters", "best_epoch", "train_seconds", "calibration_scale")}
    expected = {(v, seed) for v in plan["variants"] for seed in plan["seeds"]}
    require(set(reports) == expected, "Incomplete multi-seed matrix")
    summary = {}
    for v in plan["variants"]:
        rows = [reports[v, seed] for seed in plan["seeds"]]
        summary[v] = {"seeds": plan["seeds"], "runs": rows}
        for metric in ("mae", "rmse"):
            values = [r["val"][metric] for r in rows]
            summary[v][metric] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
    contrasts = []
    for a, b in [("acmn-0-radial", "distance-radial"),
                 ("acmn-0-chemical-radial", "acmn-0-radial"),
                 ("acmn-4-radial", "acmn-0-chemical-radial"),
                 ("acmn-4-radial-long", "acmn-4-radial"),
                 ("acmn-4-mass-long", "acmn-4-radial-long")]:
        deltas = [reports[a, seed]["val"]["mae"] - reports[b, seed]["val"]["mae"] for seed in plan["seeds"]]
        contrasts.append({"candidate": a, "control": b, "paired_seed_mae_delta": deltas,
                          "mean_delta": statistics.mean(deltas)})
    return {"scope": plan["scope"], "source_commit": commit, "versions": versions,
            "plan": plan, "split_sha256": manifest["split_sha256"], "test": None,
            "results": summary, "contrasts": contrasts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", default="benchmarks/acmn_refinement.json")
    for flag in ("manifest", "inputs", "output"):
        p.add_argument("--" + flag, required=True)
    args = p.parse_args()
    result = aggregate(args.plan, args.manifest, args.inputs)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "refinement.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = ["# ACMN refinement — validation only, three seeds", "",
             "| Variant | MAE mean ± SD | RMSE mean ± SD | Parameters |",
             "|---|---:|---:|---:|"]
    for variant, r in sorted(result["results"].items(), key=lambda x: x[1]["mae"]["mean"]):
        mae, rmse = r["mae"], r["rmse"]
        lines.append(f"| {variant} | {mae['mean']:.5f} ± {mae['sample_sd']:.5f} | "
                     f"{rmse['mean']:.5f} ± {rmse['sample_sd']:.5f} | {r['runs'][0]['parameters']} |")
    lines += ["", "Validation only; SD across training seeds. No independent holdout result."]
    summary = "\n".join(lines) + "\n"
    (output / "refinement.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
