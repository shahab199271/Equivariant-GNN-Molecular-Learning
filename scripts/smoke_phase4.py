"""Run a real-data, validation-only smoke on the frozen T036 split.

This is not a benchmark: fixed 128 train / 64 validation and one epoch.
"""
import argparse
import json
from pathlib import Path
import tempfile
import torch
from torch_geometric.loader import DataLoader
from geomol.comparison import make_comparison
from geomol.data import load_qm9
from geomol.training import seed_all, fit_neural, run_epoch
from scripts.benchmark_t036 import read_json, verify_manifest, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Accelerator unavailable")
    device = torch.device(args.device)
    plan = read_json("benchmarks/phase4_comparison.json")
    subsets, manifest = load_qm9(args.root, args.manifest, "t036", 5)
    verify_manifest(read_json("benchmarks/t036_plan.json"), manifest)
    train = [subsets["train"][i] for i in range(128)]
    val = [subsets["val"][i] for i in range(64)]
    rows = []
    for name, spec in plan["variants"].items():
        seed_all(42)
        model = make_comparison(spec).to(device)
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        require(abs(count-plan["reference_parameters"])/plan["reference_parameters"] <=
                plan["parameter_tolerance"], "Parameter budget mismatch")
        cal = DataLoader(train, batch_size=32, shuffle=False)
        tr = DataLoader(train, batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(42))
        va = DataLoader(val, batch_size=32, shuffle=False)
        model.calibrate(cal, device)
        with tempfile.TemporaryDirectory() as tmp:
            history, best = fit_neural(model, tr, va, device, 1, plan["lr"],
                                       plan["weight_decay"], Path(tmp)/"best.pt",
                                       loss_scale=float(model.scale.item()))
        metrics, _ = run_epoch(model, va, device)
        require(metrics["n"] == 64 and history[0]["train"]["n"] == 128 and best == 1,
                "Incomplete smoke")
        rows.append({"variant": name, "parameters": count, "validation": metrics})
    print(json.dumps({"scope": "smoke only; no accuracy claim", "device": str(device),
                      "train_n": 128, "val_n": 64, "epochs": 1, "test": None,
                      "results": rows}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
