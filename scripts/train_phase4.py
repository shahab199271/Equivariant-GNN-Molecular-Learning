"""Phase 4 controlled comparison; never evaluates the test split."""
import argparse
import csv
import json
import platform
import time
from pathlib import Path

import torch
import torch_geometric
import numpy as np
from torch_geometric.loader import DataLoader

from geomol.comparison import make_comparison
from geomol.data import load_qm9, file_sha256
from geomol.training import seed_all, fit_neural, run_epoch
from scripts.benchmark_t036 import read_json, verify_manifest, check_predictions, require
from scripts.train_baseline import revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "manifest", "variant", "output"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--plan", default="benchmarks/phase4_comparison.json")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    plan = read_json(args.plan)
    require(args.variant in plan["variants"], "Unregistered variant")
    require(args.seed in plan["seeds"], "Unregistered seed")
    spec = plan["variants"][args.variant]
    reference = read_json("benchmarks/t036_plan.json")
    subsets, manifest = load_qm9(args.root, args.manifest, plan["protocol"], plan["target_index"])
    verify_manifest(reference, manifest)
    seed_all(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested accelerator is unavailable")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    train = [subsets["train"][i] for i in range(len(subsets["train"]))]
    val = [subsets["val"][i] for i in range(len(subsets["val"]))]
    batch = plan["batch_size"]
    calib = DataLoader(train, batch_size=batch, shuffle=False)
    train_loader = DataLoader(train, batch_size=batch, shuffle=True,
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val, batch_size=batch, shuffle=False)
    model = make_comparison(spec).to(device)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    require(abs(parameters - plan["reference_parameters"]) / plan["reference_parameters"] <= plan["parameter_tolerance"], "Parameter budget mismatch")
    model.calibrate(calib, device)
    prior_metrics = None
    if model.radial is not None:
        prior_metrics, _ = run_epoch(model.radial, val_loader, device)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    scale = float(model.scale.item())
    start = time.perf_counter()
    checkpoint = output / "best.pt"
    history, best = fit_neural(model, train_loader, val_loader, device, plan["epochs"],
                               plan["lr"], plan["weight_decay"], checkpoint, loss_scale=scale, schedule=plan["schedule"])
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else None
    metrics, rows = run_epoch(model, val_loader, device, collect=True)
    predictions = output / "val_predictions.csv"
    with predictions.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["molecule_id", "prediction", "target"])
        writer.writerows(rows)
    check_predictions(predictions, manifest["ids"]["val"], metrics)
    report = {"scope": plan["scope"], "variant": args.variant, "seed": args.seed, "plan": plan,
              "plan_sha256": file_sha256(args.plan), "commit": revision(),
              "split_sha256": manifest["split_sha256"], "processed_sha256": manifest["processed_sha256"],
              "versions": {"torch": torch.__version__, "pyg": torch_geometric.__version__,
                           "numpy": np.__version__, "python": platform.python_version()},
              "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "train_n": len(train), "val_n": len(val), "test": None,
              "calibration_offset": model.offset.item(), "calibration_scale": scale,
              "device": str(device), "accelerator": torch.cuda.get_device_name() if device.type == "cuda" else None,
              "cuda_version": torch.version.cuda, "hip_version": torch.version.hip,
              "peak_device_bytes": peak, "train_seconds": elapsed, "best_epoch": best, "history": history, "val": metrics,
              "prior_val": prior_metrics,
              "checkpoint_sha256": file_sha256(checkpoint)}
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in ("variant", "seed", "parameters", "best_epoch", "val", "prior_val", "test")}, indent=2))


if __name__ == "__main__":
    main()
