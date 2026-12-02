"""Train an independently implemented baseline; the test split is opt-in."""
import argparse
import csv
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch_geometric
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from geomol.data import TARGETS, file_sha256, load_qm9
from geomol.models import MODEL_NAMES, LINEAR_NAMES, make_model
from geomol.training import seed_all, run_epoch, fit_neural


def revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--protocol", choices=("t036", "full"), default="t036")
    parser.add_argument("--model", choices=MODEL_NAMES, required=True)
    parser.add_argument("--target", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--weight-decay", type=float, default=1e-8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cache-samples", action="store_true",
                        help="Cache validated train/val samples in RAM")
    parser.add_argument("--smoke", action="store_true", help="128 train + 64 val; not a benchmark")
    parser.add_argument("--evaluate-test", action="store_true", help="Only after settings are frozen")
    args = parser.parse_args()
    if args.smoke and args.evaluate_test:
        parser.error("Smoke runs cannot evaluate the test set")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if not (0 <= args.target < len(TARGETS)):
        parser.error("Invalid target")
    epochs = args.epochs if args.epochs is not None else (25 if args.model == "t036-invariant" else 100)
    lr = args.lr if args.lr is not None else (2e-4 if args.model == "t036-invariant" else 3e-4)
    batch_size = args.batch_size if args.batch_size is not None else (32 if args.device == "cpu" else 256)
    if args.smoke:
        epochs = 1
    if min(epochs, batch_size, args.width) < 1 or lr <= 0 or args.weight_decay < 0:
        parser.error("Invalid training hyperparameters")
    if args.layers is not None and args.layers < 1:
        parser.error("layers must be positive")
    seed_all(args.seed)
    device = torch.device(args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    subsets, manifest = load_qm9(args.root, args.manifest, args.protocol, args.target)
    if args.smoke:
        subsets["train"] = Subset(subsets["train"], range(128))
        subsets["val"] = Subset(subsets["val"], range(64))
    if args.cache_samples:
        for name in ("train", "val"):
            subsets[name] = [subsets[name][i] for i in range(len(subsets[name]))]
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {name: DataLoader(subsets[name], batch_size=batch_size,
                                shuffle=name == "train",
                                generator=generator if name == "train" else None)
               for name in ("train", "val")}
    model = make_model(args.model, args.width, args.layers).to(device)
    checkpoint = output / "best.pt"
    start = time.perf_counter()
    if args.model in LINEAR_NAMES:
        model.fit(loaders["train"], device)
        torch.save(model.state_dict(), checkpoint)
        history, best_epoch = [], None
    else:
        history, best_epoch = fit_neural(model, loaders["train"], loaders["val"], device,
                                         epochs, lr, args.weight_decay, checkpoint)
    if device.type == "cuda":
        torch.cuda.synchronize()
    training_seconds = time.perf_counter() - start
    val, rows = run_epoch(model, loaders["val"], device, collect=True)
    def write_predictions(name, records):
        with (output / (name + "_predictions.csv")).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["molecule_id", "prediction", "target"])
            writer.writerows(records)
    write_predictions("val", rows)
    test = None
    if args.evaluate_test:
        test_loader = DataLoader(subsets["test"], batch_size=batch_size, shuffle=False)
        test, rows = run_epoch(model, test_loader, device, collect=True)
        write_predictions("test", rows)
    report = {
        "scope": "real-QM9-smoke-not-benchmark" if args.smoke else "real-QM9",
        "config": vars(args), "resolved": {"epochs": epochs, "lr": lr, "batch_size": batch_size},
        "target": TARGETS[args.target], "seed": args.seed, "commit": revision(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "pyg": torch_geometric.__version__, "numpy": np.__version__},
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "torch_threads": torch.get_num_threads(),
        "split_sha256": manifest["split_sha256"], "processed_sha256": manifest["processed_sha256"],
        "train_n": len(subsets["train"]), "val_n": len(subsets["val"]),
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_seconds": training_seconds, "best_epoch": best_epoch,
        "checkpoint_sha256": file_sha256(checkpoint), "history": history, "val": val, "test": test,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"scope": report["scope"], "val": val, "test": test}, indent=2))

if __name__ == "__main__":
    main()
