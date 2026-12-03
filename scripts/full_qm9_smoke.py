"""Real-data, multi-target integration smoke. No independent test evaluation."""
import argparse
import json
from pathlib import Path
import torch
from torch_geometric.loader import DataLoader

from geomol.data import TARGETS, file_sha256
from geomol.full_qm9 import load_full_qm9, PROPERTY_INDICES
from geomol.multiproperty import MultiPropertyNet, evaluate
from geomol.training import seed_all
from scripts.train_baseline import revision


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("root","manifest","output"):
        p.add_argument("--"+flag, required=True)
    args = p.parse_args()
    subsets, manifest = load_full_qm9(args.root,args.manifest)
    seed_all(42)
    device = torch.device("cpu")
    train = [subsets["train"][i] for i in range(128)]
    val = [subsets["val"][i] for i in range(64)]
    train_loader = DataLoader(train,batch_size=16,shuffle=True,
                              generator=torch.Generator().manual_seed(42))
    calib = DataLoader(train,batch_size=16,shuffle=False)
    val_loader = DataLoader(val,batch_size=16,shuffle=False)
    model = MultiPropertyNet(width=32, layers=2, channels=4).to(device)
    model.calibrate(calib,device)
    before = evaluate(model,val_loader,device)
    optimizer = torch.optim.Adam(model.parameters(),lr=2e-4)
    history = []
    for epoch in range(1,3):
        model.train()
        for data in train_loader:
            data = data.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.normalized_loss(data)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite normalized loss")
            loss.backward()
            if any(p.grad is None or not torch.isfinite(p.grad).all()
                   for p in model.parameters() if p.requires_grad):
                raise FloatingPointError("Missing/nonfinite gradient")
            optimizer.step()
        history.append({"epoch":epoch,"validation":evaluate(model,val_loader,device)})
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    checkpoint = out/"smoke.pt"
    torch.save(model.state_dict(),checkpoint)
    report = {"scope":"real-full-QM9-multi-property-smoke-not-benchmark",
              "protocol":manifest["protocol"],"commit":revision(),
              "seed":42,"targets":[TARGETS[i] for i in PROPERTY_INDICES],
              "split_sizes":{k:len(v) for k,v in manifest["ids"].items()},
              "split_sha256":manifest["split_sha256"],"processed_sha256":manifest["processed_sha256"],
              "historical_t036_sha256":manifest["historical_t036_sha256"],
              "train_n":128,"val_n":64,"test":None,
              "train_ids":[int(x.molecule_id.item()) for x in train],
              "val_ids":[int(x.molecule_id.item()) for x in val],
              "parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),
              "train_offsets":model.offset.tolist(),"train_scales":model.scale.tolist(),
              "initial_validation":before,"history":history,
              "checkpoint_sha256":file_sha256(checkpoint)}
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:report[k] for k in ("scope","split_sizes","split_sha256",
                   "train_n","val_n","targets","history","test")},indent=2))


if __name__ == "__main__":
    main()
