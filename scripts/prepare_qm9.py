"""Prepare and freeze a real QM9 split; no model training."""
import argparse
import json
from geomol.data import load_qm9, TARGETS

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--protocol", choices=("t036", "full"), default="t036")
    parser.add_argument("--target", type=int, default=5)
    args = parser.parse_args()
    subsets, manifest = load_qm9(args.root, args.manifest, args.protocol, args.target)
    print(json.dumps({"target": TARGETS[args.target],
                      "sizes": {k: len(v) for k, v in subsets.items()},
                      "split_sha256": manifest["split_sha256"],
                      "processed_sha256": manifest["processed_sha256"]}, indent=2))

if __name__ == "__main__":
    main()
