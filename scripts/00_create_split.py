"""
00_create_split.py — Create 60/40 SFT/GRPO index split
=======================================================
Loads vqa_rad_sft_train_full.json, shuffles with fixed seed,
writes split_indices.json for use by 01_sft_train.py and 02_grpo_train.py.

Usage:
    python 00_create_split.py --json vqa_rad_sft_train_full.json --seed 42
"""

import json
import argparse
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default="vqa_rad_sft_v2_train.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sft-ratio", type=float, default=0.60)
    parser.add_argument("--output", default="split_indices.json")
    args = parser.parse_args()

    with open(args.json) as f:
        data = json.load(f)

    N = len(data)
    indices = list(range(N))
    random.seed(args.seed)
    random.shuffle(indices)

    split = int(N * args.sft_ratio)
    sft_idx  = sorted(indices[:split])
    grpo_idx = sorted(indices[split:])

    out = {"sft": sft_idx, "grpo": grpo_idx, "total": N, "seed": args.seed}
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)

    print(f"Total samples : {N}")
    print(f"SFT  split    : {len(sft_idx)} ({len(sft_idx)/N:.0%})")
    print(f"GRPO split    : {len(grpo_idx)} ({len(grpo_idx)/N:.0%})")
    print(f"Written to    : {args.output}")


if __name__ == "__main__":
    main()
