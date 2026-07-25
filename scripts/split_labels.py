#!/usr/bin/env python3
"""
Split a labeled file into train / test for held-out evaluation.

Example (12000 labeled prompts -> 10000 train + 2000 test):

  python scripts/split_labels.py \\
    --labels data/processed/all_labels.json \\
    --hidden data/processed/all_hidden.pt \\
    --train-n 10000 --test-n 2000
"""

from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import load_labels, save_labels
from src.prod_m import load_hidden, save_hidden


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", default="data/processed/all_labels.json")
    parser.add_argument("--hidden", default="data/processed/all_hidden.pt")
    parser.add_argument("--train-n", type=int, default=10000)
    parser.add_argument("--test-n", type=int, default=2000)
    parser.add_argument("--train-labels", default="data/processed/train_labels.json")
    parser.add_argument("--train-hidden", default="data/processed/train_hidden.pt")
    parser.add_argument("--test-labels", default="data/processed/test_labels.json")
    parser.add_argument("--test-hidden", default="data/processed/test_hidden.pt")
    args = parser.parse_args()

    records, meta = load_labels(args.labels)
    hidden = load_hidden(args.hidden)
    n = min(len(records), hidden.shape[0])
    records = records[:n]
    hidden = hidden[:n]

    need = args.train_n + args.test_n
    if n < need:
        print(f"ERROR: only {n} labeled prompts, need {need} (train={args.train_n} + test={args.test_n})")
        sys.exit(1)

    train_recs = records[: args.train_n]
    test_recs = records[args.train_n : args.train_n + args.test_n]
    train_h = hidden[: args.train_n]
    test_h = hidden[args.train_n : args.train_n + args.test_n]

    train_meta = {
        **meta,
        "split": "train",
        "hidden_states_path": args.train_hidden,
        "n": len(train_recs),
    }
    test_meta = {
        **meta,
        "split": "test",
        "hidden_states_path": args.test_hidden,
        "n": len(test_recs),
    }

    save_hidden(args.train_hidden, train_h)
    save_hidden(args.test_hidden, test_h)
    save_labels(args.train_labels, train_recs, meta=train_meta, hidden_path=args.train_hidden)
    save_labels(args.test_labels, test_recs, meta=test_meta, hidden_path=args.test_hidden)

    print(f"Train: {len(train_recs)} -> {args.train_labels}")
    print(f"Test:  {len(test_recs)} -> {args.test_labels}")
    print("Train on train_*, evaluate on test_* only (held-out).")


if __name__ == "__main__":
    main()
