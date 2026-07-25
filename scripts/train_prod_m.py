#!/usr/bin/env python3
"""
Train a pointwise length predictor (2-layer MLP on Llama hidden states).

Two training modes (important for the report):

  --target median  (default)
      ProD-M labels: median of r samples. This is our addition (not in the main paper).

  --target single
      Main-paper LTR style: one noisy sample length per prompt.
      Usually saved as checkpoints/ltr_pointwise.pt.
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import load_labels
from src.metrics import mae
from src.prod_m import (
    ProDMPredictor,
    length_to_bin,
    load_hidden,
    make_bins,
    save_prod_m,
)
from src.utils import load_config, resolve_llm


def length_for_target(record, target):
    """Pick the supervision length for this prompt."""
    if target == "single":
        if record.single_sample_length:
            return record.single_sample_length
        if record.sample_lengths:
            return record.sample_lengths[0]
        return record.output_length
    return record.output_length  # median from labeling


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/live_run.yaml")
    parser.add_argument("--labels", default="data/processed/prod_labels.json")
    parser.add_argument("--output", default="checkpoints/prod_m.pt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument(
        "--target",
        choices=("median", "single"),
        default="median",
        help="median = ProD-M (ours); single = main-paper LTR labels",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    llm_info = resolve_llm(cfg)
    num_epochs = args.epochs or cfg["prod_m"]["epochs"]

    records, meta = load_labels(args.labels)
    mode_name = "ProD-M / ours" if args.target == "median" else "main-paper style LTR"
    print(f"Loaded {len(records)} labeled prompts")
    print(f"Training target: {args.target} ({mode_name})")

    bin_edges = make_bins(cfg["prod_m"]["max_length"], cfg["prod_m"]["num_bins"])
    bin_labels = torch.tensor(
        [length_to_bin(length_for_target(rec, args.target), bin_edges) for rec in records],
        dtype=torch.long,
    )

    hidden_path = meta.get("hidden_states_path", "data/processed/prod_hidden.pt")
    if not os.path.exists(hidden_path):
        print(f"ERROR: missing hidden states at {hidden_path}")
        sys.exit(1)

    features = load_hidden(hidden_path)
    print(f"Hidden states: {tuple(features.shape)}")

    train_loader = DataLoader(
        TensorDataset(features, bin_labels),
        batch_size=cfg["prod_m"]["batch_size"],
        shuffle=True,
    )

    model = ProDMPredictor(
        features.shape[1],
        cfg["prod_m"]["num_bins"],
        bin_edges,
    ).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["prod_m"]["learning_rate"])
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(num_epochs):
        running_loss = 0.0
        num_batches = 0
        for batch_feats, batch_labels in tqdm(
            train_loader, desc=f"epoch {epoch + 1}/{num_epochs}"
        ):
            batch_feats = batch_feats.to(args.device)
            batch_labels = batch_labels.to(args.device)

            loss = criterion(model(batch_feats), batch_labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            num_batches += 1

        avg_loss = running_loss / max(num_batches, 1)
        print(f"epoch {epoch + 1} loss={avg_loss:.4f}")

    predicted_lengths = model.predict_lengths(features.to(args.device))
    # evaluate against median lengths (stable target used in the ProD-M writeup)
    median_lengths = [rec.output_length for rec in records]
    mae_tokens = mae(median_lengths, predicted_lengths)
    print(f"MAE vs median lengths: {mae_tokens:.2f} tokens")

    save_prod_m(
        model,
        args.output,
        meta={
            "llm": llm_info["model"],
            "mae_vs_median": mae_tokens,
            "train_target": args.target,
        },
    )
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
