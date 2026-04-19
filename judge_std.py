#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import random
import numpy as np
import torch
import torch.nn as nn

from common import get_model, get_dataloader


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def l_judge_hc_style(model: nn.Module,
                     train_loader,
                     device: str,
                     judge_batches: int) -> float:
    """
    HC 実装と同じ定義:
      - 各ミニバッチで CE(reduction='mean') を計算（=バッチ平均損失）
      - それを judge_batches 個分足して judge_batches で割る（=バッチ平均の平均）
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="mean")

    it = iter(train_loader)
    total = 0.0
    for _ in range(judge_batches):
        x, t = next(it)  # StopIteration なら judge_batches を減らす
        x = x.to(device, non_blocking=True)
        t = t.to(device, non_blocking=True)

        out = model(x)
        loss = criterion(out, t)  # scalar
        total += float(loss.item())

    return total / judge_batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", type=str, default="mnist_fc")
    ap.add_argument("--ckpt", type=str, default="/home/mnagaya/Research/le4_img/exp8-HC-mnist/scores/SKC-0_R0.pt", help="state_dict path (optional)")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--judge_batches", type=int, default=64)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    seed_all(args.seed)
    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"

    # model
    model = get_model(args.model_name)
    if args.ckpt:
        state = torch.load(args.ckpt, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)

    model.to(device)
    model.eval()

    vals = []
    for t in range(args.trials):
        # trial ごとに再現可能な別 shuffle にする
        seed_all(args.seed + 1000 + t)

        train_loader, _ = get_dataloader(args.model_name, batch_size=args.batch_size)
        lj = l_judge_hc_style(model, train_loader, device=device, judge_batches=args.judge_batches)
        vals.append(lj)

        if (t + 1) % max(1, args.trials // 10) == 0:
            print(f"trial {t+1}/{args.trials}: L_judge={lj:.6f}")

    vals = np.asarray(vals, dtype=np.float64)
    mean = float(vals.mean())
    std = float(vals.std(ddof=1)) if len(vals) >= 2 else 0.0

    print("\n=== L_judge (HC-style) resampling stats ===")
    # print(f"model_name    : {args.model_name}")
    # print(f"batch_size    : {args.batch_size}")
    print(f"judge_batches : {args.judge_batches}")
    # print(f"trials        : {args.trials}")
    print(f"mean          : {mean:.10f}")
    print(f"std(ddof=1)   : {std:.10f}")


if __name__ == "__main__":
    main()
