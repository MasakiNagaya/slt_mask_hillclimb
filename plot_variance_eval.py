#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_variance_eval.py
Plot results from variance_eval.py (multi-base version).

Inputs (from --in_dir):
  - summary.csv  (required)
  - raw_losses.csv (optional; used for extra plots if present)

Outputs (to --out_dir):
  - std_vs_batches.png
  - mean_vs_batches.png
  - delta_vs_batches.png (only if --compare is given)
  - raw_scatter.png (only if raw_losses.csv exists and --plot_raw)

Usage
-----
# Basic (std + mean plots):
python3 plot_variance_eval.py --in_dir ./var_out --out_dir ./var_out/plots

# Compare two masks (delta plot):
python3 plot_variance_eval.py \
  --in_dir ./var_out --out_dir ./var_out/plots \
  --compare LFSS_init RANDOM_init

# Compare by partial match (if labels are long):
python3 plot_variance_eval.py \
  --in_dir ./var_out --out_dir ./var_out/plots \
  --compare_contains LFSS_init RANDOM_init

# Also plot raw replicate scatter (if raw_losses.csv exists):
python3 plot_variance_eval.py --in_dir ./var_out --out_dir ./var_out/plots --plot_raw
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _load_csvs(in_dir: Path):
    summary_path = in_dir / "summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"summary.csv not found in: {in_dir}")

    summary = pd.read_csv(summary_path)

    raw_path = in_dir / "raw_losses.csv"
    raw = None
    if raw_path.exists():
        raw = pd.read_csv(raw_path)

    return summary, raw


def _ensure_numeric(df: pd.DataFrame, cols):
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def _pick_mask_exact_or_contains(names, query, contains=False):
    if not contains:
        if query in names:
            return query
        return None
    # contains mode
    hits = [n for n in names if query in n]
    if len(hits) == 1:
        return hits[0]
    if len(hits) == 0:
        return None
    # If multiple hits, prefer shortest (often most specific), else first
    hits.sort(key=lambda s: (len(s), s))
    return hits[0]


def plot_std_vs_batches(summary: pd.DataFrame, out_path: Path):
    """
    Plot std_loss vs judge_batches (log x).
    """
    df = summary.copy()
    df = _ensure_numeric(df, ["judge_batches", "std_loss"])
    df = df.dropna(subset=["judge_batches", "std_loss"])

    # sort for line plotting
    df = df.sort_values(["mask", "judge_batches"])

    masks = df["mask"].unique().tolist()

    plt.figure()
    for m in masks:
        sub = df[df["mask"] == m]
        xs = sub["judge_batches"].to_numpy()
        ys = sub["std_loss"].to_numpy()
        plt.plot(xs, ys, marker="o", label=m)

    plt.xscale("log")
    plt.xlabel("judge_batches (B)")
    plt.ylabel("std of estimated loss")
    plt.title("Estimator noise (std) vs judge_batches")
    plt.grid(True, which="both", linestyle="-", linewidth=0.5, alpha=0.5)
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_mean_vs_batches(summary: pd.DataFrame, out_path: Path):
    """
    Plot mean_loss vs judge_batches with 95% CI half-width error bars.
    """
    df = summary.copy()
    df = _ensure_numeric(df, ["judge_batches", "mean_loss", "ci95_half"])
    df = df.dropna(subset=["judge_batches", "mean_loss", "ci95_half"])
    df = df.sort_values(["mask", "judge_batches"])

    masks = df["mask"].unique().tolist()

    plt.figure()
    for m in masks:
        sub = df[df["mask"] == m]
        xs = sub["judge_batches"].to_numpy()
        ys = sub["mean_loss"].to_numpy()
        es = sub["ci95_half"].to_numpy()
        plt.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=m)

    plt.xscale("log")
    plt.xlabel("judge_batches (B)")
    plt.ylabel("mean estimated loss (±95% CI)")
    plt.title("Estimated loss vs judge_batches")
    plt.grid(True, which="both", linestyle="-", linewidth=0.5, alpha=0.5)
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_delta_vs_batches(
    summary: pd.DataFrame,
    out_path: Path,
    mask_a: str,
    mask_b: str,
    use_contains: bool = False,
):
    """
    For two masks A, B:
      delta(B - A) = mean_loss(B) - mean_loss(A)
      SE(delta) ≈ sqrt(sdA^2 + sdB^2) / sqrt(R)
      95% CI half ≈ 1.96 * SE(delta)

    This directly supports the “effect size vs estimator noise” argument in Ch.4.
    """
    df = summary.copy()
    df = _ensure_numeric(df, ["judge_batches", "mean_loss", "std_loss", "repeats"])
    df = df.dropna(subset=["judge_batches", "mean_loss", "std_loss", "repeats"])

    names = df["mask"].unique().tolist()
    a = _pick_mask_exact_or_contains(names, mask_a, contains=use_contains)
    b = _pick_mask_exact_or_contains(names, mask_b, contains=use_contains)
    if a is None:
        raise ValueError(f"Mask '{mask_a}' not found (contains={use_contains}). Available: {names}")
    if b is None:
        raise ValueError(f"Mask '{mask_b}' not found (contains={use_contains}). Available: {names}")

    da = df[df["mask"] == a].set_index("judge_batches")
    db = df[df["mask"] == b].set_index("judge_batches")

    common_B = sorted(set(da.index.tolist()).intersection(set(db.index.tolist())))
    if not common_B:
        raise ValueError(f"No common judge_batches between '{a}' and '{b}'")

    xs = []
    delta = []
    ci = []
    zscore = []

    for B in common_B:
        ma = float(da.loc[B, "mean_loss"])
        mb = float(db.loc[B, "mean_loss"])
        sda = float(da.loc[B, "std_loss"])
        sdb = float(db.loc[B, "std_loss"])
        Ra = int(da.loc[B, "repeats"])
        Rb = int(db.loc[B, "repeats"])
        R = min(Ra, Rb)

        d = mb - ma
        se = (np.sqrt(sda * sda + sdb * sdb) / np.sqrt(max(R, 1)))
        ci_half = 1.96 * se if np.isfinite(se) else np.nan
        z = d / se if se > 0 else np.nan

        xs.append(B)
        delta.append(d)
        ci.append(ci_half)
        zscore.append(z)

    xs = np.array(xs, dtype=float)
    delta = np.array(delta, dtype=float)
    ci = np.array(ci, dtype=float)

    plt.figure()
    plt.errorbar(xs, delta, yerr=ci, marker="o", capsize=3)
    plt.axhline(0.0, linewidth=1.0)
    plt.xscale("log")
    plt.xlabel("judge_batches (B)")
    plt.ylabel(f"Δ mean_loss = mean({b}) - mean({a}) (±95% CI)")
    plt.title("Effect size vs estimator noise (delta of mean loss)")
    plt.grid(True, which="both", linestyle="-", linewidth=0.5, alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_raw_scatter(raw: pd.DataFrame, out_path: Path):
    """
    Optional: scatter of raw replicate losses vs judge_batches for each mask.
    This is a quick sanity visualization (not strictly necessary for the thesis).
    """
    df = raw.copy()
    df = _ensure_numeric(df, ["judge_batches", "rep", "loss"])
    df = df.dropna(subset=["judge_batches", "rep", "loss"])

    masks = df["mask"].unique().tolist()

    plt.figure()
    for m in masks:
        sub = df[df["mask"] == m]
        # jitter x slightly so points don't overlap completely
        xs = sub["judge_batches"].to_numpy(dtype=float)
        jitter = (np.random.rand(xs.size) - 0.5) * 0.08
        # jitter in log-space effect: scale by x
        xj = xs * (1.0 + jitter)
        ys = sub["loss"].to_numpy(dtype=float)
        plt.scatter(xj, ys, s=8, alpha=0.4, label=m)

    plt.xscale("log")
    plt.xlabel("judge_batches (B)")
    plt.ylabel("raw estimated loss")
    plt.title("Raw replicate losses (scatter)")
    plt.grid(True, which="both", linestyle="-", linewidth=0.5, alpha=0.5)
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", type=str, required=True, help="Directory containing summary.csv (and optionally raw_losses.csv)")
    ap.add_argument("--out_dir", type=str, required=True, help="Output directory for plots")

    # Compare two masks for delta plot
    ap.add_argument("--compare", nargs=2, default=None, metavar=("MASK_A", "MASK_B"),
                    help="Exact mask labels to compare (delta = B - A)")
    ap.add_argument("--compare_contains", nargs=2, default=None, metavar=("SUBSTR_A", "SUBSTR_B"),
                    help="Use substring match for mask labels (delta = B - A)")

    ap.add_argument("--plot_raw", action="store_true", help="If raw_losses.csv exists, also plot raw scatter")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary, raw = _load_csvs(in_dir)

    # Standard plots
    plot_std_vs_batches(summary, out_dir / "std_vs_batches.png")
    plot_mean_vs_batches(summary, out_dir / "mean_vs_batches.png")

    # Delta plot
    if args.compare is not None:
        a, b = args.compare
        plot_delta_vs_batches(summary, out_dir / "delta_vs_batches.png", a, b, use_contains=False)

    if args.compare_contains is not None:
        a, b = args.compare_contains
        plot_delta_vs_batches(summary, out_dir / "delta_vs_batches.png", a, b, use_contains=True)

    # Raw scatter
    if args.plot_raw and raw is not None:
        plot_raw_scatter(raw, out_dir / "raw_scatter.png")

    print(f"[plot_variance_eval] saved plots to: {out_dir}")


if __name__ == "__main__":
    main()
