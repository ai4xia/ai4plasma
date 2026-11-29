#!/usr/bin/env python3
"""Generate epoch_recursive_validation.csv and validation plots from recursive_val_history.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RUN_DIR = Path("runs/general_v12_recursive_random_k2to4_extended")
OUT = Path("evaluations/general_v12_recursive_k2to4_extended_final_analysis_20261128")
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    data = json.loads((RUN_DIR / "recursive_val_history.json").read_text())
    rows = []
    for entry in data:
        ep = int(entry["epoch"])
        steps = int(entry.get("successful_optimizer_steps", 0))
        fwds = int(entry.get("multistep_total_forwards", 0))
        for k in (1, 2, 3, 4):
            d = entry["depths"][str(k)]
            row = {
                "epoch": ep,
                "successful_optimizer_steps": steps,
                "multistep_total_forwards": fwds,
                "depth_k": k,
                "n_traj": int(d["n_traj"]),
                "mse": float(d["mse"]),
                "var": float(d["var"]),
                "var_mse_ratio": float(d["var_mse_ratio"]),
                "gkl": float(d["gkl"]),
            }
            for key in (
                "Bx_mse", "Bx_var_mse", "By_mse", "By_var_mse",
                "Bz_mse", "Bz_var_mse", "Density_mse", "Density_var_mse",
                "short_s1_6_mse", "short_s1_6_var_mse",
                "fresh_s24_mse", "fresh_s24_var_mse",
                "high_beta_mse", "high_beta_var_mse",
            ):
                row[key] = float(d[key])
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "epoch_recursive_validation.csv", index=False)

    # Plot 1: epoch_recursive_validation.png (Var/MSE, GKL, MSE across ep 269..281)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True)
    colors = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c", 4: "#d62728"}
    for k in (1, 2, 3, 4):
        sub = df[df["depth_k"] == k].sort_values("epoch")
        axes[0].plot(sub["epoch"], sub["var_mse_ratio"], marker="o", ms=4, color=colors[k], label=f"k={k}")
        axes[1].plot(sub["epoch"], sub["gkl"], marker="o", ms=4, color=colors[k], label=f"k={k}")
        axes[2].plot(sub["epoch"], sub["mse"], marker="o", ms=4, color=colors[k], label=f"k={k}")
    axes[0].axhline(1.0, color="black", linestyle="--", linewidth=1, alpha=0.7)
    axes[0].axvline(271, color="purple", linestyle=":", linewidth=1.2, label="ep271 (selected)")
    axes[1].axvline(271, color="purple", linestyle=":", linewidth=1.2)
    axes[2].axvline(271, color="purple", linestyle=":", linewidth=1.2)
    axes[0].set_title("Validation Var / MSE Ratio (k=1..4)")
    axes[1].set_title("Validation Generalized KL (k=1..4)")
    axes[2].set_title("Validation Reconstruction MSE (k=1..4)")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.set_xticks(range(269, 282, 2))
    axes[0].set_ylabel("Var / MSE")
    axes[1].set_ylabel("GKL")
    axes[2].set_ylabel("MSE")
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle("Extended K=2-4 Recursive Training: Per-Epoch Validation (20 runs, 116 traj/depth)")
    fig.tight_layout()
    fig.savefig(OUT / "epoch_recursive_validation.png", dpi=180)
    plt.close(fig)

    # Plot 2: variance_vs_mse_evolution.png (MSE vs Predicted Variance per depth + short_s1_6 vs fresh_s24)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for k in (1, 2, 3, 4):
        sub = df[df["depth_k"] == k].sort_values("epoch")
        axes[0].plot(sub["epoch"], sub["mse"], linestyle="-", marker="o", ms=3.5, color=colors[k], label=f"k={k} MSE")
        axes[0].plot(sub["epoch"], sub["var"], linestyle="--", marker="x", ms=4, color=colors[k], label=f"k={k} Var")
    axes[0].axvline(271, color="purple", linestyle=":", linewidth=1.2)
    axes[0].set_title("MSE vs Mean Predicted Variance by Depth")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Normalized Squared Units")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)

    for k in (2, 3, 4):
        sub = df[df["depth_k"] == k].sort_values("epoch")
        axes[1].plot(sub["epoch"], sub["short_s1_6_var_mse"], linestyle="-", marker="o", ms=3.5, color=colors[k], label=f"k={k} short |s|<=6")
        axes[1].plot(sub["epoch"], sub["fresh_s24_var_mse"], linestyle="--", marker="^", ms=3.5, color=colors[k], label=f"k={k} fresh |s|=24")
    axes[1].axhline(1.0, color="black", linestyle="--", linewidth=1, alpha=0.7)
    axes[1].axvline(271, color="purple", linestyle=":", linewidth=1.2)
    axes[1].set_title("Var / MSE: High-Overlap (|s|<=6) vs Fresh (|s|=24)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Var / MSE")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "variance_vs_mse_evolution.png", dpi=180)
    plt.close(fig)
    print("Saved epoch_recursive_validation.csv and validation plots.")


if __name__ == "__main__":
    main()
