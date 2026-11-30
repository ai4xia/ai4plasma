#!/usr/bin/env python3
"""Controlled paired evaluation of the 12-epoch Phase D sliding pilot vs. v11 baseline."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy import stats

from data.masking import (
    FIXED_VALIDATION_PATTERNS,
    full_mse_loss,
    make_fixed_validation_mask,
)
from data.vpic_hdf5_dataset import VPICWindowDataset, load_fixed_split
from models.unet3d import UNet3D
from train_masked_unet3d import (
    build_sliding_reuse_input,
    sample_sliding_window_pair,
)
from visualize_mask_patterns_unet3d import normalize, predict_masked_fields

SLIDE_STEPS = (0, 1, -1, 6, -6, 12, -12, 18, -18, 24, -24)


def load_model(ckpt_path: Path, device: torch.device) -> Tuple[torch.nn.Module, torch.Tensor, torch.Tensor, Dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = ckpt["args"]
    model = UNet3D(
        in_channels=8,
        out_channels=4,
        base_channels=int(args["base_channels"]),
        channel_mults=tuple(args["channel_mults"]),
        architecture=str(args["model_version"]),
        use_attention=bool(args["use_attention"]),
        spatial_only_pooling=bool(args["spatial_only_pooling"]),
        uncertainty_aware=bool(args["uncertainty_aware"]),
        variance_head_type=str(args.get("variance_head_type", "linear")),
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    mean = torch.tensor(ckpt["stats"]["mean"], dtype=torch.float32, device=device).view(1, 4, 1, 1, 1)
    std = torch.tensor(ckpt["stats"]["std"], dtype=torch.float32, device=device).view(1, 4, 1, 1, 1)
    return model, mean, std, ckpt


def paired_stats(v_base: Sequence[float], v_pilot: Sequence[float], higher_is_better: bool = False) -> Dict:
    a = np.asarray(list(v_base), dtype=np.float64)
    b = np.asarray(list(v_pilot), dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    n = int(a.size)
    if n == 0:
        return {"n_runs": 0}
    diff = b - a
    ma, mb = float(np.mean(a)), float(np.mean(b))
    med_a, med_b = float(np.median(a)), float(np.median(b))
    rel_pct = float((mb - ma) / abs(ma) * 100.0) if abs(ma) > 1e-15 else float("nan")
    imp = int(np.sum(diff > 1e-15)) if higher_is_better else int(np.sum(diff < -1e-15))
    deg = int(np.sum(diff < -1e-15)) if higher_is_better else int(np.sum(diff > 1e-15))
    try:
        pval = float(stats.wilcoxon(diff).pvalue) if (n >= 5 and np.any(np.abs(diff) > 1e-15)) else float("nan")
    except Exception:
        pval = float("nan")
    return {
        "n_runs": n,
        "v11_mean": ma,
        "pilot_mean": mb,
        "v11_median": med_a,
        "pilot_median": med_b,
        "abs_diff": float(np.mean(diff)),
        "rel_change_pct": rel_pct,
        "runs_improved": imp,
        "runs_degraded": deg,
        "p_wilcoxon": pval,
    }


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 10 or np.std(x) < 1e-15 or np.std(y) < 1e-15:
        return float("nan")
    return float(stats.spearmanr(x, y).statistic)


def select_stratified_test_runs(dataset: VPICWindowDataset, test_runs: Sequence[str], runs_per_beta: int = 3, min_length: int = 48) -> List[str]:
    by_beta: Dict[str, List[str]] = {}
    for r in sorted(test_runs):
        if r not in dataset.run_file_indices:
            continue
        if dataset.get_run_length(r) < min_length:
            continue
        b_tag = r.split("_")[0]
        by_beta.setdefault(b_tag, []).append(r)
    selected: List[str] = []
    for b_tag in sorted(by_beta):
        selected.extend(by_beta[b_tag][:runs_per_beta])
    return selected


@torch.no_grad()
def evaluate_part_a_standard(
    models: Dict[str, torch.nn.Module],
    dataset: VPICWindowDataset,
    runs: Sequence[str],
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    seed: int = 4321,
) -> pd.DataFrame:
    """Evaluate 5 standardized masks on identical windows and noise."""
    rows = []
    dummy = torch.zeros((1, 4, 24, 154, 62), device=device, dtype=torch.float32)
    masks = [make_fixed_validation_mask(p, dummy.shape, device=device, dtype=torch.float32)[0] for p in FIXED_VALIDATION_PATTERNS]
    stacked_masks = torch.cat(masks, dim=0)  # (5, 4, 24, 154, 62)

    for r_idx, rname in enumerate(runs):
        L = dataset.get_run_length(rname)
        t0 = max(0, (L - 24) // 2)
        phys = dataset.get_run_slice(rname, t0, t0 + 24).unsqueeze(0).to(device)
        tgt = normalize(phys, mean, std)
        g = torch.Generator(device="cpu").manual_seed(seed + r_idx * 101)
        noise = torch.randn(tgt.shape, generator=g, dtype=torch.float32).to(device)
        stacked_tgt = tgt.expand(len(FIXED_VALIDATION_PATTERNS), -1, -1, -1, -1)

        for mname, model in models.items():
            pred, var = predict_masked_fields(model, stacked_tgt, stacked_masks, noise=noise)
            pred, var = pred.float(), var.float()
            for p_idx, pat in enumerate(FIXED_VALIDATION_PATTERNS):
                m_i = stacked_masks[p_idx:p_idx + 1]
                p_i = pred[p_idx:p_idx + 1]
                v_i = var[p_idx:p_idx + 1]
                unobs = (m_i[0] < 0.5)
                sq_err_all = (p_i[0] - tgt[0]).square()
                overall_mse = float(sq_err_all.mean().item())
                val_mse = float(full_mse_loss(p_i, tgt, m_i).item())
                density_mse_unobs = float((p_i[0, 3] - tgt[0, 3]).square()[unobs[3]].mean().item())
                density_var_unobs = float(v_i[0, 3][unobs[3]].mean().item())
                all_mse_unobs = float(sq_err_all[unobs].mean().item())
                all_var_unobs = float(v_i[0][unobs].mean().item())
                # Subsample 4096 voxels for fast Spearman rank correlation
                u_np = v_i[0, 3][unobs[3]].cpu().numpy().ravel()
                e_np = (p_i[0, 3] - tgt[0, 3]).square()[unobs[3]].cpu().numpy().ravel()
                step_sub = max(1, u_np.size // 4096)
                sp_r = _safe_spearman(u_np[::step_sub], e_np[::step_sub])
                rows.append({
                    "run_name": rname,
                    "model": mname,
                    "pattern": pat,
                    "overall_mse": overall_mse,
                    "validate_style_mse": val_mse,
                    "density_mse_unobs": density_mse_unobs,
                    "density_var_unobs": density_var_unobs,
                    "density_u_over_mse": density_var_unobs / (density_mse_unobs + 1e-12),
                    "all_mse_unobs": all_mse_unobs,
                    "all_var_unobs": all_var_unobs,
                    "spearman_r": sp_r,
                })
    return pd.DataFrame(rows)


@torch.no_grad()
def evaluate_part_b_sliding(
    models: Dict[str, torch.nn.Module],
    dataset: VPICWindowDataset,
    runs: Sequence[str],
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    seed: int = 5678,
) -> pd.DataFrame:
    """Evaluate two-forward bidirectional sliding steps s in {0, +-1, +-6, +-12, +-18, +-24}."""
    rows = []
    dummy = torch.zeros((1, 4, 24, 154, 62), device=device, dtype=torch.float32)
    mask_a, _ = make_fixed_validation_mask("spatial_random", dummy.shape, device=device, dtype=torch.float32)
    mask_b, _ = make_fixed_validation_mask("temporal_random", dummy.shape, device=device, dtype=torch.float32)
    unobs_b = (mask_b[0] < 0.5)
    unobs_d = unobs_b[3]

    for r_idx, rname in enumerate(runs):
        L = dataset.get_run_length(rname)
        for s in SLIDE_STEPS:
            # Deterministic valid t_a in [0, L-24] such that t_b in [0, L-24]
            t_a = (L - 24) // 2
            if t_a + s < 0:
                t_a = -s
            elif t_a + s > L - 24:
                t_a = (L - 24) - s
            g_win = torch.Generator(device="cpu").manual_seed(seed + r_idx * 100 + s + 30)
            win_a, win_b, _, _ = sample_sliding_window_pair(
                dataset, rname, t0_hint=t_a, slide_step=s, window_size=24,
                mean=mean, std=std, device=device, generator=g_win,
            )
            win_a = win_a.unsqueeze(0)
            win_b = win_b.unsqueeze(0)

            g_noise = torch.Generator(device="cpu").manual_seed(seed + r_idx * 1000 + s + 30)
            noise_a = torch.randn(win_a.shape, generator=g_noise, dtype=torch.float32).to(device)
            noise_b = torch.randn(win_b.shape, generator=g_noise, dtype=torch.float32).to(device)

            for mname, model in models.items():
                pred_a, var_a = predict_masked_fields(model, win_a, mask_a, noise=noise_a)
                inp_b, exact_b = build_sliding_reuse_input(
                    win_b, mask_b, pred_a, var_a, slide_step=s,
                    noise_b=noise_b, reuse_gradient_scale=0.0,
                )
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                    pred_b, var_b = model(inp_b)
                pred_b, var_b = pred_b.float(), var_b.float()

                sq_err = (pred_b[0] - win_b[0]).square()
                overall_mse = float(sq_err.mean().item())
                unobs_mse = float(sq_err[unobs_b].mean().item())
                unobs_var = float(var_b[0][unobs_b].mean().item())
                d_mse = float(sq_err[3][unobs_d].mean().item())
                d_var = float(var_b[0, 3][unobs_d].mean().item())
                u_np = var_b[0, 3][unobs_d].cpu().numpy().ravel()
                e_np = sq_err[3][unobs_d].cpu().numpy().ravel()
                step_sub = max(1, u_np.size // 4096)
                sp_r = _safe_spearman(u_np[::step_sub], e_np[::step_sub])
                rows.append({
                    "run_name": rname,
                    "model": mname,
                    "slide_step": s,
                    "overall_mse": overall_mse,
                    "unobs_mse": unobs_mse,
                    "unobs_var": unobs_var,
                    "u_over_mse": unobs_var / (unobs_mse + 1e-12),
                    "density_unobs_mse": d_mse,
                    "density_unobs_var": d_var,
                    "density_u_over_mse": d_var / (d_mse + 1e-12),
                    "spearman_r": sp_r,
                })
    return pd.DataFrame(rows)


@torch.no_grad()
def evaluate_part_b_accumulation(
    models: Dict[str, torch.nn.Module],
    dataset: VPICWindowDataset,
    runs: Sequence[str],
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    n_steps: int = 4,
    seed: int = 9999,
) -> pd.DataFrame:
    """Evaluate multi-step successive sliding error accumulation for s in {+1, -1, +6, -6}."""
    rows = []
    # Use runs with L >= 48 (4 * 6 + 24 = 48 frames max span)
    long_runs = [r for r in runs if dataset.get_run_length(r) >= 48]
    dummy = torch.zeros((1, 4, 24, 154, 62), device=device, dtype=torch.float32)
    mask, _ = make_fixed_validation_mask("spatial_random", dummy.shape, device=device, dtype=torch.float32)
    unobs = (mask[0] < 0.5)

    for r_idx, rname in enumerate(long_runs):
        L = dataset.get_run_length(rname)
        phys = dataset.get_run_slice(rname, 0, L).unsqueeze(0).to(device)
        full_norm = normalize(phys, mean, std)

        for s in (1, -1, 6, -6):
            start_0 = 0 if s > 0 else (L - 24)
            g_noise = torch.Generator(device="cpu").manual_seed(seed + r_idx * 100 + s + 10)
            all_noise = torch.randn((1, 4, L, 154, 62), generator=g_noise, dtype=torch.float32).to(device)

            for mname, model in models.items():
                prev_pred = None
                prev_var = None
                for k in range(n_steps):
                    t_k = start_0 + k * s
                    win_k = full_norm[:, :, t_k:t_k + 24]
                    noise_k = all_noise[:, :, t_k:t_k + 24]
                    if k == 0:
                        iv = 1.0 - mask
                        inp_k = torch.cat([torch.where(iv > 0.5, noise_k, win_k), iv], dim=1)
                    else:
                        inp_k, _ = build_sliding_reuse_input(
                            win_k, mask, prev_pred, prev_var, slide_step=s,
                            noise_b=noise_k, reuse_gradient_scale=0.0,
                        )
                    with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=torch.bfloat16):
                        pred_k, var_k = model(inp_k)
                    pred_k, var_k = pred_k.float(), var_k.float()
                    sq_err = (pred_k[0] - win_k[0]).square()
                    unobs_mse = float(sq_err[unobs].mean().item())
                    unobs_var = float(var_k[0][unobs].mean().item())
                    rows.append({
                        "run_name": rname,
                        "model": mname,
                        "slide_step": s,
                        "rollout_step": k + 1,
                        "unobs_mse": unobs_mse,
                        "unobs_var": unobs_var,
                        "u_over_mse": unobs_var / (unobs_mse + 1e-12),
                    })
                    prev_pred, prev_var = pred_k, var_k
    return pd.DataFrame(rows)


def plot_figures(df_a: pd.DataFrame, df_b: pd.DataFrame, df_acc: pd.DataFrame, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {"v11": "#1F77B4", "pilot": "#D62728"}
    labels = {"v11": "Baseline v11 (256 ep)", "pilot": "Phase D Sliding Pilot (12 ep)"}

    # Fig 1: Standard 5-mask reconstruction
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    x = np.arange(len(FIXED_VALIDATION_PATTERNS))
    w = 0.35
    for idx, mname in enumerate(("v11", "pilot")):
        vals = [df_a[(df_a["model"] == mname) & (df_a["pattern"] == p)]["overall_mse"].mean() for p in FIXED_VALIDATION_PATTERNS]
        ax.bar(x + (idx - 0.5) * w, vals, w, label=labels[mname], color=colors[mname], alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels([p.replace("_", "\n") for p in FIXED_VALIDATION_PATTERNS])
    ax.set_ylabel("Standardized Overall MSE")
    ax.set_title("Part A: Standard 5-Mask Reconstruction (30 Held-Out Test Runs)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_standard_5mask.png", dpi=220)
    plt.close(fig)

    # Fig 2: Bidirectional sliding MSE & u/MSE ratio
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2))
    steps_sorted = sorted(SLIDE_STEPS)
    for mname in ("v11", "pilot"):
        sub = df_b[df_b["model"] == mname]
        mses = [sub[sub["slide_step"] == s]["unobs_mse"].mean() for s in steps_sorted]
        ratios = [sub[sub["slide_step"] == s]["u_over_mse"].mean() for s in steps_sorted]
        axes[0].plot(steps_sorted, mses, marker="o", lw=2.0, color=colors[mname], label=labels[mname])
        axes[1].plot(steps_sorted, ratios, marker="s", lw=2.0, color=colors[mname], label=labels[mname])
    axes[0].axvline(0, color="0.5", ls=":", lw=1.0)
    axes[0].set_title("Part B: Bidirectional Sliding Unobserved MSE")
    axes[0].set_xlabel("Slide step s")
    axes[0].set_ylabel("Unobserved MSE")
    axes[0].grid(True, ls=":", alpha=0.45)
    axes[0].legend(frameon=True)

    axes[1].axhline(1.0, color="k", ls="--", lw=1.2, label="Ideal calibration (u/MSE = 1)")
    axes[1].axvline(0, color="0.5", ls=":", lw=1.0)
    axes[1].set_title("Part C: Uncertainty Calibration Ratio (u / MSE)")
    axes[1].set_xlabel("Slide step s")
    axes[1].set_ylabel("Predicted Variance / Actual MSE")
    axes[1].grid(True, ls=":", alpha=0.45)
    axes[1].legend(frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_sliding_mse_and_calibration.png", dpi=220)
    plt.close(fig)

    # Fig 3: Multi-step successive sliding error accumulation
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.6), sharey=True)
    for ax, s in zip(axes, (1, -1, 6, -6)):
        for mname in ("v11", "pilot"):
            sub = df_acc[(df_acc["model"] == mname) & (df_acc["slide_step"] == s)]
            ks = sorted(sub["rollout_step"].unique())
            mses = [sub[sub["rollout_step"] == k]["unobs_mse"].mean() for k in ks]
            ax.plot(ks, mses, marker="o", lw=2.0, color=colors[mname], label=labels[mname])
        ax.set_title(f"Successive slide s = {s:+d}")
        ax.set_xlabel("Successive step k")
        ax.set_xticks([1, 2, 3, 4])
        ax.grid(True, ls=":", alpha=0.45)
    axes[0].set_ylabel("Unobserved MSE")
    axes[0].legend(frameon=True, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_error_accumulation.png", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v11-ckpt", type=Path, default=Path("runs/multi_beta_gkl_v11_fromscratch_256ep_20261122/final.pt"))
    parser.add_argument("--pilot-ckpt", type=Path, default=Path("runs/multi_beta_gkl_v11_phase_d_sliding_pilot_12ep_ddp_20261124/final.pt"))
    parser.add_argument("--h5-dir", type=Path, default=Path("/pscratch/sd/b/binxia/VPIC_PPPL_HDF5_by_beta_official2500_none_compat"))
    parser.add_argument("--out-dir", type=Path, default=Path("evaluations/phase_d_sliding_pilot_12ep_20261124"))
    parser.add_argument("--runs-per-beta", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    v11_model, mean, std, _ = load_model(args.v11_ckpt, device)
    pilot_model, _, _, _ = load_model(args.pilot_ckpt, device)
    models = {"v11": v11_model, "pilot": pilot_model}

    split = load_fixed_split()
    test_runs = sorted(split["test_runs"])
    dataset = VPICWindowDataset(
        h5_dir=args.h5_dir,
        betas=[0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2],
        delta_t=24, stride_t=2, layout="C T X Z", include_runs=set(test_runs),
    )
    selected_runs = select_stratified_test_runs(dataset, test_runs, runs_per_beta=args.runs_per_beta, min_length=48)
    print(f"Evaluating on {len(selected_runs)} stratified held-out test runs (length >= 48) on {device}...")

    df_a = evaluate_part_a_standard(models, dataset, selected_runs, mean, std, device)
    df_b = evaluate_part_b_sliding(models, dataset, selected_runs, mean, std, device)
    df_acc = evaluate_part_b_accumulation(models, dataset, selected_runs, mean, std, device)
    dataset.close()

    df_a.to_csv(data_dir / "part_a_standard_5mask.csv", index=False)
    df_b.to_csv(data_dir / "part_b_sliding.csv", index=False)
    df_acc.to_csv(data_dir / "part_b_accumulation.csv", index=False)

    # Compute paired stats summary
    summary = {"n_runs": len(selected_runs), "runs": selected_runs, "part_a": {}, "part_b": {}, "part_b_acc": {}}
    for pat in list(FIXED_VALIDATION_PATTERNS) + ["AGGREGATE"]:
        if pat == "AGGREGATE":
            g_v = df_a[df_a["model"] == "v11"].groupby("run_name")[["overall_mse", "density_mse_unobs", "density_var_unobs", "density_u_over_mse", "spearman_r"]].mean()
            g_p = df_a[df_a["model"] == "pilot"].groupby("run_name")[["overall_mse", "density_mse_unobs", "density_var_unobs", "density_u_over_mse", "spearman_r"]].mean()
        else:
            g_v = df_a[(df_a["model"] == "v11") & (df_a["pattern"] == pat)].set_index("run_name")
            g_p = df_a[(df_a["model"] == "pilot") & (df_a["pattern"] == pat)].set_index("run_name")
        common = sorted(set(g_v.index) & set(g_p.index))
        summary["part_a"][pat] = {
            "overall_mse": paired_stats(g_v.loc[common, "overall_mse"], g_p.loc[common, "overall_mse"]),
            "density_mse_unobs": paired_stats(g_v.loc[common, "density_mse_unobs"], g_p.loc[common, "density_mse_unobs"]),
            "density_var_unobs": paired_stats(g_v.loc[common, "density_var_unobs"], g_p.loc[common, "density_var_unobs"]),
            "density_u_over_mse": paired_stats(g_v.loc[common, "density_u_over_mse"], g_p.loc[common, "density_u_over_mse"]),
            "spearman_r": paired_stats(g_v.loc[common, "spearman_r"], g_p.loc[common, "spearman_r"], higher_is_better=True),
        }

    for s in SLIDE_STEPS:
        g_v = df_b[(df_b["model"] == "v11") & (df_b["slide_step"] == s)].set_index("run_name")
        g_p = df_b[(df_b["model"] == "pilot") & (df_b["slide_step"] == s)].set_index("run_name")
        common = sorted(set(g_v.index) & set(g_p.index))
        summary["part_b"][str(s)] = {
            "unobs_mse": paired_stats(g_v.loc[common, "unobs_mse"], g_p.loc[common, "unobs_mse"]),
            "unobs_var": paired_stats(g_v.loc[common, "unobs_var"], g_p.loc[common, "unobs_var"]),
            "u_over_mse": paired_stats(g_v.loc[common, "u_over_mse"], g_p.loc[common, "u_over_mse"]),
            "spearman_r": paired_stats(g_v.loc[common, "spearman_r"], g_p.loc[common, "spearman_r"], higher_is_better=True),
        }

    for s in (1, -1, 6, -6):
        summary["part_b_acc"][str(s)] = {}
        for k in (1, 2, 3, 4):
            g_v = df_acc[(df_acc["model"] == "v11") & (df_acc["slide_step"] == s) & (df_acc["rollout_step"] == k)].set_index("run_name")
            g_p = df_acc[(df_acc["model"] == "pilot") & (df_acc["slide_step"] == s) & (df_acc["rollout_step"] == k)].set_index("run_name")
            common = sorted(set(g_v.index) & set(g_p.index))
            summary["part_b_acc"][str(s)][f"step_{k}"] = {
                "unobs_mse": paired_stats(g_v.loc[common, "unobs_mse"], g_p.loc[common, "unobs_mse"]),
                "u_over_mse": paired_stats(g_v.loc[common, "u_over_mse"], g_p.loc[common, "u_over_mse"]),
            }

    (data_dir / "paired_summary.json").write_text(json.dumps(summary, indent=2))
    plot_figures(df_a, df_b, df_acc, args.out_dir / "figures")
    print("Saved all evaluation CSVs, JSON, and figures to", args.out_dir)


if __name__ == "__main__":
    main()
