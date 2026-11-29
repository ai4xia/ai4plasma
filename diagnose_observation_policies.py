#!/usr/bin/env python3
"""Audit physical-coordinate observation counts and evaluate Policy A/B/C on validation data."""
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from data.masking import _random_probe_plane, make_fixed_validation_mask
from data.vpic_hdf5_dataset import VPICWindowDataset
from evaluate_phase_d_sliding_pilot import load_model
from train_masked_unet3d import build_sliding_reuse_input, sample_training_mask
from visualize_mask_patterns_unet3d import normalize

OUT = Path("evaluations/recursive_observation_consistency_20261129")
OUT.mkdir(parents=True, exist_ok=True)


def _gkl(sq: torch.Tensor, vf: torch.Tensor) -> float:
    m_safe = sq.clamp_min(1e-8)
    v_safe = vf.clamp_min(1e-8)
    return float((m_safe * torch.log(m_safe / v_safe) - m_safe + v_safe).mean().item())


def _make_indep_bd_spatial_mask(b_pct: int, d_pct: int, T: int, X: int, Z: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    S = X * Z
    pb = _random_probe_plane(1, 1, X, Z, int(round(S * b_pct / 100.0)), gen)[0]
    pd_p = _random_probe_plane(1, 1, X, Z, int(round(S * d_pct / 100.0)), gen)[0]
    return torch.cat([pb.expand(1, 3, T, X, Z), pd_p.expand(1, 1, T, X, Z)], dim=1).to(device=device, dtype=torch.float32)


def _trace_k4_physical_coords(
    model: torch.nn.Module,
    ds: VPICWindowDataset,
    val_runs: List[str],
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
) -> pd.DataFrame:
    """Trace exact (c, t_abs, x, z) observation counts & reused-region MSE/Var for K=4."""
    T, X, Z = 24, 154, 62
    dummy = torch.zeros((1, 4, T, X, Z), device=device, dtype=torch.float32)
    pat_weights = {
        "spatial_random": 0.30,
        "spatial_grid": 0.25,
        "spatial_block": 0.15,
        "temporal_random": 0.15,
        "temporal_block": 0.15,
    }
    rows = []
    sample_runs = val_runs[:6]
    for r_idx, rname in enumerate(sample_runs):
        L = ds.get_run_length(rname)
        full_norm = normalize(ds.get_run_slice(rname, 0, L).unsqueeze(0).to(device), mean, std)
        for s in (1, 6, 12, 24):
            if L < T + 3 * s:
                continue
            gn = torch.Generator("cpu").manual_seed(71000 + r_idx * 100 + s)
            all_n = torch.randn((1, 4, L, X, Z), generator=gn, dtype=torch.float32).to(device)
            for pol_name in ("PolicyA_shared_fixed", "PolicyB_indep_50_50_fixed", "PolicyC_train_sampler_refreshed"):
                seen_ever = torch.zeros((4, L, X, Z), dtype=torch.bool, device=device)
                if pol_name == "PolicyA_shared_fixed":
                    fixed_m, _ = make_fixed_validation_mask("spatial_random", dummy.shape, device=device, dtype=torch.float32)
                elif pol_name == "PolicyB_indep_50_50_fixed":
                    gm = torch.Generator("cpu").manual_seed(72000 + r_idx * 17)
                    fixed_m = _make_indep_bd_spatial_mask(50, 50, T, X, Z, gm, device)
                else:
                    fixed_m = None

                pp = pv = None
                for k in range(4):
                    tk = k * s
                    wk = full_norm[:, :, tk : tk + T]
                    nk = all_n[:, :, tk : tk + T]
                    if fixed_m is not None:
                        mk = fixed_m
                    else:
                        mk = sample_training_mask(
                            wk, pat_weights, 0.05, 0.05, 0.05, 0.05,
                            interior_uniform_weight=0.50, diverse_spatial_grid=True, reject_joint_empty=True,
                        )[0]
                    obs_k = mk[0] > 0.5
                    prev_seen_slice = seen_ever[:, tk : tk + T]
                    n_obs = int(obs_k.sum().item())
                    n_new = int((obs_k & (~prev_seen_slice)).sum().item())
                    n_repeat = int((obs_k & prev_seen_slice).sum().item())
                    # Overlap region with k-1: frames 0 .. T-s-1 when k > 0 and s < T
                    if k > 0 and s < T:
                        ov_len = T - s
                        obs_ov = obs_k[:, :ov_len]
                        prev_ov = prev_seen_slice[:, :ov_len]
                        n_hidden_ov_revealed = int((obs_ov & (~prev_ov)).sum().item())
                    else:
                        n_hidden_ov_revealed = 0

                    seen_ever[:, tk : tk + T] |= obs_k
                    if k == 0:
                        iv = 1.0 - mk
                        ik = torch.cat([torch.where(iv > 0.5, nk, wk), iv], dim=1)
                    else:
                        ik, _ = build_sliding_reuse_input(wk, mk, pp, pv, slide_step=s, noise_b=nk, reuse_gradient_scale=0.0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pk, vk = model(ik)
                    sq = (pk[0].float() - wk[0]).square()
                    vf = vk[0].float()
                    unobs = ~obs_k
                    if k > 0 and s < T:
                        ov_unobs = unobs[:, : T - s]
                        reused_mse = float(sq[:, : T - s][ov_unobs].mean().item()) if ov_unobs.any() else float("nan")
                        reused_var = float(vf[:, : T - s][ov_unobs].mean().item()) if ov_unobs.any() else float("nan")
                    else:
                        reused_mse = float(sq[unobs].mean().item()) if unobs.any() else float("nan")
                        reused_var = float(vf[unobs].mean().item()) if unobs.any() else float("nan")
                    rows.append({
                        "run_name": rname, "policy": pol_name, "slide_step": s, "forward_k": k + 1,
                        "exact_obs_voxels": n_obs,
                        "genuinely_new_obs": n_new,
                        "repeated_obs": n_repeat,
                        "hidden_overlap_revealed": n_hidden_ov_revealed,
                        "cum_unique_obs": int(seen_ever.sum().item()),
                        "reused_unobs_mse": reused_mse,
                        "reused_unobs_var": reused_var,
                    })
                    pp, pv = pk, vk
    return pd.DataFrame(rows)


def main() -> None:
    split = json.loads(Path("split.json").read_text())
    val_all = split["val_runs"]
    by_beta: Dict[float, List[str]] = {}
    for r in val_all:
        b = float(str(r).split("_")[0].replace("beta", ""))
        by_beta.setdefault(b, []).append(str(r))
    val_20 = []
    for b in sorted(by_beta.keys()):
        val_20.extend(sorted(by_beta[b])[:2])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = Path("runs/general_v12_recursive_random_k2to4_extended/checkpoint_ep271.pt")
    model, mean, std, _ = load_model(ckpt, device)

    ds = VPICWindowDataset(
        h5_dir=Path("/pscratch/sd/b/binxia/VPIC_PPPL_HDF5_by_beta_official2500_none_compat"),
        betas=[0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2],
        delta_t=24, stride_t=2, layout="C T X Z", include_runs=set(val_20),
    )

    df_trace = _trace_k4_physical_coords(model, ds, val_20, mean, std, device)
    df_trace.to_csv(OUT / "observation_information_counts.csv", index=False)
    print("Done 1: observation_information_counts.csv")

    T, X, Z = 24, 154, 62
    dummy = torch.zeros((1, 4, T, X, Z), device=device, dtype=torch.float32)
    mask_shared, _ = make_fixed_validation_mask("spatial_random", dummy.shape, device=device, dtype=torch.float32)

    policies = [
        ("PolicyA_shared_50_50", "shared", 50, 50, False),
        ("PolicyB_indep_50_50", "indep_fixed", 50, 50, False),
        ("PolicyB_indep_50_5", "indep_fixed", 50, 5, False),
        ("PolicyB_indep_75_10", "indep_fixed", 75, 10, False),
        ("PolicyB_indep_5_5", "indep_fixed", 5, 5, False),
        ("PolicyC_refresh_50_50", "indep_refresh", 50, 50, True),
        ("PolicyC_refresh_50_5", "indep_refresh", 50, 5, True),
    ]
    depths_keep = {1, 2, 3, 4, 6, 8}
    raw_rows = []
    for r_idx, rname in enumerate(val_20):
        L = ds.get_run_length(rname)
        beta_v = float(rname.split("_")[0].replace("beta", ""))
        full_norm = normalize(ds.get_run_slice(rname, 0, L).unsqueeze(0).to(device), mean, std)
        for s in (1, -1, 6, -6, 12, -12, 24, -24):
            if L < T + 3 * abs(s):
                continue
            max_k = min(8, 1 + (L - T) // abs(s))
            start_0 = 0 if s > 0 else (L - T)
            gn = torch.Generator("cpu").manual_seed(81000 + r_idx * 100 + s + 10)
            all_n = torch.randn((1, 4, L, X, Z), generator=gn, dtype=torch.float32).to(device)
            for pol_name, ptype, b_pct, d_pct, refresh in policies:
                seen_ever = torch.zeros((4, L, X, Z), dtype=torch.bool, device=device)
                if ptype == "shared":
                    fixed_m = mask_shared
                elif ptype == "indep_fixed":
                    gm = torch.Generator("cpu").manual_seed(82000 + r_idx * 31 + b_pct * 7 + d_pct)
                    fixed_m = _make_indep_bd_spatial_mask(b_pct, d_pct, T, X, Z, gm, device)
                else:
                    fixed_m = None
                pp = pv = None
                for k in range(max_k):
                    tk = start_0 + k * s
                    wk = full_norm[:, :, tk : tk + T]
                    nk = all_n[:, :, tk : tk + T]
                    if fixed_m is not None:
                        mk = fixed_m
                    else:
                        gm = torch.Generator("cpu").manual_seed(83000 + r_idx * 97 + (s + 30) * 13 + k * 5 + b_pct)
                        mk = _make_indep_bd_spatial_mask(b_pct, d_pct, T, X, Z, gm, device)
                    obs_k = mk[0] > 0.5
                    n_new = int((obs_k & (~seen_ever[:, tk : tk + T])).sum().item())
                    seen_ever[:, tk : tk + T] |= obs_k
                    if k == 0:
                        iv = 1.0 - mk
                        ik = torch.cat([torch.where(iv > 0.5, nk, wk), iv], dim=1)
                    else:
                        ik, _ = build_sliding_reuse_input(wk, mk, pp, pv, slide_step=s, noise_b=nk, reuse_gradient_scale=0.0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pk, vk = model(ik)
                    kd = k + 1
                    if kd in depths_keep:
                        sq = (pk[0].float() - wk[0]).square()
                        vf = vk[0].float()
                        unobs = ~obs_k
                        row = {
                            "run_name": rname, "beta": beta_v, "policy": pol_name,
                            "b_pct": b_pct, "d_pct": d_pct, "slide_step": s, "abs_s": abs(s),
                            "rollout_step": kd,
                            "overlap_frac": max(0.0, (T - abs(s)) / float(T)) if kd > 1 else 0.0,
                            "new_obs_frac": n_new / float(4 * T * X * Z),
                            "cum_unique_obs": int(seen_ever.sum().item()),
                            "unobs_mse": float(sq[unobs].mean().item()),
                            "unobs_var": float(vf[unobs].mean().item()),
                            "unobs_gkl": _gkl(sq[unobs], vf[unobs]),
                            "mag_mse": float(sq[:3][unobs[:3]].mean().item()),
                            "mag_var": float(vf[:3][unobs[:3]].mean().item()),
                            "mag_gkl": _gkl(sq[:3][unobs[:3]], vf[:3][unobs[:3]]),
                            "Density_mse": float(sq[3][unobs[3]].mean().item()),
                            "Density_var": float(vf[3][unobs[3]].mean().item()),
                            "Density_gkl": _gkl(sq[3][unobs[3]], vf[3][unobs[3]]),
                        }
                        for ci, cn in enumerate(("Bx", "By", "Bz")):
                            row[f"{cn}_mse"] = float(sq[ci][unobs[ci]].mean().item())
                            row[f"{cn}_var"] = float(vf[ci][unobs[ci]].mean().item())
                        raw_rows.append(row)
                    pp, pv = pk, vk

    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(OUT / "raw_policy_abc_validation.csv", index=False)

    # Aggregate baseline_policy_comparison.csv
    agg = df_raw.groupby(["policy", "rollout_step"], as_index=False).agg(
        n_traj=("unobs_mse", "count"),
        mse=("unobs_mse", "mean"),
        var=("unobs_var", "mean"),
        gkl=("unobs_gkl", "mean"),
        mag_mse=("mag_mse", "mean"),
        mag_var=("mag_var", "mean"),
        mag_gkl=("mag_gkl", "mean"),
        Density_mse=("Density_mse", "mean"),
        Density_var=("Density_var", "mean"),
        Density_gkl=("Density_gkl", "mean"),
        cum_unique_obs=("cum_unique_obs", "mean"),
    )
    agg["var_mse_ratio"] = agg["var"] / agg["mse"]
    agg["mag_var_mse"] = agg["mag_var"] / agg["mag_mse"]
    agg["Density_var_mse"] = agg["Density_var"] / agg["Density_mse"]
    agg.to_csv(OUT / "baseline_policy_comparison.csv", index=False)

    # Compute MSE(k)/MSE(k-1) and Var(k)/Var(k-1) for recursive_variance_decay.csv
    dec_rows = []
    for (pol, abs_s), sub in df_raw.groupby(["policy", "abs_s"]):
        by_k = sub.groupby("rollout_step")[["unobs_mse", "unobs_var", "unobs_gkl", "new_obs_frac", "overlap_frac"]].mean()
        for k in (2, 3, 4, 6, 8):
            prev_k = {2: 1, 3: 2, 4: 3, 6: 4, 8: 6}[k]
            if k not in by_k.index or prev_k not in by_k.index:
                continue
            dec_rows.append({
                "policy": pol, "abs_s": abs_s, "rollout_step": k, "prev_step": prev_k,
                "overlap_frac": float(by_k.loc[k, "overlap_frac"]),
                "new_obs_frac": float(by_k.loc[k, "new_obs_frac"]),
                "mse_ratio_k_over_prev": float(by_k.loc[k, "unobs_mse"] / by_k.loc[prev_k, "unobs_mse"]),
                "var_ratio_k_over_prev": float(by_k.loc[k, "unobs_var"] / by_k.loc[prev_k, "unobs_var"]),
                "var_mse_ratio": float(by_k.loc[k, "unobs_var"] / by_k.loc[k, "unobs_mse"]),
                "gkl": float(by_k.loc[k, "unobs_gkl"]),
            })
    pd.DataFrame(dec_rows).to_csv(OUT / "recursive_variance_decay.csv", index=False)
    ds.close()
    print("Done 2: baseline_policy_comparison.csv & recursive_variance_decay.csv")


if __name__ == "__main__":
    main()
