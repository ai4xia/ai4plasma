#!/usr/bin/env python3
"""Evaluate general_v12, control_k2, and random_k2to4 on k=1..8, sliding, and indep B/D."""
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from data.masking import make_fixed_validation_mask
from data.vpic_hdf5_dataset import VPICWindowDataset
from evaluate_generalization_validation import _build_geom_mask
from evaluate_phase_d_sliding_pilot import SLIDE_STEPS, load_model
from train_masked_unet3d import build_sliding_reuse_input, sample_sliding_window_pair
from visualize_mask_patterns_unet3d import normalize, predict_masked_fields

OUT = Path("evaluations/general_v12_multistep_recursive_training_20261128")
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    prev_dir = Path("evaluations/general_v12_final_analysis_20261128")
    ref_dir = Path("evaluations/adaptive_abcd_254ep_20261125/generalization_validation/data")
    manifest = json.loads((ref_dir / "independent_test_manifest.json").read_text())
    runs_60: List[str] = manifest["runs"]
    runs_30: List[str] = [r for i, r in enumerate(runs_60) if (i % 6) < 3]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = {
        "general_v12": Path("runs/multi_beta_gkl_v12_general_adaptive_abcd_cosine256_fromscratch_20261127/final.pt"),
        "control_k2": Path("runs/general_v12_recursive_control_k2/final.pt"),
        "random_k2to4": Path("runs/general_v12_recursive_random_k2to4/final.pt"),
    }
    models: Dict[str, torch.nn.Module] = {}
    mean = std = None
    for name, p in ckpts.items():
        m, mn, sd, _ = load_model(p, device)
        models[name] = m
        if mean is None:
            mean, std = mn, sd

    ds = VPICWindowDataset(
        h5_dir=Path("/pscratch/sd/b/binxia/VPIC_PPPL_HDF5_by_beta_official2500_none_compat"),
        betas=[0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2],
        delta_t=24,
        stride_t=2,
        layout="C T X Z",
        include_runs=set(runs_60),
    )
    T, X, Z = 24, 154, 62
    dummy = torch.zeros((1, 4, T, X, Z), device=device, dtype=torch.float32)
    mask_a, _ = make_fixed_validation_mask("spatial_random", dummy.shape, device=device, dtype=torch.float32)
    mask_b, _ = make_fixed_validation_mask("temporal_random", dummy.shape, device=device, dtype=torch.float32)
    unobs_a = mask_a[0] < 0.5
    unobs_b = mask_b[0] < 0.5

    # 1. Recursive k=1..8 (evaluate up to k=8 where L >= 24 + 7*|s|, and k=1..4 where L >= 24 + 3*|s|)
    rows_rec = []
    for r_idx, rname in enumerate(runs_60):
        L = ds.get_run_length(rname)
        beta_v = float(rname.split("_")[0].replace("beta", ""))
        full_norm = normalize(ds.get_run_slice(rname, 0, L).unsqueeze(0).to(device), mean, std)
        for s in (1, -1, 6, -6, 12, -12, 24, -24):
            if L < 24 + 3 * abs(s):
                continue
            max_k = min(8, 1 + (L - 24) // abs(s))
            start_0 = 0 if s > 0 else (L - 24)
            gn = torch.Generator("cpu").manual_seed(49999 + r_idx * 100 + s + 10)
            all_n = torch.randn((1, 4, L, X, Z), generator=gn, dtype=torch.float32).to(device)
            for mname, mod in models.items():
                pp = pv = None
                for k in range(max_k):
                    tk = start_0 + k * s
                    wk = full_norm[:, :, tk : tk + 24]
                    nk = all_n[:, :, tk : tk + 24]
                    if k == 0:
                        iv = 1.0 - mask_a
                        ik = torch.cat([torch.where(iv > 0.5, nk, wk), iv], dim=1)
                    else:
                        ik, _ = build_sliding_reuse_input(wk, mask_a, pp, pv, slide_step=s, noise_b=nk, reuse_gradient_scale=0.0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pk, vk = mod(ik)
                    sq = (pk[0].float() - wk[0]).square()
                    vf = vk[0].float()
                    row = {
                        "run_name": rname, "beta": beta_v, "model": mname, "slide_step": s, "rollout_step": k + 1,
                        "unobs_mse": float(sq[unobs_a].mean().item()),
                        "unobs_var": float(vf[unobs_a].mean().item()),
                        "mag_unobs_mse": float(sq[:3][unobs_a[:3]].mean().item()),
                        "mag_unobs_var": float(vf[:3][unobs_a[:3]].mean().item()),
                        "density_unobs_mse": float(sq[3][unobs_a[3]].mean().item()),
                        "density_unobs_var": float(vf[3][unobs_a[3]].mean().item()),
                    }
                    for ci, cn in enumerate(("Bx", "By", "Bz", "Density")):
                        row[f"{cn}_mse"] = float(sq[ci][unobs_a[ci]].mean().item())
                        row[f"{cn}_var"] = float(vf[ci][unobs_a[ci]].mean().item())
                    rows_rec.append(row)
                    pp, pv = pk, vk
    df_rec = pd.DataFrame(rows_rec)
    df_rec.to_csv(OUT / "recursive_depth_comparison.csv", index=False)
    print("Done 1: recursive k=1..8")

    # Save per_channel_uncertainty.csv summary
    ch_rows = []
    for k in (1, 2, 3, 4, 5, 6, 8):
        sub_k = df_rec[df_rec["rollout_step"] == k]
        for mname in ("general_v12", "control_k2", "random_k2to4"):
            sm = sub_k[sub_k["model"] == mname]
            if len(sm) == 0:
                continue
            for cn in ("Bx", "By", "Bz", "Density"):
                mse_m = float(sm[f"{cn}_mse"].mean())
                var_m = float(sm[f"{cn}_var"].mean())
                ch_rows.append({
                    "rollout_step": k, "model": mname, "channel": cn, "n_trajectories": len(sm),
                    "mse": mse_m, "var": var_m, "var_mse_ratio": var_m / mse_m,
                })
    pd.DataFrame(ch_rows).to_csv(OUT / "per_channel_uncertainty.csv", index=False)

    # 2. Bidirectional sliding on 60 runs (control_k2 and random_k2to4; reuse general_v12)
    rows_sl = []
    for r_idx, rname in enumerate(runs_60):
        L = ds.get_run_length(rname)
        beta_v = float(rname.split("_")[0].replace("beta", ""))
        for s in SLIDE_STEPS:
            t_a = max(0, min((L - T) // 2, L - T - s))
            g_w = torch.Generator("cpu").manual_seed(35678 + r_idx * 100 + s + 30)
            wa, wb, _, _ = sample_sliding_window_pair(ds, rname, t0_hint=t_a, slide_step=s, window_size=T, mean=mean, std=std, device=device, generator=g_w)
            wa, wb = wa.unsqueeze(0), wb.unsqueeze(0)
            gn = torch.Generator("cpu").manual_seed(35678 + r_idx * 1000 + s + 30)
            na = torch.randn(wa.shape, generator=gn, dtype=torch.float32).to(device)
            nb = torch.randn(wb.shape, generator=gn, dtype=torch.float32).to(device)
            for mname in ("control_k2", "random_k2to4"):
                mod = models[mname]
                pa, va = predict_masked_fields(mod, wa, mask_a, noise=na)
                ib, _ = build_sliding_reuse_input(wb, mask_b, pa, va, slide_step=s, noise_b=nb, reuse_gradient_scale=0.0)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    pb, vb = mod(ib)
                sq = (pb[0].float() - wb[0]).square()
                vf = vb[0].float()
                rows_sl.append({
                    "run_name": rname, "beta": beta_v, "model": mname, "slide_step": s,
                    "unobs_mse": float(sq[unobs_b].mean().item()),
                    "unobs_var": float(vf[unobs_b].mean().item()),
                    "mag_unobs_mse": float(sq[:3][unobs_b[:3]].mean().item()),
                    "density_unobs_mse": float(sq[3][unobs_b[3]].mean().item()),
                    "Bx_unobs_mse": float(sq[0][unobs_b[0]].mean().item()),
                    "Bz_unobs_mse": float(sq[2][unobs_b[2]].mean().item()),
                })
    df_sl_prev = pd.read_csv(prev_dir / "sliding_comparison.csv")
    df_sl_prev = df_sl_prev[df_sl_prev["model"] == "general_v12"]
    pd.concat([df_sl_prev, pd.DataFrame(rows_sl)], ignore_index=True).to_csv(OUT / "sliding_comparison.csv", index=False)
    print("Done 2: sliding comparison")

    # 3. Independent B/D geometry preservation on 30 runs (control_k2 and random_k2to4; reuse general_v12)
    geom_specs = [
        ("checkerboard", "shared", (50,)),
        ("checkerboard", "independent", (50,)),
        ("near_regular_grid", "independent", (10, 25, 50, 75)),
        ("alt_strided_grid", "independent", (10, 25, 50, 75)),
        ("jittered_grid", "independent", (10, 25, 50, 75)),
        ("uniform_random", "independent", (10, 25, 50, 75)),
    ]
    rows_g = []
    for r_idx, rname in enumerate(runs_30):
        L = ds.get_run_length(rname)
        t0 = max(0, (L - T) // 2)
        tgt = normalize(ds.get_run_slice(rname, t0, t0 + T).unsqueeze(0).to(device), mean, std)
        noise = torch.randn(tgt.shape, generator=torch.Generator("cpu").manual_seed(28000 + r_idx * 101), dtype=torch.float32).to(device)
        beta_v = float(rname.split("_")[0].replace("beta", ""))
        for geom, coupling, pcts in geom_specs:
            for pct in pcts:
                for s_i in range(2):
                    g_m = torch.Generator("cpu").manual_seed(29000 + r_idx * 37 + pct * 3 + s_i)
                    mask, n_vis = _build_geom_mask(geom, coupling, pct, X, Z, T, g_m, s_i, device)
                    unobs = mask[0] < 0.5
                    for mname in ("control_k2", "random_k2to4"):
                        pred, var = predict_masked_fields(models[mname], tgt, mask, noise=noise)
                        sq = (pred[0].float() - tgt[0]).square()
                        vf = var[0].float()
                        rows_g.append({
                            "run_name": rname, "beta": beta_v, "geometry": geom, "coupling": coupling,
                            "severity_pct": pct, "n_vis": n_vis, "seed_idx": s_i, "model": mname,
                            "Bx_hidden_mse": float(sq[0][unobs[0]].mean().item()),
                            "By_hidden_mse": float(sq[1][unobs[1]].mean().item()),
                            "Bz_hidden_mse": float(sq[2][unobs[2]].mean().item()),
                            "Density_hidden_mse": float(sq[3][unobs[3]].mean().item()),
                            "mag_hidden_mse": float(sq[:3][unobs[:3]].mean().item()),
                            "all_hidden_mse": float(sq[unobs].mean().item()),
                            "all_hidden_var": float(vf[unobs].mean().item()),
                        })
    df_g_prev = pd.read_csv(prev_dir / "independent_bd_geometry.csv")
    df_g_prev = df_g_prev[df_g_prev["model"] == "general_v12"]
    pd.concat([df_g_prev, pd.DataFrame(rows_g)], ignore_index=True).to_csv(OUT / "independent_bd_comparison.csv", index=False)
    ds.close()
    print("Done 3: independent B/D comparison!")


if __name__ == "__main__":
    main()
