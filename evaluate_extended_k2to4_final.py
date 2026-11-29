#!/usr/bin/env python3
"""Final held-out recursive (k=1..8) and independent B/D evaluation for extended K=2-4."""
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from data.masking import (
    _checkerboard_spatial_plane,
    _random_probe_plane,
    make_fixed_validation_mask,
)
from data.vpic_hdf5_dataset import VPICWindowDataset
from evaluate_generalization_validation import _build_geom_mask
from evaluate_phase_d_sliding_pilot import load_model
from train_masked_unet3d import build_sliding_reuse_input
from visualize_mask_patterns_unet3d import normalize, predict_masked_fields

OUT = Path("evaluations/general_v12_recursive_k2to4_extended_final_analysis_20261128")
OUT.mkdir(parents=True, exist_ok=True)


def _gkl(sq: torch.Tensor, vf: torch.Tensor) -> float:
    m_safe = sq.clamp_min(1e-8)
    v_safe = vf.clamp_min(1e-8)
    return float((m_safe * torch.log(m_safe / v_safe) - m_safe + v_safe).mean().item())


def main() -> None:
    ref_dir = Path("evaluations/adaptive_abcd_254ep_20261125/generalization_validation/data")
    manifest = json.loads((ref_dir / "independent_test_manifest.json").read_text())
    runs_60: List[str] = manifest["runs"]
    runs_30: List[str] = [r for i, r in enumerate(runs_60) if (i % 6) < 3]
    runs_20: List[str] = runs_60[:20]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = {
        "general_v12": Path("runs/multi_beta_gkl_v12_general_adaptive_abcd_cosine256_fromscratch_20261127/final.pt"),
        "random_k2to4": Path("runs/general_v12_recursive_random_k2to4/final.pt"),
        "extended_ep271": Path("runs/general_v12_recursive_random_k2to4_extended/checkpoint_ep271.pt"),
        "extended_ep281": Path("runs/general_v12_recursive_random_k2to4_extended/final.pt"),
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
    S = X * Z
    dummy = torch.zeros((1, 4, T, X, Z), device=device, dtype=torch.float32)
    mask_a, _ = make_fixed_validation_mask("spatial_random", dummy.shape, device=device, dtype=torch.float32)
    unobs_a = mask_a[0] < 0.5

    # 1. Held-out recursive k=1..8 (60 runs, identical seeds/masks as evaluate_multistep_continuations.py)
    rows_rec = []
    rel_store: Dict[tuple, tuple] = {}
    runs_20_set = set(runs_20)
    for mname in models:
        for kd in (1, 2, 4, 8):
            rel_store[(mname, kd)] = ([], [])

    for r_idx, rname in enumerate(runs_60):
        L = ds.get_run_length(rname)
        beta_v = float(rname.split("_")[0].replace("beta", ""))
        full_norm = normalize(ds.get_run_slice(rname, 0, L).unsqueeze(0).to(device), mean, std)
        in_20 = rname in runs_20_set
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
                        ik, _ = build_sliding_reuse_input(
                            wk, mask_a, pp, pv, slide_step=s, noise_b=nk, reuse_gradient_scale=0.0
                        )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pk, vk = mod(ik)
                    sq = (pk[0].float() - wk[0]).square()
                    vf = vk[0].float()
                    kd = k + 1
                    row = {
                        "run_name": rname,
                        "beta": beta_v,
                        "model": mname,
                        "slide_step": s,
                        "rollout_step": kd,
                        "unobs_mse": float(sq[unobs_a].mean().item()),
                        "unobs_var": float(vf[unobs_a].mean().item()),
                        "unobs_gkl": _gkl(sq[unobs_a], vf[unobs_a]),
                        "mag_unobs_mse": float(sq[:3][unobs_a[:3]].mean().item()),
                        "mag_unobs_var": float(vf[:3][unobs_a[:3]].mean().item()),
                        "density_unobs_mse": float(sq[3][unobs_a[3]].mean().item()),
                        "density_unobs_var": float(vf[3][unobs_a[3]].mean().item()),
                    }
                    for ci, cn in enumerate(("Bx", "By", "Bz", "Density")):
                        row[f"{cn}_mse"] = float(sq[ci][unobs_a[ci]].mean().item())
                        row[f"{cn}_var"] = float(vf[ci][unobs_a[ci]].mean().item())
                        row[f"{cn}_gkl"] = _gkl(sq[ci][unobs_a[ci]], vf[ci][unobs_a[ci]])
                    rows_rec.append(row)
                    if in_20 and kd in (1, 2, 4, 8):
                        rel_store[(mname, kd)][0].append(vf[unobs_a].detach().cpu().numpy())
                        rel_store[(mname, kd)][1].append(sq[unobs_a].detach().cpu().numpy())
                    pp, pv = pk, vk

    df_rec = pd.DataFrame(rows_rec)
    df_rec.to_csv(OUT / "raw_heldout_recursive_k1to8.csv", index=False)
    print("Done 1: raw_heldout_recursive_k1to8.csv", len(df_rec))

    rel_rows = []
    for (mname, kd), (v_list, e_list) in rel_store.items():
        if not v_list:
            continue
        v_cat = np.concatenate(v_list)
        e_cat = np.concatenate(e_list)
        qs = np.quantile(v_cat, np.linspace(0, 1, 11))
        for b in range(10):
            sel = (v_cat >= qs[b]) & (v_cat < qs[b + 1]) if b < 9 else (v_cat >= qs[b]) & (v_cat <= qs[b + 1])
            pv_m = float(v_cat[sel].mean())
            ee_m = float(e_cat[sel].mean())
            rel_rows.append({
                "model": mname, "rollout_step": kd, "bin": b,
                "pred_var": pv_m, "emp_sq_err": ee_m, "var_mse_ratio": pv_m / max(1e-12, ee_m),
            })
    pd.DataFrame(rel_rows).to_csv(OUT / "raw_heldout_reliability_bins.csv", index=False)
    print("Done 2: raw_heldout_reliability_bins.csv")

    # 2. Independent B/D geometry suite (30 runs, 2 seeds)
    geom_specs = [
        ("checkerboard", "independent", (50,)),
        ("checkerboard", "shared", (50,)),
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
                    for mname, mod in models.items():
                        pred, var = predict_masked_fields(mod, tgt, mask, noise=noise)
                        sq = (pred[0].float() - tgt[0]).square()
                        vf = var[0].float()
                        rows_g.append({
                            "run_name": rname, "beta": beta_v, "geometry": geom, "coupling": coupling,
                            "severity_pct": pct, "n_vis": n_vis, "seed_idx": s_i, "model": mname,
                            "mag_hidden_mse": float(sq[:3][unobs[:3]].mean().item()),
                            "Density_hidden_mse": float(sq[3][unobs[3]].mean().item()),
                            "all_hidden_mse": float(sq[unobs].mean().item()),
                            "all_hidden_var": float(vf[unobs].mean().item()),
                        })
    pd.DataFrame(rows_g).to_csv(OUT / "raw_independent_bd_geometries.csv", index=False)
    print("Done 3: raw_independent_bd_geometries.csv")

    # 3. Independent B/D probe-count & imbalanced regime suite (30 runs)
    pc_specs = [
        ("indep_rand_5_5", "independent_random", 5, 5),
        ("indep_rand_25_25", "independent_random", 25, 25),
        ("indep_rand_50_50", "independent_random", 50, 50),
        ("indep_rand_75_75", "independent_random", 75, 75),
        ("indep_rand_50_5_BgtD", "independent_random", 50, 5),
        ("indep_rand_75_10_BgtD", "independent_random", 75, 10),
        ("indep_rand_10_50_DgtB", "independent_random", 10, 50),
        ("indep_rand_5_50_DgtB", "independent_random", 5, 50),
        ("disjoint_cb_50_50", "disjoint", 50, 50),
        ("shared_cb_50_50", "shared", 50, 50),
    ]
    rows_pc = []
    for r_idx, rname in enumerate(runs_30):
        L = ds.get_run_length(rname)
        t0 = max(0, (L - T) // 2)
        tgt = normalize(ds.get_run_slice(rname, t0, t0 + T).unsqueeze(0).to(device), mean, std)
        noise = torch.randn(tgt.shape, generator=torch.Generator("cpu").manual_seed(61000 + r_idx * 101), dtype=torch.float32).to(device)
        beta_v = float(rname.split("_")[0].replace("beta", ""))
        for cfg_name, coupling, b_pct, d_pct in pc_specs:
            gm = torch.Generator("cpu").manual_seed(62000 + r_idx * 41 + b_pct * 7 + d_pct)
            if coupling == "independent_random":
                pb = _random_probe_plane(1, 1, X, Z, int(round(S * b_pct / 100.0)), gm)[0]
                pd_p = _random_probe_plane(1, 1, X, Z, int(round(S * d_pct / 100.0)), gm)[0]
            elif coupling == "disjoint":
                pb = _checkerboard_spatial_plane(X, Z)
                pd_p = 1.0 - pb
            else:
                pb = _checkerboard_spatial_plane(X, Z)
                pd_p = pb
            mask = torch.cat([pb.expand(1, 3, T, X, Z), pd_p.expand(1, 1, T, X, Z)], dim=1).to(device=device, dtype=torch.float32)
            unobs = mask[0] < 0.5
            for mname, mod in models.items():
                pred, var = predict_masked_fields(mod, tgt, mask, noise=noise)
                sq = (pred[0].float() - tgt[0]).square()
                vf = var[0].float()
                rows_pc.append({
                    "run_name": rname, "beta": beta_v, "config": cfg_name, "coupling": coupling,
                    "b_pct": b_pct, "d_pct": d_pct, "model": mname,
                    "mag_hidden_mse": float(sq[:3][unobs[:3]].mean().item()),
                    "Density_hidden_mse": float(sq[3][unobs[3]].mean().item()),
                    "all_hidden_mse": float(sq[unobs].mean().item()),
                    "all_hidden_var": float(vf[unobs].mean().item()),
                })
    pd.DataFrame(rows_pc).to_csv(OUT / "raw_independent_bd_probecounts.csv", index=False)
    ds.close()
    print("Done 4: raw_independent_bd_probecounts.csv")


if __name__ == "__main__":
    main()
