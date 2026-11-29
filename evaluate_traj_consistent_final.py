#!/usr/bin/env python3
"""Final held-out evaluation: general_v12, ep271, ctrl_ep274, traj_ep276."""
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

OUT = Path("evaluations/recursive_observation_consistency_20261129")
OUT.mkdir(parents=True, exist_ok=True)


def _gkl(sq: torch.Tensor, vf: torch.Tensor) -> float:
    m_safe = sq.clamp_min(1e-8)
    v_safe = vf.clamp_min(1e-8)
    return float((m_safe * torch.log(m_safe / v_safe) - m_safe + v_safe).mean().item())


def _make_indep_bd(b_pct: int, d_pct: int, T: int, X: int, Z: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    S = X * Z
    pb = _random_probe_plane(1, 1, X, Z, int(round(S * b_pct / 100.0)), gen)[0]
    pd_p = _random_probe_plane(1, 1, X, Z, int(round(S * d_pct / 100.0)), gen)[0]
    return torch.cat([pb.expand(1, 3, T, X, Z), pd_p.expand(1, 1, T, X, Z)], dim=1).to(device=device, dtype=torch.float32)


def main() -> None:
    ref_dir = Path("evaluations/adaptive_abcd_254ep_20261125/generalization_validation/data")
    manifest = json.loads((ref_dir / "independent_test_manifest.json").read_text())
    runs_60: List[str] = manifest["runs"]
    runs_30: List[str] = [r for i, r in enumerate(runs_60) if (i % 6) < 3]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = {
        "general_v12": Path("runs/multi_beta_gkl_v12_general_adaptive_abcd_cosine256_fromscratch_20261127/final.pt"),
        "ep271": Path("runs/general_v12_recursive_random_k2to4_extended/checkpoint_ep271.pt"),
        "ctrl_ep274": Path("runs/general_v12_k2to4_ctrl_ep272to276/checkpoint_ep274.pt"),
        "traj_ep276": Path("runs/general_v12_k2to4_trajconsistent_ep272to276/checkpoint_ep276.pt"),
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
        delta_t=24, stride_t=2, layout="C T X Z", include_runs=set(runs_60),
    )
    T, X, Z = 24, 154, 62
    S = X * Z
    dummy = torch.zeros((1, 4, T, X, Z), device=device, dtype=torch.float32)
    mask_shared, _ = make_fixed_validation_mask("spatial_random", dummy.shape, device=device, dtype=torch.float32)

    # 1. Main evaluation: Independent B/D recursive (60 runs for 50/50 + shared secondary, 30 runs for 50/5, 75/10, 5/5)
    layouts = [
        ("indep_50_50", 50, 50, runs_60),
        ("indep_50_5", 50, 5, runs_30),
        ("indep_75_10", 75, 10, runs_30),
        ("indep_5_5", 5, 5, runs_30),
        ("shared_50_50_diag", 50, 50, runs_60),
    ]
    depths_keep = {1, 2, 3, 4, 5, 6, 8}
    rows_rec = []
    runs_60_idx = {r: i for i, r in enumerate(runs_60)}
    for layout_name, b_pct, d_pct, run_list in layouts:
        for rname in run_list:
            r_idx = runs_60_idx[rname]
            L = ds.get_run_length(rname)
            beta_v = float(rname.split("_")[0].replace("beta", ""))
            full_norm = normalize(ds.get_run_slice(rname, 0, L).unsqueeze(0).to(device), mean, std)
            if layout_name == "shared_50_50_diag":
                mk = mask_shared
            else:
                gm = torch.Generator("cpu").manual_seed(95000 + r_idx * 31 + b_pct * 7 + d_pct)
                mk = _make_indep_bd(b_pct, d_pct, T, X, Z, gm, device)
            unobs = mk[0] < 0.5
            for s in (1, -1, 6, -6, 12, -12, 24, -24):
                if L < T + 3 * abs(s):
                    continue
                max_k = min(8, 1 + (L - T) // abs(s))
                start_0 = 0 if s > 0 else (L - T)
                gn = torch.Generator("cpu").manual_seed(49999 + r_idx * 100 + s + 10)
                all_n = torch.randn((1, 4, L, X, Z), generator=gn, dtype=torch.float32).to(device)
                for mname, mod in models.items():
                    pp = pv = None
                    for k in range(max_k):
                        tk = start_0 + k * s
                        wk = full_norm[:, :, tk : tk + T]
                        nk = all_n[:, :, tk : tk + T]
                        if k == 0:
                            iv = 1.0 - mk
                            ik = torch.cat([torch.where(iv > 0.5, nk, wk), iv], dim=1)
                        else:
                            ik, _ = build_sliding_reuse_input(
                                wk, mk, pp, pv, slide_step=s, noise_b=nk, reuse_gradient_scale=0.0
                            )
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            pk, vk = mod(ik)
                        kd = k + 1
                        if kd in depths_keep:
                            sq = (pk[0].float() - wk[0]).square()
                            vf = vk[0].float()
                            row = {
                                "layout": layout_name, "run_name": rname, "beta": beta_v,
                                "model": mname, "slide_step": s, "abs_s": abs(s), "rollout_step": kd,
                                "unobs_mse": float(sq[unobs].mean().item()),
                                "unobs_var": float(vf[unobs].mean().item()),
                                "unobs_gkl": _gkl(sq[unobs], vf[unobs]),
                                "mag_mse": float(sq[:3][unobs[:3]].mean().item()),
                                "mag_var": float(vf[:3][unobs[:3]].mean().item()),
                                "Density_mse": float(sq[3][unobs[3]].mean().item()),
                                "Density_var": float(vf[3][unobs[3]].mean().item()),
                            }
                            for ci, cn in enumerate(("Bx", "By", "Bz", "Density")):
                                row[f"{cn}_mse"] = float(sq[ci][unobs[ci]].mean().item())
                                row[f"{cn}_var"] = float(vf[ci][unobs[ci]].mean().item())
                            rows_rec.append(row)
                        pp, pv = pk, vk

    df_rec = pd.DataFrame(rows_rec)
    df_rec.to_csv(OUT / "raw_final_heldout_recursive.csv", index=False)
    print("Done 1: raw_final_heldout_recursive.csv", len(df_rec))

    # 2. Independent B/D single-window preservation (30 runs)
    pc_specs = [
        ("indep_rand_25_25", "independent_random", 25, 25),
        ("indep_rand_50_50", "independent_random", 50, 50),
        ("indep_rand_50_5_BgtD", "independent_random", 50, 5),
        ("indep_rand_5_50_DgtB", "independent_random", 5, 50),
        ("disjoint_cb_50_50", "disjoint", 50, 50),
    ]
    rows_bd = []
    for r_idx, rname in enumerate(runs_30):
        L = ds.get_run_length(rname)
        t0 = max(0, (L - T) // 2)
        tgt = normalize(ds.get_run_slice(rname, t0, t0 + T).unsqueeze(0).to(device), mean, std)
        noise = torch.randn(tgt.shape, generator=torch.Generator("cpu").manual_seed(61000 + r_idx * 101), dtype=torch.float32).to(device)
        for cfg_name, coupling, b_pct, d_pct in pc_specs:
            gm = torch.Generator("cpu").manual_seed(62000 + r_idx * 41 + b_pct * 7 + d_pct)
            if coupling == "independent_random":
                pb = _random_probe_plane(1, 1, X, Z, int(round(S * b_pct / 100.0)), gm)[0]
                pd_p = _random_probe_plane(1, 1, X, Z, int(round(S * d_pct / 100.0)), gm)[0]
            else:
                pb = _checkerboard_spatial_plane(X, Z)
                pd_p = 1.0 - pb
            mask = torch.cat([pb.expand(1, 3, T, X, Z), pd_p.expand(1, 1, T, X, Z)], dim=1).to(device=device, dtype=torch.float32)
            unobs = mask[0] < 0.5
            for mname, mod in models.items():
                pred, var = predict_masked_fields(mod, tgt, mask, noise=noise)
                sq = (pred[0].float() - tgt[0]).square()
                vf = var[0].float()
                rows_bd.append({
                    "run_name": rname, "regime": cfg_name, "model": mname,
                    "mag_hidden_mse": float(sq[:3][unobs[:3]].mean().item()),
                    "Density_hidden_mse": float(sq[3][unobs[3]].mean().item()),
                    "all_hidden_mse": float(sq[unobs].mean().item()),
                    "all_hidden_var": float(vf[unobs].mean().item()),
                })
    pd.DataFrame(rows_bd).to_csv(OUT / "raw_final_indep_bd_single.csv", index=False)
    ds.close()
    print("Done 2: raw_final_indep_bd_single.csv")


if __name__ == "__main__":
    main()
