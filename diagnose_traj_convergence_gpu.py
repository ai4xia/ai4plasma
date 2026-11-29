#!/usr/bin/env python3
"""GPU diagnostic: overlap vs fresh, offline reuse-count, and quantile reliability bins."""
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from data.masking import _random_probe_plane
from data.vpic_hdf5_dataset import VPICWindowDataset
from evaluate_phase_d_sliding_pilot import load_model
from train_masked_unet3d import build_sliding_reuse_input
from visualize_mask_patterns_unet3d import normalize

OUT = Path("evaluations/trajectory_consistent_convergence_20261129")
OUT.mkdir(parents=True, exist_ok=True)


def _gkl_tensor(sq: torch.Tensor, vf: torch.Tensor) -> torch.Tensor:
    m_safe = sq.clamp_min(1e-8)
    v_safe = vf.clamp_min(1e-8)
    return m_safe * torch.log(m_safe / v_safe) - m_safe + v_safe


def _make_indep_bd(b_pct: int, d_pct: int, T: int, X: int, Z: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    S = X * Z
    pb = _random_probe_plane(1, 1, X, Z, int(round(S * b_pct / 100.0)), gen)[0]
    pd_p = _random_probe_plane(1, 1, X, Z, int(round(S * d_pct / 100.0)), gen)[0]
    return torch.cat([pb.expand(1, 3, T, X, Z), pd_p.expand(1, 1, T, X, Z)], dim=1).to(device=device, dtype=torch.float32)


def main() -> None:
    ref_dir = Path("evaluations/adaptive_abcd_254ep_20261125/generalization_validation/data")
    manifest = json.loads((ref_dir / "independent_test_manifest.json").read_text())
    runs_20: List[str] = manifest["runs"][:20]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = {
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
        delta_t=24, stride_t=2, layout="C T X Z", include_runs=set(runs_20),
    )
    T, X, Z = 24, 154, 62
    depths_keep = {1, 2, 3, 4, 6, 8}

    ov_rows = []
    rel_store: Dict[tuple, tuple] = {
        (m, kd): ([], []) for m in models for kd in depths_keep
    }

    for r_idx, rname in enumerate(runs_20):
        L = ds.get_run_length(rname)
        full_norm = normalize(ds.get_run_slice(rname, 0, L).unsqueeze(0).to(device), mean, std)
        gm = torch.Generator("cpu").manual_seed(95000 + r_idx * 31 + 50 * 7 + 50)
        mk = _make_indep_bd(50, 50, T, X, Z, gm, device)
        unobs = mk[0] < 0.5

        for s in (1, -1, 6, -6, 12, -12, 24, -24):
            if L < T + 3 * abs(s):
                continue
            max_k = min(8, 1 + (L - T) // abs(s))
            start_0 = 0 if s > 0 else (L - T)
            gn = torch.Generator("cpu").manual_seed(49999 + r_idx * 100 + s + 10)
            all_n = torch.randn((1, 4, L, X, Z), generator=gn, dtype=torch.float32).to(device)

            # Precompute offline reuse-count for each frame in window k (0 = fresh unobserved, r >= 1 = predicted r times)
            pred_counts_abs = torch.zeros(L, dtype=torch.int32, device=device)
            reuse_counts_per_k = []
            for k in range(max_k):
                tk = start_0 + k * s
                reuse_counts_per_k.append(pred_counts_abs[tk : tk + T].clone())
                pred_counts_abs[tk : tk + T] += 1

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
                        gkl_t = _gkl_tensor(sq, vf)
                        rc = reuse_counts_per_k[k].view(1, T, 1, 1).expand(4, T, X, Z)

                        # Region groups: all_unobs, fresh (rc==0), reused (rc>=1), and exact rc=1..7
                        groups = [("all_unobs", unobs), ("fresh_rc0", unobs & (rc == 0)), ("reused_rc1plus", unobs & (rc >= 1))]
                        for r_val in range(1, kd):
                            groups.append((f"rc_{r_val}", unobs & (rc == r_val)))
                        for gname, gmask in groups:
                            if not bool(gmask.any().item()):
                                continue
                            ov_rows.append({
                                "run_name": rname, "model": mname, "slide_step": s, "abs_s": abs(s),
                                "rollout_step": kd, "region": gname, "n_vox": int(gmask.sum().item()),
                                "mse": float(sq[gmask].mean().item()),
                                "var": float(vf[gmask].mean().item()),
                                "gkl": float(gkl_t[gmask].mean().item()),
                            })
                        rel_store[(mname, kd)][0].append(vf[unobs].detach().cpu().numpy())
                        rel_store[(mname, kd)][1].append(sq[unobs].detach().cpu().numpy())
                    pp, pv = pk, vk

    df_ov = pd.DataFrame(ov_rows)
    df_ov_agg = df_ov.groupby(["model", "rollout_step", "region"], as_index=False).agg(
        n_traj=("mse", "count"), mse=("mse", "mean"), var=("var", "mean"), gkl=("gkl", "mean")
    )
    df_ov_agg["var_mse_ratio"] = df_ov_agg["var"] / df_ov_agg["mse"]
    # Also save abs_s=1 vs 24 breakdown for fresh vs reused
    df_ov_s = df_ov[df_ov["abs_s"].isin([1, 24]) & df_ov["region"].isin(["all_unobs", "fresh_rc0", "reused_rc1plus"])].groupby(
        ["model", "abs_s", "rollout_step", "region"], as_index=False
    ).agg(n_traj=("mse", "count"), mse=("mse", "mean"), var=("var", "mean"), gkl=("gkl", "mean"))
    df_ov_s["var_mse_ratio"] = df_ov_s["var"] / df_ov_s["mse"]
    df_ov_all = pd.concat([
        df_ov_agg.assign(abs_s="all"),
        df_ov_s.assign(abs_s=df_ov_s["abs_s"].astype(str)),
    ], ignore_index=True)
    df_ov_all.to_csv(OUT / "overlap_uncertainty_analysis.csv", index=False)

    rel_rows = []
    for (mname, kd), (v_list, e_list) in rel_store.items():
        v_cat = np.concatenate(v_list)
        e_cat = np.concatenate(e_list)
        qs = np.quantile(v_cat, np.linspace(0, 1, 11))
        for b in range(10):
            sel = (v_cat >= qs[b]) & (v_cat < qs[b + 1]) if b < 9 else (v_cat >= qs[b]) & (v_cat <= qs[b + 1])
            pv_m = float(v_cat[sel].mean())
            ee_m = float(e_cat[sel].mean())
            m_s = np.maximum(1e-8, e_cat[sel])
            v_s = np.maximum(1e-8, v_cat[sel])
            gkl_m = float(np.mean(m_s * np.log(m_s / v_s) - m_s + v_s))
            rel_rows.append({
                "model": mname, "rollout_step": kd, "bin": b,
                "pred_var": pv_m, "emp_sq_err": ee_m, "var_mse_ratio": pv_m / max(1e-12, ee_m), "bin_gkl": gkl_m,
            })
    pd.DataFrame(rel_rows).to_csv(OUT / "gkl_reliability_comparison.csv", index=False)
    ds.close()
    print("Done: overlap_uncertainty_analysis.csv & gkl_reliability_comparison.csv")


if __name__ == "__main__":
    main()
