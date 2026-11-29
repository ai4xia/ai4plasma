#!/usr/bin/env python3
"""Final held-out evaluation comparing general_v12, ep271, ctrl_uniform_ep276, ho50_ep276."""
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from data.masking import _checkerboard_spatial_plane, _random_probe_plane
from data.vpic_hdf5_dataset import VPICWindowDataset
from evaluate_phase_d_sliding_pilot import load_model
from train_masked_unet3d import build_sliding_reuse_input
from visualize_mask_patterns_unet3d import normalize, predict_masked_fields

OUT = Path("evaluations/high_overlap_recursive_training_20261129")
OUT.mkdir(parents=True, exist_ok=True)
MODELS = ["general_v12", "ep271", "ctrl_uniform_ep276", "ho50_ep276"]


def _gkl_t(sq: torch.Tensor, vf: torch.Tensor) -> torch.Tensor:
    m_s = sq.clamp_min(1e-8)
    v_s = vf.clamp_min(1e-8)
    return m_s * torch.log(m_s / v_s) - m_s + v_s


def _make_indep_bd(b_pct: int, d_pct: int, T: int, X: int, Z: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    S = X * Z
    pb = _random_probe_plane(1, 1, X, Z, int(round(S * b_pct / 100.0)), gen)[0]
    pd_p = _random_probe_plane(1, 1, X, Z, int(round(S * d_pct / 100.0)), gen)[0]
    return torch.cat([pb.expand(1, 3, T, X, Z), pd_p.expand(1, 1, T, X, Z)], dim=1).to(device=device, dtype=torch.float32)


def _paired_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 12345):
    d = a - b
    m = float(d.mean())
    if len(d) < 2:
        return m, m, m
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return m, float(lo), float(hi)


def main() -> None:
    ref_dir = Path("evaluations/adaptive_abcd_254ep_20261125/generalization_validation/data")
    manifest = json.loads((ref_dir / "independent_test_manifest.json").read_text())
    runs_60: List[str] = manifest["runs"]
    runs_30: List[str] = [r for i, r in enumerate(runs_60) if (i % 6) < 3]
    runs_20_set = set(runs_60[:20])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = {
        "general_v12": Path("runs/multi_beta_gkl_v12_general_adaptive_abcd_cosine256_fromscratch_20261127/final.pt"),
        "ep271": Path("runs/general_v12_recursive_random_k2to4_extended/checkpoint_ep271.pt"),
        "ctrl_uniform_ep276": Path("runs/general_v12_k2to4_trajconsistent_ep272to276/checkpoint_ep276.pt"),
        "ho50_ep276": Path("runs/general_v12_k2to4_trajconsistent_highoverlap_ep272to276/checkpoint_ep276.pt"),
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
    depths_keep = {1, 2, 3, 4, 5, 6, 8}
    layouts = [
        ("indep_50_50", 50, 50, runs_60),
        ("indep_50_5", 50, 5, runs_30),
        ("indep_5_50", 5, 50, runs_30),
    ]
    runs_60_idx = {r: i for i, r in enumerate(runs_60)}

    rec_rows = []
    rc_rows = []
    rel_store: Dict[tuple, tuple] = {(m, kd): ([], []) for m in MODELS for kd in (1, 2, 4, 8)}

    for layout_name, b_pct, d_pct, run_list in layouts:
        for rname in run_list:
            r_idx = runs_60_idx[rname]
            L = ds.get_run_length(rname)
            beta_v = float(rname.split("_")[0].replace("beta", ""))
            full_norm = normalize(ds.get_run_slice(rname, 0, L).unsqueeze(0).to(device), mean, std)
            gm = torch.Generator("cpu").manual_seed(95000 + r_idx * 31 + b_pct * 7 + d_pct)
            mk = _make_indep_bd(b_pct, d_pct, T, X, Z, gm, device)
            unobs = mk[0] < 0.5
            in_20 = (layout_name == "indep_50_50") and (rname in runs_20_set)

            for s in (1, -1, 6, -6, 12, -12, 24, -24):
                if L < T + 3 * abs(s):
                    continue
                max_k = min(8, 1 + (L - T) // abs(s))
                start_0 = 0 if s > 0 else (L - T)
                gn = torch.Generator("cpu").manual_seed(49999 + r_idx * 100 + s + 10)
                all_n = torch.randn((1, 4, L, X, Z), generator=gn, dtype=torch.float32).to(device)

                pred_cnt_abs = torch.zeros(L, dtype=torch.int32, device=device)
                rc_per_k = []
                for k in range(max_k):
                    tk = start_0 + k * s
                    rc_per_k.append(pred_cnt_abs[tk : tk + T].clone())
                    pred_cnt_abs[tk : tk + T] += 1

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
                            gkl_t = _gkl_t(sq, vf)
                            row = {
                                "layout": layout_name, "run_name": rname, "beta": beta_v,
                                "model": mname, "slide_step": s, "abs_s": abs(s), "rollout_step": kd,
                                "unobs_mse": float(sq[unobs].mean().item()),
                                "unobs_var": float(vf[unobs].mean().item()),
                                "unobs_gkl": float(gkl_t[unobs].mean().item()),
                            }
                            for ci, cn in enumerate(("Bx", "By", "Bz", "Density")):
                                row[f"{cn}_mse"] = float(sq[ci][unobs[ci]].mean().item())
                                row[f"{cn}_var"] = float(vf[ci][unobs[ci]].mean().item())
                                row[f"{cn}_gkl"] = float(gkl_t[ci][unobs[ci]].mean().item())
                            rec_rows.append(row)

                            if in_20:
                                if kd in (1, 2, 4, 8):
                                    rel_store[(mname, kd)][0].append(vf[unobs].detach().cpu().numpy())
                                    rel_store[(mname, kd)][1].append(sq[unobs].detach().cpu().numpy())
                                rc = rc_per_k[k].view(1, T, 1, 1).expand(4, T, X, Z)
                                for gname, gmask in [
                                    ("fresh_rc0", unobs & (rc == 0)),
                                    ("reuse_1", unobs & (rc == 1)),
                                    ("reuse_2plus", unobs & (rc >= 2)),
                                ]:
                                    if bool(gmask.any().item()):
                                        rc_rows.append({
                                            "run_name": rname, "model": mname, "abs_s": abs(s),
                                            "rollout_step": kd, "region": gname,
                                            "mse": float(sq[gmask].mean().item()),
                                            "var": float(vf[gmask].mean().item()),
                                            "gkl": float(gkl_t[gmask].mean().item()),
                                        })
                        pp, pv = pk, vk

    df_rec = pd.DataFrame(rec_rows)

    # Aggregate heldout_recursive_comparison.csv
    sum_rows = []
    for lay, sl in df_rec.groupby("layout"):
        for k, sk in sl.groupby("rollout_step"):
            rm = sk.groupby(["model", "run_name"])[["unobs_mse", "unobs_var", "unobs_gkl"]].mean().reset_index()
            b_ctrl = rm[rm["model"] == "ctrl_uniform_ep276"].set_index("run_name")
            b_ep271 = rm[rm["model"] == "ep271"].set_index("run_name")
            for m in MODELS:
                sm = sk[sk["model"] == m]
                cur = rm[rm["model"] == m].set_index("run_name").loc[b_ctrl.index]
                dm_c, dm_c_lo, dm_c_hi = _paired_ci(cur["unobs_mse"].to_numpy(), b_ctrl["unobs_mse"].to_numpy())
                dg_c, dg_c_lo, dg_c_hi = _paired_ci(cur["unobs_gkl"].to_numpy(), b_ctrl["unobs_gkl"].to_numpy())
                dm_e, dm_e_lo, dm_e_hi = _paired_ci(cur["unobs_mse"].to_numpy(), b_ep271["unobs_mse"].to_numpy())
                dg_e, dg_e_lo, dg_e_hi = _paired_ci(cur["unobs_gkl"].to_numpy(), b_ep271["unobs_gkl"].to_numpy())
                mse_m = float(sm["unobs_mse"].mean())
                var_m = float(sm["unobs_var"].mean())
                sum_rows.append({
                    "layout": lay, "rollout_step": int(k), "model": m,
                    "n_runs": int(sm["run_name"].nunique()), "n_traj": int(len(sm)),
                    "mse": mse_m, "var": var_m, "var_mse_ratio": var_m / max(1e-12, mse_m),
                    "gkl": float(sm["unobs_gkl"].mean()),
                    "dMSE_vs_ctrl": dm_c, "dMSE_vs_ctrl_lo": dm_c_lo, "dMSE_vs_ctrl_hi": dm_c_hi,
                    "dGKL_vs_ctrl": dg_c, "dGKL_vs_ctrl_lo": dg_c_lo, "dGKL_vs_ctrl_hi": dg_c_hi,
                    "dMSE_vs_ep271": dm_e, "dMSE_vs_ep271_lo": dm_e_lo, "dMSE_vs_ep271_hi": dm_e_hi,
                    "dGKL_vs_ep271": dg_e, "dGKL_vs_ep271_lo": dg_e_lo, "dGKL_vs_ep271_hi": dg_e_hi,
                })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT / "heldout_recursive_comparison.csv", index=False)

    # Save reuse_count_analysis.csv
    df_rc = pd.DataFrame(rc_rows)
    df_rc_agg = df_rc.groupby(["model", "rollout_step", "region"], as_index=False).agg(
        n_traj=("mse", "count"), mse=("mse", "mean"), var=("var", "mean"), gkl=("gkl", "mean")
    )
    df_rc_agg["var_mse_ratio"] = df_rc_agg["var"] / df_rc_agg["mse"]
    df_rc_agg.to_csv(OUT / "reuse_count_analysis.csv", index=False)

    # Save low_variance_reliability.csv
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
            rel_rows.append({
                "model": mname, "rollout_step": kd, "bin": b,
                "pred_var": pv_m, "emp_sq_err": ee_m,
                "var_mse_ratio": pv_m / max(1e-12, ee_m),
                "bin_gkl": float(np.mean(m_s * np.log(m_s / v_s) - m_s + v_s)),
            })
    df_rel = pd.DataFrame(rel_rows)
    df_rel.to_csv(OUT / "low_variance_reliability.csv", index=False)

    # Save per_channel_reconstruction.csv (indep_50_50 by channel, abs_s, beta group, plus single-window B/D)
    ch_rows = []
    df_50 = df_rec[df_rec["layout"] == "indep_50_50"]
    for k in (1, 2, 3, 4, 6, 8):
        sk = df_50[df_50["rollout_step"] == k]
        for cn in ("Bx", "By", "Bz", "Density"):
            for m in MODELS:
                sm = sk[sk["model"] == m]
                cm, cv = float(sm[f"{cn}_mse"].mean()), float(sm[f"{cn}_var"].mean())
                ch_rows.append({
                    "group_type": "channel", "group_val": cn, "rollout_step": k, "model": m,
                    "mse": cm, "var": cv, "var_mse_ratio": cv / max(1e-12, cm),
                    "gkl": float(sm[f"{cn}_gkl"].mean()),
                })
        for abs_s in (1, 6, 12, 24):
            ss = sk[sk["abs_s"] == abs_s]
            for m in MODELS:
                sm = ss[ss["model"] == m]
                cm, cv = float(sm["unobs_mse"].mean()), float(sm["unobs_var"].mean())
                ch_rows.append({
                    "group_type": "abs_s", "group_val": str(abs_s), "rollout_step": k, "model": m,
                    "mse": cm, "var": cv, "var_mse_ratio": cv / max(1e-12, cm),
                    "gkl": float(sm["unobs_gkl"].mean()),
                })

    # Single-window independent B/D preservation (30 runs)
    for r_idx, rname in enumerate(runs_30):
        L = ds.get_run_length(rname)
        t0 = max(0, (L - T) // 2)
        tgt = normalize(ds.get_run_slice(rname, t0, t0 + T).unsqueeze(0).to(device), mean, std)
        noise = torch.randn(tgt.shape, generator=torch.Generator("cpu").manual_seed(61000 + r_idx * 101), dtype=torch.float32).to(device)
        for cfg_name, coup, b_p, d_p in [("indep_rand_50_50", "rand", 50, 50), ("indep_rand_50_5", "rand", 50, 5), ("disjoint_cb_50_50", "disjoint", 50, 50)]:
            gm = torch.Generator("cpu").manual_seed(62000 + r_idx * 41 + b_p * 7 + d_p)
            if coup == "rand":
                pb = _random_probe_plane(1, 1, X, Z, int(round(S * b_p / 100.0)), gm)[0]
                pd_p = _random_probe_plane(1, 1, X, Z, int(round(S * d_p / 100.0)), gm)[0]
            else:
                pb = _checkerboard_spatial_plane(X, Z)
                pd_p = 1.0 - pb
            mask = torch.cat([pb.expand(1, 3, T, X, Z), pd_p.expand(1, 1, T, X, Z)], dim=1).to(device=device, dtype=torch.float32)
            unobs_s = mask[0] < 0.5
            for mname, mod in models.items():
                pred, var = predict_masked_fields(mod, tgt, mask, noise=noise)
                sq = (pred[0].float() - tgt[0]).square()
                vf = var[0].float()
                ch_rows.append({
                    "group_type": f"single_{cfg_name}", "group_val": "mag", "rollout_step": 1, "model": mname,
                    "mse": float(sq[:3][unobs_s[:3]].mean().item()), "var": float(vf[:3][unobs_s[:3]].mean().item()),
                    "var_mse_ratio": float(vf[:3][unobs_s[:3]].mean().item() / max(1e-12, sq[:3][unobs_s[:3]].mean().item())),
                    "gkl": float(_gkl_t(sq[:3][unobs_s[:3]], vf[:3][unobs_s[:3]]).mean().item()),
                })
                ch_rows.append({
                    "group_type": f"single_{cfg_name}", "group_val": "Density", "rollout_step": 1, "model": mname,
                    "mse": float(sq[3][unobs_s[3]].mean().item()), "var": float(vf[3][unobs_s[3]].mean().item()),
                    "var_mse_ratio": float(vf[3][unobs_s[3]].mean().item() / max(1e-12, sq[3][unobs_s[3]].mean().item())),
                    "gkl": float(_gkl_t(sq[3][unobs_s[3]], vf[3][unobs_s[3]]).mean().item()),
                })

    df_ch = pd.DataFrame(ch_rows)
    df_ch = df_ch.groupby(["group_type", "group_val", "rollout_step", "model"], as_index=False)[["mse", "var", "var_mse_ratio", "gkl"]].mean()
    df_ch.to_csv(OUT / "per_channel_reconstruction.csv", index=False)

    # Plot heldout_uncertainty_reliability.png
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    styles = {
        "general_v12": ("#7f7f7f", "--", "s", "general_v12"),
        "ep271": ("#1f77b4", "-", "o", "ep271"),
        "ctrl_uniform_ep276": ("#2ca02c", "--", "^", "ctrl_uniform_ep276"),
        "ho50_ep276": ("#d62728", "-", "d", "ho50_ep276"),
    }
    sub50 = df_sum[df_sum["layout"] == "indep_50_50"]
    for m, (c, ls, mk, lbl) in styles.items():
        sm = sub50[sub50["model"] == m].sort_values("rollout_step")
        axes[0].plot(sm["rollout_step"], sm["var_mse_ratio"], color=c, linestyle=ls, marker=mk, ms=5, label=lbl)
        axes[1].plot(sm["rollout_step"], sm["gkl"], color=c, linestyle=ls, marker=mk, ms=5, label=lbl)
        sr = df_rel[(df_rel["model"] == m) & (df_rel["rollout_step"] == 4)].sort_values("bin")
        axes[2].loglog(sr["pred_var"], sr["emp_sq_err"], color=c, linestyle=ls, marker=mk, ms=4, label=lbl)
    axes[0].axhline(1.0, color="black", linestyle=":", alpha=0.6)
    axes[2].loglog([1e-5, 1e-1], [1e-5, 1e-1], "k--", alpha=0.6)
    axes[0].set_title("Held-Out Indep 50/50: Var/MSE (k=1..8)")
    axes[1].set_title("Held-Out Indep 50/50: GKL (k=1..8)")
    axes[2].set_title("k=4 Quantile Reliability (bins 0..9)")
    for ax in axes[:2]:
        ax.set_xlabel("Rollout Depth k")
        ax.set_xticks([1, 2, 3, 4, 5, 6, 8])
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[2].set_xlabel("Predicted Variance")
    axes[2].set_ylabel("Empirical Squared Error")
    axes[2].grid(True, which="both", alpha=0.25)
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "heldout_uncertainty_reliability.png", dpi=180)
    plt.close(fig)

    ds.close()
    print("Done all final evaluations!")


if __name__ == "__main__":
    main()
