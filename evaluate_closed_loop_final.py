#!/usr/bin/env python3
"""Final held-out evaluation for A_orig, B_linear_ep278, C0_zeroshot_mlp, C_mlp_ep281."""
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
from models.unet3d import UNet3D
from train_masked_unet3d import build_sliding_reuse_input
from visualize_mask_patterns_unet3d import normalize, predict_masked_fields

OUT = Path("evaluations/closed_loop_variance_head_adaptation_20261129")
MODELS = ["A_orig", "B_linear_ep278", "C0_zeroshot_mlp", "C_mlp_ep281"]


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
    src_ckpt = Path("runs/general_v12_k2to4_trajconsistent_highoverlap_ep272to276/checkpoint_ep276.pt")
    probe_ckpt_path = Path("evaluations/frozen_representation_uncertainty_probe_20261129/checkpoints/probe_mlp_best.pt")

    m_a, mean, std, ck_a = load_model(src_ckpt, device)
    m_b, _, _, _ = load_model(Path("runs/general_v12_headonly_linear_ep277to281/checkpoint_ep278.pt"), device)
    m_c, _, _, _ = load_model(Path("runs/general_v12_headonly_mlp_ep277to281/checkpoint_ep281.pt"), device)

    args = ck_a["args"]
    m_c0 = UNet3D(
        in_channels=8, out_channels=4,
        base_channels=int(args["base_channels"]), channel_mults=tuple(args["channel_mults"]),
        architecture=str(args["model_version"]), use_attention=bool(args["use_attention"]),
        spatial_only_pooling=bool(args["spatial_only_pooling"]), uncertainty_aware=bool(args["uncertainty_aware"]),
        variance_head_type="mlp",
    ).to(device)
    m_c0.load_state_dict({k: v for k, v in ck_a["model"].items() if not k.startswith("variance_out.")}, strict=False)
    probe_ck = torch.load(probe_ckpt_path, map_location=device, weights_only=False)
    m_c0.variance_out.load_state_dict({k.replace("net.", ""): v for k, v in probe_ck["state_dict"].items()}, strict=True)
    m_c0.eval()

    models = {"A_orig": m_a, "B_linear_ep278": m_b, "C0_zeroshot_mlp": m_c0, "C_mlp_ep281": m_c}

    ds = VPICWindowDataset(
        h5_dir=Path("/pscratch/sd/b/binxia/VPIC_PPPL_HDF5_by_beta_official2500_none_compat"),
        betas=[0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2],
        delta_t=24, stride_t=2, layout="C T X Z", include_runs=set(runs_60),
    )
    T, X, Z = 24, 154, 62
    S = X * Z
    depths_keep = {1, 2, 3, 4, 5, 6, 8}
    layouts = [("indep_50_50", 50, 50, runs_60), ("indep_50_5", 50, 5, runs_30), ("indep_5_50", 5, 50, runs_30)]
    runs_60_idx = {r: i for i, r in enumerate(runs_60)}

    rec_rows, rc_rows = [], []
    rel_store: Dict[tuple, list] = {(m, kd): [] for m in MODELS for kd in (1, 2, 4, 8)}

    with torch.no_grad():
        for lay_name, b_pct, d_pct, run_list in layouts:
            for rname in run_list:
                r_idx = runs_60_idx[rname]
                L = ds.get_run_length(rname)
                beta_v = float(rname.split("_")[0].replace("beta", ""))
                full_norm = normalize(ds.get_run_slice(rname, 0, L).unsqueeze(0).to(device), mean, std)
                gm = torch.Generator("cpu").manual_seed(95000 + r_idx * 31 + b_pct * 7 + d_pct)
                mk = _make_indep_bd(b_pct, d_pct, T, X, Z, gm, device)
                unobs = mk[0] < 0.5
                in_20 = (lay_name == "indep_50_50") and (rname in runs_20_set)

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
                                ik, _ = build_sliding_reuse_input(wk, mk, pp, pv, slide_step=s, noise_b=nk, reuse_gradient_scale=0.0)
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                                pk, vk = mod(ik)
                            kd = k + 1
                            if kd in depths_keep:
                                sq = (pk[0].float() - wk[0]).square()
                                vf = vk[0].float()
                                gkl_t = _gkl_t(sq, vf)
                                row = {
                                    "layout": lay_name, "run_name": rname, "beta": beta_v,
                                    "model": mname, "abs_s": abs(s), "rollout_step": kd,
                                    "mse": float(sq[unobs].mean().item()), "var": float(vf[unobs].mean().item()),
                                    "gkl": float(gkl_t[unobs].mean().item()),
                                }
                                for ci, cn in enumerate(("Bx", "By", "Bz", "Density")):
                                    row[f"{cn}_mse"] = float(sq[ci][unobs[ci]].mean().item())
                                    row[f"{cn}_var"] = float(vf[ci][unobs[ci]].mean().item())
                                    row[f"{cn}_gkl"] = float(gkl_t[ci][unobs[ci]].mean().item())
                                rec_rows.append(row)

                                if in_20 and kd in (1, 2, 4, 8):
                                    rel_store[(mname, kd)].append((
                                        vf[unobs].detach().cpu().numpy().astype(np.float32),
                                        sq[unobs].detach().cpu().numpy().astype(np.float32),
                                        np.full(int(unobs.sum().item()), r_idx, dtype=np.int16),
                                    ))
                                if in_20 and kd in (2, 4, 8):
                                    rc_t = rc_per_k[k].view(1, T, 1, 1).expand(4, T, X, Z)
                                    for gname, gmask in [
                                        ("fresh_rc0", unobs & (rc_t == 0)),
                                        ("reuse_1", unobs & (rc_t == 1)),
                                        ("reuse_2plus", unobs & (rc_t >= 2)),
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

    # 1. closed_loop_recursive_comparison.csv
    sum_rows = []
    for lay, sl in df_rec.groupby("layout"):
        for k, sk in sl.groupby("rollout_step"):
            rm = sk.groupby(["model", "run_name"])[["mse", "var", "gkl"]].mean().reset_index()
            b_a = rm[rm["model"] == "A_orig"].set_index("run_name")
            for m in MODELS:
                sm = sk[sk["model"] == m]
                cur = rm[rm["model"] == m].set_index("run_name").loc[b_a.index]
                dm, dm_lo, dm_hi = _paired_ci(cur["mse"].to_numpy(), b_a["mse"].to_numpy())
                dg, dg_lo, dg_hi = _paired_ci(cur["gkl"].to_numpy(), b_a["gkl"].to_numpy())
                mse_m, var_m = float(sm["mse"].mean()), float(sm["var"].mean())
                sum_rows.append({
                    "layout": lay, "rollout_step": int(k), "model": m,
                    "n_runs": int(sm["run_name"].nunique()), "n_traj": int(len(sm)),
                    "mse": mse_m, "var": var_m, "var_mse_ratio": var_m / max(1e-12, mse_m),
                    "gkl": float(sm["gkl"].mean()),
                    "dMSE_vs_A": dm, "dMSE_lo": dm_lo, "dMSE_hi": dm_hi,
                    "dGKL_vs_A": dg, "dGKL_lo": dg_lo, "dGKL_hi": dg_hi,
                })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT / "closed_loop_recursive_comparison.csv", index=False)

    # 2. low_variance_tail_comparison.csv (FIXED A_orig bottom decile)
    tail_rows = []
    for kd in (1, 2, 4, 8):
        v_a = np.concatenate([c[0] for c in rel_store[("A_orig", kd)]])
        e_a = np.concatenate([c[1] for c in rel_store[("A_orig", kd)]])
        r_a = np.concatenate([c[2] for c in rel_store[("A_orig", kd)]])
        q10 = float(np.quantile(v_a, 0.10))
        bot_mask = v_a <= q10
        gkl_a_bot = _gkl_t(torch.from_numpy(e_a[bot_mask]), torch.from_numpy(v_a[bot_mask])).numpy()
        for mname in MODELS:
            v_m = np.concatenate([c[0] for c in rel_store[(mname, kd)]])
            e_m = np.concatenate([c[1] for c in rel_store[(mname, kd)]])
            gkl_all = _gkl_t(torch.from_numpy(e_m), torch.from_numpy(v_m)).numpy()
            tot_gkl = float(gkl_all.sum())
            vb, eb, rb, gb = v_m[bot_mask], e_m[bot_mask], r_a[bot_mask], gkl_all[bot_mask]
            run_m = np.array([gb[rb == ri].mean() for ri in np.unique(rb)])
            run_a = np.array([gkl_a_bot[rb == ri].mean() for ri in np.unique(rb)])
            dg, dg_lo, dg_hi = _paired_ci(run_m, run_a)
            tail_rows.append({
                "rollout_step": kd, "model": mname, "n_vox": int(bot_mask.sum()),
                "mean_var": float(vb.mean()), "mean_mse": float(eb.mean()),
                "var_mse_ratio": float(vb.mean() / max(1e-12, eb.mean())),
                "gkl": float(gb.mean()), "median_sq_err": float(np.median(eb)),
                "p95_sq_err": float(np.quantile(eb, 0.95)), "p99_sq_err": float(np.quantile(eb, 0.99)),
                "frac_total_gkl": float(gb.sum() / max(1e-12, tot_gkl)),
                "dGKL_vs_A": dg, "dGKL_lo": dg_lo, "dGKL_hi": dg_hi,
            })
    pd.DataFrame(tail_rows).to_csv(OUT / "low_variance_tail_comparison.csv", index=False)

    # 3. first_reuse_comparison.csv
    df_rc = pd.DataFrame(rc_rows)
    df_rc_agg = df_rc.groupby(["model", "rollout_step", "region"], as_index=False)[["mse", "var", "gkl"]].mean()
    df_rc_agg["var_mse_ratio"] = df_rc_agg["var"] / df_rc_agg["mse"]
    df_rc_agg.to_csv(OUT / "first_reuse_comparison.csv", index=False)

    # 4. per_channel_reconstruction.csv (indep_50_50)
    df_50 = df_rec[df_rec["layout"] == "indep_50_50"]
    ch_rows = []
    for k in (1, 2, 3, 4, 6, 8):
        sk = df_50[df_50["rollout_step"] == k]
        for cn in ("Bx", "By", "Bz", "Density"):
            for m in MODELS:
                sm = sk[sk["model"] == m]
                cm, cv = float(sm[f"{cn}_mse"].mean()), float(sm[f"{cn}_var"].mean())
                ch_rows.append({"group": "channel", "val": cn, "rollout_step": k, "model": m,
                                "mse": cm, "var": cv, "var_mse_ratio": cv / max(1e-12, cm), "gkl": float(sm[f"{cn}_gkl"].mean())})
        for abs_s in (1, 6, 12, 24):
            ss = sk[sk["abs_s"] == abs_s]
            for m in MODELS:
                sm = ss[ss["model"] == m]
                cm, cv = float(sm["mse"].mean()), float(sm["var"].mean())
                ch_rows.append({"group": "abs_s", "val": str(abs_s), "rollout_step": k, "model": m,
                                "mse": cm, "var": cv, "var_mse_ratio": cv / max(1e-12, cm), "gkl": float(sm["gkl"].mean())})
    pd.DataFrame(ch_rows).to_csv(OUT / "per_channel_reconstruction.csv", index=False)

    # 5. independent_bd_preservation.csv (single-window 30 runs)
    bd_rows = []
    with torch.no_grad():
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
                    bd_rows.append({
                        "regime": cfg_name, "model": mname,
                        "mag_mse": float(sq[:3][unobs_s[:3]].mean().item()),
                        "Density_mse": float(sq[3][unobs_s[3]].mean().item()),
                        "all_mse": float(sq[unobs_s].mean().item()),
                        "all_var": float(vf[unobs_s].mean().item()),
                        "all_gkl": float(_gkl_t(sq[unobs_s], vf[unobs_s]).mean().item()),
                    })
    df_bd = pd.DataFrame(bd_rows).groupby(["regime", "model"], as_index=False).mean()
    df_bd["var_mse_ratio"] = df_bd["all_var"] / df_bd["all_mse"]
    df_bd.to_csv(OUT / "independent_bd_preservation.csv", index=False)

    # 6. Plot uncertainty_reliability.png
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    styles = {
        "A_orig": ("black", "--", "s", "A_orig (linear)"),
        "B_linear_ep278": ("#1f77b4", "--", "o", "B_linear_ep278"),
        "C0_zeroshot_mlp": ("#2ca02c", "-", "^", "C0_zeroshot_mlp"),
        "C_mlp_ep281": ("#d62728", "-", "d", "C_mlp_ep281"),
    }
    sub50 = df_sum[df_sum["layout"] == "indep_50_50"]
    for m, (c, ls, mk, lbl) in styles.items():
        sm = sub50[sub50["model"] == m].sort_values("rollout_step")
        axes[0].plot(sm["rollout_step"], sm["var_mse_ratio"], color=c, linestyle=ls, marker=mk, ms=5, label=lbl)
        axes[1].plot(sm["rollout_step"], sm["gkl"], color=c, linestyle=ls, marker=mk, ms=5, label=lbl)
        v_m = np.concatenate([c[0] for c in rel_store[(m, 4)]])
        e_m = np.concatenate([c[1] for c in rel_store[(m, 4)]])
        qs = np.quantile(v_m, np.linspace(0, 1, 11))
        px, py = [], []
        for b in range(10):
            sel = (v_m >= qs[b]) & (v_m < qs[b + 1]) if b < 9 else (v_m >= qs[b]) & (v_m <= qs[b + 1])
            px.append(float(v_m[sel].mean()))
            py.append(float(e_m[sel].mean()))
        axes[2].loglog(px, py, color=c, linestyle=ls, marker=mk, ms=4, label=lbl)
    axes[0].axhline(1.0, color="black", linestyle=":", alpha=0.6)
    axes[2].loglog([1e-5, 1e-1], [1e-5, 1e-1], "k:", alpha=0.6)
    axes[0].set_title("Closed-Loop Indep 50/50: Var/MSE")
    axes[1].set_title("Closed-Loop Indep 50/50: GKL")
    axes[2].set_title("k=4 Quantile Reliability (own bins)")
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
    fig.savefig(OUT / "uncertainty_reliability.png", dpi=180)
    plt.close(fig)
    ds.close()
    print("Done all closed-loop held-out evaluations!")


if __name__ == "__main__":
    main()
