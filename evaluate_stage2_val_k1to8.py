#!/usr/bin/env python3
"""Evaluate Stage 2 Fixed K=2 vs Random K=2-4 checkpoints on val_20 across K=1..8."""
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

OUT = Path("evaluations/unified_mlp_fromscratch_20261129")

CKPTS = {
    "ep276_consolidated": Path("runs/general_v12_highoverlap_mlp_consolidated/model.pt"),
    "fixed_k2_ep278": Path("runs/stage2_mlp_fixed_k2_fwd10k/checkpoint_ep278.pt"),
    "fixed_k2_ep281": Path("runs/stage2_mlp_fixed_k2_fwd10k/checkpoint_ep281.pt"),
    "random_k2to4_ep280": Path("runs/stage2_mlp_random_k2to4_fwd10k/checkpoint_ep280.pt"),
}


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
    OUT.mkdir(parents=True, exist_ok=True)
    ref_dir = Path("evaluations/adaptive_abcd_254ep_20261125/generalization_validation/data")
    manifest = json.loads((ref_dir / "independent_test_manifest.json").read_text())
    runs_20: List[str] = manifest["runs"][:20]
    runs_20_idx = {r: i for i, r in enumerate(runs_20)}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    mean = std = None
    for name, path in CKPTS.items():
        mod, m, s, _ = load_model(path, device)
        models[name] = mod
        if mean is None:
            mean, std = m, s

    ds = VPICWindowDataset(
        h5_dir=Path("/pscratch/sd/b/binxia/VPIC_PPPL_HDF5_by_beta_official2500_none_compat"),
        betas=[0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2],
        delta_t=24, stride_t=2, layout="C T X Z", include_runs=set(runs_20),
    )

    T, X, Z = 24, 154, 62
    depths_keep = {1, 2, 3, 4, 5, 6, 8}
    rec_rows, rc_rows = [], []
    rel_store: Dict[tuple, list] = {(m, kd): [] for m in CKPTS for kd in (1, 2, 4, 8)}

    with torch.no_grad():
        for rname in runs_20:
            r_idx = runs_20_idx[rname]
            L = ds.get_run_length(rname)
            beta_v = float(rname.split("_")[0].replace("beta", ""))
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
                                "run_name": rname, "beta": beta_v,
                                "model": mname, "abs_s": abs(s), "rollout_step": kd,
                                "mse": float(sq[unobs].mean().item()),
                                "var": float(vf[unobs].mean().item()),
                                "gkl": float(gkl_t[unobs].mean().item()),
                            }
                            for ci, cn in enumerate(("Bx", "By", "Bz", "Density")):
                                row[f"{cn}_mse"] = float(sq[ci][unobs[ci]].mean().item())
                                row[f"{cn}_var"] = float(vf[ci][unobs[ci]].mean().item())
                                row[f"{cn}_gkl"] = float(gkl_t[ci][unobs[ci]].mean().item())
                            rec_rows.append(row)

                            if kd in (1, 2, 4, 8):
                                rel_store[(mname, kd)].append((
                                    vf[unobs].detach().cpu().numpy().astype(np.float32),
                                    sq[unobs].detach().cpu().numpy().astype(np.float32),
                                ))
                            if kd in (2, 4, 8):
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
    sum_rows = []
    for k, sk in df_rec.groupby("rollout_step"):
        rm = sk.groupby(["model", "run_name"])[["mse", "var", "gkl"]].mean().reset_index()
        b_ref = rm[rm["model"] == "ep276_consolidated"].set_index("run_name")
        b_k2 = rm[rm["model"] == "fixed_k2_ep278"].set_index("run_name")
        for m in CKPTS:
            sm = sk[sk["model"] == m]
            cur = rm[rm["model"] == m].set_index("run_name").loc[b_ref.index]
            dm, dm_lo, dm_hi = _paired_ci(cur["mse"].to_numpy(), b_ref["mse"].to_numpy())
            dg, dg_lo, dg_hi = _paired_ci(cur["gkl"].to_numpy(), b_ref["gkl"].to_numpy())
            dg_k2, dg_k2_lo, dg_k2_hi = _paired_ci(cur["gkl"].to_numpy(), b_k2["gkl"].to_numpy())
            mse_m, var_m = float(sm["mse"].mean()), float(sm["var"].mean())
            sum_rows.append({
                "rollout_step": int(k), "model": m,
                "n_runs": int(sm["run_name"].nunique()), "n_traj": int(len(sm)),
                "mse": mse_m, "var": var_m, "var_mse_ratio": var_m / max(1e-12, mse_m),
                "gkl": float(sm["gkl"].mean()),
                "dMSE_vs_ep276": dm, "dMSE_lo": dm_lo, "dMSE_hi": dm_hi,
                "dGKL_vs_ep276": dg, "dGKL_lo": dg_lo, "dGKL_hi": dg_hi,
                "dGKL_vs_k2_ep278": dg_k2, "dGKL_k2_lo": dg_k2_lo, "dGKL_k2_hi": dg_k2_hi,
            })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT / "stage2_val20_k1to8_summary.csv", index=False)

    df_rc = pd.DataFrame(rc_rows)
    rc_sum = df_rc.groupby(["rollout_step", "region", "model"], as_index=False)[["mse", "var", "gkl"]].mean()
    rc_sum["var_mse_ratio"] = rc_sum["var"] / rc_sum["mse"].clip(lower=1e-12)
    rc_sum.to_csv(OUT / "stage2_val20_regions.csv", index=False)

    dec_rows = []
    for kd in (1, 2, 4, 8):
        v_ref = np.concatenate([x[0] for x in rel_store[("ep276_consolidated", kd)]])
        q10_ref = np.quantile(v_ref, 0.10)
        mask_ref = v_ref <= q10_ref
        for m in CKPTS:
            vm = np.concatenate([x[0] for x in rel_store[(m, kd)]])
            qm = np.concatenate([x[1] for x in rel_store[(m, kd)]])
            q10_own = np.quantile(vm, 0.10)
            mask_own = vm <= q10_own
            for kind, msk in [("ep276_bottom10", mask_ref), ("own_bottom10", mask_own)]:
                v_sub, q_sub = vm[msk], qm[msk]
                dec_rows.append({
                    "rollout_step": kd, "model": m, "decile_def": kind,
                    "mse": float(q_sub.mean()), "var": float(v_sub.mean()),
                    "var_mse_ratio": float(v_sub.mean() / max(1e-12, q_sub.mean())),
                })
    df_dec = pd.DataFrame(dec_rows)
    df_dec.to_csv(OUT / "stage2_val20_deciles.csv", index=False)

    ch_rows = []
    for k, sk in df_rec.groupby("rollout_step"):
        if k not in (1, 2, 4, 8):
            continue
        for m in CKPTS:
            sm = sk[sk["model"] == m]
            for cn in ("Bx", "By", "Bz", "Density"):
                mse_c = float(sm[f"{cn}_mse"].mean())
                var_c = float(sm[f"{cn}_var"].mean())
                ch_rows.append({
                    "rollout_step": int(k), "model": m, "channel": cn,
                    "mse": mse_c, "var": var_c, "var_mse_ratio": var_c / max(1e-12, mse_c),
                    "gkl": float(sm[f"{cn}_gkl"].mean()),
                })
    df_ch = pd.DataFrame(ch_rows)
    df_ch.to_csv(OUT / "stage2_val20_channels.csv", index=False)

    print("=== SUMMARY K=1..8 ===")
    print(df_sum.to_string(index=False))
    print("\n=== REGIONS K=2,4,8 ===")
    print(rc_sum.to_string(index=False))
    print("\n=== LOW-VAR DECILE ===")
    print(df_dec.to_string(index=False))
    print("\n=== CHANNELS K=4,8 ===")
    print(df_ch[df_ch["rollout_step"].isin([4, 8])].to_string(index=False))


if __name__ == "__main__":
    main()
