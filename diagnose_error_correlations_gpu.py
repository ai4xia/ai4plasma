#!/usr/bin/env python3
"""Comprehensive mechanism diagnostic: consecutive correlations, k=1->2 contraction,
low-variance tail, spatiotemporal ACF, matched-state test, and variance-input perturbation.
"""
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from data.masking import _random_probe_plane
from data.vpic_hdf5_dataset import VPICWindowDataset
from evaluate_phase_d_sliding_pilot import load_model
from train_masked_unet3d import PhaseDStreamingBatch, build_sliding_reuse_input
from visualize_mask_patterns_unet3d import normalize

OUT = Path("evaluations/recursive_error_correlation_diagnostic_20261129")
OUT.mkdir(parents=True, exist_ok=True)


def _gkl_t(sq: torch.Tensor, vf: torch.Tensor) -> torch.Tensor:
    m_s = sq.clamp_min(1e-8)
    v_s = vf.clamp_min(1e-8)
    return m_s * torch.log(m_s / v_s) - m_s + v_s


def _pearson(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() < 10:
        return float("nan")
    ac = a - a.mean()
    bc = b - b.mean()
    denom = torch.sqrt((ac * ac).sum() * (bc * bc).sum()).clamp_min(1e-12)
    return float((ac * bc).sum().item() / denom.item())


def _make_indep_bd(b_pct: int, d_pct: int, T: int, X: int, Z: int, gen: torch.Generator, device: torch.device) -> torch.Tensor:
    S = X * Z
    pb = _random_probe_plane(1, 1, X, Z, int(round(S * b_pct / 100.0)), gen)[0]
    pd_p = _random_probe_plane(1, 1, X, Z, int(round(S * d_pct / 100.0)), gen)[0]
    return torch.cat([pb.expand(1, 3, T, X, Z), pd_p.expand(1, 1, T, X, Z)], dim=1).to(device=device, dtype=torch.float32)


def main() -> None:
    split = json.loads(Path("split.json").read_text())
    by_beta: Dict[float, List[str]] = {}
    for r in split["val_runs"]:
        b = float(str(r).split("_")[0].replace("beta", ""))
        by_beta.setdefault(b, []).append(str(r))
    val_20 = [r for b in sorted(by_beta) for r in sorted(by_beta[b])[:2]]

    ref_dir = Path("evaluations/adaptive_abcd_254ep_20261125/generalization_validation/data")
    manifest = json.loads((ref_dir / "independent_test_manifest.json").read_text())
    runs_60: List[str] = manifest["runs"]
    heldout_30: List[str] = [r for i, r in enumerate(runs_60) if (i % 6) < 3]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpts = {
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

    all_runs = list(set(val_20) | set(heldout_30))
    ds = VPICWindowDataset(
        h5_dir=Path("/pscratch/sd/b/binxia/VPIC_PPPL_HDF5_by_beta_official2500_none_compat"),
        betas=[0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2],
        delta_t=24, stride_t=2, layout="C T X Z", include_runs=set(all_runs),
    )
    T, X, Z = 24, 154, 62

    # ------------------------------------------------------------------
    # PART A: Mechanism exploration on val_20 (indep_50_50, 50_5, 5_50)
    # ------------------------------------------------------------------
    corr_rows = []
    first_reuse_rows = []
    acf_rows = []
    matched_state_samples = []  # compact subsample for matched-state analysis
    rel_store_val: Dict[tuple, list] = {(m, kd): [] for m in models for kd in (1, 2, 4, 8)}

    layouts_val = [("indep_50_50", 50, 50), ("indep_50_5", 50, 5), ("indep_5_50", 5, 50)]
    for lay_name, b_pct, d_pct in layouts_val:
        for r_idx, rname in enumerate(val_20):
            L = ds.get_run_length(rname)
            beta_v = float(rname.split("_")[0].replace("beta", ""))
            full_norm = normalize(ds.get_run_slice(rname, 0, L).unsqueeze(0).to(device), mean, std)
            gm = torch.Generator("cpu").manual_seed(82000 + r_idx * 31 + b_pct * 7 + d_pct)
            mk = _make_indep_bd(b_pct, d_pct, T, X, Z, gm, device)
            unobs = mk[0] < 0.5

            for s in (1, -1, 6, -6, 12, -12, 24, -24):
                if L < T + 3 * abs(s):
                    continue
                max_k = min(8, 1 + (L - T) // abs(s))
                start_0 = 0 if s > 0 else (L - T)
                gn = torch.Generator("cpu").manual_seed(81000 + r_idx * 100 + s + 10)
                all_n = torch.randn((1, 4, L, X, Z), generator=gn, dtype=torch.float32).to(device)

                pred_cnt_abs = torch.zeros(L, dtype=torch.int32, device=device)
                rc_per_k = []
                for k in range(max_k):
                    tk = start_0 + k * s
                    rc_per_k.append(pred_cnt_abs[tk : tk + T].clone())
                    pred_cnt_abs[tk : tk + T] += 1

                for mname, mod in models.items():
                    if lay_name != "indep_50_50" and mname == "ctrl_uniform_ep276":
                        continue
                    pp = pv = prev_err = None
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
                        err_k = pk[0].float() - wk[0]
                        vf_k = vk[0].float()
                        sq_k = err_k.square()
                        kd = k + 1

                        # 1. Consecutive error correlation on overlapping unobserved voxels
                        if k > 0 and abs(s) < T and lay_name == "indep_50_50":
                            curr_sl, prev_sl = PhaseDStreamingBatch.overlap_slices(s, T)
                            ov_unobs = unobs[:, curr_sl]
                            e0 = prev_err[:, prev_sl][ov_unobs]
                            e1 = err_k[:, curr_sl][ov_unobs]
                            v0 = pv[0].float()[:, prev_sl][ov_unobs]
                            v1 = vf_k[:, curr_sl][ov_unobs]
                            m0 = e0.square().mean().item()
                            m1 = e1.square().mean().item()
                            vm0 = v0.mean().item()
                            vm1 = v1.mean().item()
                            corr_rows.append({
                                "run_name": rname, "beta": beta_v, "model": mname, "slide_step": s,
                                "abs_s": abs(s), "transition": f"{k}->{kd}", "k_next": kd, "channel": "all",
                                "pearson_e": _pearson(e0, e1),
                                "pearson_sq": _pearson(e0.square(), e1.square()),
                                "sign_agree": float(((e0 >= 0) == (e1 >= 0)).float().mean().item()),
                                "mse_prev": m0, "mse_next": m1, "var_prev": vm0, "var_next": vm1,
                                "var_ratio": vm1 / max(1e-12, vm0), "mse_ratio": m1 / max(1e-12, m0),
                                "contraction_ratio": (vm1 / max(1e-12, vm0)) / max(1e-12, m1 / max(1e-12, m0)),
                            })
                            for ci, cn in enumerate(("Bx", "By", "Bz", "Density")):
                                u_c = ov_unobs[ci]
                                ec0 = prev_err[ci, prev_sl][u_c]
                                ec1 = err_k[ci, curr_sl][u_c]
                                vc0 = pv[0, ci].float()[prev_sl][u_c]
                                vc1 = vf_k[ci, curr_sl][u_c]
                                mc0, mc1 = ec0.square().mean().item(), ec1.square().mean().item()
                                vmc0, vmc1 = vc0.mean().item(), vc1.mean().item()
                                corr_rows.append({
                                    "run_name": rname, "beta": beta_v, "model": mname, "slide_step": s,
                                    "abs_s": abs(s), "transition": f"{k}->{kd}", "k_next": kd, "channel": cn,
                                    "pearson_e": _pearson(ec0, ec1),
                                    "pearson_sq": _pearson(ec0.square(), ec1.square()),
                                    "sign_agree": float(((ec0 >= 0) == (ec1 >= 0)).float().mean().item()),
                                    "mse_prev": mc0, "mse_next": mc1, "var_prev": vmc0, "var_next": vmc1,
                                    "var_ratio": vmc1 / max(1e-12, vmc0), "mse_ratio": mc1 / max(1e-12, mc0),
                                    "contraction_ratio": (vmc1 / max(1e-12, vmc0)) / max(1e-12, mc1 / max(1e-12, mc0)),
                                })

                            # 2. First-reuse k=1->2 detailed binning by incoming var_1
                            if kd == 2 and r_idx < 10:
                                q_edges = torch.quantile(v0, torch.linspace(0, 1, 6, device=device))
                                gkl12 = _gkl_t(e1.square(), v1)
                                for qb in range(5):
                                    sel = (v0 >= q_edges[qb]) & (v0 < q_edges[qb + 1]) if qb < 4 else (v0 >= q_edges[qb]) & (v0 <= q_edges[qb + 1])
                                    if bool(sel.any().item()):
                                        first_reuse_rows.append({
                                            "run_name": rname, "model": mname, "abs_s": abs(s), "in_var_quintile": qb,
                                            "var_1": float(v0[sel].mean().item()),
                                            "mse_1": float(e0[sel].square().mean().item()),
                                            "var_2": float(v1[sel].mean().item()),
                                            "mse_2": float(e1[sel].square().mean().item()),
                                            "gkl_2": float(gkl12[sel].mean().item()),
                                            "pearson_e": _pearson(e0[sel], e1[sel]),
                                        })

                        # 3. Low-variance reliability store (indep_50_50)
                        if lay_name == "indep_50_50" and kd in (1, 2, 4, 8):
                            rc_t = rc_per_k[k].view(1, T, 1, 1).expand(4, T, X, Z)
                            # Store compact float16/int8 numpy arrays for quantile & tail anatomy
                            rel_store_val[(mname, kd)].append((
                                vf_k[unobs].detach().cpu().numpy().astype(np.float32),
                                sq_k[unobs].detach().cpu().numpy().astype(np.float32),
                                rc_t[unobs].detach().cpu().numpy().astype(np.int8),
                                np.broadcast_to(np.arange(4, dtype=np.int8)[:, None, None, None], (4, T, X, Z))[unobs.cpu().numpy()],
                                np.full(int(unobs.sum().item()), beta_v, dtype=np.float32),
                                np.full(int(unobs.sum().item()), abs(s), dtype=np.int8),
                            ))

                        # 4. Spatiotemporal ACF at k=1 and k=4 on indep_50_50 (first 10 runs)
                        if lay_name == "indep_50_50" and r_idx < 10 and kd in (1, 4) and s in (1, 6, 12, 24):
                            for ci, cn in enumerate(("Bx", "By", "Bz", "Density")):
                                uc = unobs[ci]
                                ec = err_k[ci]
                                for lag in (1, 2, 4, 8):
                                    # Temporal lag
                                    mt = uc[:-lag] & uc[lag:]
                                    acf_rows.append({"model": mname, "k": kd, "abs_s": s, "channel": cn, "axis": "dt", "lag": lag,
                                                     "corr_e": _pearson(ec[:-lag][mt], ec[lag:][mt]),
                                                     "corr_sq": _pearson(ec[:-lag][mt].square(), ec[lag:][mt].square())})
                                    # Spatial x lag
                                    mx = uc[:, :-lag] & uc[:, lag:]
                                    acf_rows.append({"model": mname, "k": kd, "abs_s": s, "channel": cn, "axis": "dx", "lag": lag,
                                                     "corr_e": _pearson(ec[:, :-lag][mx], ec[:, lag:][mx]),
                                                     "corr_sq": _pearson(ec[:, :-lag][mx].square(), ec[:, lag:][mx].square())})
                                    # Spatial z lag
                                    mz = uc[:, :, :-lag] & uc[:, :, lag:]
                                    acf_rows.append({"model": mname, "k": kd, "abs_s": s, "channel": cn, "axis": "dz", "lag": lag,
                                                     "corr_e": _pearson(ec[:, :, :-lag][mz], ec[:, :, lag:][mz]),
                                                     "corr_sq": _pearson(ec[:, :, :-lag][mz].square(), ec[:, :, lag:][mz].square())})

                        # 5. Matched-state subsample on ho50_ep276, indep_50_50, k=4, s in (1,6,12)
                        if lay_name == "indep_50_50" and mname == "ho50_ep276" and kd == 4 and s in (1, 6, 12):
                            rc_t = rc_per_k[k].view(1, T, 1, 1).expand(4, T, X, Z)
                            reused_m = unobs & (rc_t >= 1)
                            if bool(reused_m.any().item()):
                                in_val = ik[0, :4]
                                in_var = ik[0, 4:]
                                # Local spatial gradient magnitude & local neighbor variance
                                gx = torch.zeros_like(in_val)
                                gx[:, :, :-1] = (in_val[:, :, 1:] - in_val[:, :, :-1]).abs()
                                gz = torch.zeros_like(in_val)
                                gz[:, :, :, :-1] = (in_val[:, :, :, 1:] - in_val[:, :, :, :-1]).abs()
                                grad_mag = gx + gz
                                ch_idx = torch.arange(4, device=device).view(4, 1, 1, 1).expand(4, T, X, Z)
                                idx_flat = torch.nonzero(reused_m, as_tuple=False)
                                step_sub = max(1, idx_flat.shape[0] // 250)
                                sel_idx = idx_flat[::step_sub]
                                c_i, t_i, x_i, z_i = sel_idx[:, 0], sel_idx[:, 1], sel_idx[:, 2], sel_idx[:, 3]
                                for j in range(min(250, sel_idx.shape[0])):
                                    ci_, ti_, xi_, zi_ = int(c_i[j]), int(t_i[j]), int(x_i[j]), int(z_i[j])
                                    matched_state_samples.append({
                                        "beta": beta_v, "abs_s": s, "channel": ci_,
                                        "reuse_count": int(rc_t[ci_, ti_, xi_, zi_].item()),
                                        "in_var": float(in_var[ci_, ti_, xi_, zi_].item()),
                                        "grad_mag": float(grad_mag[ci_, ti_, xi_, zi_].item()),
                                        "pred_var": float(vf_k[ci_, ti_, xi_, zi_].item()),
                                        "sq_err": float(sq_k[ci_, ti_, xi_, zi_].item()),
                                    })

                        pp, pv, prev_err = pk, vk, err_k

    pd.DataFrame(corr_rows).to_csv(OUT / "matched_recursive_error_statistics.csv", index=False)
    pd.DataFrame(first_reuse_rows).to_csv(OUT / "first_reuse_variance_contraction.csv", index=False)
    pd.DataFrame(acf_rows).to_csv(OUT / "spatiotemporal_error_correlations.csv", index=False)
    pd.DataFrame(matched_state_samples).to_csv(OUT / "raw_matched_state_samples.csv", index=False)

    # Process low_variance_reliability.csv on val_20
    rel_rows = []
    tail_rows = []
    for (mname, kd), chunks in rel_store_val.items():
        v_cat = np.concatenate([c[0] for c in chunks])
        e_cat = np.concatenate([c[1] for c in chunks])
        rc_cat = np.concatenate([c[2] for c in chunks])
        ch_cat = np.concatenate([c[3] for c in chunks])
        b_cat = np.concatenate([c[4] for c in chunks])
        s_cat = np.concatenate([c[5] for c in chunks])
        m_s = np.maximum(1e-8, e_cat)
        v_s = np.maximum(1e-8, v_cat)
        gkl_all = m_s * np.log(m_s / v_s) - m_s + v_s
        total_gkl = float(gkl_all.sum())
        qs = np.quantile(v_cat, np.linspace(0, 1, 11))
        for b in range(10):
            sel = (v_cat >= qs[b]) & (v_cat < qs[b + 1]) if b < 9 else (v_cat >= qs[b]) & (v_cat <= qs[b + 1])
            pv_m = float(v_cat[sel].mean())
            ee_m = float(e_cat[sel].mean())
            ee_med = float(np.median(e_cat[sel]))
            ee_p99 = float(np.quantile(e_cat[sel], 0.99))
            g_sum = float(gkl_all[sel].sum())
            rel_rows.append({
                "split": "val_20", "model": mname, "rollout_step": kd, "bin": b,
                "n_vox": int(sel.sum()), "pred_var": pv_m, "emp_sq_err": ee_m,
                "emp_sq_err_median": ee_med, "emp_sq_err_p99": ee_p99,
                "var_mse_ratio": pv_m / max(1e-12, ee_m),
                "bin_gkl": float(gkl_all[sel].mean()),
                "frac_total_gkl": g_sum / max(1e-12, total_gkl),
            })
            if b == 0 and mname == "ho50_ep276" and kd == 4:
                for ci, cn in enumerate(("Bx", "By", "Bz", "Density")):
                    tail_rows.append({"dim": "channel", "val": cn, "share": float((ch_cat[sel] == ci).mean())})
                for abs_s in (1, 6, 12, 24):
                    tail_rows.append({"dim": "abs_s", "val": str(abs_s), "share": float((s_cat[sel] == abs_s).mean())})
                for rc_v in (0, 1, 2, 3):
                    tail_rows.append({"dim": "reuse_count", "val": str(rc_v), "share": float((rc_cat[sel] == rc_v).mean())})
                tail_rows.append({"dim": "beta_low_le06", "val": "share", "share": float((b_cat[sel] <= 0.06).mean())})
                tail_rows.append({"dim": "beta_high_ge15", "val": "share", "share": float((b_cat[sel] >= 0.15).mean())})
    pd.DataFrame(rel_rows).to_csv(OUT / "low_variance_reliability.csv", index=False)
    pd.DataFrame(tail_rows).to_csv(OUT / "raw_tail_anatomy.csv", index=False)

    # ------------------------------------------------------------------
    # PART B: Controlled variance-input perturbation probe on val_20 (ho50_ep276, s in {1,6}, k=1..4)
    # ------------------------------------------------------------------
    pert_rows = []
    mod_ho = models["ho50_ep276"]
    for scale in (0.5, 1.0, 2.0, 4.0):
        for r_idx, rname in enumerate(val_20[:10]):
            L = ds.get_run_length(rname)
            full_norm = normalize(ds.get_run_slice(rname, 0, L).unsqueeze(0).to(device), mean, std)
            gm = torch.Generator("cpu").manual_seed(82000 + r_idx * 31 + 50 * 7 + 50)
            mk = _make_indep_bd(50, 50, T, X, Z, gm, device)
            unobs = mk[0] < 0.5
            for s in (1, 6):
                if L < T + 3 * s:
                    continue
                gn = torch.Generator("cpu").manual_seed(81000 + r_idx * 100 + s + 10)
                all_n = torch.randn((1, 4, L, X, Z), generator=gn, dtype=torch.float32).to(device)
                pp = pv = None
                for k in range(4):
                    tk = k * s
                    wk = full_norm[:, :, tk : tk + T]
                    nk = all_n[:, :, tk : tk + T]
                    if k == 0:
                        iv = 1.0 - mk
                        ik = torch.cat([torch.where(iv > 0.5, nk, wk), iv], dim=1)
                    else:
                        ik, _ = build_sliding_reuse_input(
                            wk, mk, pp, pv * scale, slide_step=s, noise_b=nk, reuse_gradient_scale=0.0
                        )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pk, vk = mod_ho(ik)
                    sq = (pk[0].float() - wk[0]).square()
                    vf = vk[0].float()
                    pert_rows.append({
                        "scale": scale, "run_name": rname, "abs_s": s, "rollout_step": k + 1,
                        "mse": float(sq[unobs].mean().item()),
                        "var": float(vf[unobs].mean().item()),
                        "gkl": float(_gkl_t(sq[unobs], vf[unobs]).mean().item()),
                    })
                    pp, pv = pk, vk
    pd.DataFrame(pert_rows).to_csv(OUT / "raw_perturbation_probe.csv", index=False)
    ds.close()
    print("Done all GPU diagnostics!")


if __name__ == "__main__":
    main()
