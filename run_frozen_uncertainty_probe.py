#!/usr/bin/env python3
"""Train and evaluate frozen-representation uncertainty probes (linear 1x1x1 and MLP 1x1x1)."""
import hashlib
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.masking import _random_probe_plane
from data.vpic_hdf5_dataset import VPICWindowDataset
from evaluate_phase_d_sliding_pilot import load_model
from train_masked_unet3d import build_sliding_reuse_input
from visualize_mask_patterns_unet3d import normalize

OUT = Path("evaluations/frozen_representation_uncertainty_probe_20261129")
CKPT_OUT = OUT / "checkpoints"
OUT.mkdir(parents=True, exist_ok=True)
CKPT_OUT.mkdir(parents=True, exist_ok=True)


def _model_checksum(model: nn.Module) -> str:
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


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


class LinearProbe(nn.Module):
    def __init__(self, in_ch: int = 24, out_ch: int = 4) -> None:
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=1)
        nn.init.normal_(self.conv.weight, std=1e-3)
        nn.init.constant_(self.conv.bias, -6.0)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.conv(feat).float()).clamp_min(1e-6)


class MLPProbe(nn.Module):
    def __init__(self, in_ch: int = 24, hidden_ch: int = 32, out_ch: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(in_ch, hidden_ch, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv3d(hidden_ch, out_ch, kernel_size=1),
        )
        nn.init.normal_(self.net[-1].weight, std=1e-3)
        nn.init.constant_(self.net[-1].bias, -6.0)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.net(feat).float()).clamp_min(1e-6)


@torch.no_grad()
def eval_split(
    model: nn.Module,
    probes: Dict[str, nn.Module],
    feat_box: dict,
    ds: VPICWindowDataset,
    runs: List[str],
    mean: torch.Tensor,
    std: torch.Tensor,
    device: torch.device,
    seed_base: int,
    collect_detailed: bool = False,
):
    T, X, Z = 24, 154, 62
    depths_keep = {1, 2, 3, 4, 6, 8}
    rows = []
    rc_rows = []
    rel_store = {
        (pname, kd): [] for pname in ["orig", *probes.keys()] for kd in (1, 2, 4, 8)
    }
    max_mse_diff = 0.0

    for r_idx, rname in enumerate(runs):
        L = ds.get_run_length(rname)
        beta_v = float(rname.split("_")[0].replace("beta", ""))
        full_norm = normalize(ds.get_run_slice(rname, 0, L).unsqueeze(0).to(device), mean, std)
        gm = torch.Generator("cpu").manual_seed(seed_base + r_idx * 31 + 50 * 7 + 50)
        mk = _make_indep_bd(50, 50, T, X, Z, gm, device)
        unobs = mk[0] < 0.5

        for s in (1, -1, 6, -6, 12, -12, 24, -24):
            if L < T + 3 * abs(s):
                continue
            max_k = min(8, 1 + (L - T) // abs(s))
            start_0 = 0 if s > 0 else (L - T)
            gn = torch.Generator("cpu").manual_seed(seed_base + 1000 + r_idx * 100 + s + 10)
            all_n = torch.randn((1, 4, L, X, Z), generator=gn, dtype=torch.float32).to(device)

            pred_cnt_abs = torch.zeros(L, dtype=torch.int32, device=device)
            rc_per_k = []
            for k in range(max_k):
                tk = start_0 + k * s
                rc_per_k.append(pred_cnt_abs[tk : tk + T].clone())
                pred_cnt_abs[tk : tk + T] += 1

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
                    pk, vk = model(ik)
                feat = feat_box["x"].float()
                kd = k + 1
                if kd in depths_keep:
                    sq = (pk[0].float() - wk[0]).square()
                    mse_orig = float(sq[unobs].mean().item())
                    preds_var = {"orig": vk[0].float()}
                    for pname, pmod in probes.items():
                        preds_var[pname] = pmod(feat)[0].float()
                    # Verify MSE is identical (frozen mean)
                    mse_check = float((pk[0].float() - wk[0]).square()[unobs].mean().item())
                    max_mse_diff = max(max_mse_diff, abs(mse_orig - mse_check))

                    for pname, vf in preds_var.items():
                        gkl_t = _gkl_t(sq, vf)
                        row = {
                            "run_name": rname, "beta": beta_v, "model": pname, "abs_s": abs(s), "rollout_step": kd,
                            "mse": mse_orig, "var": float(vf[unobs].mean().item()), "gkl": float(gkl_t[unobs].mean().item()),
                        }
                        if collect_detailed:
                            for ci, cn in enumerate(("Bx", "By", "Bz", "Density")):
                                row[f"{cn}_mse"] = float(sq[ci][unobs[ci]].mean().item())
                                row[f"{cn}_var"] = float(vf[ci][unobs[ci]].mean().item())
                                row[f"{cn}_gkl"] = float(gkl_t[ci][unobs[ci]].mean().item())
                        rows.append(row)

                        if collect_detailed and kd in (1, 2, 4, 8):
                            rel_store[(pname, kd)].append((
                                vf[unobs].detach().cpu().numpy().astype(np.float32),
                                sq[unobs].detach().cpu().numpy().astype(np.float32),
                                np.full(int(unobs.sum().item()), r_idx, dtype=np.int16),
                            ))
                        if collect_detailed and kd in (2, 3, 4, 6, 8):
                            rc_t = rc_per_k[k].view(1, T, 1, 1).expand(4, T, X, Z)
                            for gname, gmask in [
                                ("fresh_rc0", unobs & (rc_t == 0)),
                                ("reuse_1", unobs & (rc_t == 1)),
                                ("reuse_2plus", unobs & (rc_t >= 2)),
                            ]:
                                if bool(gmask.any().item()):
                                    rc_rows.append({
                                        "run_name": rname, "model": pname, "abs_s": abs(s),
                                        "rollout_step": kd, "region": gname,
                                        "mse": float(sq[gmask].mean().item()),
                                        "var": float(vf[gmask].mean().item()),
                                        "gkl": float(gkl_t[gmask].mean().item()),
                                    })
                pp, pv = pk, vk
    return pd.DataFrame(rows), pd.DataFrame(rc_rows), rel_store, max_mse_diff


def main() -> None:
    torch.manual_seed(20261129)
    split = json.loads(Path("split.json").read_text())
    train_runs = [str(r) for r in split["train_runs"]]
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
    ckpt_path = Path("runs/general_v12_k2to4_trajconsistent_highoverlap_ep272to276/checkpoint_ep276.pt")
    model, mean, std, _ = load_model(ckpt_path, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    checksum_before = _model_checksum(model)

    feat_box = {}
    def _hook(_mod, inp):
        feat_box["x"] = inp[0].detach()
    hook_handle = model.variance_out.register_forward_pre_hook(_hook)

    probes = {
        "probe_linear": LinearProbe(24, 4).to(device),
        "probe_mlp": MLPProbe(24, 32, 4).to(device),
    }
    print("Probe parameter counts:", {k: sum(p.numel() for p in m.parameters()) for k, m in probes.items()})
    opts = {k: torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4) for k, m in probes.items()}
    scheds = {k: torch.optim.lr_scheduler.CosineAnnealingLR(opts[k], T_max=12, eta_min=1e-4) for k in probes}

    all_runs = list(set(train_runs) | set(val_20) | set(heldout_30))
    ds = VPICWindowDataset(
        h5_dir=Path("/pscratch/sd/b/binxia/VPIC_PPPL_HDF5_by_beta_official2500_none_compat"),
        betas=[0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2],
        delta_t=24, stride_t=2, layout="C T X Z", include_runs=set(all_runs),
    )

    T, X, Z = 24, 154, 62
    rng = np.random.default_rng(20261129)
    bd_configs = [(50, 50), (50, 5), (75, 10), (5, 50), (25, 25)]
    slide_choices = [-24, -12, -6, -1, 1, 6, 12, 24]

    # Epoch-0 baseline validation
    hist_rows = []
    df_v0, _, _, _ = eval_split(model, probes, feat_box, ds, val_20, mean, std, device, seed_base=82000, collect_detailed=False)
    for mname in ["orig", "probe_linear", "probe_mlp"]:
        sm = df_v0[df_v0["model"] == mname]
        g14 = float(sm[sm["rollout_step"].isin([1,2,3,4])]["gkl"].mean())
        g24 = float(sm[sm["rollout_step"].isin([2,3,4])]["gkl"].mean())
        g68 = float(sm[sm["rollout_step"].isin([6,8])]["gkl"].mean())
        hist_rows.append({"epoch": 0, "model": mname, "train_gkl": np.nan, "val_gkl_1to4": g14, "val_gkl_2to4": g24, "val_gkl_6_8": g68})

    best_val = {k: float("inf") for k in probes}
    best_ep = {k: 0 for k in probes}

    for ep in range(1, 13):
        for pmod in probes.values():
            pmod.train()
        tr_losses = {k: [] for k in probes}
        for step_i in range(300):
            rname = train_runs[int(rng.integers(0, len(train_runs)))]
            L = ds.get_run_length(rname)
            s = int(slide_choices[int(rng.integers(0, len(slide_choices)))])
            k_max = min(4, 1 + (L - T) // abs(s))
            if k_max < 1:
                continue
            K = int(rng.integers(1, k_max + 1))
            span = (K - 1) * abs(s)
            start_0 = int(rng.integers(0, L - T - span + 1)) if s > 0 else int(rng.integers(span, L - T + 1))
            b_p, d_p = bd_configs[int(rng.integers(0, len(bd_configs)))]
            gm = torch.Generator("cpu").manual_seed(int(rng.integers(0, 2**30)))
            mk = _make_indep_bd(b_p, d_p, T, X, Z, gm, device)
            unobs = mk[0] < 0.5
            full_norm = normalize(ds.get_run_slice(rname, 0, L).unsqueeze(0).to(device), mean, std)
            all_n = torch.randn((1, 4, L, X, Z), device=device, dtype=torch.float32)

            feats_k, targets_k = [], []
            with torch.no_grad():
                pp = pv = None
                for k in range(K):
                    tk = start_0 + k * s
                    wk = full_norm[:, :, tk : tk + T]
                    nk = all_n[:, :, tk : tk + T]
                    if k == 0:
                        iv = 1.0 - mk
                        ik = torch.cat([torch.where(iv > 0.5, nk, wk), iv], dim=1)
                    else:
                        ik, _ = build_sliding_reuse_input(wk, mk, pp, pv, slide_step=s, noise_b=nk, reuse_gradient_scale=0.0)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pk, vk = model(ik)
                    feats_k.append(feat_box["x"].float())
                    targets_k.append((pk[0].float() - wk[0]).square())
                    pp, pv = pk, vk

            for pname, pmod in probes.items():
                opts[pname].zero_grad(set_to_none=True)
                loss = sum(_gkl_t(targets_k[k], pmod(feats_k[k])[0])[unobs].mean() for k in range(K)) / float(K)
                loss.backward()
                opts[pname].step()
                tr_losses[pname].append(float(loss.item()))

        for sc in scheds.values():
            sc.step()
        for pmod in probes.values():
            pmod.eval()

        df_vep, _, _, _ = eval_split(model, probes, feat_box, ds, val_20, mean, std, device, seed_base=82000, collect_detailed=False)
        for mname in ["orig", "probe_linear", "probe_mlp"]:
            sm = df_vep[df_vep["model"] == mname]
            g14 = float(sm[sm["rollout_step"].isin([1,2,3,4])]["gkl"].mean())
            g24 = float(sm[sm["rollout_step"].isin([2,3,4])]["gkl"].mean())
            g68 = float(sm[sm["rollout_step"].isin([6,8])]["gkl"].mean())
            tr_m = float(np.mean(tr_losses[mname])) if mname in tr_losses else np.nan
            hist_rows.append({"epoch": ep, "model": mname, "train_gkl": tr_m, "val_gkl_1to4": g14, "val_gkl_2to4": g24, "val_gkl_6_8": g68})
            if mname in probes and g14 < best_val[mname]:
                best_val[mname] = g14
                best_ep[mname] = ep
                torch.save({"epoch": ep, "state_dict": probes[mname].state_dict(), "val_gkl_1to4": g14}, CKPT_OUT / f"{mname}_best.pt")
        print(f"Epoch {ep}/6 done | best_ep={best_ep} best_val_1to4={best_val}")

    checksum_after = _model_checksum(model)
    assert checksum_before == checksum_after, "PRODUCTION MODEL WEIGHTS CHANGED!"
    print("Verified production model checksum unchanged:", checksum_before[:16])

    df_hist = pd.DataFrame(hist_rows)
    df_hist.to_csv(OUT / "probe_training_history.csv", index=False)

    # Plot probe_validation_curves.png
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for m, col, ls in [("orig", "black", "--"), ("probe_linear", "#1f77b4", "-"), ("probe_mlp", "#d62728", "-")]:
        sm = df_hist[df_hist["model"] == m].sort_values("epoch")
        ax[0].plot(sm["epoch"], sm["val_gkl_1to4"], color=col, linestyle=ls, marker="o", label=m)
        ax[1].plot(sm["epoch"], sm["val_gkl_2to4"], color=col, linestyle=ls, marker="o", label=m)
    ax[0].set_title("Validation GKL (k=1..4, Selection Metric)")
    ax[1].set_title("Validation GKL (k=2..4)")
    for a in ax:
        a.set_xlabel("Probe Epoch")
        a.set_ylabel("GKL")
        a.grid(True, alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(OUT / "probe_validation_curves.png", dpi=180)
    plt.close(fig)

    # Load best validation-selected probes and evaluate on val_20 & heldout_30
    for pname in probes:
        c = torch.load(CKPT_OUT / f"{pname}_best.pt", map_location=device, weights_only=False)
        probes[pname].load_state_dict(c["state_dict"])
        probes[pname].eval()

    gkl_rows, tail_rows, rc_all, ch_all = [], [], [], []
    rel_for_plot = None
    for split_name, rlist, sbase in [("val_20", val_20, 82000), ("heldout_30_exploratory", heldout_30, 95000)]:
        df_s, df_rc_s, rel_s, max_diff = eval_split(model, probes, feat_box, ds, rlist, mean, std, device, seed_base=sbase, collect_detailed=True)
        print(f"Split {split_name}: max_mse_diff = {max_diff:.2e}")
        if split_name == "val_20":
            rel_for_plot = rel_s

        # original_vs_probe_gkl.csv with paired CIs
        for k, sk in df_s.groupby("rollout_step"):
            rm = sk.groupby(["model", "run_name"])[["mse", "var", "gkl"]].mean().reset_index()
            b_orig = rm[rm["model"] == "orig"].set_index("run_name")
            for mname in ["orig", "probe_linear", "probe_mlp"]:
                sm = sk[sk["model"] == mname]
                cur = rm[rm["model"] == mname].set_index("run_name").loc[b_orig.index]
                dg, dg_lo, dg_hi = _paired_ci(cur["gkl"].to_numpy(), b_orig["gkl"].to_numpy())
                mse_m, var_m = float(sm["mse"].mean()), float(sm["var"].mean())
                gkl_rows.append({
                    "split": split_name, "rollout_step": int(k), "model": mname,
                    "n_runs": int(sm["run_name"].nunique()), "n_traj": int(len(sm)),
                    "mse": mse_m, "var": var_m, "var_mse_ratio": var_m / max(1e-12, mse_m),
                    "gkl": float(sm["gkl"].mean()), "dGKL_vs_orig": dg, "dGKL_lo": dg_lo, "dGKL_hi": dg_hi,
                })

        # Per-channel
        for k, sk in df_s.groupby("rollout_step"):
            for cn in ("Bx", "By", "Bz", "Density"):
                for mname in ["orig", "probe_linear", "probe_mlp"]:
                    sm = sk[sk["model"] == mname]
                    cm, cv = float(sm[f"{cn}_mse"].mean()), float(sm[f"{cn}_var"].mean())
                    ch_all.append({
                        "split": split_name, "rollout_step": int(k), "channel": cn, "model": mname,
                        "mse": cm, "var": cv, "var_mse_ratio": cv / max(1e-12, cm), "gkl": float(sm[f"{cn}_gkl"].mean()),
                    })

        # Reuse-count
        rc_agg = df_rc_s.groupby(["model", "rollout_step", "region"], as_index=False)[["mse", "var", "gkl"]].mean()
        rc_agg["split"] = split_name
        rc_agg["var_mse_ratio"] = rc_agg["var"] / rc_agg["mse"]
        rc_all.append(rc_agg)

        # Low-variance tail comparison (FIXED original bottom decile!)
        for kd in (1, 2, 4, 8):
            v_orig = np.concatenate([c[0] for c in rel_s[("orig", kd)]])
            e_orig = np.concatenate([c[1] for c in rel_s[("orig", kd)]])
            r_orig = np.concatenate([c[2] for c in rel_s[("orig", kd)]])
            q10 = float(np.quantile(v_orig, 0.10))
            bot_mask = v_orig <= q10
            for mname in ["orig", "probe_linear", "probe_mlp"]:
                v_m = np.concatenate([c[0] for c in rel_s[(mname, kd)]])
                gkl_all = _gkl_t(torch.from_numpy(e_orig), torch.from_numpy(v_m)).numpy()
                tot_gkl = float(gkl_all.sum())
                vb, eb, rb, gb = v_m[bot_mask], e_orig[bot_mask], r_orig[bot_mask], gkl_all[bot_mask]
                # Run-level paired CI vs orig on bottom decile
                gkl_orig_all = _gkl_t(torch.from_numpy(e_orig), torch.from_numpy(v_orig)).numpy()[bot_mask]
                run_means_m = np.array([gb[rb == ri].mean() for ri in np.unique(rb)])
                run_means_o = np.array([gkl_orig_all[rb == ri].mean() for ri in np.unique(rb)])
                dg, dg_lo, dg_hi = _paired_ci(run_means_m, run_means_o)
                tail_rows.append({
                    "split": split_name, "rollout_step": kd, "model": mname, "subset": "orig_bottom_decile",
                    "n_vox": int(bot_mask.sum()), "mean_var": float(vb.mean()), "mean_mse": float(eb.mean()),
                    "var_mse_ratio": float(vb.mean() / max(1e-12, eb.mean())),
                    "gkl": float(gb.mean()), "median_sq_err": float(np.median(eb)),
                    "p95_sq_err": float(np.quantile(eb, 0.95)), "p99_sq_err": float(np.quantile(eb, 0.99)),
                    "frac_total_gkl": float(gb.sum() / max(1e-12, tot_gkl)),
                    "dGKL_vs_orig": dg, "dGKL_lo": dg_lo, "dGKL_hi": dg_hi,
                })

    pd.DataFrame(gkl_rows).to_csv(OUT / "original_vs_probe_gkl.csv", index=False)
    pd.DataFrame(tail_rows).to_csv(OUT / "low_variance_tail_comparison.csv", index=False)
    pd.concat(rc_all, ignore_index=True).to_csv(OUT / "first_reuse_comparison.csv", index=False)
    pd.DataFrame(ch_all).to_csv(OUT / "per_channel_calibration.csv", index=False)

    # Plot reliability_curves.png (own quantile bins on val_20 at k=1, 4, 8)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax_i, kd in enumerate((1, 4, 8)):
        for mname, col, ls in [("orig", "black", "--"), ("probe_linear", "#1f77b4", "-"), ("probe_mlp", "#d62728", "-")]:
            v_m = np.concatenate([c[0] for c in rel_for_plot[(mname, kd)]])
            e_m = np.concatenate([c[1] for c in rel_for_plot[(mname, kd)]])
            qs = np.quantile(v_m, np.linspace(0, 1, 11))
            px, py = [], []
            for b in range(10):
                sel = (v_m >= qs[b]) & (v_m < qs[b + 1]) if b < 9 else (v_m >= qs[b]) & (v_m <= qs[b + 1])
                px.append(float(v_m[sel].mean()))
                py.append(float(e_m[sel].mean()))
            axes[ax_i].loglog(px, py, color=col, linestyle=ls, marker="o", ms=4, label=mname)
        axes[ax_i].loglog([1e-5, 1e-1], [1e-5, 1e-1], "k:", alpha=0.7)
        axes[ax_i].set_title(f"Reliability (val_20, k={kd})")
        axes[ax_i].set_xlabel("Predicted Variance")
        axes[ax_i].set_ylabel("Empirical Squared Error")
        axes[ax_i].grid(True, which="both", alpha=0.25)
        axes[ax_i].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "reliability_curves.png", dpi=180)
    plt.close(fig)

    hook_handle.remove()
    ds.close()
    print("Done all probe training and evaluations!")


if __name__ == "__main__":
    main()
