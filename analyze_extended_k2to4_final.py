#!/usr/bin/env python3
"""Aggregate held-out k=1..8 and independent B/D results into final deliverables."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("evaluations/general_v12_recursive_k2to4_extended_final_analysis_20261128")
MODELS = ["general_v12", "random_k2to4", "extended_ep271", "extended_ep281"]
DEPTHS = [1, 2, 3, 4, 5, 6, 8]


def _paired_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 12345):
    diff = a - b
    mean_d = float(diff.mean())
    if len(diff) < 2:
        return mean_d, mean_d, mean_d
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean_d, float(lo), float(hi)


def main() -> None:
    df_rec = pd.read_csv(OUT / "raw_heldout_recursive_k1to8.csv")
    df_rel = pd.read_csv(OUT / "raw_heldout_reliability_bins.csv")
    df_geom = pd.read_csv(OUT / "raw_independent_bd_geometries.csv")
    df_pc = pd.read_csv(OUT / "raw_independent_bd_probecounts.csv")

    # 1. heldout_recursive_comparison.csv
    rec_rows = []
    for k in DEPTHS:
        sk = df_rec[df_rec["rollout_step"] == k]
        # Run-level means for paired CIs vs random_k2to4
        run_means = sk.groupby(["model", "run_name"])[["unobs_mse", "unobs_var", "unobs_gkl"]].mean().reset_index()
        base_runs = run_means[run_means["model"] == "random_k2to4"].set_index("run_name")
        for m in MODELS:
            sm = sk[sk["model"] == m]
            mse_m = float(sm["unobs_mse"].mean())
            var_m = float(sm["unobs_var"].mean())
            gkl_m = float(sm["unobs_gkl"].mean())
            rat_m = var_m / max(1e-12, mse_m)
            cur_runs = run_means[run_means["model"] == m].set_index("run_name").loc[base_runs.index]
            dmse, dmse_lo, dmse_hi = _paired_ci(cur_runs["unobs_mse"].to_numpy(), base_runs["unobs_mse"].to_numpy())
            dgkl, dgkl_lo, dgkl_hi = _paired_ci(cur_runs["unobs_gkl"].to_numpy(), base_runs["unobs_gkl"].to_numpy())
            cur_rat = cur_runs["unobs_var"].to_numpy() / np.maximum(1e-12, cur_runs["unobs_mse"].to_numpy())
            base_rat = base_runs["unobs_var"].to_numpy() / np.maximum(1e-12, base_runs["unobs_mse"].to_numpy())
            drat, drat_lo, drat_hi = _paired_ci(cur_rat, base_rat)
            rec_rows.append({
                "rollout_step": k,
                "model": m,
                "n_runs": int(sm["run_name"].nunique()),
                "n_traj": int(len(sm)),
                "mse": mse_m,
                "var": var_m,
                "var_mse_ratio": rat_m,
                "gkl": gkl_m,
                "mag_mse": float(sm["mag_unobs_mse"].mean()),
                "density_mse": float(sm["density_unobs_mse"].mean()),
                "delta_mse_vs_k2to4": dmse,
                "delta_mse_ci95_lo": dmse_lo,
                "delta_mse_ci95_hi": dmse_hi,
                "delta_gkl_vs_k2to4": dgkl,
                "delta_gkl_ci95_lo": dgkl_lo,
                "delta_gkl_ci95_hi": dgkl_hi,
                "delta_ratio_vs_k2to4": drat,
                "delta_ratio_ci95_lo": drat_lo,
                "delta_ratio_ci95_hi": drat_hi,
            })
    df_rec_sum = pd.DataFrame(rec_rows)
    df_rec_sum.to_csv(OUT / "heldout_recursive_comparison.csv", index=False)

    # 2. per_channel_calibration.csv
    ch_rows = []
    for k in DEPTHS:
        sk = df_rec[df_rec["rollout_step"] == k]
        for m in MODELS:
            sm = sk[sk["model"] == m]
            for cn in ("Bx", "By", "Bz", "Density"):
                cm = float(sm[f"{cn}_mse"].mean())
                cv = float(sm[f"{cn}_var"].mean())
                cg = float(sm[f"{cn}_gkl"].mean())
                ch_rows.append({
                    "rollout_step": k, "model": m, "channel": cn,
                    "n_traj": int(len(sm)), "mse": cm, "var": cv,
                    "var_mse_ratio": cv / max(1e-12, cm), "gkl": cg,
                })
    df_ch = pd.DataFrame(ch_rows)
    df_ch.to_csv(OUT / "per_channel_calibration.csv", index=False)

    # 3. sliding_offset_comparison.csv (by |slide_step| and beta group)
    df_rec["abs_s"] = df_rec["slide_step"].abs()
    sl_rows = []
    for k in (1, 2, 3, 4, 6, 8):
        sk = df_rec[df_rec["rollout_step"] == k]
        for abs_s in (1, 6, 12, 24):
            ss = sk[sk["abs_s"] == abs_s]
            if len(ss) == 0:
                continue
            for m in MODELS:
                sm = ss[ss["model"] == m]
                mse_m = float(sm["unobs_mse"].mean())
                var_m = float(sm["unobs_var"].mean())
                sl_rows.append({
                    "group_type": "abs_slide_step", "group_val": str(abs_s),
                    "rollout_step": k, "model": m, "n_traj": int(len(sm)),
                    "mse": mse_m, "var": var_m, "var_mse_ratio": var_m / max(1e-12, mse_m),
                    "gkl": float(sm["unobs_gkl"].mean()),
                })
        for beta_v, sb in sk.groupby("beta"):
            for m in MODELS:
                sm = sb[sb["model"] == m]
                mse_m = float(sm["unobs_mse"].mean())
                var_m = float(sm["unobs_var"].mean())
                sl_rows.append({
                    "group_type": "beta", "group_val": f"{beta_v:.2f}",
                    "rollout_step": k, "model": m, "n_traj": int(len(sm)),
                    "mse": mse_m, "var": var_m, "var_mse_ratio": var_m / max(1e-12, mse_m),
                    "gkl": float(sm["unobs_gkl"].mean()),
                })
    pd.DataFrame(sl_rows).to_csv(OUT / "sliding_offset_comparison.csv", index=False)

    # 4. independent_bd_preservation.csv
    bd_rows = []
    for (geom, coup, pct), sg in df_geom.groupby(["geometry", "coupling", "severity_pct"]):
        for m in MODELS:
            sm = sg[sg["model"] == m]
            mse_a = float(sm["all_hidden_mse"].mean())
            var_a = float(sm["all_hidden_var"].mean())
            bd_rows.append({
                "suite": "geometry", "regime": f"{geom}_{coup}_{pct}pct",
                "model": m, "n_eval": int(len(sm)),
                "mag_hidden_mse": float(sm["mag_hidden_mse"].mean()),
                "Density_hidden_mse": float(sm["Density_hidden_mse"].mean()),
                "all_hidden_mse": mse_a,
                "all_hidden_var": var_a,
                "var_mse_ratio": var_a / max(1e-12, mse_a),
            })
    for cfg, sc in df_pc.groupby("config"):
        for m in MODELS:
            sm = sc[sc["model"] == m]
            mse_a = float(sm["all_hidden_mse"].mean())
            var_a = float(sm["all_hidden_var"].mean())
            bd_rows.append({
                "suite": "probe_count", "regime": cfg,
                "model": m, "n_eval": int(len(sm)),
                "mag_hidden_mse": float(sm["mag_hidden_mse"].mean()),
                "Density_hidden_mse": float(sm["Density_hidden_mse"].mean()),
                "all_hidden_mse": mse_a,
                "all_hidden_var": var_a,
                "var_mse_ratio": var_a / max(1e-12, mse_a),
            })
    df_bd = pd.DataFrame(bd_rows)
    df_bd.to_csv(OUT / "independent_bd_preservation.csv", index=False)

    # 5. Plot heldout_recursive_reliability.png
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    m_styles = {
        "general_v12": ("#7f7f7f", "--", "s", "general_v12 (baseline)"),
        "random_k2to4": ("#1f77b4", "-", "o", "random_k2to4 (ep269)"),
        "extended_ep271": ("#2ca02c", "-", "^", "extended_ep271 (selected)"),
        "extended_ep281": ("#d62728", ":", "d", "extended_ep281 (final)"),
    }
    for m, (col, ls, mk, lbl) in m_styles.items():
        sub = df_rec_sum[df_rec_sum["model"] == m].sort_values("rollout_step")
        axes[0].plot(sub["rollout_step"], sub["var_mse_ratio"], color=col, linestyle=ls, marker=mk, ms=5, label=lbl)
        axes[1].plot(sub["rollout_step"], sub["gkl"], color=col, linestyle=ls, marker=mk, ms=5, label=lbl)
    axes[0].axhline(1.0, color="black", linestyle="--", linewidth=1, alpha=0.6)
    axes[0].set_title("Held-Out Var / MSE vs Rollout Depth (k=1..8)")
    axes[0].set_xlabel("Rollout Depth k")
    axes[0].set_ylabel("Var / MSE")
    axes[0].set_xticks(DEPTHS)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Held-Out Generalized KL vs Rollout Depth (k=1..8)")
    axes[1].set_xlabel("Rollout Depth k")
    axes[1].set_ylabel("GKL")
    axes[1].set_xticks(DEPTHS)
    axes[1].grid(True, alpha=0.3)

    # Reliability curves at k=1 and k=4
    for m, (col, ls, mk, lbl) in m_styles.items():
        if m == "general_v12":
            continue
        for kd, lstyle in [(1, "--"), (4, "-")]:
            sr = df_rel[(df_rel["model"] == m) & (df_rel["rollout_step"] == kd)].sort_values("bin")
            axes[2].loglog(sr["pred_var"], sr["emp_sq_err"], color=col, linestyle=lstyle, marker=mk, ms=3.5,
                           label=f"{m} k={kd}" if kd in (1, 4) else None)
    lims = [1e-4, 1e-1]
    axes[2].loglog(lims, lims, "k--", linewidth=1, alpha=0.7, label="Ideal y=x")
    axes[2].set_title("Reliability Diagram (k=1 dashed, k=4 solid)")
    axes[2].set_xlabel("Predicted Variance (quantile bin mean)")
    axes[2].set_ylabel("Empirical Squared Error")
    axes[2].grid(True, which="both", alpha=0.25)
    axes[2].legend(fontsize=7)

    fig.suptitle("Held-Out Recursive Comparison (60 Runs, k=1..8)")
    fig.tight_layout()
    fig.savefig(OUT / "heldout_recursive_reliability.png", dpi=180)
    plt.close(fig)

    # Print key summaries for verification
    print("=== HELDOUT RECURSIVE COMPARISON (k=1..8) ===")
    print(df_rec_sum[["rollout_step", "model", "n_traj", "mse", "var", "var_mse_ratio", "gkl",
                      "delta_mse_vs_k2to4", "delta_gkl_vs_k2to4", "delta_ratio_vs_k2to4"]].to_string(index=False))

    print("\n=== PER-CHANNEL CALIBRATION AT k=1, 2, 4, 8 ===")
    print(df_ch[df_ch["rollout_step"].isin([1, 2, 4, 8]) & df_ch["model"].isin(["random_k2to4", "extended_ep271", "extended_ep281"])].to_string(index=False))

    print("\n=== SLIDING OFFSET (|s|) AT k=2, 4 ===")
    df_sl = pd.DataFrame(sl_rows)
    print(df_sl[(df_sl["group_type"] == "abs_slide_step") & (df_sl["rollout_step"].isin([2, 4])) & (df_sl["model"].isin(["random_k2to4", "extended_ep271", "extended_ep281"]))].to_string(index=False))

    print("\n=== INDEPENDENT B/D PRESERVATION (KEY REGIMES) ===")
    key_regs = [
        "checkerboard_independent_50pct",
        "near_regular_grid_independent_25pct",
        "alt_strided_grid_independent_25pct",
        "jittered_grid_independent_25pct",
        "uniform_random_independent_25pct",
        "indep_rand_50_5_BgtD",
        "indep_rand_5_50_DgtB",
        "indep_rand_50_50",
        "disjoint_cb_50_50",
    ]
    print(df_bd[df_bd["regime"].isin(key_regs)].to_string(index=False))


if __name__ == "__main__":
    main()
