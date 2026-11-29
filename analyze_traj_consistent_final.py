#!/usr/bin/env python3
"""Aggregate final held-out evaluation into CSVs, CIs, and plots."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("evaluations/recursive_observation_consistency_20261129")
MODELS = ["general_v12", "ep271", "ctrl_ep274", "traj_ep276"]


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
    df_rec = pd.read_csv(OUT / "raw_final_heldout_recursive.csv")
    df_bd = pd.read_csv(OUT / "raw_final_indep_bd_single.csv")

    rows = []
    for layout, sl in df_rec.groupby("layout"):
        for k, sk in sl.groupby("rollout_step"):
            rm = sk.groupby(["model", "run_name"])[["unobs_mse", "unobs_var", "unobs_gkl"]].mean().reset_index()
            ctrl_runs = rm[rm["model"] == "ctrl_ep274"].set_index("run_name")
            ep271_runs = rm[rm["model"] == "ep271"].set_index("run_name")
            for m in MODELS:
                sm = sk[sk["model"] == m]
                mse_m = float(sm["unobs_mse"].mean())
                var_m = float(sm["unobs_var"].mean())
                gkl_m = float(sm["unobs_gkl"].mean())
                cur_runs = rm[rm["model"] == m].set_index("run_name").loc[ctrl_runs.index]

                dm_c, dm_c_lo, dm_c_hi = _paired_ci(cur_runs["unobs_mse"].to_numpy(), ctrl_runs["unobs_mse"].to_numpy())
                dg_c, dg_c_lo, dg_c_hi = _paired_ci(cur_runs["unobs_gkl"].to_numpy(), ctrl_runs["unobs_gkl"].to_numpy())
                dr_c, dr_c_lo, dr_c_hi = _paired_ci(
                    cur_runs["unobs_var"].to_numpy() / np.maximum(1e-12, cur_runs["unobs_mse"].to_numpy()),
                    ctrl_runs["unobs_var"].to_numpy() / np.maximum(1e-12, ctrl_runs["unobs_mse"].to_numpy()),
                )

                dg_e, dg_e_lo, dg_e_hi = _paired_ci(cur_runs["unobs_gkl"].to_numpy(), ep271_runs.loc[ctrl_runs.index, "unobs_gkl"].to_numpy())
                dr_e, dr_e_lo, dr_e_hi = _paired_ci(
                    cur_runs["unobs_var"].to_numpy() / np.maximum(1e-12, cur_runs["unobs_mse"].to_numpy()),
                    ep271_runs.loc[ctrl_runs.index, "unobs_var"].to_numpy() / np.maximum(1e-12, ep271_runs.loc[ctrl_runs.index, "unobs_mse"].to_numpy()),
                )

                rows.append({
                    "layout": layout, "rollout_step": int(k), "model": m,
                    "n_runs": int(sm["run_name"].nunique()), "n_traj": int(len(sm)),
                    "mse": mse_m, "var": var_m, "var_mse_ratio": var_m / max(1e-12, mse_m), "gkl": gkl_m,
                    "mag_mse": float(sm["mag_mse"].mean()), "mag_var_mse": float(sm["mag_var"].mean() / max(1e-12, sm["mag_mse"].mean())),
                    "Density_mse": float(sm["Density_mse"].mean()), "Density_var_mse": float(sm["Density_var"].mean() / max(1e-12, sm["Density_mse"].mean())),
                    "Bx_var_mse": float(sm["Bx_var"].mean() / max(1e-12, sm["Bx_mse"].mean())),
                    "By_var_mse": float(sm["By_var"].mean() / max(1e-12, sm["By_mse"].mean())),
                    "Bz_var_mse": float(sm["Bz_var"].mean() / max(1e-12, sm["Bz_mse"].mean())),
                    "dMSE_vs_ctrl": dm_c, "dMSE_vs_ctrl_lo": dm_c_lo, "dMSE_vs_ctrl_hi": dm_c_hi,
                    "dGKL_vs_ctrl": dg_c, "dGKL_vs_ctrl_lo": dg_c_lo, "dGKL_vs_ctrl_hi": dg_c_hi,
                    "dRat_vs_ctrl": dr_c, "dRat_vs_ctrl_lo": dr_c_lo, "dRat_vs_ctrl_hi": dr_c_hi,
                    "dGKL_vs_ep271": dg_e, "dGKL_vs_ep271_lo": dg_e_lo, "dGKL_vs_ep271_hi": dg_e_hi,
                    "dRat_vs_ep271": dr_e, "dRat_vs_ep271_lo": dr_e_lo, "dRat_vs_ep271_hi": dr_e_hi,
                })
    df_sum = pd.DataFrame(rows)
    df_sum.to_csv(OUT / "independent_bd_recursive_comparison.csv", index=False)

    # Plot recursive_uncertainty_reliability.png
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    styles = {
        "general_v12": ("#7f7f7f", "--", "s", "general_v12"),
        "ep271": ("#1f77b4", "-", "o", "ep271 (start)"),
        "ctrl_ep274": ("#d62728", ":", "d", "ctrl_ep274 (refreshed)"),
        "traj_ep276": ("#2ca02c", "-", "^", "traj_ep276 (consistent)"),
    }
    for col_idx, lay, title_lay in [(0, "indep_50_50", "Indep B=50%, D=50% (60 runs)"), (1, "indep_50_5", "Indep B=50%, D=5% (30 runs)")]:
        sub_l = df_sum[df_sum["layout"] == lay]
        for m, (c, ls, mk, lbl) in styles.items():
            sm = sub_l[sub_l["model"] == m].sort_values("rollout_step")
            axes[0, col_idx].plot(sm["rollout_step"], sm["var_mse_ratio"], color=c, linestyle=ls, marker=mk, ms=5, label=lbl)
            axes[1, col_idx].plot(sm["rollout_step"], sm["gkl"], color=c, linestyle=ls, marker=mk, ms=5, label=lbl)
        axes[0, col_idx].axhline(1.0, color="black", linestyle="--", linewidth=1, alpha=0.6)
        axes[0, col_idx].set_title(f"{title_lay}: Var / MSE")
        axes[1, col_idx].set_title(f"{title_lay}: Generalized KL")
        axes[0, col_idx].set_ylabel("Var / MSE")
        axes[1, col_idx].set_ylabel("GKL")
        for r_i in (0, 1):
            axes[r_i, col_idx].set_xlabel("Rollout Depth k")
            axes[r_i, col_idx].set_xticks([1, 2, 3, 4, 5, 6, 8])
            axes[r_i, col_idx].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Trajectory-Consistent vs Refreshed Control: Held-Out Independent B/D Recursive Evaluation")
    fig.tight_layout()
    fig.savefig(OUT / "recursive_uncertainty_reliability.png", dpi=180)
    plt.close(fig)

    print("=== 1. MAIN HELD-OUT indep_50_50 (60 runs, k=1..8) ===")
    print(df_sum[df_sum["layout"] == "indep_50_50"][[
        "rollout_step", "model", "mse", "var", "var_mse_ratio", "gkl", "dGKL_vs_ctrl", "dGKL_vs_ctrl_lo", "dGKL_vs_ctrl_hi", "dRat_vs_ctrl"
    ]].to_string(index=False))

    print("\n=== 2. IMBALANCED & SPARSE indep_50_5, indep_75_10, indep_5_5, shared_50_50_diag (k=1,2,4,8) ===")
    print(df_sum[(df_sum["layout"] != "indep_50_50") & (df_sum["rollout_step"].isin([1, 2, 4, 8]))][[
        "layout", "rollout_step", "model", "mse", "var_mse_ratio", "gkl", "dGKL_vs_ctrl", "dRat_vs_ctrl"
    ]].to_string(index=False))

    print("\n=== 3. OVERLAP |s| BREAKDOWN ON indep_50_50 AT k=2,4 ===")
    s_ind = df_rec[(df_rec["layout"] == "indep_50_50") & (df_rec["rollout_step"].isin([2, 4])) & (df_rec["model"].isin(["ep271", "ctrl_ep274", "traj_ep276"]))]
    g_ov = s_ind.groupby(["rollout_step", "abs_s", "model"], as_index=False)[["unobs_mse", "unobs_var", "unobs_gkl"]].mean()
    g_ov["var_mse_ratio"] = g_ov["unobs_var"] / g_ov["unobs_mse"]
    print(g_ov.to_string(index=False))

    print("\n=== 4. SINGLE-WINDOW INDEPENDENT B/D PRESERVATION (30 runs) ===")
    g_bd = df_bd.groupby(["regime", "model"], as_index=False)[["mag_hidden_mse", "Density_hidden_mse", "all_hidden_mse", "all_hidden_var"]].mean()
    g_bd["var_mse_ratio"] = g_bd["all_hidden_var"] / g_bd["all_hidden_mse"]
    print(g_bd.to_string(index=False))


if __name__ == "__main__":
    main()
