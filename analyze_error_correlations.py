#!/usr/bin/env python3
"""Analyze error correlations, k=1->2 contraction, low-variance tail, ACF, matched-state, and perturbation."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("evaluations/recursive_error_correlation_diagnostic_20261129")


def main() -> None:
    df_corr = pd.read_csv(OUT / "matched_recursive_error_statistics.csv")
    df_fr = pd.read_csv(OUT / "first_reuse_variance_contraction.csv")
    df_rel = pd.read_csv(OUT / "low_variance_reliability.csv")
    df_tail = pd.read_csv(OUT / "raw_tail_anatomy.csv")
    df_acf = pd.read_csv(OUT / "spatiotemporal_error_correlations.csv")
    df_ms = pd.read_csv(OUT / "raw_matched_state_samples.csv")
    df_pert = pd.read_csv(OUT / "raw_perturbation_probe.csv")

    print("=== 1. CONSECUTIVE ERROR CORRELATION e_k vs e_{k+1} (channel=all, by model & transition) ===")
    g1 = df_corr[df_corr["channel"] == "all"].groupby(["model", "transition"], as_index=False)[
        ["pearson_e", "pearson_sq", "sign_agree", "var_ratio", "mse_ratio", "contraction_ratio"]
    ].mean()
    print(g1[g1["transition"].isin(["1->2", "2->3", "3->4", "7->8"])].to_string(index=False))

    print("\n=== 2. CONSECUTIVE CORRELATION BY CHANNEL & abs_s (ho50_ep276, 1->2 and 3->4) ===")
    g2 = df_corr[(df_corr["model"] == "ho50_ep276") & (df_corr["transition"].isin(["1->2", "3->4"]))]
    print(g2[g2["channel"] != "all"].groupby(["transition", "channel"], as_index=False)[
        ["pearson_e", "pearson_sq", "sign_agree", "var_ratio", "mse_ratio", "contraction_ratio"]
    ].mean().to_string(index=False))
    print(g2[g2["channel"] == "all"].groupby(["transition", "abs_s"], as_index=False)[
        ["pearson_e", "pearson_sq", "sign_agree", "var_ratio", "mse_ratio", "contraction_ratio"]
    ].mean().to_string(index=False))

    print("\n=== 3. FIRST REUSE k=1->2 BY INCOMING var_1 QUINTILE (ho50_ep276 vs ep271) ===")
    g_fr = df_fr.groupby(["model", "in_var_quintile"], as_index=False)[
        ["var_1", "mse_1", "var_2", "mse_2", "gkl_2", "pearson_e"]
    ].mean()
    g_fr["var2_over_var1"] = g_fr["var_2"] / g_fr["var_1"]
    g_fr["mse2_over_mse1"] = g_fr["mse_2"] / g_fr["mse_1"]
    g_fr["var2_over_mse2"] = g_fr["var_2"] / g_fr["mse_2"]
    print(g_fr[g_fr["model"].isin(["ep271", "ho50_ep276"])].to_string(index=False))

    print("\n=== 4. LOW-VARIANCE DECILE (bin=0) & GKL CONTRIBUTION AT k=1, 4, 8 ===")
    print(df_rel[df_rel["bin"].isin([0, 1, 9]) & df_rel["rollout_step"].isin([1, 4, 8])][
        ["model", "rollout_step", "bin", "pred_var", "emp_sq_err", "emp_sq_err_median", "emp_sq_err_p99", "var_mse_ratio", "bin_gkl", "frac_total_gkl"]
    ].to_string(index=False))

    print("\n=== 5. BIN-0 ANATOMY (ho50_ep276, k=4) ===")
    print(df_tail.to_string(index=False))

    print("\n=== 6. SPATIOTEMPORAL ACF (ho50_ep276, k=1 vs k=4, all channels mean) ===")
    g_acf = df_acf[df_acf["model"] == "ho50_ep276"].groupby(["k", "axis", "lag"], as_index=False)[["corr_e", "corr_sq"]].mean()
    print(g_acf.to_string(index=False))

    print("\n=== 7. MATCHED-STATE TEST (ho50_ep276, k=4, conditioning on in_var + grad_mag + channel + beta) ===")
    df_ms["in_var_q"] = pd.qcut(df_ms["in_var"], 5, labels=False, duplicates="drop")
    df_ms["grad_q"] = pd.qcut(df_ms["grad_mag"], 3, labels=False, duplicates="drop")
    df_ms["beta_grp"] = pd.cut(df_ms["beta"], [0.0, 0.06, 0.12, 0.25], labels=[0, 1, 2])
    df_ms["rc_grp"] = (df_ms["reuse_count"] >= 2).astype(int)  # 0: rc==1, 1: rc>=2
    matched_diffs = []
    for key, grp in df_ms.groupby(["channel", "beta_grp", "in_var_q", "grad_q"], observed=True):
        g0 = grp[grp["rc_grp"] == 0]
        g1 = grp[grp["rc_grp"] == 1]
        if len(g0) >= 5 and len(g1) >= 5:
            matched_diffs.append({
                "n0": len(g0), "n1": len(g1),
                "in_var_0": g0["in_var"].mean(), "in_var_1": g1["in_var"].mean(),
                "mse_rc1": g0["sq_err"].mean(), "mse_rc2p": g1["sq_err"].mean(),
                "pvar_rc1": g0["pred_var"].mean(), "pvar_rc2p": g1["pred_var"].mean(),
            })
    df_md = pd.DataFrame(matched_diffs)
    print(f"Matched cells with >=5 samples in both rc==1 and rc>=2: {len(df_md)}")
    if len(df_md) > 0:
        print(f"  Mean in_var:  rc=1 {df_md['in_var_0'].mean():.6f} vs rc>=2 {df_md['in_var_1'].mean():.6f}")
        print(f"  Mean sq_err:  rc=1 {df_md['mse_rc1'].mean():.6f} vs rc>=2 {df_md['mse_rc2p'].mean():.6f} (ratio={df_md['mse_rc2p'].mean()/df_md['mse_rc1'].mean():.3f})")
        print(f"  Mean pred_var:rc=1 {df_md['pvar_rc1'].mean():.6f} vs rc>=2 {df_md['pvar_rc2p'].mean():.6f} (ratio={df_md['pvar_rc2p'].mean()/df_md['pvar_rc1'].mean():.3f})")
        print(f"  Var/MSE:      rc=1 {df_md['pvar_rc1'].mean()/df_md['mse_rc1'].mean():.3f} vs rc>=2 {df_md['pvar_rc2p'].mean()/df_md['mse_rc2p'].mean():.3f}")

    print("\n=== 8. VARIANCE-INPUT PERTURBATION PROBE (ho50_ep276, s=1,6) ===")
    gp = df_pert.groupby(["scale", "rollout_step"], as_index=False)[["mse", "var", "gkl"]].mean()
    gp["var_mse_ratio"] = gp["var"] / gp["mse"]
    print(gp.to_string(index=False))

    # Plot error_correlation_plots.png (2x2)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    # Panel 1: Consecutive Pearson(e_k, e_{k+1}) vs transition
    for m, col, mk in [("ep271", "#1f77b4", "o"), ("ctrl_uniform_ep276", "#2ca02c", "^"), ("ho50_ep276", "#d62728", "d")]:
        sm = g1[g1["model"] == m].sort_values("transition")
        axes[0, 0].plot(sm["transition"], sm["pearson_e"], color=col, marker=mk, ms=5, label=f"{m} r(e)")
        axes[0, 0].plot(sm["transition"], sm["contraction_ratio"], color=col, linestyle="--", marker=mk, ms=4, label=f"{m} var_rat/mse_rat")
    axes[0, 0].axhline(1.0, color="black", linestyle=":", alpha=0.6)
    axes[0, 0].set_title("Consecutive Error Corr & Contraction Ratio")
    axes[0, 0].set_xlabel("Recursive Transition")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=7, ncol=2)

    # Panel 2: k=1->2 by incoming var_1 quintile
    for m, col, mk in [("ep271", "#1f77b4", "o"), ("ho50_ep276", "#d62728", "d")]:
        sm = g_fr[g_fr["model"] == m].sort_values("in_var_quintile")
        axes[0, 1].plot(sm["in_var_quintile"], sm["var2_over_mse2"], color=col, marker=mk, ms=5, label=f"{m} Var2/MSE2")
        axes[0, 1].plot(sm["in_var_quintile"], sm["var2_over_var1"], color=col, linestyle="--", marker=mk, ms=4, label=f"{m} Var2/Var1")
    axes[0, 1].axhline(1.0, color="black", linestyle=":", alpha=0.6)
    axes[0, 1].set_title("k=1->2 Calibration by Incoming Var1 Quintile")
    axes[0, 1].set_xlabel("Incoming Var1 Quintile (0=lowest, 4=highest)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8)

    # Panel 3: Spatiotemporal ACF (ho50_ep276, k=1 vs k=4)
    for kd, ls in [(1, "--"), (4, "-")]:
        for ax_name, col, mk in [("dt", "#1f77b4", "o"), ("dx", "#ff7f0e", "^"), ("dz", "#2ca02c", "s")]:
            sa = g_acf[(g_acf["k"] == kd) & (g_acf["axis"] == ax_name)].sort_values("lag")
            axes[1, 0].plot(sa["lag"], sa["corr_e"], color=col, linestyle=ls, marker=mk, ms=4, label=f"k={kd} {ax_name}")
    axes[1, 0].set_title("Spatiotemporal Error Autocorrelation (ho50_ep276)")
    axes[1, 0].set_xlabel("Lag (frames or grid cells)")
    axes[1, 0].set_ylabel("Pearson r(e)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=7, ncol=2)

    # Panel 4: Variance-input perturbation probe
    for sc, col in [(0.5, "#1f77b4"), (1.0, "black"), (2.0, "#ff7f0e"), (4.0, "#d62728")]:
        sp = gp[gp["scale"] == sc].sort_values("rollout_step")
        axes[1, 1].plot(sp["rollout_step"], sp["var_mse_ratio"], color=col, marker="o", ms=5, label=f"scale={sc}x (k=4 gkl={sp[sp['rollout_step']==4]['gkl'].values[0]:.4f})")
    axes[1, 1].axhline(1.0, color="black", linestyle=":", alpha=0.6)
    axes[1, 1].set_title("Perturbation Probe: Scaling Input Reused Variance")
    axes[1, 1].set_xlabel("Rollout Depth k")
    axes[1, 1].set_ylabel("Var / MSE")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT / "error_correlation_plots.png", dpi=180)
    plt.close(fig)
    print("\nSaved error_correlation_plots.png")


if __name__ == "__main__":
    main()
