#!/usr/bin/env python3
"""Zero-shot closed-loop diagnostic (Condition C0) on val_20 vs Original Baseline (A)."""
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch

from data.masking import _random_probe_plane
from data.vpic_hdf5_dataset import VPICWindowDataset
from evaluate_phase_d_sliding_pilot import load_model
from models.unet3d import UNet3D
from train_masked_unet3d import build_sliding_reuse_input
from visualize_mask_patterns_unet3d import normalize

OUT = Path("evaluations/closed_loop_variance_head_adaptation_20261129")
OUT.mkdir(parents=True, exist_ok=True)


def _gkl_t(sq: torch.Tensor, vf: torch.Tensor) -> torch.Tensor:
    m_s = sq.clamp_min(1e-8)
    v_s = vf.clamp_min(1e-8)
    return m_s * torch.log(m_s / v_s) - m_s + v_s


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

    device = torch.device("cuda")
    src_ckpt = Path("runs/general_v12_k2to4_trajconsistent_highoverlap_ep272to276/checkpoint_ep276.pt")
    probe_ckpt_path = Path("evaluations/frozen_representation_uncertainty_probe_20261129/checkpoints/probe_mlp_best.pt")

    m_orig, mean, std, ck = load_model(src_ckpt, device)
    args = ck["args"]
    m_c0 = UNet3D(
        in_channels=8, out_channels=4,
        base_channels=int(args["base_channels"]), channel_mults=tuple(args["channel_mults"]),
        architecture=str(args["model_version"]), use_attention=bool(args["use_attention"]),
        spatial_only_pooling=bool(args["spatial_only_pooling"]), uncertainty_aware=bool(args["uncertainty_aware"]),
        variance_head_type="mlp",
    ).to(device)
    m_c0.load_state_dict({k: v for k, v in ck["model"].items() if not k.startswith("variance_out.")}, strict=False)
    probe_ck = torch.load(probe_ckpt_path, map_location=device, weights_only=False)
    m_c0.variance_out.load_state_dict({k.replace("net.", ""): v for k, v in probe_ck["state_dict"].items()}, strict=True)
    m_c0.eval()

    ds = VPICWindowDataset(
        h5_dir=Path("/pscratch/sd/b/binxia/VPIC_PPPL_HDF5_by_beta_official2500_none_compat"),
        betas=[0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.15, 0.18, 0.2],
        delta_t=24, stride_t=2, layout="C T X Z", include_runs=set(val_20),
    )
    T, X, Z = 24, 154, 62
    depths_keep = {1, 2, 3, 4, 6, 8}
    rows = []
    with torch.no_grad():
        for r_idx, rname in enumerate(val_20):
            L = ds.get_run_length(rname)
            full_norm = normalize(ds.get_run_slice(rname, 0, L).unsqueeze(0).to(device), mean, std)
            gm = torch.Generator("cpu").manual_seed(82000 + r_idx * 31 + 50 * 7 + 50)
            mk = _make_indep_bd(50, 50, T, X, Z, gm, device)
            unobs = mk[0] < 0.5
            for s in (1, -1, 6, -6, 12, -12, 24, -24):
                if L < T + 3 * abs(s):
                    continue
                max_k = min(8, 1 + (L - T) // abs(s))
                start_0 = 0 if s > 0 else (L - T)
                gn = torch.Generator("cpu").manual_seed(83000 + r_idx * 100 + s + 10)
                all_n = torch.randn((1, 4, L, X, Z), generator=gn, dtype=torch.float32).to(device)
                for mname, mod in [("A_orig_linear", m_orig), ("C0_zeroshot_mlp", m_c0)]:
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
                            rows.append({
                                "run_name": rname, "model": mname, "abs_s": abs(s), "rollout_step": kd,
                                "mse": float(sq[unobs].mean().item()),
                                "var": float(vf[unobs].mean().item()),
                                "gkl": float(_gkl_t(sq[unobs], vf[unobs]).mean().item()),
                            })
                        pp, pv = pk, vk
    df = pd.DataFrame(rows)
    agg = df.groupby(["model", "rollout_step"], as_index=False)[["mse", "var", "gkl"]].mean()
    agg["var_mse_ratio"] = agg["var"] / agg["mse"]
    agg.to_csv(OUT / "zero_shot_closed_loop.csv", index=False)
    print(agg.to_string(index=False))
    ds.close()


if __name__ == "__main__":
    main()
