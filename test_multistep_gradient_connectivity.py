#!/usr/bin/env python3
"""CUDA smoke test: verify full K=4 gradient connectivity and peak memory at K=2,3,4."""
import json
from pathlib import Path
import torch

from data.masking import DEFAULT_PATTERN_WEIGHTS
from evaluate_phase_d_sliding_pilot import load_model
from train_masked_unet3d import build_sliding_reuse_input, curriculum_forward_loss, sample_training_mask

OUT = Path("evaluations/general_v12_multistep_recursive_training_20261128")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path("runs/multi_beta_gkl_v12_general_adaptive_abcd_cosine256_fromscratch_20261127/final.pt")
    model, _, _, _ = load_model(ckpt_path, device)
    model.train()

    T, X, Z = 24, 154, 62
    results = {"memory": {}, "connectivity": {}}

    # 1. Peak memory for K=2,3,4 at batch_size=4 (and bs=2 if needed)
    for bs in (4,):
        for k in (2, 3, 4):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            try:
                y = torch.randn((bs, 4, T, X, Z), device=device, dtype=torch.float32)
                m0, *_ = sample_training_mask(
                    y, DEFAULT_PATTERN_WEIGHTS, 0.05, 0.05, 0.05, 0.05,
                    interior_uniform_weight=0.5, diverse_spatial_grid=True, reject_joint_empty=True,
                )
                iv0 = 1.0 - m0
                mi = torch.cat([torch.where(iv0 > 0.5, torch.randn_like(y), y), iv0], dim=1)
                rmasks = tuple(
                    sample_training_mask(
                        y, DEFAULT_PATTERN_WEIGHTS, 0.05, 0.05, 0.05, 0.05,
                        interior_uniform_weight=0.5, diverse_spatial_grid=True, reject_joint_empty=True,
                    )[0]
                    for _ in range(k - 1)
                )
                rtargets = tuple(torch.randn_like(y) for _ in range(k - 1))
                opt = torch.optim.AdamW(model.parameters(), lr=1e-5)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    loss, pred, var, comp = curriculum_forward_loss(
                        model, mi, y, m0, 1.0, 1.0, reuse_masks=rmasks,
                        uncertainty_loss="generalized_kl", curriculum_config="three_phase_global_cosine",
                        detach_variance_features=False, detach_mean=False,
                        reuse_gradient_scale=1.0, mean_only_phase_c_reuse=False,
                        slide_step=6, reuse_targets=rtargets,
                        reconstruction_loss_weighting="channel_equal", multistep_forwards=k,
                    )
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                results["memory"][f"bs{bs}_k{k}"] = {
                    "status": "OK",
                    "peak_gib": round(peak_gib, 3),
                    "loss": float(loss.detach()),
                    "grad_norm": float(gn.detach()),
                    "forwards": int(comp["forwards"]),
                }
            except RuntimeError as e:
                results["memory"][f"bs{bs}_k{k}"] = {"status": "ERROR", "error": str(e)}

    # 2. Explicit backward connectivity test from Forward 4 -> Forward 3 -> Forward 2 -> Forward 1
    model.zero_grad(set_to_none=True)
    y = torch.randn((1, 4, T, X, Z), device=device, dtype=torch.float32)
    m0, *_ = sample_training_mask(y, DEFAULT_PATTERN_WEIGHTS, 0.05, 0.05, 0.05, 0.05, interior_uniform_weight=0.5, diverse_spatial_grid=True, reject_joint_empty=True)
    iv0 = 1.0 - m0
    mi = torch.cat([torch.where(iv0 > 0.5, torch.randn_like(y), y), iv0], dim=1)
    means, vars_ = [], []
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        p, v = model(mi, detach_variance_features=False)
        p.retain_grad(); v.retain_grad()
        means.append(p); vars_.append(v)
        for step_i in range(3):
            mk, *_ = sample_training_mask(y, DEFAULT_PATTERN_WEIGHTS, 0.05, 0.05, 0.05, 0.05, interior_uniform_weight=0.5, diverse_spatial_grid=True, reject_joint_empty=True)
            ri, _ = build_sliding_reuse_input(
                y, mk, p, v, slide_step=6, reuse_gradient_scale=1.0, mean_only_phase_c_reuse=False,
            )
            p, v = model(ri, detach_variance_features=False)
            p.retain_grad(); v.retain_grad()
            means.append(p); vars_.append(v)
        # Loss strictly from Forward 4 only
        l4_only = (means[3] - y).square().mean() + vars_[3].mean()
    l4_only.backward()
    for idx in range(4):
        mg = means[idx].grad
        vg = vars_[idx].grad
        results["connectivity"][f"forward_{idx+1}"] = {
            "mean_grad_nonzero": bool(mg is not None and torch.isfinite(mg).all() and mg.abs().max().item() > 0),
            "mean_grad_norm": float(mg.norm().item()) if mg is not None else 0.0,
            "var_grad_nonzero": bool(vg is not None and torch.isfinite(vg).all() and vg.abs().max().item() > 0),
            "var_grad_norm": float(vg.norm().item()) if vg is not None else 0.0,
        }

    print(json.dumps(results, indent=2))
    (OUT / "gradient_connectivity_smoke.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
