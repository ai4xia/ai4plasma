#!/usr/bin/env python3
"""Verify all 10 autograd, freezing, and integration checks for head-only MLP/linear adaptation."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate_phase_d_sliding_pilot import load_model
from models.unet3d import UNet3D
from run_frozen_uncertainty_probe import MLPProbe
from train_masked_unet3d import (
    DEFAULT_PATTERN_WEIGHTS,
    build_trajectory_consistent_reuse_masks,
    curriculum_forward_loss,
    sample_training_mask,
)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda")

    src_ckpt = Path("runs/general_v12_k2to4_trajconsistent_highoverlap_ep272to276/checkpoint_ep276.pt")
    probe_ckpt_path = Path("evaluations/frozen_representation_uncertainty_probe_20261129/checkpoints/probe_mlp_best.pt")

    # 9. Original linear model loads and behaves identically
    m_lin, _, _, ck = load_model(src_ckpt, device)
    assert m_lin.variance_head_type == "linear"
    assert sum(p.numel() for p in m_lin.variance_out.parameters()) == 100

    # Build integrated MLP model and load backbone + probe_mlp_best.pt
    args = ck["args"]
    m_mlp = UNet3D(
        in_channels=8, out_channels=4,
        base_channels=int(args["base_channels"]),
        channel_mults=tuple(args["channel_mults"]),
        architecture=str(args["model_version"]),
        use_attention=bool(args["use_attention"]),
        spatial_only_pooling=bool(args["spatial_only_pooling"]),
        uncertainty_aware=bool(args["uncertainty_aware"]),
        variance_head_type="mlp",
    ).to(device)
    src_sd = {k: v for k, v in ck["model"].items() if not k.startswith("variance_out.")}
    incomp = m_mlp.load_state_dict(src_sd, strict=False)
    assert not [k for k in incomp.missing_keys if not k.startswith("variance_out.")]
    assert not incomp.unexpected_keys
    assert sum(p.numel() for p in m_mlp.variance_out.parameters()) == 932

    probe_ck = torch.load(probe_ckpt_path, map_location=device, weights_only=False)
    mapped_sd = {k.replace("net.", ""): v for k, v in probe_ck["state_dict"].items()}
    m_mlp.variance_out.load_state_dict(mapped_sd, strict=True)

    # Verify non-variance-head params match original checkpoint exactly
    for k, v in ck["model"].items():
        if not k.startswith("variance_out."):
            assert torch.equal(m_mlp.state_dict()[k].cpu(), v.cpu()), f"Mismatch in {k}"

    # 10. Integrated MLP matches standalone frozen probe on identical features before training
    standalone_probe = MLPProbe(24, 32, 4).to(device)
    standalone_probe.load_state_dict(probe_ck["state_dict"], strict=True)
    standalone_probe.eval()
    m_lin.eval()
    m_mlp.eval()

    feat_box = {}
    h = m_lin.variance_out.register_forward_pre_hook(lambda _m, inp: feat_box.__setitem__("x", inp[0].detach()))
    x_in = torch.randn(1, 8, 24, 32, 32, device=device)
    with torch.no_grad():
        mean_lin, _ = m_lin(x_in)
        mean_mlp, var_mlp = m_mlp(x_in)
        var_standalone = standalone_probe(feat_box["x"].float())
    h.remove()
    assert torch.allclose(mean_lin, mean_mlp, atol=1e-6), "Mean outputs must match!"
    max_var_diff = float((var_mlp - var_standalone).abs().max().item())
    assert max_var_diff < 1e-6, f"Integrated MLP vs standalone probe diff={max_var_diff}"
    print(f"PASS checks 9-10: linear intact, backbone exact, MLP vs standalone max_diff={max_var_diff:.2e}")

    # 1-8. Freeze backbone + out, verify K=4 autograd through frozen backbone from k=4 loss to u_1
    for pname, p in m_mlp.named_parameters():
        p.requires_grad_(pname.startswith("variance_out."))
    assert all(p.requires_grad for n, p in m_mlp.named_parameters() if n.startswith("variance_out."))
    assert all(not p.requires_grad for n, p in m_mlp.named_parameters() if not n.startswith("variance_out."))

    backbone_before = {n: p.detach().clone() for n, p in m_mlp.named_parameters() if not n.startswith("variance_out.")}
    vh_before = {n: p.detach().clone() for n, p in m_mlp.named_parameters() if n.startswith("variance_out.")}

    # Verify u_1 receives gradient from k=4 loss through frozen backbone
    traj = [torch.randn(1, 4, 24, 32, 32, device=device) for _ in range(4)]
    m0, _, m_pats, d_pats, _, _, m_cnts, d_cnts = sample_training_mask(
        traj[0], DEFAULT_PATTERN_WEIGHTS, 0.05, 0.05, 0.05, 0.05,
        interior_uniform_weight=0.5, diverse_spatial_grid=True, reject_joint_empty=True,
    )
    rm = build_trajectory_consistent_reuse_masks(m0, m_pats, d_pats, m_cnts, d_cnts, slide_step=6, reuse_steps=3)
    iv0 = 1.0 - m0
    in0 = torch.cat([torch.where(iv0 > 0.5, torch.randn_like(traj[0]), traj[0]), iv0], dim=1)

    u1_holder = {}
    def _save_u1(_m, _inp, out):
        if "u1" not in u1_holder:
            out[1].retain_grad()
            u1_holder["u1"] = out[1]
    h_u1 = m_mlp.register_forward_hook(_save_u1)

    opt = torch.optim.AdamW([p for p in m_mlp.parameters() if p.requires_grad], lr=1e-4)
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss, pred, var, comp = curriculum_forward_loss(
            m_mlp, in0, traj[0], m0, lambda_v=1.0, lambda_r=1.0,
            reuse_masks=rm, uncertainty_loss="generalized_kl",
            detach_variance_features=False, detach_mean=False,
            reuse_gradient_scale=1.0, slide_step=6,
            reuse_targets=tuple(traj[1:]),
            reconstruction_loss_weighting="channel_equal",
            multistep_forwards=4,
        )
    h_u1.remove()
    assert int(comp["forwards"]) == 4
    assert torch.isfinite(pred).all() and torch.isfinite(var).all() and (var > 0).all()
    loss.backward()

    vh_grad_sum = sum(float(p.grad.abs().sum().item()) for n, p in m_mlp.named_parameters() if n.startswith("variance_out.") and p.grad is not None)
    u1_grad_sum = float(u1_holder["u1"].grad.abs().sum().item()) if u1_holder["u1"].grad is not None else 0.0
    assert vh_grad_sum > 0.0 and torch.isfinite(torch.tensor(vh_grad_sum))
    assert u1_grad_sum > 0.0, "u_1 must receive gradient from recursive trajectory!"

    opt.step()
    for n, p in m_mlp.named_parameters():
        if not n.startswith("variance_out."):
            assert torch.equal(p.detach(), backbone_before[n]), f"Backbone param {n} changed!"
    vh_changed = any(not torch.equal(p.detach(), vh_before[n]) for n, p in m_mlp.named_parameters() if n.startswith("variance_out."))
    assert vh_changed, "variance_out did not update!"
    print(f"PASS checks 1-8: K=4 autograd OK | vh_grad={vh_grad_sum:.2f} | u1_grad={u1_grad_sum:.2e} | backbone frozen exact!")


if __name__ == "__main__":
    main()
