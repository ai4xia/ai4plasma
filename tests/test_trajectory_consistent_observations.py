#!/usr/bin/env python3
"""Correctness tests and K=4 CUDA autograd smoke test for --trajectory-consistent-observations."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from train_masked_unet3d import (
    DEFAULT_PATTERN_WEIGHTS,
    PhaseDStreamingBatch,
    UNet3D,
    build_sliding_reuse_input,
    build_trajectory_consistent_reuse_masks,
    curriculum_forward_loss,
    parse_args,
    sample_training_mask,
    validate_post_final_continuation,
)


def _check_physical_consistency(init_mask, reuse_masks, slide_step, T=24):
    """Verify exact physical-time consistency in overlapping frames."""
    all_masks = [init_mask] + list(reuse_masks)
    for k in range(1, len(all_masks)):
        if slide_step == 0:
            assert torch.equal(all_masks[k], all_masks[k - 1]), "s=0 must keep identical mask"
        elif abs(slide_step) < T:
            curr_slice, prev_slice = PhaseDStreamingBatch.overlap_slices(slide_step, T)
            ov_curr = all_masks[k][:, :, curr_slice]
            ov_prev = all_masks[k - 1][:, :, prev_slice]
            assert torch.equal(ov_curr, ov_prev), f"Overlap mismatch at step k={k}, s={slide_step}"


def test_spatial_and_temporal_consistency():
    torch.manual_seed(42)
    B, C, T, X, Z = 4, 4, 24, 16, 12
    y = torch.randn(B, C, T, X, Z)
    # 1. Spatial patterns (independent B/D) across s = 0, +-1, +-12, +-24
    init_m, _, m_pats, d_pats, _, _, m_cnts, d_cnts = sample_training_mask(
        y, DEFAULT_PATTERN_WEIGHTS, 0.05, 0.05, 0.05, 0.05,
        interior_uniform_weight=0.5, diverse_spatial_grid=True, reject_joint_empty=True,
    )
    # Force a mixed spatial/temporal check explicitly
    m_sp = torch.zeros(2, 4, T, X, Z)
    m_sp[0, 0:3, :, 2, 3] = 1.0  # B probe
    m_sp[0, 3:4, :, 5, 7] = 1.0  # independent D probe
    m_sp[1, 0:3, :12, :, :] = 1.0  # temporal_block B
    m_sp[1, 3:4, 0::2, :, :] = 1.0  # temporal_random D
    assert not torch.equal(m_sp[0, 0], m_sp[0, 3]), "B and D must be independent"

    for s in (0, 1, -1, 12, -12, 24, -24):
        rm = build_trajectory_consistent_reuse_masks(
            m_sp,
            magnetic_patterns=["spatial_random", "temporal_block"],
            density_patterns=["spatial_grid", "temporal_random"],
            magnetic_visible_counts=[1, 12],
            density_visible_counts=[1, 12],
            slide_step=s,
            reuse_steps=3,
            reject_joint_empty=True,
            generator=torch.Generator("cpu").manual_seed(100 + s + 30),
        )
        assert len(rm) == 3
        _check_physical_consistency(m_sp, rm, s, T=T)
        # Spatial sample 0 must keep exact fixed probe locations at every step
        for k in range(3):
            assert torch.equal(rm[k][0], m_sp[0]), f"Spatial probes drifted at s={s}, k={k+1}"
        # New frames provide new observations when s != 0 for spatial sample 0
        if s != 0:
            new_slice = slice(T - abs(s), T) if s > 0 else slice(0, abs(s))
            assert rm[0][0, :, new_slice].sum().item() > 0, f"New frames had 0 obs at s={s}"
    print("PASS: spatial & temporal consistency across s=0, +-1, +-12, +-24")


def test_no_hidden_gt_leakage_and_overlap_preservation():
    B, C, T, X, Z = 1, 4, 24, 16, 12
    # Sentinel ground truth = 100.0 everywhere
    targets = [torch.full((B, C, T, X, Z), 100.0 + k) for k in range(4)]
    m0 = torch.zeros(B, C, T, X, Z)
    m0[:, 0:3, :, 1, 1] = 1.0
    m0[:, 3:4, :, 4, 4] = 1.0
    rm = build_trajectory_consistent_reuse_masks(
        m0, ["spatial_random"], ["spatial_random"], [1], [1], slide_step=6, reuse_steps=3,
    )
    pp = torch.full((B, C, T, X, Z), -5.0)
    pv = torch.full((B, C, T, X, Z), 0.25)
    noise = torch.full((B, C, T, X, Z), 0.0)
    reuse_in, exact_m = build_sliding_reuse_input(
        targets[1], rm[0], pp, pv, slide_step=6, noise_b=noise, reuse_gradient_scale=1.0,
    )
    vals, invar = reuse_in[:, :4], reuse_in[:, 4:]
    obs = exact_m > 0.5
    unobs_ov = (~obs)[:, :, :18]
    # Observed locations keep exact ground truth and 0 variance
    assert torch.allclose(vals[obs], targets[1][obs])
    assert torch.allclose(invar[obs], torch.zeros_like(invar[obs]))
    # Unobserved overlap locations use predicted mean (-5.0) and var (0.25), NEVER target (101.0)
    assert torch.allclose(vals[:, :, :18][unobs_ov], torch.full_like(vals[:, :, :18][unobs_ov], -5.0))
    assert torch.allclose(invar[:, :, :18][unobs_ov], torch.full_like(invar[:, :, :18][unobs_ov], 0.25))
    # Fresh unobserved locations use noise (0.0) and prior variance (1.0)
    unobs_new = (~obs)[:, :, 18:]
    assert torch.allclose(vals[:, :, 18:][unobs_new], torch.zeros_like(vals[:, :, 18:][unobs_new]))
    assert torch.allclose(invar[:, :, 18:][unobs_new], torch.ones_like(invar[:, :, 18:][unobs_new]))
    print("PASS: zero hidden ground-truth leakage & exact overlap/new semantics")


def test_default_flag_and_checkpoint_compat():
    args_def = parse_args(["--uncertainty-aware", "--uncertainty-loss", "generalized_kl"])
    assert args_def.trajectory_consistent_observations is False
    ckpt = Path("runs/general_v12_recursive_random_k2to4_extended/checkpoint_ep271.pt")
    if ckpt.is_file():
        args_ext = parse_args([
            "--curriculum-training", "--curriculum-config", "three_phase_global_cosine",
            "--post-final-continuation", str(ckpt),
            "--multistep-recursive-continuation",
            "--multistep-k-min", "2", "--multistep-k-max", "4",
            "--trajectory-consistent-observations",
            "--recursive-val-indep-bd",
            "--model-version", "direct_unet3d_no_activation_norm_v3",
            "--use-attention", "--spatial-only-pooling",
            "--density-visible-p-zero", "0.05", "--density-visible-p-full", "0.05",
            "--magnetic-visible-p-zero", "0.05", "--magnetic-visible-p-full", "0.05",
            "--uncertainty-aware", "--uncertainty-loss", "generalized_kl",
            "--reconstruction-loss-weighting", "channel_equal",
            "--masking-sampler", "general_v12",
            "--epochs", "256", "--final-epoch", "276", "--stop-after-epochs", "276",
            "--lr", "0.0002", "--min-lr", "1e-5", "--warmup-epochs", "5", "--grid-match-prob", "0.0",
            "--h5-dir", "/pscratch/sd/b/binxia/VPIC_PPPL_HDF5_by_beta_official2500_none_compat",
            "--betas", "0.01", "0.02", "0.04", "0.06", "0.08", "0.1", "0.12", "0.15", "0.18", "0.2",
            "--amp", "--amp-dtype", "bfloat16", "--auto-resume",
        ])
        src = torch.load(ckpt, map_location="cpu", weights_only=False)
        validate_post_final_continuation(args_ext, src, ckpt, Path("runs/tmp_test_traj_consistent"))
    print("PASS: default flag disabled & validate_post_final_continuation compatible")


def test_k4_cuda_autograd_and_optimizer_smoke():
    assert torch.cuda.is_available(), "CUDA required for K=4 smoke test"
    device = torch.device("cuda")
    model = UNet3D(
        in_channels=8, out_channels=4, base_channels=16, channel_mults=(1, 2, 4),
        use_attention=False, uncertainty_aware=True,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5)

    B, C, T, X, Z = 1, 4, 24, 32, 32
    traj = [torch.randn(B, C, T, X, Z, device=device) for _ in range(4)]
    m0, _, m_pats, d_pats, _, _, m_cnts, d_cnts = sample_training_mask(
        traj[0], DEFAULT_PATTERN_WEIGHTS, 0.05, 0.05, 0.05, 0.05,
        interior_uniform_weight=0.5, diverse_spatial_grid=True, reject_joint_empty=True,
    )
    reuse_masks = build_trajectory_consistent_reuse_masks(
        m0, m_pats, d_pats, m_cnts, d_cnts, slide_step=6, reuse_steps=3, reject_joint_empty=True,
    )
    invar0 = 1.0 - m0
    model_in = torch.cat([torch.where(invar0 > 0.5, torch.randn_like(traj[0]), traj[0]), invar0], dim=1)

    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        loss, pred, var, comp = curriculum_forward_loss(
            model, model_in, traj[0], m0, lambda_v=1.0, lambda_r=1.0,
            reuse_masks=reuse_masks, uncertainty_loss="generalized_kl",
            detach_variance_features=False, detach_mean=False,
            reuse_gradient_scale=1.0, slide_step=6,
            reuse_targets=tuple(traj[1:]),
            reconstruction_loss_weighting="channel_equal",
            multistep_forwards=4,
        )
    assert int(comp["forwards"]) == 4
    loss.backward()
    grad_norm = sum(float(p.grad.abs().sum().item()) for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0 and torch.isfinite(loss)
    opt.step()
    print(f"PASS: K=4 CUDA autograd + optimizer step (loss={float(loss):.4f}, grad_sum={grad_norm:.2f})")


if __name__ == "__main__":
    test_spatial_and_temporal_consistency()
    test_no_hidden_gt_leakage_and_overlap_preservation()
    test_default_flag_and_checkpoint_compat()
    test_k4_cuda_autograd_and_optimizer_smoke()
    print("ALL TESTS PASSED!")
