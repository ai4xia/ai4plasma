import pytest
import torch

from data.masking import predicted_error_mse_loss, reconstruction_mse_loss
from models.unet3d import UNet3D
from train_masked_unet3d import (
    PhaseDStreamingBatch,
    build_trajectory_consistent_reuse_masks,
    curriculum_forward_loss,
    sample_sliding_window_trajectory,
)


class _DummyRunDataset:
    def __init__(self, runs):
        self.runs = runs
        self.run_lengths = {name: int(tensor.shape[1]) for name, tensor in runs.items()}

    def get_run_length(self, run_name: str) -> int:
        return self.run_lengths[run_name]

    def get_run_slice(self, run_name: str, start: int, end: int) -> torch.Tensor:
        return self.runs[run_name][:, start:end]


@pytest.mark.parametrize("run_len,slide_step,num_windows", [
    (120, 6, 2), (120, -6, 2), (120, 12, 3), (120, -12, 3), (120, 24, 4), (120, -24, 4),
    (29, 6, 2), (29, -6, 2), (29, 24, 2), (29, -24, 2),
    (29, 6, 3), (29, -6, 3), (29, 12, 3), (29, -12, 3),
    (29, 6, 4), (29, -6, 4), (29, 9, 4), (29, -9, 4),
])
def test_feasible_trajectory_has_finite_targets_and_correct_alignment(
    run_len: int, slide_step: int, num_windows: int
):
    T, X, Z = 24, 8, 8
    raw = torch.arange(run_len, dtype=torch.float32).view(1, run_len, 1, 1).expand(4, run_len, X, Z).clone()
    raw = raw + torch.tensor([0.0, 100.0, 200.0, 300.0]).view(4, 1, 1, 1)
    ds = _DummyRunDataset({"run": raw})
    mean = torch.tensor([1.0, 2.0, 3.0, 4.0]).view(1, 4, 1, 1, 1)
    std = torch.tensor([2.0, 4.0, 5.0, 10.0]).view(1, 4, 1, 1, 1)

    windows = sample_sliding_window_trajectory(
        ds,
        "run",
        t0_hint=None,
        slide_step=slide_step,
        num_windows=num_windows,
        window_size=T,
        mean=mean,
        std=std,
        device=torch.device("cpu"),
        generator=torch.Generator().manual_seed(42),
    )
    assert len(windows) == num_windows
    expected_norm = (raw - mean[0]) / (std[0] + 1e-8)

    for win in windows:
        assert win.shape == (4, T, X, Z)
        assert torch.isfinite(win).any(), "Every sampled window must contain physical ground truth"

    # Physical-time overlap alignment between consecutive windows
    for k in range(num_windows - 1):
        if abs(slide_step) < T:
            curr_sl, prev_sl = PhaseDStreamingBatch.overlap_slices(slide_step, T)
            prev_overlap = windows[k][:, prev_sl]
            curr_overlap = windows[k + 1][:, curr_sl]
            both_finite = torch.isfinite(prev_overlap) & torch.isfinite(curr_overlap)
            assert both_finite.any()
            assert torch.allclose(prev_overlap[both_finite], curr_overlap[both_finite], atol=1e-6)
        # Check normalization on all finite slices
        fin_t = torch.isfinite(windows[k][0, :, 0, 0])
        assert fin_t.any()
        assert torch.isfinite(windows[k][:, fin_t]).all()
        assert windows[k][:, fin_t].min() >= expected_norm.min() - 1e-5
        assert windows[k][:, fin_t].max() <= expected_norm.max() + 1e-5


@pytest.mark.parametrize("slide_step,num_windows", [(24, 3), (-24, 3), (12, 4), (-12, 4), (24, 4), (-24, 4)])
def test_infeasible_empty_tail_trajectory_rejected(slide_step: int, num_windows: int):
    T, L, X, Z = 24, 29, 8, 8
    raw = torch.randn(4, L, X, Z)
    ds = _DummyRunDataset({"short_run": raw})
    mean = torch.zeros(1, 4, 1, 1, 1)
    std = torch.ones(1, 4, 1, 1, 1)

    with pytest.raises(ValueError, match="non-empty"):
        sample_sliding_window_trajectory(
            ds,
            "short_run",
            t0_hint=None,
            slide_step=slide_step,
            num_windows=num_windows,
            window_size=T,
            mean=mean,
            std=std,
            device=torch.device("cpu"),
            generator=torch.Generator().manual_seed(0),
        )


def test_loss_semantics_valid_mixed_and_all_nan():
    B, C, T, X, Z = 2, 4, 4, 4, 4
    pred = torch.randn(B, C, T, X, Z, requires_grad=True)
    var = torch.ones(B, C, T, X, Z, requires_grad=True)
    mask = torch.zeros(B, C, T, X, Z)
    mask[:, :, :, ::2, ::2] = 1.0

    # 1. Mixed batch: sample 0 valid, sample 1 all-NaN -> loss equals sample 0 alone
    target_mixed = torch.randn(B, C, T, X, Z)
    target_mixed[1] = float("nan")
    mse_mixed = reconstruction_mse_loss(pred, target_mixed, mask, weighting="channel_equal")
    mse_s0 = reconstruction_mse_loss(pred[:1], target_mixed[:1], mask[:1], weighting="channel_equal")
    assert torch.allclose(mse_mixed, mse_s0, atol=1e-6)

    gkl_mixed = predicted_error_mse_loss(var, pred, target_mixed, objective="generalized_kl", detach_mean=False)
    gkl_s0 = predicted_error_mse_loss(var[:1], pred[:1], target_mixed[:1], objective="generalized_kl", detach_mean=False)
    assert torch.allclose(gkl_mixed, gkl_s0, atol=1e-6)

    # 2. Entirely all-NaN batch raises ValueError in base losses (guarded at curriculum_forward_loss)
    target_nan = torch.full((B, C, T, X, Z), float("nan"))
    with pytest.raises(ValueError, match="finite target"):
        reconstruction_mse_loss(pred, target_nan, mask, weighting="channel_equal")
    with pytest.raises(ValueError, match="finite target"):
        predicted_error_mse_loss(var, pred, target_nan, objective="generalized_kl")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for K=4 fallback GPU check")
@pytest.mark.parametrize("slide_step", [6, -6, 9, -9])
def test_padded_k4_cuda_forward_backward_and_masks(slide_step: int):
    device = torch.device("cuda")
    T, L, X, Z = 24, 29, 32, 32
    torch.manual_seed(123)
    raw = torch.randn(4, L, X, Z, dtype=torch.float32)
    ds = _DummyRunDataset({"short_run": raw})
    mean = torch.zeros(1, 4, 1, 1, 1, device=device)
    std = torch.ones(1, 4, 1, 1, 1, device=device)

    ws = sample_sliding_window_trajectory(
        ds,
        "short_run",
        t0_hint=None,
        slide_step=slide_step,
        num_windows=4,
        window_size=T,
        mean=mean,
        std=std,
        device=device,
        generator=torch.Generator().manual_seed(7),
    )
    y = ws[0].unsqueeze(0)
    reuse_targets = tuple(w.unsqueeze(0) for w in ws[1:])
    for wt in reuse_targets:
        assert torch.isfinite(wt).any()

    mask = torch.zeros(1, 4, T, X, Z, device=device)
    mask[:, :3, :, ::2, ::2] = 1.0
    mask[:, 3:4, :, 1::2, 1::2] = 1.0

    reuse_masks = build_trajectory_consistent_reuse_masks(
        mask,
        magnetic_patterns=["spatial_grid"],
        density_patterns=["spatial_grid"],
        magnetic_visible_counts=[int(mask[0, 0, 0].sum().item())],
        density_visible_counts=[int(mask[0, 3, 0].sum().item())],
        slide_step=slide_step,
        reuse_steps=3,
        reject_joint_empty=True,
    )
    assert len(reuse_masks) == 3

    input_var = 1.0 - mask
    noise = torch.randn_like(y)
    model_input = torch.cat([torch.where(input_var > 0.5, noise, y), input_var], dim=1)
    assert torch.isfinite(model_input).all()

    model = UNet3D(
        in_channels=8,
        out_channels=4,
        base_channels=16,
        channel_mults=(1, 2, 4),
        architecture="direct_unet3d_no_activation_norm_v3",
        use_attention=False,
        spatial_only_pooling=True,
        uncertainty_aware=True,
        variance_head_type="mlp",
    ).to(device)
    model.train()

    loss, pred, variance, components = curriculum_forward_loss(
        model,
        model_input,
        y,
        mask,
        lambda_v=1.0,
        lambda_r=1.0,
        reuse_masks=reuse_masks,
        uncertainty_loss="generalized_kl",
        curriculum_config="three_phase_global_cosine",
        detach_variance_features=False,
        detach_mean=False,
        reuse_gradient_scale=1.0,
        slide_step=slide_step,
        reuse_targets=reuse_targets,
        reconstruction_loss_weighting="channel_equal",
        multistep_forwards=4,
    )

    assert components["forwards"] == 4
    assert torch.isfinite(loss)
    assert torch.isfinite(pred).all()
    assert torch.isfinite(variance).all() and (variance > 0).all()

    model.zero_grad(set_to_none=True)
    loss.backward()

    var_grads = [p.grad for n, p in model.named_parameters() if n.startswith("variance_out.") and p.grad is not None]
    bb_grads = [p.grad for n, p in model.named_parameters() if not n.startswith("variance_out.") and p.grad is not None]
    assert len(var_grads) > 0 and any(g.abs().sum().item() > 0 for g in var_grads)
    assert len(bb_grads) > 0 and any(g.abs().sum().item() > 0 for g in bb_grads)
    assert all(torch.isfinite(g).all() for g in var_grads + bb_grads)
