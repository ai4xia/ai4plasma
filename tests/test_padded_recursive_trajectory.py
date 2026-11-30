import pytest
import torch

from models.unet3d import UNet3D
from train_masked_unet3d import (
    PhaseDStreamingBatch,
    build_sliding_reuse_input,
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


@pytest.mark.parametrize("slide_step", [6, 12, 24, -6, -12, -24])
@pytest.mark.parametrize("num_windows", [2, 3, 4])
def test_padded_trajectory_boundary_alignment_and_normalization(slide_step: int, num_windows: int):
    T, L, X, Z = 24, 29, 8, 8
    raw = torch.arange(L, dtype=torch.float32).view(1, L, 1, 1).expand(4, L, X, Z).clone()
    raw = raw + torch.tensor([0.0, 100.0, 200.0, 300.0]).view(4, 1, 1, 1)
    ds = _DummyRunDataset({"short_run": raw})
    mean = torch.tensor([1.0, 2.0, 3.0, 4.0]).view(1, 4, 1, 1, 1)
    std = torch.tensor([2.0, 4.0, 5.0, 10.0]).view(1, 4, 1, 1, 1)
    device = torch.device("cpu")

    windows = sample_sliding_window_trajectory(
        ds,
        "short_run",
        t0_hint=None,
        slide_step=slide_step,
        num_windows=num_windows,
        window_size=T,
        mean=mean,
        std=std,
        device=device,
        generator=torch.Generator().manual_seed(42),
    )
    assert len(windows) == num_windows

    t0 = 0 if slide_step > 0 else (L - T)
    expected_norm = (raw - mean[0]) / (std[0] + 1e-8)

    for k, win in enumerate(windows):
        assert win.shape == (4, T, X, Z)
        start = t0 + k * slide_step
        src_start = max(start, 0)
        src_end = min(start + T, L)
        finite_t = torch.isfinite(win[0, :, 0, 0])
        if src_start < src_end:
            dst_start = src_start - start
            dst_end = dst_start + (src_end - src_start)
            assert finite_t[dst_start:dst_end].all()
            if dst_start > 0:
                assert not finite_t[:dst_start].any()
            if dst_end < T:
                assert not finite_t[dst_end:].any()
            assert torch.allclose(
                win[:, dst_start:dst_end],
                expected_norm[:, src_start:src_end],
                atol=1e-6,
            )
        else:
            assert not finite_t.any()

    # Check physical-time overlap alignment between consecutive windows
    for k in range(num_windows - 1):
        if abs(slide_step) < T:
            curr_sl, prev_sl = PhaseDStreamingBatch.overlap_slices(slide_step, T)
            prev_overlap = windows[k][:, prev_sl]
            curr_overlap = windows[k + 1][:, curr_sl]
            both_finite = torch.isfinite(prev_overlap) & torch.isfinite(curr_overlap)
            if both_finite.any():
                assert torch.allclose(prev_overlap[both_finite], curr_overlap[both_finite], atol=1e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for K=4 fallback GPU check")
@pytest.mark.parametrize("slide_step", [6, -6, 24, -24])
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
