import os
import random
import socket
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from models.unet3d import UNet3D
from train_masked_unet3d import (
    gather_rng_states_for_checkpoint,
    make_curriculum_state,
    restore_local_rng_state,
    save_checkpoint,
    set_seed,
    train_one_epoch,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _DummyDataset:
    def __init__(self, runs):
        self.runs = runs
        self.run_lengths = {name: int(t.shape[1]) for name, t in runs.items()}

    def get_run_length(self, run_name: str) -> int:
        return self.run_lengths[run_name]

    def get_run_slice(self, run_name: str, start: int, end: int) -> torch.Tensor:
        return self.runs[run_name][:, start:end]


class _FixedLoader:
    def __init__(self, rank: int, ds: _DummyDataset, n_steps: int = 4, T: int = 24):
        self.rank = rank
        self.ds = ds
        self.n_steps = n_steps
        self.T = T
        self.run_name = f"beta0.1_nu0_Bz0.1_dt2_r{rank}"

    def __len__(self) -> int:
        return self.n_steps

    def __iter__(self):
        L = self.ds.get_run_length(self.run_name)
        for step in range(self.n_steps):
            t0 = (step * 5) % (L - self.T + 1)
            blk = self.ds.get_run_slice(self.run_name, t0, t0 + self.T).unsqueeze(0).expand(2, -1, -1, -1, -1).clone()
            yield {
                "block": blk,
                "metadata": {"run_name": [self.run_name, self.run_name], "t0": [t0, t0], "beta": [0.1, 0.1]},
            }


def _make_epoch_kwargs(rank, ddp_model, loader, optimizer, scaler, device, ds, cstate, epoch, seed=1234):
    mean = torch.zeros(1, 4, 1, 1, 1, device=device)
    std = torch.ones(1, 4, 1, 1, 1, device=device)
    return dict(
        model=ddp_model,
        loader=loader,
        optimizer=optimizer,
        device=device,
        mean=mean,
        std=std,
        pattern_weights={"spatial_random": 1.0, "spatial_grid": 1.0, "spatial_block": 1.0, "temporal_random": 1.0, "temporal_block": 1.0},
        density_visible_p_zero=0.05,
        density_visible_p_full=0.05,
        magnetic_visible_p_zero=0.05,
        magnetic_visible_p_full=0.05,
        amp=True,
        grad_clip=1.0,
        epoch_number=epoch,
        uncertainty_aware=True,
        uncertainty_loss="generalized_kl",
        scaler=scaler,
        amp_dtype=torch.bfloat16,
        curriculum_state=cstate,
        curriculum_log_every=100,
        curriculum_config="three_phase_global_cosine",
        joint_nll_grad=True,
        differentiable_phase_c_reuse=True,
        adaptive_phase_d_sliding=True,
        dataset=ds,
        slide_rng=torch.Generator().manual_seed(seed + epoch * 1009),
        local_slide_rng=torch.Generator().manual_seed(seed + epoch * 1009 + 7919 * (rank + 1)),
        reconstruction_loss_weighting="channel_equal",
        interior_uniform_weight=0.5,
        diverse_spatial_grid=True,
        reject_joint_empty=True,
        phase_d_multistep_active=True,
        multistep_k_min=2,
        multistep_k_max=4,
        trajectory_consistent_observations=True,
        high_overlap_sampling_prob=0.5,
    )


def _worker_uninterrupted_vs_resumed(rank: int, world_size: int, port: int, tmp_dir: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    try:
        device = torch.device("cuda", rank)
        T, X, Z = 24, 32, 32
        rank_lengths = [29, 120, 48, 96]
        torch.manual_seed(555 + rank)
        runs = {
            f"beta0.1_nu0_Bz0.1_dt2_r{r}": torch.randn(4, L, X, Z, dtype=torch.float32)
            for r, L in enumerate(rank_lengths)
        }
        ds = _DummyDataset(runs)
        loader = _FixedLoader(rank, ds, n_steps=4, T=T)

        def build_state():
            set_seed(1234 + rank)
            m = UNet3D(
                in_channels=8, out_channels=4, base_channels=16, channel_mults=(1, 2, 4),
                architecture="direct_unet3d_no_activation_norm_v3", use_attention=False,
                spatial_only_pooling=True, uncertainty_aware=True, variance_head_type="mlp",
            ).to(device)
            ddp = DDP(m, device_ids=[rank], find_unused_parameters=False)
            opt = torch.optim.AdamW(ddp.parameters(), lr=1e-4)
            sc = torch.cuda.amp.GradScaler(enabled=False)

            class _A:
                variance_ramp_start_epoch = 0
                variance_ramp_epochs = 1.0
                rollout_ramp_start_epoch = 1
                rollout_ramp_epochs = 1.0
                arm_variance_ramp = False
                arm_rollout_ramp = False
                adaptive_phase_d_sliding = True
                slide_ramp_epochs = 1.0
                phase_d_sliding_curriculum = False

            cs = make_curriculum_state(_A(), updates_per_epoch=4)
            cs["successful_optimizer_steps"] = 100
            cs["slide_ramp_armed"] = True
            cs["slide_ramp_start_step"] = 24
            return ddp, opt, sc, cs

        # --- Branch A: Uninterrupted Epochs 216 -> 217 ---
        ddp_a, opt_a, sc_a, cs_a = build_state()
        m_a_ep216 = train_one_epoch(**_make_epoch_kwargs(rank, ddp_a, loader, opt_a, sc_a, device, ds, cs_a, epoch=216))

        # Capture exact pre-epoch-217 RNG draws & states
        cpu_before_a = torch.get_rng_state().clone()
        cuda_before_a = torch.cuda.get_rng_state(device).clone()
        py_before_a = random.getstate()
        np_before_a = np.random.get_state()

        ckpt_path = Path(tmp_dir) / "latest.pt"
        dummy_args = SimpleNamespace(
            epochs=256, warmup_epochs=5, lr=1e-4, min_lr=1e-5, seed=1234,
        )
        gathered_rng = gather_rng_states_for_checkpoint(device)
        if rank == 0:
            save_checkpoint(
                ckpt_path, ddp_a, opt_a, epoch=216, args=dummy_args,
                stats={"mean": [0.0]*4, "std": [1.0]*4},
                curriculum_state=cs_a, rng_state=gathered_rng,
            )
        dist.barrier()

        m_a_ep217 = train_one_epoch(**_make_epoch_kwargs(rank, ddp_a, loader, opt_a, sc_a, device, ds, cs_a, epoch=217))
        draw_a = (torch.rand(4).tolist(), torch.randn(4, device=device).tolist(), random.random(), float(np.random.rand()))

        # --- Branch B: Interrupted at 216, scrambled RNG, restored from checkpoint, run 217 ---
        set_seed(99999 + rank)
        _ = torch.rand(17)
        _ = torch.randn(17, device=device)

        ddp_b, opt_b, sc_b, _ = build_state()
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        ddp_b.module.load_state_dict(ck["model"])
        opt_b.load_state_dict(ck["optimizer"])
        cs_b = dict(ck["curriculum_state"])
        mode = restore_local_rng_state(
            ck.get("rng_state"), rank=rank, world_size=world_size, device=device, seed=1234, resume_epoch=217,
        )
        assert mode == "per_rank", f"Expected per_rank mode, got {mode}"

        # Exact RNG state equality before Epoch 217
        assert torch.equal(torch.get_rng_state(), cpu_before_a)
        assert torch.equal(torch.cuda.get_rng_state(device), cuda_before_a)
        assert random.getstate() == py_before_a
        assert np.array_equal(np.random.get_state()[1], np_before_a[1])

        m_b_ep217 = train_one_epoch(**_make_epoch_kwargs(rank, ddp_b, loader, opt_b, sc_b, device, ds, cs_b, epoch=217))
        draw_b = (torch.rand(4).tolist(), torch.randn(4, device=device).tolist(), random.random(), float(np.random.rand()))

        # Exact stochastic trajectory, mask pattern shares, slide_counts, and subsequent RNG draws!
        assert draw_a == draw_b
        assert m_a_ep217["magnetic_pattern_share"] == m_b_ep217["magnetic_pattern_share"]
        assert m_a_ep217["density_pattern_share"] == m_b_ep217["density_pattern_share"]
        assert m_a_ep217["sliding_curriculum"]["s_counts"] == m_b_ep217["sliding_curriculum"]["s_counts"]
        assert cs_a["successful_optimizer_steps"] == cs_b["successful_optimizer_steps"]

        # Parameters remain tightly aligned (allowing only minor bf16/CUDA atomic nondeterminism if any)
        for (na, pa), (nb, pb) in zip(ddp_a.module.named_parameters(), ddp_b.module.named_parameters()):
            assert torch.allclose(pa, pb, atol=1e-4, rtol=1e-4), f"Param {na} diverged"
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="4 CUDA GPUs required for DDP checkpoint/resume test")
def test_ddp_per_rank_rng_checkpoint_and_uninterrupted_vs_resumed_4gpu():
    port = _find_free_port()
    with tempfile.TemporaryDirectory() as tmp_dir:
        mp.spawn(_worker_uninterrupted_vs_resumed, args=(4, port, tmp_dir), nprocs=4, join=True)


def test_restore_local_rng_state_backward_compat_and_world_size_mismatch():
    device = torch.device("cpu")
    # 1. Legacy rank-0-only checkpoint
    set_seed(111)
    legacy_rng = {"torch_cpu": torch.get_rng_state()}
    set_seed(222)
    m0 = restore_local_rng_state(legacy_rng, rank=0, world_size=4, device=device, seed=1234, resume_epoch=10)
    m1 = restore_local_rng_state(legacy_rng, rank=1, world_size=4, device=device, seed=1234, resume_epoch=10)
    assert m0 == "legacy_rank0_fallback"
    assert m1 == "legacy_reseeded"

    # 2. World size mismatch (4 -> 2)
    per_rank_4 = {"world_size": 4, "per_rank": {r: {"torch_cpu": torch.get_rng_state()} for r in range(4)}}
    mm = restore_local_rng_state(per_rank_4, rank=1, world_size=2, device=device, seed=1234, resume_epoch=10)
    assert mm == "reseeded_world_size_mismatch(4->2)"

    # 3. Single-GPU / world_size=1 exact restore
    set_seed(333)
    expected = torch.get_rng_state().clone()
    single = {"world_size": 1, "per_rank": {0: {"torch_cpu": expected, "python_random": random.getstate(), "numpy_random": np.random.get_state()}}}
    set_seed(444)
    ms = restore_local_rng_state(single, rank=0, world_size=1, device=device, seed=1234, resume_epoch=10)
    assert ms == "per_rank"
    assert torch.equal(torch.get_rng_state(), expected)
