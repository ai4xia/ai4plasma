import os
import socket
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from models.unet3d import UNet3D
from train_masked_unet3d import make_curriculum_state, train_one_epoch


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _HeterogeneousDummyDataset:
    def __init__(self, runs):
        self.runs = runs
        self.run_lengths = {name: int(t.shape[1]) for name, t in runs.items()}

    def get_run_length(self, run_name: str) -> int:
        return self.run_lengths[run_name]

    def get_run_slice(self, run_name: str, start: int, end: int) -> torch.Tensor:
        return self.runs[run_name][:, start:end]


class _FixedRankLoader:
    """Yields 12 consecutive batches with heterogeneous run lengths across ranks."""

    def __init__(self, rank: int, dataset: _HeterogeneousDummyDataset, n_steps: int = 12, T: int = 24):
        self.rank = rank
        self.dataset = dataset
        self.n_steps = n_steps
        self.T = T
        self.run_name = f"beta0.1_nu0_Bz0.1_dt2_rank{rank}"

    def __len__(self) -> int:
        return self.n_steps

    def __iter__(self):
        L = self.dataset.get_run_length(self.run_name)
        for step in range(self.n_steps):
            t0 = (step * 3) % (L - self.T + 1)
            blk = self.dataset.get_run_slice(self.run_name, t0, t0 + self.T).unsqueeze(0).expand(2, -1, -1, -1, -1).clone()
            yield {
                "block": blk,
                "metadata": {
                    "run_name": [self.run_name, self.run_name],
                    "t0": [t0, t0],
                    "beta": [0.1, 0.1],
                },
            }


def _ddp_worker(rank: int, world_size: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=world_size)
    try:
        device = torch.device("cuda", rank)
        T, X, Z = 24, 32, 32
        # Heterogeneous run lengths across ranks: rank 0 has L=29, rank 1 has L=150, rank 2 has L=40, rank 3 has L=120
        rank_lengths = [29, 150, 40, 120]
        torch.manual_seed(100 + rank)
        runs = {
            f"beta0.1_nu0_Bz0.1_dt2_rank{r}": torch.randn(4, L, X, Z, dtype=torch.float32)
            for r, L in enumerate(rank_lengths)
        }
        ds = _HeterogeneousDummyDataset(runs)
        loader = _FixedRankLoader(rank, ds, n_steps=12, T=T)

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
        ddp_model = DDP(model, device_ids=[rank], find_unused_parameters=False)
        optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1e-4)
        scaler = torch.cuda.amp.GradScaler(enabled=False)

        mean = torch.zeros(1, 4, 1, 1, 1, device=device)
        std = torch.ones(1, 4, 1, 1, 1, device=device)

        class _Args:
            variance_ramp_start_epoch = 0
            variance_ramp_epochs = 1.0
            rollout_ramp_start_epoch = 1
            rollout_ramp_epochs = 1.0
            arm_variance_ramp = False
            arm_rollout_ramp = False
            adaptive_phase_d_sliding = True
            slide_ramp_epochs = 1.0
            phase_d_sliding_curriculum = False

        cstate = make_curriculum_state(_Args(), updates_per_epoch=12)
        cstate["successful_optimizer_steps"] = 100
        cstate["slide_ramp_armed"] = True
        cstate["slide_ramp_start_step"] = 24

        slide_rng = torch.Generator().manual_seed(20261130)
        local_slide_rng = torch.Generator().manual_seed(20261130 + 7919 * (rank + 1))

        metrics = train_one_epoch(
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
            epoch_number=216,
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
            slide_rng=slide_rng,
            local_slide_rng=local_slide_rng,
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

        assert cstate["successful_optimizer_steps"] == 112
        assert metrics["optimizer_updates"] == 12

        # 1. Shared global slide_rng state must remain byte-for-byte identical across all 4 ranks
        rng_state = slide_rng.get_state().to(device)
        gathered = [torch.empty_like(rng_state) for _ in range(world_size)]
        dist.all_gather(gathered, rng_state)
        for r in range(1, world_size):
            assert torch.equal(gathered[0], gathered[r]), f"Global slide_rng diverged on rank {r}!"

        # 2. Rank-local RNG states must differ across ranks (independent offsets)
        local_state = local_slide_rng.get_state().to(device)
        gathered_local = [torch.empty_like(local_state) for _ in range(world_size)]
        dist.all_gather(gathered_local, local_state)
        assert any(not torch.equal(gathered_local[0], gathered_local[r]) for r in range(1, world_size))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="4 CUDA GPUs required for heterogeneous DDP test")
def test_ddp_heterogeneous_run_lengths_12_steps():
    port = _find_free_port()
    mp.spawn(_ddp_worker, args=(4, port), nprocs=4, join=True)
