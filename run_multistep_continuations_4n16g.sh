#!/bin/bash
# Sequential 4-node / 16-GPU compute-matched multi-step recursive continuations
# Run inside: salloc -N4 -q interactive -C 'gpu&hbm80g' -t 4:00:00 bash run_multistep_continuations_4n16g.sh
set -euo pipefail

module load pytorch
export OMP_NUM_THREADS=4
export NCCL_NET_GDR_LEVEL=PHB
export FI_CXI_DISABLE_HOST_REGISTER=1

PROJECT_DIR="/pscratch/sd/b/binxia/ai4plasma"
cd "${PROJECT_DIR}"
mkdir -p logs

SRC_CKPT="${PROJECT_DIR}/runs/multi_beta_gkl_v12_general_adaptive_abcd_cosine256_fromscratch_20261127/final.pt"
NNODES="${SLURM_JOB_NUM_NODES:-4}"
GPUS_PER_NODE=4
MASTER_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)

run_one() {
    local run_name="$1"
    local k_min="$2"
    local k_max="$3"
    local master_port="$4"
    local out_dir="${PROJECT_DIR}/runs/${run_name}"
    local log_file="${PROJECT_DIR}/logs/train_${run_name}_${SLURM_JOB_ID}.out"

    echo "=== Starting ${run_name} (K=${k_min}..${k_max}, max_forwards=12828) at $(date) ==="
    srun \
        --nodes="${NNODES}" \
        --ntasks="${NNODES}" \
        --ntasks-per-node=1 \
        --cpus-per-task=128 \
        --cpu-bind=cores \
        --gpus-per-task="${GPUS_PER_NODE}" \
        --gpu-bind=none \
        --kill-on-bad-exit=1 \
        bash -c '
            exec python3 -m torch.distributed.run \
                --nnodes="$1" \
                --nproc-per-node="$2" \
                --rdzv-backend=c10d \
                --rdzv-endpoint="$3:$4" \
                --rdzv-id="$5" \
                "${@:6}"
        ' bash "${NNODES}" "${GPUS_PER_NODE}" "${MASTER_ADDR}" "${master_port}" "${SLURM_JOB_ID}_${k_min}_${k_max}" \
        train_masked_unet3d.py \
            --h5-dir /pscratch/sd/b/binxia/VPIC_PPPL_HDF5_by_beta_official2500_none_compat \
            --betas 0.01 0.02 0.04 0.06 0.08 0.1 0.12 0.15 0.18 0.2 \
            --density-visible-p-zero 0.05 \
            --density-visible-p-full 0.05 \
            --magnetic-visible-p-zero 0.05 \
            --magnetic-visible-p-full 0.05 \
            --out-dir "${out_dir}" \
            --post-final-continuation "${SRC_CKPT}" \
            --multistep-recursive-continuation \
            --multistep-k-min "${k_min}" \
            --multistep-k-max "${k_max}" \
            --max-total-forwards 12828 \
            --model-version direct_unet3d_no_activation_norm_v3 \
            --use-attention \
            --spatial-only-pooling \
            --uncertainty-aware \
            --uncertainty-loss generalized_kl \
            --curriculum-training \
            --curriculum-config three_phase_global_cosine \
            --lr 0.0002 \
            --min-lr 1e-5 \
            --warmup-epochs 5 \
            --epochs 256 \
            --final-epoch 270 \
            --stop-after-epochs 270 \
            --batch-size 4 \
            --num-workers 4 \
            --amp \
            --amp-dtype bfloat16 \
            --reconstruction-loss-weighting channel_equal \
            --masking-sampler general_v12 \
            --interior-uniform-weight 0.5 \
            --diverse-spatial-grid \
            --reject-joint-empty \
            --grid-match-prob 0.0 \
            --no-auto-resume \
            --wandb-project ai4plasma \
            --wandb-name "${run_name}" \
            --wandb-tags multistep-continuation general-v12 "k-${k_min}-to-${k_max}" \
        2>&1 | tee "${log_file}"
    echo "=== Finished ${run_name} at $(date) ==="
}

run_one "general_v12_recursive_control_k2" 2 2 29511
run_one "general_v12_recursive_random_k2to4" 2 4 29512
