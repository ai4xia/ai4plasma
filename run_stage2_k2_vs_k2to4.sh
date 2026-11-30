#!/usr/bin/env bash
set -euo pipefail

cd /pscratch/sd/b/binxia/ai4plasma
mkdir -p logs

SRC_CKPT="/pscratch/sd/b/binxia/ai4plasma/runs/general_v12_highoverlap_mlp_consolidated/model.pt"

run_k_arm() {
    local RUN_NAME="$1"
    local K_MIN="$2"
    local K_MAX="$3"
    local OUT_DIR="/pscratch/sd/b/binxia/ai4plasma/runs/${RUN_NAME}"
    local LOG_FILE="/pscratch/sd/b/binxia/ai4plasma/logs/train_${RUN_NAME}_${SLURM_JOB_ID}.out"
    local MASTER_ADDR
    MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
    local MASTER_PORT=$((29830 + RANDOM % 1000))

    echo "[$(date '+%F %T')] Starting ${RUN_NAME} (K=${K_MIN}..${K_MAX}, max_total_forwards=10000) on ${SLURM_JOB_NUM_NODES} nodes (${MASTER_ADDR}:${MASTER_PORT})"
    srun --nodes="${SLURM_JOB_NUM_NODES}" --ntasks="${SLURM_JOB_NUM_NODES}" --ntasks-per-node=1 \
        --cpus-per-task=128 --cpu-bind=cores --gpus-per-task=4 --gpu-bind=none --kill-on-bad-exit=1 \
        bash -c '
            module load pytorch
            export OMP_NUM_THREADS=16
            exec python3 -m torch.distributed.run \
                --nnodes="'"${SLURM_JOB_NUM_NODES}"'" \
                --nproc-per-node=4 \
                --rdzv-backend=c10d \
                --rdzv-endpoint="'"${MASTER_ADDR}:${MASTER_PORT}"'" \
                --rdzv-id="'"${SLURM_JOB_ID}_${RUN_NAME}"'" \
                train_masked_unet3d.py \
                --h5-dir /pscratch/sd/b/binxia/VPIC_PPPL_HDF5_by_beta_official2500_none_compat \
                --betas 0.01 0.02 0.04 0.06 0.08 0.1 0.12 0.15 0.18 0.2 \
                --density-visible-p-zero 0.05 \
                --density-visible-p-full 0.05 \
                --magnetic-visible-p-zero 0.05 \
                --magnetic-visible-p-full 0.05 \
                --out-dir "'"${OUT_DIR}"'" \
                --auto-resume \
                --post-final-continuation "'"${SRC_CKPT}"'" \
                --fresh-optimizer-continuation \
                --multistep-recursive-continuation \
                --multistep-k-min '"${K_MIN}"' \
                --multistep-k-max '"${K_MAX}"' \
                --max-total-forwards 10000 \
                --save-epoch-checkpoints \
                --recursive-val-every-epoch \
                --recursive-val-indep-bd \
                --trajectory-consistent-observations \
                --high-overlap-sampling-prob 0.5 \
                --variance-head-type mlp \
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
                --final-epoch 286 \
                --stop-after-epochs 286 \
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
                --wandb-project ai4plasma \
                --wandb-name "'"${RUN_NAME}"'" \
                --wandb-tags stage2-ablation mlp-head
        ' > "${LOG_FILE}" 2>&1
    echo "[$(date '+%F %T')] Finished ${RUN_NAME}"
}

run_k_arm "stage2_mlp_fixed_k2_fwd10k" 2 2
run_k_arm "stage2_mlp_random_k2to4_fwd10k" 2 4
