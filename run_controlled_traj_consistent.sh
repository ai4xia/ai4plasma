#!/usr/bin/env bash
set -euo pipefail

cd /pscratch/sd/b/binxia/ai4plasma
mkdir -p logs

SRC_CKPT="/pscratch/sd/b/binxia/ai4plasma/runs/general_v12_recursive_random_k2to4_extended/checkpoint_ep271.pt"

run_arm() {
    local RUN_NAME="$1"
    local EXTRA_FLAG="$2"
    local OUT_DIR="/pscratch/sd/b/binxia/ai4plasma/runs/${RUN_NAME}"
    local LOG_FILE="/pscratch/sd/b/binxia/ai4plasma/logs/train_${RUN_NAME}_${SLURM_JOB_ID}.out"
    local MASTER_ADDR
    MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
    local MASTER_PORT=$((29530 + RANDOM % 1000))

    echo "[$(date '+%F %T')] Starting ${RUN_NAME} on ${SLURM_JOB_NUM_NODES} nodes (${MASTER_ADDR}:${MASTER_PORT})"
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
                --multistep-recursive-continuation \
                --multistep-k-min 2 \
                --multistep-k-max 4 \
                --save-epoch-checkpoints \
                --recursive-val-every-epoch \
                --recursive-val-indep-bd \
                '"${EXTRA_FLAG}"' \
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
                --final-epoch 276 \
                --stop-after-epochs 276 \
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
                --wandb-tags multistep-continuation general-v12 controlled-5ep
        ' > "${LOG_FILE}" 2>&1
    echo "[$(date '+%F %T')] Finished ${RUN_NAME}"
}

run_arm "general_v12_k2to4_ctrl_ep272to276" ""
run_arm "general_v12_k2to4_trajconsistent_ep272to276" "--trajectory-consistent-observations"
