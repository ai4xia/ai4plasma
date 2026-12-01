#!/bin/bash
# Persistent 4-node/16-GPU salloc/resume wrapper for the clean frozen 256-epoch
# unified from-scratch training run.
# Pins exact verified Git commit 26699ba570159dbae469a314f66067917ddd067a in an
# immutable detached git worktree so automatic resumes cannot pick up later edits.
set -euo pipefail

module load pytorch
export OMP_NUM_THREADS=4
export NCCL_NET_GDR_LEVEL=PHB
export FI_CXI_DISABLE_HOST_REGISTER=1

PROJECT_DIR="/pscratch/sd/b/binxia/ai4plasma"
FROZEN_COMMIT="26699ba570159dbae469a314f66067917ddd067a"
RUN_NAME="multi_beta_gkl_v12_mlp_k2to4_trajcons_highoverlap_ranklocal_frozen_cosine256_fromscratch_20261201"
OUT_DIR="${PROJECT_DIR}/runs/${RUN_NAME}"
CODE_DIR="${PROJECT_DIR}/runs/.code_${RUN_NAME}"
MONITOR_DIR="${PROJECT_DIR}/runs/.monitor_${RUN_NAME}"
MONITOR_LOG="${MONITOR_DIR}/auto_resume_monitor.log"
mkdir -p "${MONITOR_DIR}" "${PROJECT_DIR}/logs"

log() {
    local msg="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
    echo "${msg}"
    echo "${msg}" >> "${MONITOR_LOG}"
}

if [[ ! -d "${CODE_DIR}" ]]; then
    git -C "${PROJECT_DIR}" worktree add --detach "${CODE_DIR}" "${FROZEN_COMMIT}"
fi
ACTUAL_COMMIT="$(git -C "${CODE_DIR}" rev-parse HEAD)"
if [[ "${ACTUAL_COMMIT}" != "${FROZEN_COMMIT}" ]]; then
    log "FATAL: Code directory ${CODE_DIR} commit ${ACTUAL_COMMIT} != pinned ${FROZEN_COMMIT}"
    exit 1
fi
log "Pinned production code at ${CODE_DIR} (commit ${ACTUAL_COMMIT})"

while true; do
    if [[ -s "${OUT_DIR}/final.pt" ]]; then
        log "SUCCESS: ${OUT_DIR}/final.pt exists. Exiting controller."
        exit 0
    fi
    log "Requesting 4-node / 16-GPU interactive allocation for ${RUN_NAME}..."
    set +e
    salloc -N4 -q interactive -C 'gpu&hbm80g' -t 4:00:00 bash -c '
        set -euo pipefail
        cd "'"${CODE_DIR}"'"
        if [[ "$(git rev-parse HEAD)" != "'"${FROZEN_COMMIT}"'" ]]; then
            echo "FATAL: commit mismatch on resume" >&2
            exit 1
        fi
        NNODES="${SLURM_JOB_NUM_NODES:-4}"
        GPUS_PER_NODE=4
        MASTER_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
        LOG_FILE="'"${PROJECT_DIR}/logs/train_${RUN_NAME}"'_${SLURM_JOB_ID}.out"
        srun \
            --nodes="${NNODES}" \
            --ntasks="${NNODES}" \
            --ntasks-per-node=1 \
            --cpus-per-task=128 \
            --cpu-bind=cores \
            --gpus-per-task="${GPUS_PER_NODE}" \
            --gpu-bind=none \
            --kill-on-bad-exit=1 \
            bash -c '\''
                exec python3 -m torch.distributed.run \
                    --nnodes="$1" \
                    --nproc-per-node="$2" \
                    --rdzv-backend=c10d \
                    --rdzv-endpoint="$3:$4" \
                    --rdzv-id="$5" \
                    "${@:6}"
            '\'' bash "${NNODES}" "${GPUS_PER_NODE}" "${MASTER_ADDR}" "29526" "${SLURM_JOB_ID}_v3" \
            train_masked_unet3d.py \
                --h5-dir /pscratch/sd/b/binxia/VPIC_PPPL_HDF5_by_beta_official2500_none_compat \
                --betas 0.01 0.02 0.04 0.06 0.08 0.1 0.12 0.15 0.18 0.2 \
                --delta-t 24 \
                --stride-t 2 \
                --density-visible-p-zero 0.05 \
                --density-visible-p-full 0.05 \
                --magnetic-visible-p-zero 0.05 \
                --magnetic-visible-p-full 0.05 \
                --out-dir "'"${OUT_DIR}"'" \
                --auto-resume \
                --model-version direct_unet3d_no_activation_norm_v3 \
                --base-channels 24 \
                --channel-mults 1 2 4 8 \
                --use-attention \
                --spatial-only-pooling \
                --uncertainty-aware \
                --variance-head-type mlp \
                --uncertainty-loss generalized_kl \
                --uncertainty-loss-weight 1.0 \
                --joint-nll-grad \
                --differentiable-phase-c-reuse \
                --curriculum-training \
                --curriculum-config three_phase_global_cosine \
                --adaptive-phase-d-sliding \
                --variance-ramp-epochs 40.0 \
                --rollout-ramp-epochs 40.0 \
                --slide-ramp-epochs 40.0 \
                --phase-d-multistep-recursive \
                --multistep-k-min 2 \
                --multistep-k-max 4 \
                --trajectory-consistent-observations \
                --high-overlap-sampling-prob 0.5 \
                --recursive-val-every-epoch \
                --recursive-val-indep-bd \
                --lr 0.0002 \
                --min-lr 1e-5 \
                --warmup-epochs 5 \
                --weight-decay 0.0001 \
                --grad-clip 1.0 \
                --epochs 256 \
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
                --wandb \
                --wandb-project ai4plasma \
                --wandb-name "'"${RUN_NAME}"'" \
                --wandb-tags from-scratch general-v12 mlp-variance-head k-2-to-4 trajectory-consistent high-overlap-50 rank-local-feasible frozen-26699ba \
            2>&1 | tee -a "${LOG_FILE}"
    '
    rc=$?
    set -e
    log "salloc ended with exit code ${rc}."
    if [[ -s "${OUT_DIR}/final.pt" ]]; then
        log "SUCCESS: ${OUT_DIR}/final.pt completed. Exiting controller."
        exit 0
    fi
    sleep 30
done
