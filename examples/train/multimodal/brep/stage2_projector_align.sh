#!/usr/bin/env bash
# Stage 2 -- Projector alignment.
# Freeze Qwen3-VL (LLM + ViT + visual aligner) and UV-Net; train ONLY the B-Rep
# resampler + projector. brep_resampler / brep_projector are not registered to any
# model_arch group, so they stay trainable; --trainable_parameters makes that explicit.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${BREP_ENV_FILE:-${SCRIPT_DIR}/env.sh}"

MODEL="${BASE_MODEL:-Qwen/Qwen3-VL-2B-Instruct}"
DATASET="${BREP_DATASET:?Set BREP_DATASET to the training JSONL}"
OUTPUT_DIR="${STAGE2_OUTPUT_DIR:-output/qwen3_vl_brep_stage2}"

NPROC_PER_NODE="${NPROC_PER_NODE:-1}" \
swift sft \
    --model "$MODEL" \
    --model_type qwen3_vl_brep \
    --template qwen3_vl_brep \
    --tuner_type full \
    --dataset "$DATASET" \
    --freeze_llm true \
    --freeze_vit true \
    --freeze_aligner true \
    --trainable_parameters model.brep_resampler model.brep_projector \
    --torch_dtype bfloat16 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-4 \
    --max_length 2048 \
    --dataset_num_proc 1 \
    --dataloader_num_workers 0 \
    --load_from_cache_file false \
    --ddp_find_unused_parameters true \
    --save_steps 1000 \
    --logging_steps 10 \
    --output_dir "$OUTPUT_DIR"
