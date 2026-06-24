#!/usr/bin/env bash
# Stage 3 -- Tri-modal instruction tuning.
# Load a stage-2 checkpoint (its resampler/projector are restored automatically), then
# train the LLM with LoRA while continuing to train resampler/projector via
# --modules_to_save. ViT, visual aligner and UV-Net stay frozen.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
source "${BREP_ENV_FILE:-${SCRIPT_DIR}/env.sh}"

MODEL="${STAGE2_MODEL:-output/qwen3_vl_brep_stage2/checkpoint-last}"
DATASET="${BREP_INSTRUCTION_DATASET:-${BREP_DATASET:?Set BREP_DATASET or BREP_INSTRUCTION_DATASET}}"
OUTPUT_DIR="${STAGE3_OUTPUT_DIR:-output/qwen3_vl_brep_stage3_lora}"

NPROC_PER_NODE="${NPROC_PER_NODE:-1}" \
swift sft \
    --model "$MODEL" \
    --model_type qwen3_vl_brep \
    --template qwen3_vl_brep \
    --tuner_type lora \
    --dataset "$DATASET" \
    --target_regex '^model\.language_model\..*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$' \
    --modules_to_save brep_resampler brep_projector \
    --lora_rank 64 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --torch_dtype bfloat16 \
    --num_train_epochs 2 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --learning_rate 1e-4 \
    --max_length 2048 \
    --dataset_num_proc 1 \
    --dataloader_num_workers 0 \
    --load_from_cache_file false \
    --ddp_find_unused_parameters true \
    --save_steps 1000 \
    --logging_steps 10 \
    --output_dir "$OUTPUT_DIR"
