#!/usr/bin/env bash
# Run from the project root with the pinned RPMem checkout.
set -euo pipefail
project=$(cd "$(dirname "$0")/.." && pwd)
upstream=$(cd "${UPSTREAM:-RPMem}" && pwd)
revision=9b73f99e7ed45f67cf30bdb3ea8b0f5b4a745fc0
[[ $(git -C "$upstream" rev-parse HEAD) == "$revision" ]] || { echo "Check the RPMem revision" >&2; exit 1; }
corpus=${CORPUS:-"$project/data/rpmem/compiler/train.corpus.json"}
reader=${BASE_MODEL:-Qwen/Qwen3-8B}
encoder=${CTX_ENCODER:-answerdotai/ModernBERT-base}
out=${OUT:-"$project/outputs"}
mkdir -p "$out"
out=$(cd "$out" && pwd)
[[ -f "$corpus" ]] || { echo "Set CORPUS to train.corpus.json" >&2; exit 1; }
case "${1:-}" in
  teacher)
    # A single process by default. For parallel precomputation use one process per GPU.
    export PYTHONPATH="$upstream${PYTHONPATH:+:$PYTHONPATH}"
    python -m rpmem.training.precompute_teacher \
      --base_model_path "$reader" --train_data "$corpus" --output_dir "$out/teacher" \
      --top_k 32 --max_seq_len 640 --max_teacher_ctx_tokens 4096 --max_teacher_seq_len 4864 \
      --num_shards "${NUM_SHARDS:-1}" --shard_id "${SHARD_ID:-0}" --no-use_flash_attn
    ;;
  fit)
    # Apply the scheduler correction to an isolated copy, leaving the checkout intact.
    runtime=$(mktemp -d "$out/compiler-src.XXXXXXXX")
    git -C "$upstream" archive "$revision" rpmem configs | tar -xf - -C "$runtime"
    (cd "$runtime" && patch -s -p1 < "$project/patches/compiler-schedule.patch")
    grep -q "step_scheduler_with_optimizer=False" "$runtime/rpmem/training/train_hypernet.py"
    export PYTHONPATH="$runtime${PYTHONPATH:+:$PYTHONPATH}"
    accelerate launch --config_file "$runtime/configs/accelerate_8gpu.yaml" \
      -m rpmem.training.train_hypernet --config "$runtime/configs/compiler/qwen3_8b.yaml" \
      --base_model_path "$reader" --ctx_encoder_path "$encoder" --train_data "$corpus" \
      --teacher_logprobs_dir "$out/teacher" --output_dir "$out/compiler" \
      --base_model_gradient_checkpointing --no-use_flash_attn
    ;;
  *) echo "Usage: bash scripts/train_compiler.sh {teacher|fit}" >&2; exit 2 ;;
esac
