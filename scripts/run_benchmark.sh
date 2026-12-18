#!/usr/bin/env bash
# One task-specific run. Keep each seed and PERMA fold in its own directory.
set -euo pipefail
: "${COMPILER:?Set COMPILER to a trained RPMem pytorch_model.bin}"
benchmark=${1:?Choose prefeval, personamem_v2 or perma}
seed=${SEED:-42}
upstream=${UPSTREAM:-RPMem}
data_root=${DATA_ROOT:-data/rpmem/benchmarks}
out=${OUT:-outputs}
base=("$benchmark" --compiler "$COMPILER" --upstream "$upstream")
if [[ -n "${BASE_MODEL:-}" ]]; then base+=(--base-model "$BASE_MODEL"); fi
if [[ -n "${CTX_ENCODER:-}" ]]; then base+=(--ctx-encoder "$CTX_ENCODER"); fi

fit_and_score() {
    local job=$1
    shift
    if [[ -e "$job" ]]; then
        echo "Run already exists. Use a fresh output directory or resume from a stage via the CLI." >&2
        exit 1
    fi
    local task=("${base[@]}" "$@")
    local train=("${task[@]}" --seed "$seed")
    python -m memdelta train "${train[@]}" --stage initial --output "$job/initial.safetensors"
    python -m memdelta train "${train[@]}" --stage gate \
        --source "$job/initial.safetensors" --output "$job/gate.safetensors"
    python -m memdelta train "${train[@]}" --stage adapt \
        --source "$job/gate.safetensors" --output "$job/writer.safetensors"
    python -m memdelta evaluate "${task[@]}" --writer "$job/writer.safetensors" \
        --output "$job/metrics.json"
}

case "$benchmark" in
    prefeval|personamem_v2)
        cache="$out/latents/$benchmark"
        base+=(--data "$data_root/$benchmark/formal_v1" --latents "$cache")
        if [[ ! -d "$cache" ]]; then python -m memdelta encode "${base[@]}"; fi
        fit_and_score "$out/seed-$seed/$benchmark"
        ;;
    perma)
        export PERMA_DATA_ROOT="$data_root/perma"
        python "$upstream/experiments/perma/validate_variants.py" \
            --variants clean_sd noisy_sd clean_md noisy_md
        users=$(PYTHONPATH="$upstream" python -c \
            'from experiments.perma.data_adapter import ALL_USER_IDS; print(*ALL_USER_IDS)')
        for variant in clean_sd noisy_sd clean_md noisy_md; do
            cache="$out/latents/perma/$variant"
            fold=(--data "$PERMA_DATA_ROOT" --variant "$variant" --latents "$cache")
            if [[ ! -d "$cache" ]]; then python -m memdelta encode "${base[@]}" "${fold[@]}"; fi
            for user in $users; do
                fit_and_score "$out/seed-$seed/perma/$variant/$user" "${fold[@]}" --test-user "$user"
            done
        done
        python -m memdelta.aggregate "$out/seed-$seed"/perma/*/*/metrics.json
        ;;
    *) echo "Choose prefeval, personamem_v2 or perma" >&2; exit 2 ;;
esac
