#!/usr/bin/env bash
# One bounded unit; no allocator, no background GPU work and no implicit retries.
set -euo pipefail
mode=${1:?refs, smoke, or measure}
attempt=$(realpath "${2:?absolute path to immutable model capture}")
unit=${3:?DSV2L_DECODE etc.}
pair=${4:-1}
orientation=${5:-forward}
case "$unit" in DSV2L_DECODE|DSV2L_PREFILL|GLM_DECODE|GLM_PREFILL|QWEN35_DECODE|QWEN35_PREFILL) ;; *) exit 2;; esac
case "$pair:$orientation" in [123]:forward|[123]:reverse) ;; *) exit 2;; esac
root=${EDMIR_RUN_ROOT:-/srv/edmir-run}
record=${EDMIR_FULL_LAYER_RESULTS:-$root/evidence/full-layer}
inside=/repo/experiments/2026-12-01-evidence/full_layer/replay_native
image=edmir/vllm:0.20.1-locked
bucket="$record/$(basename "$attempt")/$unit"
refs="$bucket/references"
mkdir -p "$refs"
common=(--rm --pull never --network none --ipc=host --hostname edmir --add-host edmir:127.0.0.1
        -v "$root/code:/repo:ro" -v "$attempt:/capture:ro" --entrypoint python3)
if [[ $mode == refs ]]; then
    docker run "${common[@]}" --cpus 3 -e OMP_NUM_THREADS=3 -e MKL_NUM_THREADS=3 -e NVIDIA_VISIBLE_DEVICES=void \
        -v "$refs:/refs" "$image" "$inside/reference_files.py" "/capture/$unit.ready.json" /refs
    exit
fi
extra=()
case "$mode" in smoke) extra=(--admit-only);; measure) ;; *) exit 2;; esac
test -s "$refs/ready.json"
case_id="$unit-p$pair-$orientation"
# Retain all unsuccessful attempts and permit the scheduler to choose a new attempt explicitly.
slot=$(mktemp -d "$bucket/$mode-$case_id-XXXXXXXX")
printf '%s\n' "$slot"
mkdir -p "$record/.triton-cache"
docker run "${common[@]}" --gpus all -v "$root/receipts:/receipts:ro" -v "$root/work/moe_configs:/tunes:ro" \
    -v "$refs:/refs:ro" -v "$slot:/out" -v "$record/.triton-cache:/triton" \
    -e VLLM_TUNED_CONFIG_FOLDER=/tunes -e VLLM_NO_USAGE_STATS=1 -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    -e DO_NOT_TRACK=1 -e VLLM_HOST_IP=127.0.0.1 -e TORCH_COMPILE_DISABLE=1 -e TRITON_CACHE_DIR=/triton \
    -e OMP_NUM_THREADS=1 -e MKL_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 "$image" -m torch.distributed.run \
    --standalone --nproc-per-node=8 "$inside/benchmark.py" --gate /receipts/gate.json --attempt /capture --case "$case_id" \
    --refs /refs --out /out/receipt.json "${extra[@]}" >"$slot/run.log" 2>&1
