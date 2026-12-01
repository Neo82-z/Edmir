#!/usr/bin/env bash
# Capture both designated registered-layer steps for one model on a prepared node.
set -euo pipefail
model=${1:?GLM, QWEN35 or DSV2L}
root=${EDMIR_RUN_ROOT:-/srv/edmir-run}
assets=${EDMIR_ASSET_ROOT:-/srv/edmir-assets}
case "$model" in
    GLM) manifest=/code/experiments/2026-11-16-next-window/model-manifest.json; config='E=8,N=1536,device_name=NVIDIA_A100-SXM4-80GB.json';;
    QWEN35) manifest=/cpu-records/manifests/QWEN35.json; config='E=32,N=512,device_name=NVIDIA_A100-SXM4-80GB.json';;
    DSV2L) manifest=/cpu-records/manifests/DSV2L.json; config='E=8,N=1408,device_name=NVIDIA_A100-SXM4-80GB.json';;
    *) exit 2;;
esac
test -s "$root/work/moe_configs/$config"
test -s "$assets/models/$model/config.json"
test -s "$assets/cpu-records/$model/cpu-receipt.json"
mkdir -p "$root/full-layer-capture"
folder=$(mktemp -d "$root/full-layer-capture/$model-XXXXXXXX")
echo "New collection: $folder"
host_hooks=$(cd "$(dirname "$0")" && pwd)
python3 "$host_hooks/freeze.py" begin "$folder" "$model" "$root/receipts/gate.json"
python3 "$host_hooks/freeze.py" watch "$folder" "$model" >"$folder/freeze.log" 2>&1 &
watcher=$!
trap 'kill "$watcher" 2>/dev/null || true' EXIT
hooks=/code/experiments/2026-12-01-evidence/full_layer
common=(--rm --pull never --network none --ipc=host --hostname edmir --add-host edmir:127.0.0.1
  -v "$root/code:/code:ro" -v "$folder:/work" -e "PYTHONPATH=$hooks:/code/EDM-IR" --entrypoint python3)
image=edmir/vllm:0.20.1-locked
docker run "${common[@]}" -e "EDMIR_MOE_MODEL=$model" -e EDMIR_FULL_ROUTED_CAPTURE=1 "$image" -c \
    'from edmir.benchmark import vllm0201_capture as c; assert hasattr(c.install, "__wrapped__") and hasattr(c.CaptureState.kernel, "__wrapped__")'
docker run "${common[@]}" --gpus all -v "$assets/models/$model:/model:ro" -v "$assets/cpu-records:/cpu-records:ro" \
    -v "$root/work/moe_configs:/moe_configs:ro" -e "EDMIR_MOE_MODEL=$model" -e EDMIR_FULL_ROUTED_CAPTURE=1 \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
    -e HF_HOME=/work/cache/hf -e XDG_CACHE_HOME=/work/cache -e VLLM_CACHE_ROOT=/work/cache/vllm \
    -e TRITON_CACHE_DIR=/work/cache/triton -e TOKENIZERS_PARALLELISM=false -e PYTHONUNBUFFERED=1 \
    -e VLLM_HOST_IP=127.0.0.1 "$image" /code/EDM-IR/tools/run_real_moe.py --execute --mode routes \
    --snapshot-replay --native-tune "/moe_configs/$config" \
    --corpus /code/experiments/2026-11-17-real-moe-local/corpus/requests-source.json \
    --tokens "/cpu-records/$model/requests-tokenized.json" --cpu-receipt "/cpu-records/$model/cpu-receipt.json" \
    --manifest "$manifest" --model-dir /model \
    --source-lock /code/experiments/2026-11-17-real-moe-local/vllm-source-lock.json --out "/work/$model" \
    >"$folder/capture.log" 2>&1
# The background watcher can publish an earlier phase while collection is
# still running. Check both before reporting a complete model capture.
python3 "$host_hooks/freeze.py" finalize "$folder" "$model"
wait "$watcher"
trap - EXIT
for phase in PREFILL DECODE; do
    docker run "${common[@]}" "$image" "$hooks/validate_cpu.py" "/work/$model/workers" "${model}_$phase" \
        --identity-only --out "/work/$phase-identity.json"
done
