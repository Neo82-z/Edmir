#!/usr/bin/env bash
# On the prepared eight-GPU node, run:
#   bash /srv/edmir-run/code/experiments/2026-11-26-peer-read-probe/node/validate_pull.sh
# Uses the installed image, bundled node B GEMM choices and registered GLM decode capture.
# Each invocation preserves its three receipts and process logs in its own directory.
# A zero exit means all three validators returned success and wrote passing receipts.
set -euo pipefail

if (( $# )); then
    echo "Usage: bash validate_pull.sh" >&2
    exit 2
fi

run_root=${EDMIR_RUN_ROOT:-/srv/edmir-run}
replay=/repo/experiments/2026-11-23-replay
probe=/repo/experiments/2026-11-26-peer-read-probe
snapshot_root=capture/GLM/workers/snapshots

require_file() {
    if [[ ! -s $1 || ! -r $1 ]]; then
        echo "Missing, empty, or unreadable input: $1" >&2
        exit 1
    fi
}

require_file "$run_root/code/${probe#/repo/}/validate_pull.py"
require_file "$run_root/code/${probe#/repo/}/pull_oracle.py"
require_file "$run_root/code/${probe#/repo/}/validate_pull_slt.json"
require_file "$run_root/receipts/gate.json"
require_file "$run_root/work/libedmir_replay.so"
require_file "$run_root/work/run/RUN.json"
for rank in {0..7}; do
    require_file "$run_root/$snapshot_root/GLM_DECODE/rank-$rank.json"
    require_file "$run_root/$snapshot_root/GLM_DECODE/rank-$rank.pt"
done

mkdir -p "$run_root/pull-validation"
results=$(mktemp -d "$run_root/pull-validation/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "Writing pull validation receipts and logs to $results"
launcher=(
    docker run --rm --pull never --network none --gpus all --ipc=host
    --hostname edmir --add-host edmir:127.0.0.1
    -v "$run_root/code:/repo:ro" -v "$run_root/work:/work:ro"
    -v "$run_root/receipts:/receipts:ro" -v "$run_root/capture:/capture:ro"
    -v "$results:/results" -e TRITON_CACHE_DIR=/results/.triton-cache
    -e PYTHONUNBUFFERED=1 -e "PYTHONPATH=$replay:$probe" -w "$replay"
    --entrypoint python3 edmir/vllm:0.20.1-locked
    -m torch.distributed.run --standalone --nproc-per-node=8 "$probe/validate_pull.py"
)

validate() {
    local unit=$1
    shift
    echo "Checking $unit (log: $results/$unit.log)"
    "${launcher[@]}" --unit "$unit" --gate /receipts/gate.json "$@" \
        --out "/results/$unit.json" >"$results/$unit.log" 2>&1
    python3 - "$results/$unit.json" "$unit" <<'PY'
import json
import sys

with open(sys.argv[1]) as stream:
    receipt = json.load(stream)
if (receipt.get("schema"), receipt.get("unit"), receipt.get("status")) != (
    "edmir.pull-replay-validation.v1", sys.argv[2], "pass"
):
    raise SystemExit(f"Invalid or failed validation receipt: {sys.argv[1]}")
PY
}

for unit in GLM_M0001 GLM_M1024; do
    validate "$unit" --library /work/libedmir_replay.so
done
validate GLM_DECODE --run /work/run --snapshots "/$snapshot_root"
echo "All three pull validation receipts passed in $results"
