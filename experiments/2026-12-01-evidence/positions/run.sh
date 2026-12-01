#!/usr/bin/env bash
# Run diagnostics serially under the node owner's exclusive outer scheduler.
set -euo pipefail
root=${EDMIR_RUN_ROOT:-/srv/edmir-run}
entry=experiments/2026-12-01-evidence/positions
src=$root/code/$entry
out=${EDMIR_POSITION_OUT:-$root/results/positions}
: "${EDMIR_STOP_EPOCH:?set the absolute work cutoff}"
selected=
while (( $# )); do
    case $1 in
        --resume) shift ;;
        --process) selected=${2:?missing process}; shift 2 ;;
        *) echo "Usage: run.sh [--resume] [--process P0001]" >&2; exit 2 ;;
    esac
done
mkdir -p "$out/out" "$out/logs" "$out/cache"
exec 9>"$out/.queue.lock"
flock -n 9 || exit 1
(cd "$root/code" && sha256sum --quiet -c "$src/SOURCE_SHA256")
python3 "$src/position_design.py" | cmp - "$src/queue.csv"
if [[ -n $selected ]]; then grep -q "^${selected}," "$src/queue.csv" || exit 2; fi
name=
cleanup() {
    if [[ -n $name ]]; then docker rm -f "$name" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
while IFS=, read -r id unit original arm mode positions; do
    [[ -z $selected || $id == "$selected" ]] || continue
    file=$id-$unit.json
    if [[ ! -f $out/out/$file ]]; then
        now=$(date +%s)
        left=$((EDMIR_STOP_EPOCH - now))
        (( left >= 60 )) || break
        limit=$((left < 600 ? left : 600))
        name="edmir-position-${id,,}-$now-$$"
        log=$out/logs/$id-$now-$$.log
        echo "$(date -u +%FT%TZ) diagnostic $id $unit $arm@$mode $positions slots ($log)"
        timeout --kill-after=4s "${limit}s" docker run --rm --pull never --name "$name" \
            --network none --gpus all --ipc=host --hostname edmir --add-host edmir:127.0.0.1 \
            -v "$root/code:/repo:ro" -v "$root/work:/work:ro" -v "$root/receipts:/receipts:ro" \
            -v "$root/capture:/capture:ro" -v "$out:/position-out" -e TRITON_CACHE_DIR=/position-out/cache \
            -e PYTHONUNBUFFERED=1 -w /repo/experiments/2026-11-23-replay --entrypoint python3 \
            "${EDMIR_IMAGE:-edmir/vllm:0.20.1-locked}" -m torch.distributed.run --standalone --nproc-per-node=8 \
            "/repo/$entry/positions.py" --process "$id" --out "/position-out/out/$file" >"$log" 2>&1 </dev/null
        name=
    fi
    python3 "$src/check_positions.py" "$out/out" --gate "$root/receipts/gate.json" --check "$id"
    python3 "$src/check_positions.py" "$out/out" --gate "$root/receipts/gate.json"
done < <(tail -n +2 "$src/queue.csv")
python3 "$src/check_positions.py" "$out/out" --gate "$root/receipts/gate.json"
