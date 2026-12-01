#!/usr/bin/env bash
set -euo pipefail
root=${EDMIR_RUN_ROOT:-/srv/edmir-run}
output=${EDMIR_PREDICT_OUT:-$root/results/prediction-grid}
entry=experiments/2026-12-01-evidence/factorial/grid
src=$root/code/$entry
: "${EDMIR_STOP_EPOCH:?set the absolute work cutoff, in Unix seconds}"
unit_filter=
while (( $# )); do
    case $1 in
        --resume) shift ;;
        --unit) unit_filter=${2:?missing unit}; shift 2 ;;
        *) echo 'Usage: run_grid.sh [--resume] [--unit N1536_M0008]' >&2; exit 2 ;;
    esac
done
mkdir -p "$output/out" "$output/logs" "$output/choices" "$output/cache"
exec 9>"$output/.queue.lock"
flock -n 9 || exit 1
python3 "$src/matrix.py" | cmp - "$src/queue.csv"
if [[ -n $unit_filter ]]; then grep -q ",${unit_filter}," "$src/queue.csv" || exit 2; fi
name=
cleanup() {
    if [[ -n $name ]]; then docker rm -f "$name" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
launch() {
    local label=$1
    shift
    local now seconds remaining log
    now=$(date +%s)
    remaining=$(( EDMIR_STOP_EPOCH - now ))
    if (( remaining<60 )); then
        python3 "$src/report_grid.py" "$output/out"
        exit 0
    fi
    seconds=$(( remaining<600 ? remaining : 600 ))
    name="edmir-grid-${label,,}-$now-$$"
    log=$output/logs/$label-$now.log
    echo "$(date -u +%FT%TZ) $label ($log)"
    timeout --kill-after=4s "${seconds}s" docker run --rm --pull never --name "$name" \
        --network none --gpus all --ipc=host --hostname edmir --add-host edmir:127.0.0.1 \
        -v "$root/code:/repo:ro" -v "$root/work:/work:ro" -v "$root/receipts:/receipts:ro" \
        -v "$output:/grid-out" -e TRITON_CACHE_DIR=/grid-out/cache -e PYTHONUNBUFFERED=1 \
        -w /repo/experiments/2026-11-23-replay --entrypoint python3 "${EDMIR_IMAGE:-edmir/vllm:0.20.1-locked}" \
        -m torch.distributed.run --standalone --nproc-per-node=8 "$@" >"$log" 2>&1 < /dev/null
    name=
}
while IFS=, read -r id unit pair rep orientation; do
    [[ -z $unit_filter || $unit == "$unit_filter" ]] || continue
    file=$id-$unit-p$pair-$orientation.json
    if [[ -f $output/out/$file ]]; then
        python3 "$src/report_grid.py" "$output/out" --check "$id"
        continue
    fi
    if [[ $(python3 "$src/matrix.py" --source "$unit") == archive ]]; then
        slt=/work/slt.json
    else
        slt=/grid-out/choices/$unit.json
        if [[ ! -s $output/choices/$unit.json ]]; then
            launch "tune-$unit" "/repo/$entry/tune.py" --unit "$unit" --out "$slt"
        fi
    fi
    launch "$id" "/repo/$entry/perform.py" --process "$id" --out "/grid-out/out/$file" --slt "$slt"
    python3 "$src/report_grid.py" "$output/out" --check "$id"
    if [[ $pair == 3 && $orientation == reverse ]]; then
        python3 "$src/report_grid.py" "$output/out"
    fi
done < <(tail -n +2 "$src/queue.csv")
python3 "$src/report_grid.py" "$output/out"
