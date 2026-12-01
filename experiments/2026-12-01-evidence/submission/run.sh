#!/usr/bin/env bash
# Host runner. Set EDMIR_STOP_EPOCH before starting, allowing time for export/deletion.
set -euo pipefail
only_unit=
only_process=
while (( $# )); do
    case $1 in
        --resume) shift ;;
        --process) only_process=${2:?missing process}; shift 2 ;;
        --unit) only_unit=${2:?missing unit}; shift 2 ;;
        *) echo "Usage: run.sh [--resume] [--process S0001 | --unit GLM_M0001]" >&2; exit 2 ;;
    esac
done
run_root=${EDMIR_RUN_ROOT:-/srv/edmir-run}
out=${EDMIR_SUBMISSION_OUT:-$run_root/evidence/submission}
entry=experiments/2026-12-01-evidence/submission
src=$run_root/code/$entry
image=${EDMIR_IMAGE:-edmir/vllm:0.20.1-locked}
: "${EDMIR_STOP_EPOCH:?set the absolute UTC work cutoff, in Unix seconds}"
mkdir -p "$out/out" "$out/logs" "$out/cache/triton"
exec 9>"$out/.queue.lock"
flock -n 9 || { echo "another submission runner is active" >&2; exit 1; }
python3 "$src/design.py" | cmp - "$src/queue.csv"
if [[ -n $only_process ]]; then grep -q "^${only_process}," "$src/queue.csv" || exit 2; fi
if [[ -n $only_unit ]]; then grep -q ",${only_unit}," "$src/queue.csv" || exit 2; fi
name=
cleanup() {
    if [[ -n $name ]]; then docker rm -f "$name" >/dev/null 2>&1 || true; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
while IFS=, read -r id unit pair rep orientation; do
    [[ -z $only_process || $id == "$only_process" ]] || continue
    [[ -z $only_unit || $unit == "$only_unit" ]] || continue
    file=$id-$unit-p$pair-$orientation.json
    if [[ -f $out/out/$file ]]; then
        python3 "$src/results.py" "$out/out" --check "$id"
        continue
    fi
    now=$(date +%s)
    remaining=$(( EDMIR_STOP_EPOCH - now ))
    # Do not start another process within the reserved last minute.
    if (( remaining < 60 )); then break; fi
    seconds=$(( remaining < 600 ? remaining : 600 ))
    name="edmir-submit-${id,,}-$now-$$"
    log="$out/logs/$id-$now.log"
    echo "$(date -u +%FT%TZ) $id $unit pair $pair $orientation ($log)"
    timeout --kill-after=4s "${seconds}s" docker run --rm --pull never --name "$name" \
        --network none --gpus all --ipc=host --hostname edmir --add-host edmir:127.0.0.1 \
        -v "$run_root/code:/repo:ro" -v "$run_root/work:/work:ro" \
        -v "$run_root/receipts:/receipts:ro" -v "$run_root/capture:/capture:ro" \
        -v "$out:/submission" -e TRITON_CACHE_DIR=/submission/cache/triton -e PYTHONUNBUFFERED=1 \
        -w /repo/experiments/2026-11-23-replay --entrypoint python3 "$image" \
        -m torch.distributed.run --standalone --nproc-per-node=8 "/repo/$entry/measure.py" \
        --process "$id" --out "/submission/out/$file" >"$log" 2>&1 < /dev/null || {
            code=$?
            echo "Process $id stopped (exit $code); original log saved at $log." >&2
            exit "$code"
        }
    name=
    python3 "$src/results.py" "$out/out" --check "$id"
    if [[ $pair == 3 && $orientation == reverse ]]; then
        python3 "$src/results.py" "$out/out"
    fi
done < <(tail -n +2 "$src/queue.csv")
python3 "$src/results.py" "$out/out"
