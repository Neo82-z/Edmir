#!/usr/bin/env bash
set -euo pipefail
root=${EDMIR_RUN_ROOT:-/srv/edmir-run}
entry=experiments/2026-12-01-evidence/overlap_more
src=$root/code/$entry
out=${EDMIR_OVERLAP_MORE_OUT:-$root/results/overlap-more}
: "${EDMIR_STOP_EPOCH:?set the absolute owner-approved stop time}"
wanted=; selected=
while (( $# )); do case $1 in
    --resume) shift ;;
    --unit) wanted=${2:?missing unit}; [[ $wanted == QWEN35_PREFILL || $wanted == DSV2L_PREFILL ]] || exit 2; shift 2 ;;
    --pair) selected=${2:?missing pair}; [[ $selected =~ ^[123]$ ]] || exit 2; shift 2 ;;
    *) echo "Usage: run.sh [--resume] [--unit QWEN35_PREFILL|DSV2L_PREFILL] [--pair 1|2|3]" >&2; exit 2 ;;
esac; done
mkdir -p "$out"
exec 9>"$out/.queue.lock"
flock -n 9 || exit 1
(cd "$root/code" && sha256sum --quiet -c "$src/SOURCE_SHA256")
python3 "$src/extend.py" queue | cmp - "$src/queue.csv"
name=
cleanup() { if [[ -n $name ]]; then docker rm -f "$name" >/dev/null 2>&1 || true; fi; }
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
while IFS=, read -r id unit pair orientation scope; do
    [[ -z $wanted || $unit == "$wanted" ]] || continue
    [[ -z $selected || $pair == "$selected" ]] || continue
    target=$out/$unit
    mkdir -p "$target/out" "$target/logs" "$target/cache"
    file=$id-$unit-p$pair-$orientation.json
    if [[ ! -f $target/out/$file ]]; then
        now=$(date +%s);left=$((EDMIR_STOP_EPOCH-now))
        (( left>=60 )) || break
        limit=$((left<600 ? left : 600))
        name="edmir-overlap-more-${id,,}-$now-$$"
        log=$target/logs/$id-$now-$$.log
        echo "$(date -u +%FT%TZ) exploratory $id $unit pair $pair $orientation ($log)"
        timeout --kill-after=4s "${limit}s" docker run --rm --pull never --name "$name" \
            --network none --gpus all --ipc=host --hostname edmir --add-host edmir:127.0.0.1 \
            -v "$root/code:/repo:ro" -v "$root/work:/work:ro" -v "$root/receipts:/receipts:ro" \
            -v "$root/capture:/capture:ro" -v "$target:/overlap-more-out" -e TRITON_CACHE_DIR=/overlap-more-out/cache \
            -e PYTHONUNBUFFERED=1 -w /repo/experiments/2026-11-23-replay --entrypoint python3 \
            "${EDMIR_IMAGE:-edmir/vllm:0.20.1-locked}" -m torch.distributed.run --standalone --nproc-per-node=8 \
            "/repo/$entry/extend.py" measure --unit "$unit" --process "$id" --out "/overlap-more-out/out/$file" >"$log" 2>&1 </dev/null
        name=
    fi
    python3 "$src/extend.py" report --unit "$unit" --out "$target/out" --gate "$root/receipts/gate.json" --process "$id"
    python3 "$src/extend.py" report --unit "$unit" --out "$target/out" --gate "$root/receipts/gate.json"
done < <(tail -n +2 "$src/queue.csv")
