#!/usr/bin/env bash
# Host entry point: capability, level1 [unit ...], or ncu-smoke.
set -euo pipefail
mode=${1:?expected capability, level1, or ncu-smoke}
shift
root=${EDMIR_RUN_ROOT:-/srv/edmir-run}
out=${EDMIR_COUNTER_RESULTS:-$root/evidence/counters}
ctr=/repo/experiments/2026-12-01-evidence/counters
cfg="$root/code/${ctr#/repo/}/queue.json"
mkdir -p "$out"
attempt=$(mktemp -d "$out/$mode-XXXXXXXX")
echo "$attempt"
image=edmir/vllm:0.20.1-locked
docker_args=(--rm --pull never --network none --gpus all --ipc=host --hostname edmir --add-host edmir:127.0.0.1
  -v "$root/code:/repo:ro" -v "$root/work:/work:ro" -v "$root/receipts:/receipts:ro"
  -v "$attempt:/results" -e TRITON_CACHE_DIR=/results/.triton-cache -e OMP_NUM_THREADS=1 -e PYTHONUNBUFFERED=1)

# Save the native driver's plain text even when its Python interface or some
# endpoints reject field queries. Never enable, reset, or reconfigure a counter.
if [[ $mode == capability ]]; then
    { nvidia-smi nvlink -s; nvidia-smi nvlink --getthroughput d; } >"$attempt/host-nvlink.log" 2>&1 || true
    {
        command -v ncu || true
        for ncu in /opt/nvidia/nsight-compute/*/ncu /usr/local/cuda*/bin/ncu /usr/local/cuda*/nsight-compute*/ncu; do
            if [[ -x $ncu ]]; then echo "$ncu"; "$ncu" --version; fi
        done
    } >"$attempt/host-ncu.log" 2>&1
    docker run "${docker_args[@]}" --entrypoint python3 "$image" "$ctr/nvlink.py" --out /results/capability.json
    exit
fi

if [[ $mode == level1 ]]; then
    mapfile -t units < <(python3 -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["units"]))' "$cfg")
    (( ${#units[@]} == 3 ))
    if (($#)); then
        for unit in "$@"; do
            [[ " ${units[*]} " == *" $unit "* ]] || { echo "Unknown unit: $unit" >&2; exit 2; }
        done
        units=("$@")
    fi
    docker run "${docker_args[@]}" --entrypoint python3 "$image" "$ctr/nvlink.py" --out /results/capability.json
    if ! python3 -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["status"]=="readable" else 1)' "$attempt/capability.json"; then
        echo "NVLink field unavailable. Raw driver response is preserved; no payload measured."
        exit 0
    fi
    for unit in "${units[@]}"; do
        docker run "${docker_args[@]}" --entrypoint python3 "$image" -m torch.distributed.run \
            --standalone --nproc-per-node=8 "$ctr/measure.py" --gate /receipts/gate.json --unit "$unit" \
            --slt /work/slt.json --library /work/libedmir_replay.so --output /results >"$attempt/$unit.log" 2>&1
        echo "Finished $unit"
    done
    exit
fi

[[ $mode == ncu-smoke ]] || exit 2
binary=${EDMIR_NCU_BIN:-$(command -v ncu || true)}
if [[ -z $binary ]]; then
    for candidate in /opt/nvidia/nsight-compute/*/ncu /usr/local/cuda*/bin/ncu /usr/local/cuda*/nsight-compute*/ncu; do
        if [[ -x $candidate ]]; then binary=$candidate; break; fi
    done
fi
if [[ -z $binary || ! -x $binary ]]; then
    echo "Host ncu is absent. The locked image also lacks ncu." >"$attempt/ncu-unavailable.txt"
    exit 0
fi
binary=$(readlink -f "$binary")
install=$(dirname "$binary")
while [[ $install != / && ! -d $install/target ]]; do install=$(dirname "$install"); done
if [[ $install == / ]]; then
    echo "Could not locate ncu installation for $binary" >"$attempt/ncu-unavailable.txt"
    exit 0
fi
"$binary" --version >"$attempt/ncu-version.log" 2>&1
docker_args+=(-v "$install:$install:ro" -e "EDMIR_NCU_BIN=$binary")
if docker run "${docker_args[@]}" --entrypoint timeout "$image" --kill-after=10 150s python3 -m torch.distributed.run \
        --standalone --nproc-per-node=8 --no-python bash "$ctr/ncu_rank.sh" "$ctr/measure.py" \
        --unit GLM_M0001 --ncu-smoke --gate /receipts/gate.json --slt /work/slt.json \
        --library /work/libedmir_replay.so --output /results >"$attempt/ncu-run.log" 2>&1 &&
        python3 - "$attempt/ncu.csv" <<'PY'
import csv, pathlib, sys
path = pathlib.Path(sys.argv[1])
with path.open() as stream:
    for row in csv.reader(stream):
        if "sm__cycles_elapsed.avg" in row and any("copy_rows" in cell for cell in row):
            try:
                if float(row[-1].replace(",", "")) > 0:
                    sys.exit(0)
            except ValueError:
                pass
sys.exit(1)
PY
then
    echo "One eager rank-zero copy kernel produced a positive cycle count." >"$attempt/ncu-smoke-pass.txt"
else
    echo "No confirmed rank-zero copy-kernel metric. Inspect ncu-run.log and ncu.csv." >"$attempt/ncu-unavailable.txt"
fi
