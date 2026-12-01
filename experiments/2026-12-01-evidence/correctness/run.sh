#!/usr/bin/env bash
# Run on the host. Pass unit names to select only those entries in the frozen queue.
set -euo pipefail
root=${EDMIR_RUN_ROOT:-/srv/edmir-run}
results=${EDMIR_CORRECTNESS_RESULTS:-$root/evidence/correctness}
replay=/repo/experiments/2026-11-23-replay
probe=/repo/experiments/2026-11-26-peer-read-probe
check=/repo/experiments/2026-12-01-evidence/correctness
queue="$root/code/${check#/repo/}/queue.json"
mkdir -p "$results"
mapfile -t cases < <(python3 -c 'import json,sys;print("\n".join(c["unit"] for c in json.load(open(sys.argv[1]))["cases"]))' "$queue")
(( ${#cases[@]} == 6 ))
if (($#)); then
    for unit in "$@"; do
        [[ " ${cases[*]} " == *" $unit "* ]] || { echo "Unknown unit $unit" >&2; exit 2; }
    done
    cases=("$@")
fi

check_receipt() {
    python3 - "$results/$1.json" "$1" "$root" <<'PY'
import hashlib, json, sys
from pathlib import Path
path, unit, root = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
if not path.exists():
    sys.exit(1)
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
check_dir = root / "code/experiments/2026-12-01-evidence/correctness"
sys.path.insert(0, str(check_dir))
import snapshot_check as check
try:
    data = json.loads(path.read_text())
    design = json.loads(check.QUEUE.read_text())
    case = next(c for c in design["cases"] if c["unit"] == unit)
    run = root / "work/run/RUN.json"
    if (data["schema"], data["unit"], data["status"]) != (check.SCHEMA, unit, "pass"):
        raise ValueError("schema/unit/status mismatch")
    if not check.receipt_passes(data["ranks"], case, design):
        raise ValueError("rank, arm or phase checks incomplete")
    if (data["gate_sha256"], data["run_sha256"], data["input_sha256"]) != (
            sha(root / "receipts/gate.json"), sha(run), json.loads(run.read_text())["inputs"][unit + ":real"]):
        raise ValueError("input or node gate changed")
    for name, digest in data["implementation_sha256"].items():
        found = [p / name for p in (check.HERE, check.PROBE, check.REPLAY) if (p / name).is_file()]
        if len(found) != 1 or sha(found[0]) != digest:
            raise ValueError(f"source changed: {name}")
except (KeyError, ValueError, OSError) as exc:
    print(f"Invalid or stale {path}: {exc}", file=sys.stderr)
    sys.exit(1)
PY
}

for unit in "${cases[@]}"; do
    if [[ -e "$results/$unit.json" ]]; then
        if check_receipt "$unit"; then
            echo "$unit verified on this node, skipping"
            continue
        fi
        echo "Prior result retained; use a separate EDMIR_CORRECTNESS_RESULTS for a retry" >&2
        exit 1
    fi
    model=${unit%%_*}
    snapshots="capture/$model/workers/snapshots"
    for rank in {0..7}; do
        for extension in json pt; do
            test -s "$root/$snapshots/$unit/rank-$rank.$extension" || { echo "Missing $unit rank-$rank.$extension" >&2; exit 1; }
        done
    done
    log=$(mktemp "$results/$unit.XXXXXXXX.log")
    echo "Starting $unit: $log"
    docker run --rm --pull never --network none --gpus all --ipc=host \
        --hostname edmir --add-host edmir:127.0.0.1 \
        -v "$root/code:/repo:ro" -v "$root/work:/work:ro" -v "$root/receipts:/receipts:ro" \
        -v "$root/capture:/capture:ro" -v "$results:/results" \
        -e TRITON_CACHE_DIR=/results/.triton-cache -e OMP_NUM_THREADS=1 -e PYTHONUNBUFFERED=1 \
        -e "PYTHONPATH=$replay:$probe" -w "$replay" --entrypoint python3 edmir/vllm:0.20.1-locked \
        -m torch.distributed.run --standalone --nproc-per-node=8 "$check/snapshot_check.py" \
        --gate /receipts/gate.json --run /work/run --snapshots "/$snapshots" --unit "$unit" \
        --out "/results/$unit.json" >"$log" 2>&1
    check_receipt "$unit"
    echo "Passed $unit"
done
