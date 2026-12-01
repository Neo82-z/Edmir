#!/usr/bin/env bash
set -euo pipefail
if [[ ${LOCAL_RANK:?} != 0 ]]; then
    exec python3 "$@"
fi
exec "$EDMIR_NCU_BIN" --nvtx --nvtx-include 'edmir_ncu/' --kernel-name 'regex:.*copy_rows.*' \
    --launch-count 1 --metrics sm__cycles_elapsed.avg --csv --log-file /results/ncu.csv python3 "$@"
