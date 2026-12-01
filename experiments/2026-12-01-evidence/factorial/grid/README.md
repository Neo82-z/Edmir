# Grid prediction test

Twenty exact (M,K,N) cells, K=2048, eight ranks, five original computation paths with graph mode as in the published protocol. Each orientation first checks all five against an independent FP32 result; the three paths that write an input buffer also require bitwise equality. The fitted and frozen predictions in ../predictions.json predate these measurements. The largest tile uses the original eight warps, and the smallest uses the original four. Do not combine this grid's held-out predictions with the new locality evidence.

Nine cells use the original full node B choices after checking the historical shape, bridge and file hashes. The eleven new geometries undergo separate, per-rank tuning before the first orientation. All admissible heuristics, event medians, numerical errors, exact (M,K,N), gate, GPU and bridge identities are recorded in choices/. The archived tuner uses its separate "tune-only" input. Each formal process checks that its chosen algorithm is the fastest screened exact-shape candidate for that rank and the same node and bridge. Tuning time is outside the comparative timing.

With the locked image, registered bridge + complete slt.json, qualified gate and module 1 and factorial code on the node:

```bash
export EDMIR_STOP_EPOCH=...  # UTC Unix work cutoff
bash /srv/edmir-run/code/experiments/2026-12-01-evidence/factorial/grid/run_grid.sh --resume
```

New widths N=1536,2048 are first. Each unit finishes three independent order-balanced pairs consecutively. An explicit `--unit N1536_M0008` runs one entire cell. Export `/srv/edmir-run/results/prediction-grid/{out,choices,logs}`. `python3 report_grid.py out` regenerates all scored and unscored predictions, marks overlapping training geometry and incomplete cells, and preserves unconfirmed predictions. The full five-arm rank-by-iteration measurements are retained in every process receipt.
