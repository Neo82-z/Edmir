# Repeated-arm position diagnostic

This exploratory timing diagnostic was designed after examining the earlier measurements. It tests whether repeated timing blocks of the same implementation give different values at different ordinal positions in a process. It supplies six additional eight-rank process receipts. These runs do not add forward/reverse pairs or change the earlier statistical decisions.

The queue uses each M1 unit's original first forward process, official input seed or real snapshot, original pre-timing graph capture, complete ordered admission sequence, and independent copy and FP32 verification on every rank. Only the timed sequence is replaced. The three prefill units repeat PULL_BLAS_R in its original graph mode at all four snapshot slots, and the three M=8 units repeat ordinary SLT at all seven grid slots. Each slot calls the original replay.timed with 20 warmups and 100 measured iterations. Each receipt gives the original slot identity, the actual repeated arm/mode, the one-based position, and raw per-rank wall, enqueue and CUDA event milliseconds. All timings are local to that process on the registered node. Effects of preceding different paths, and across-process or directional variability, require distinct evidence.

Run cpu_preflight.py with Python 3.10+ and bash -n run.sh before deployment. SOURCE_SHA256 pins the old paths, full submission sources, diagnostic implementation and queue. Use the original locked image, work/slt.json and bridge, registered work/run/RUN.json, captured inputs, hardware receipt and existing node-owner deadline. Under the exclusive outer GPU scheduler run

```sh
EDMIR_STOP_EPOCH=1796119500 bash /srv/edmir-run/code/experiments/2026-12-01-evidence/positions/run.sh --resume
```

An optional --process P0001 selects one unit. The node validates existing receipts before skipping them, records each attempted process in its own log, and writes each successful receipt atomically under /srv/edmir-run/results/positions/out. Export out/, logs/ and the frozen source manifest. The summary presents position times and descriptive end/start and max/min ratios for each complete unit. The cpu_preflight data are synthetic fixtures for the diagnostic bookkeeping and are discarded.
