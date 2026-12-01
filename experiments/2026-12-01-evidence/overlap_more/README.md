# Exploratory replications of the GLM two-microbatch overlap experiment

Qwen prefill and DeepSeek-V2-Lite prefill were added together after inspecting the GLM experiment. Their fixed order is Qwen followed by DeepSeek. Each uses its own original v3 input from the earlier first-projection study, with the exact rank-receipt-set identity and expected routed rows recorded in units.json. All eight destination ranks receive valid rows on both selected captures.

This adapter binds the existing overlap program's workload, receipt labels and input validation to each named snapshot. The core functions for buffers, projection, two CUDA stream schedules, profile, timer and source replacement come directly from the frozen implementation at commit 532f6711e054c33accd21561b60fb9f3e740e633. Each process retains two physical microbatches with identical routing and weights, one captured BF16 payload and one separate negated payload, per-rank copy/FP32 admission before timing and after a physical source swap, 20 warmups, 100 timed replays and one independent sampled CUDA kernel trace for each schedule. The adapter additionally verifies observed row counts, projection width and local expert index bounds. The GLM directory and its protocol retain their original contents.

The six processes per snapshot are three order-balanced pairs. Both follow-ups are exploratory diagnostics outside the registered 390 processes. A partial unit contributes its completed orientations and complete pairs only.

With the existing locked environment and node-owner cutoff, run both in order with

```sh
bash /srv/edmir-run/code/experiments/2026-12-01-evidence/overlap_more/run.sh --resume
```

Use `--unit QWEN35_PREFILL` or `--unit DSV2L_PREFILL` for one unit and optionally `--pair 1` for a single pair. Each unit writes independent raw receipts, logs and paired summaries under `/srv/edmir-run/results/overlap-more/<unit>/`. The original sources and follow-up sources are both hashed into each receipt. Local CPU verification uses `python3 cpu_preflight.py`; the shared engine’s eight-rank numerical emulation and each follow-up snapshot’s actual input checks also have controller-side receipts.
