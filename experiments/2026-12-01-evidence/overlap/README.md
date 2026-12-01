# Two independent microbatches on GLM prefill

This diagnostic was designed after the preceding measurements. Its unit is one pair of complete routed first projections on eight A100 GPUs. Both microbatches use the original GLM prefill snapshot's routes, weights, per-expert row boundaries and local GEMM shapes. The first uses the captured BF16 activations. The second uses their negation in a distinct eight-rank symmetric allocation. Each has a distinct local GEMM-input and output buffer. These are two separate payloads under one route pattern.

Both schedules replay the same four captured CUDA graphs. Two graphs execute the original wide peer row-copy kernel; two run the original BF16 per-expert torch.mm operations in the same order on the same weights. The serial schedule places all four graphs in one worker stream. The pipeline uses one copy stream and one compute stream, with each GEMM waiting for its own input-copy event. The second copy may execute while the first microbatch computes. The controller joins both streams before releasing either source. All mandatory source-publish and release barriers for both allocations, submission of both copies and both GEMM groups, and terminal completion are inside wall time. The initial distributed rank barrier, previous-work drain, established peer mappings, routing-table construction, graph capture and input preparation precede timing. Outputs remain in common expert-major order.

Each schedule must pass eight-rank admission. Poison both intermediate input and output buffers, compare copies bitwise to the independently constructed routed rows, canonicalize each projection output, and compare to direct FP32. After formal timing and trace sampling, swap both physical source payloads, poison both buffers again, and repeat both checks. The same captured graphs must now produce the other batch's results.

Each independent eight-rank process records 20 warmups and 100 measured iterations per schedule. Six diagnostic processes provide three forward/reverse pairs. Complete pairs use the geometric mean of serial wall / pipeline wall across the two orientations. Each process time is the median of the 100 iteration-wise maxima across eight ranks. Every rank's raw wall time and the CUDA-event bounds of both copies and both GEMM groups are saved. Event-window intersection can include idle time. Independently run one untimed Kineto sample per rank and schedule and report the union of second-copy kernel time concurrently covered by actual GEMM kernels. Retain trace availability, unmatched kernel names and null overlap when CUDA tracing or kernel identification fails. The trace collector does not enter the formal timing loops.

These runs follow the installed first-projection implementation. They assess finite two-microbatch communication/computation overlap, with two separately captured component graphs per batch. Earlier in-process single-graph path timings retain their original protocol. This is a post-observation diagnostic outside the registered 390 processes.

CPU preflight comprises `python3 cpu_preflight.py` for the real stream-submission dependency graph and trace parser, and `python3 cpu_numeric.py` under the locked Torch environment for eight-rank synthetic numerical emulation and cross-batch negative controls. No timing from the CPU fixtures enters a result. The local CPU asset record additionally binds the original eight GLM prefill tensors and captured route to the source digest in protocol.py.

On the exclusively scheduled node, set EDMIR_STOP_EPOCH to the owner's authorized Unix work cutoff and run

```sh
bash /srv/edmir-run/code/experiments/2026-12-01-evidence/overlap/run.sh --resume --pair 1
```

For all three pairs omit `--pair 1`. Completed process receipts undergo source, gate, correctness and timing validation before resume skips them. Export `/srv/edmir-run/results/overlap/{out,logs}`. The partial summary retains each completed orientation separately.
