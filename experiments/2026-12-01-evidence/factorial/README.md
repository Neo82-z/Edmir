# Snapshot configuration and input locality

This block contains the six frozen snapshot cells of module 3, 36 independent eight-rank processes. It also freezes the 20 grid predictions from the paper's archived cost coefficients. Grid measurements have their own runner and tuning gate.

In each snapshot measure all height {16,64} × width {256,512} × split-K {1,8} combinations at eight warps, plus the published small configuration (16 × 256, split-K 8, four warps). For each configuration the original projection and reduction kernels run with a peer or a local address table. The extra pull arm uses the archived local per-expert GEMMs. The four-warp versus eight-warp fork changes only the projection's Triton launch parameter during graph capture. Capture fallback is disallowed. Each mode is first checked against the independent FP32 reference. Timing follows each successful per-rank admission.

Two scopes are kept distinct. Full-path wall time includes the original placement protocol: prepare/index-select and All-to-All for the locally staged direct kernel or publish/release for the remote one. For the matched address-source comparison, materialize the inputs once and synchronize, then time only the already-captured projection/merge graph. Both arms use the same outer rank barrier and device synchronization, outside the graph. The resident comparison saves wall and CUDA event times. It holds the captured hardware, workload, tiling and dispatch constant, but still includes differences in row placement and address locality. The pull arm's full path includes its copy and local library GEMMs. Do not use staged full-path minus direct full-path to infer a remote-read penalty.

Ratios and completeness follow the existing three-pair, 3% rules. The mechanism comparison uses paired remote/local consumer-only device times together with the absolute per-rank samples across widths and numbers of column tiles. A single comparison does not distinguish the hypotheses. The paper's two competing explanations and twenty grid predictions are frozen in predictions.json. Large-configuration predictions transfer a fit from prefills to the grid; original and overlapping training geometries must be identified when reporting validation.

With the locked image, the old replay/probe directories, module 1's frozen submission sources, hardware gate, registered RUN.json and six complete snapshots present:

```bash
export EDMIR_STOP_EPOCH=...  # UTC Unix work cutoff, retaining node export/release margin
bash /srv/edmir-run/code/experiments/2026-12-01-evidence/factorial/run.sh --resume
```

The six processes of QWEN35_PREFILL run first, then the other two prefills and the three decodes. Optional filters are `--unit QWEN35_PREFILL` and `--process F0001`. Each process receipt is written atomically. Validation runs before skipping it on resume. Export `/srv/edmir-run/results/factorial/{out,logs}`, and regenerate `out/summary.json` using `python3 report.py out`.

CPU preparation uses `cpu_preflight.py grid` and `cpu_preflight.py snapshot` in separate Python processes with PyTorch and NumPy. Eight threads use the archived simulator with small synthetic fixtures, which checks each module 1 arm/mode, all 19 factorial arms, and the 18 standalone prepositioned projections, including exact copies where applicable. The local CPU model executes FP32 arithmetic on the actual address and routing tables. It cannot validate CUDA compilation or measure device performance.
