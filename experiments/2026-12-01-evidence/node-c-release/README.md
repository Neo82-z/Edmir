# Node C scientific records

This release contains 332 JSON files from the 1 December 2026 study on one eight-GPU A100 SXM4 80 GB node. It retains the recorded fidelity of each measurement. The submission, factorial, grid, full-sublayer, position and overlap records include the original rank/iteration samples where recorded. Additional-layer runs retain the process summaries emitted by that driver. Missing cells and directions have no synthetic entries.

Use Python 3.10 or later. The verifier checks the archive SHA-256 and every member before exposing the extracted directory. Use a destination that does not already exist.

```sh
python3 experiments/2026-12-01-evidence/node-c-release/unpack.py /tmp/edmir-node-c
```

Omit the destination to verify the archive in place. The extracted layout matches the first argument of the accompanying manuscript's `latex/scripts/extract_evidence_20261201.py`. The optional second argument of that script is the `experiments/2026-12-01-evidence` directory of this checkout.

| Records | Count | Contents |
|---|---:|---|
| Formal timing processes | 241 | 73 submission, 36 complete routed expert sublayer, 18 prefill configuration factorial, 66 prediction grid, 48 additional-layer processes |
| Position diagnostics | 6 | One repeated arm across all positions in each cell |
| Communication–computation overlap diagnostics | 18 | Six processes per prefill snapshot, including paired execution order, real CUDA kernel intervals and per-rank admission |
| Overlap summaries | 3 | One summary per model, generated from its six processes |
| NVLink receive/transmit counters | 21 | Seven arms at each of three model widths |
| Additional correctness, sublayer admission and reference records | 18 | Six snapshot correctness receipts, six smoke receipts and six reference manifests |
| GEMM tuning and phase admission | 19 | Eleven per-shape choices and eight phase-admission receipts |
| Environment and archive records | 6 | Hardware characteristics, NCCL EP compatibility gate, two upstream SM80 build checks, export verification and the relevant portion of the original on-node file index |

Three pairs of forward and reverse processes constitute a complete formal cell. Of the 390 registered processes, 241 produced admissible records across 40 complete cells and one single-direction cell. Position and overlap diagnostics are counted separately. Qwen and DSV2-Lite overlap replications were frozen together after observing GLM.

`publication-manifest.json` gives the group, public SHA-256, original SHA-256 and transformation for each file. Its two hashes distinguish the public file a reader can check directly from the original controller receipt recorded in the manuscript's source ledger. Fifty-one files, including all 36 formal complete-sublayer receipts, are byte-identical to their originals. In 267 files the only byte substitutions map device UUIDs to stable `node-c-rank-0` through `node-c-rank-7` labels. Counters keyed by device use the same labels as the timing receipts. The other 14 files retain selected scientific fields from environment, admission or provenance records. `remote-sha256.json` indexes the original checksums of the on-node records included here. In these records, cross-references such as `gate_sha256` refer to original files; the manifest supplies the corresponding public digest.

The local export separately verified 666 files, including operational logs. That count describes the original archive. This public package distributes the scientific records, source identities and provenance needed for offline reanalysis. Model weights, captured activations, operational logs and billing records are outside the package. GPU execution requires appropriate tensors; offline reduction uses only the released JSON and the registered design.

`make_release.py` reproduces this publication from the verified controller export and checks each included on-node file against the original hash index. Original code, queue and prediction design are in the parent experiment directory.
