# Run records of the two studies

The paper describes the two studies without repository identifiers. This file holds them: the
commits that fixed each design before its measurement, the preparation steps on each node, the
deviations, and the names of the arms in the output files.

## What was fixed before each measurement

| What | Commit | Date | Where |
|---|---|---|---|
| First study: design `path-replay-2026-11-24.v3`, queue of 234 processes, decision rule, scores, pre-boot prediction | `a405c34` | 2026-11-22 | `experiments/2026-11-23-replay/` |
| Second study: expectation file generated from two screening processes per unit | `5968229` | 2026-11-27 | `experiments/2026-11-27-confirm/` |
| Second study: queue file rewritten with plain line endings, same rows | `f46b5ff` | 2026-11-27 | `experiments/2026-11-27-confirm/` |

The first commit predates the booking of node A. The second and third predate the first timed
process of the second study's queue.

## First study (node A)

- The run produced 1170 timing rows with every arm admitted. No process was rerun, no consumer
  launch fell back from graph replay, and the bridge comparison registered for a failed staged arm
  was not needed.
- The direct and staged arms of a process always share a launch mode. Rows whose graph capture
  failed would have been excluded by a rule fixed in advance; none occurred.
- Hardware gate. The gate rejects a node whose GPUs run below a clock threshold under load. On
  node A every GPU draws its full 400 W in the dense-GEMM load test and runs at 1215-1245 MHz,
  below the 1275 MHz threshold. The only reported cause is the software power cap, and 400 W is
  both the default and the maximum limit. A rule that accepts this case was added and recorded
  with the gate's output.
- Code fixes before any timing. The device smoke test exposed four defects: a missing container
  hostname for the launcher, a redundant selection of the symmetric-memory backend, a type cast in
  the source check of the snapshot admission, and an admission that a replay writing nothing could
  have passed. The last one was closed by filling the output buffer with NaN before every check.
- Raw outputs and the script that recomputes the analysis: `experiments/2026-11-26-run/`.

## Second study (node B)

- Sequence. The hardware gate, the smoke test, the tuning of the native kernels and of the tuned
  staged path, and the registered microbenchmark were rerun on node B. Exploratory runs then
  compared arm variants. Two screening processes per unit followed, with the final arm lists; the
  grid screening used input seeds different from those of the timed queue. The expectation file
  was generated from them by script and committed (`5968229`) before the queue started.
- The published outputs carry an `exploratory` schema label, because the study lies outside the
  registered design of the first.
- Deviation 1. The first start of the queue stopped in argument parsing because the queue file had
  the wrong line endings. No process ran and nothing was timed. The file was rewritten with the
  same rows (`f46b5ff`), and the expectation file was not touched.
- Deviation 2. A single-connection upload test overlapped five processes of the first pair on the
  prefill snapshots. Before their values were read they were set aside, and those five were rerun
  after the queue. The decisions use the reruns; the set-aside outputs are published with the
  others.
- Deviation 3. During the queue a script on another machine logged in every 30 seconds to check
  for files, and a person logged in about every ten minutes.
- Not run. Two further batches were sealed and not executed for lack of machine time: the same
  snapshot expectations on two other layers per model (`arms-layers.json`), and a three-pair
  comparison of load widths (`arms-ablation.json`).
- Outputs and the check that binds them to the queue: `experiments/2026-11-27-confirm/`
  (`verify.py`).

## Names of the arms in the output files

| Name | Arm in the paper |
|---|---|
| `SLT` | Tuned staged path |
| `PULLW_SLT` | Row pull, then the tuned merged GEMM |
| `PULLR_SLT` | Block pull, then the tuned merged GEMM |
| `D_MRG16_Q8_G2_K64_W` | One-launch consumer on the grids: 16 x 256 tile, q = 8, K block 64 |
| `D_Q1_G2`, `D_Q4_G2` | Per-source consumer, q = 1 and q = 4 |
| `BNEW_Q1_G2`, `BNEW_Q4_G2` | The same consumer on rows staged by an All-to-All |
| `NATIVE` | Native path |
| `PULL_BLAS_R` | Pull in expert order, one library GEMM per expert |
| `BNEW_BLAS_R` | Pack, All-to-All, reorder, the same GEMMs |
| `D_GATHER16_Q8_G2_K64_W_R` | One-launch consumer on the snapshots, small tiles: 16 x 256, q = 8 |
| `D_GATHER64_Q1_G4_K64_W_R` | One-launch consumer on the snapshots, large tiles: 64 x 512, q = 1 |
| `D_Q1_G2_R`, `D_Q4_G2_R` | Per-source consumer on the snapshots; reference of the numerical check |
