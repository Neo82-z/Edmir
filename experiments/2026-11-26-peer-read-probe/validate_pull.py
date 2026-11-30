#!/usr/bin/env python3
"""Functional check of the archived FP16 grid pulls and BF16 snapshot pull.

On a prepared eight-A100 node, run node/validate_pull.sh. No performance samples
are collected. The original drivers own the paths, mappings, launch parameters,
barriers and CUDA graphs. Their timing callback is replaced for this process
only, after their normal initialization, admission and graph preparation.
"""
import argparse
from contextlib import ExitStack
from importlib.metadata import version
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPLAY = HERE.parent / "2026-11-23-replay"
sys.path.insert(0, str(REPLAY))

GRID_ARMS = ("PULLW_SLT", "PULLR_SLT")
SNAPSHOT_ARM = "PULL_BLAS_R"
SCHEMA = "edmir.pull-replay-validation.v1"
FROZEN_CHOICES = HERE / "validate_pull_slt.json"


class OmitLastRow:
    """While preparing the fault graph, leave the last destination row untouched."""

    def __init__(self, row_kernel, block_kernel):
        self.row_kernel = row_kernel
        self.block_kernel = block_kernel
        self.destination = None

    def _ends_at_target(self, out):
        target = self.destination
        return (target is not None and out.numel() > 0 and
                out.data_ptr() + out.numel() * out.element_size() ==
                target.data_ptr() + target.numel() * target.element_size())

    def row(self, base, offsets, out, unit=1):
        if self._ends_at_target(out):
            offsets, out = offsets[:-1], out[:-1]
        if len(out):
            self.row_kernel(base, offsets, out, unit)

    def block(self, source, out, ctas=432):
        # The formal block graph launches one kernel per source in rotated order.
        # Only the source whose view ends at the last logical row is shortened.
        if self._ends_at_target(out):
            source, out = source[:-1], out[:-1]
        if len(out):
            self.block_kernel(source, out, ctas)


def check_observation(actual_rows, expected_rows, actual_output, expected_fp32, omitted_row=None):
    import torch
    from snapshots import correctness

    if (actual_rows.shape != expected_rows.shape or actual_rows.dtype != expected_rows.dtype
            or actual_rows.dtype not in (torch.float16, torch.bfloat16)
            or actual_rows.ndim != 2 or min(actual_rows.shape) == 0
            or actual_output.shape != expected_fp32.shape or actual_output.ndim != 2
            or len(actual_output) != len(actual_rows) or expected_fp32.dtype != torch.float32):
        raise ValueError("copy or projection shape/dtype differs from the validation contract")
    mismatch = actual_rows.view(torch.int16) != expected_rows.view(torch.int16)
    bad = mismatch.any(dim=1).nonzero().flatten()
    first = int(bad[0]) if len(bad) else None
    elements = int(mismatch.sum())
    error, nonfinite = correctness(actual_output, expected_fp32, dtype=actual_rows.dtype)
    gemm_ok = nonfinite == 0 and error is not None and error <= 0.02
    passed = len(bad) == 0 and gemm_ok
    if omitted_row is not None:
        if omitted_row != len(actual_rows) - 1:
            raise ValueError("the negative control omits the last valid row")
        kept_error, kept_nonfinite = correctness(actual_output[:-1], expected_fp32[:-1], dtype=actual_rows.dtype)
        passed = (len(bad) == 1 and first == omitted_row and elements == actual_rows.shape[1]
                  and bool(actual_rows[omitted_row].isnan().all())
                  and bool(actual_output[omitted_row].isnan().all())
                  and kept_nonfinite == 0 and kept_error is not None and kept_error <= 0.02 and not gemm_ok)
    return dict(passed=passed, omitted_row=omitted_row, bad_rows=len(bad), first_bad_row=first,
                mismatched_elements=elements, gemm_ok=gemm_ok, scaled_max_err=error, nonfinite=nonfinite)


def validate_arm(paths, arm, group, rank_ids, fault):
    import torch
    from balanced import ConsumerGraphs
    from pull_oracle import PullOracle
    from replay import spread

    normal = paths.graphs
    if normal.launch_mode(arm) != "graph":
        raise RuntimeError(f"{arm}: production graph unavailable")
    oracle = PullOracle(paths, arm, paths.rank, rank_ids=rank_ids)
    if not all(spread(bool(len(oracle.destination)), group)):
        raise ValueError(f"{arm}: every participating rank needs a live row for its omission control")
    faulty = ConsumerGraphs(torch, lambda error: spread(error, group))
    checks = {}
    try:
        paths.graphs = faulty
        fault.destination = oracle.destination
        paths.prepare_graphs([arm])
        if faulty.launch_mode(arm) != "graph":
            raise RuntimeError(f"{arm}: fault graph capture failed: {faulty.errors}")
        fault.destination = None
        phases = [("fresh", 1), ("omit_one", 2), ("restored", 3)]
        if arm == SNAPSHOT_ARM:
            phases.append(("captured", None))
        for name, epoch in phases:
            paths.graphs = faulty if name == "omit_one" else normal
            source, expected_rows, expected_fp32 = oracle.input_and_reference(epoch)
            oracle.source.copy_(source)
            oracle.destination.fill_(float("nan"))
            oracle.output.fill_(float("nan"))
            result = paths.run(arm)
            torch.cuda.synchronize()
            omitted = len(expected_rows) - 1 if name == "omit_one" else None
            checks[name] = check_observation(oracle.destination, expected_rows, result, expected_fp32, omitted)
            checks[name]["source_epoch"] = epoch
    finally:
        paths.graphs = normal
        fault.destination = None
    return dict(launch_mode="graph", valid_rows=len(oracle.destination),
                columns=oracle.destination.shape[1], checks=checks)


def receipt_passes(rank_reports, arms, snapshot):
    from snapshots import WORLD

    phases = {"fresh", "omit_one", "restored"}
    if snapshot:
        phases.add("captured")
    if len(rank_reports) != WORLD or {r["rank"] for r in rank_reports} != set(range(WORLD)):
        return False
    for rank in rank_reports:
        if set(rank["arms"]) != set(arms):
            return False
        for result in rank["arms"].values():
            if result["launch_mode"] != "graph" or set(result["checks"]) != phases:
                return False
            if not all(check["passed"] is True for check in result["checks"].values()):
                return False
    return True


def validate(args, driver_out):
    import replay
    import snapshots
    import variant_kernels
    from make_design import ROOT, sha

    snapshot = args.unit not in replay.cells(ROOT / "design")
    if snapshot:
        import snapshot_variants as driver
        arms = (SNAPSHOT_ARM,)
        run_file = args.run / "RUN.json"
        driver_args = ["--run", str(args.run)]
        for directory in args.snapshots:
            driver_args.extend(["--snapshots", str(directory)])
        # The archived driver's admission uses this arm to qualify the snapshot.
        driver_arms = ("D_Q1_G2_R", *arms)
        inputs = {"snapshot": json.loads(run_file.read_text())["inputs"][args.unit + ":real"]}
    else:
        import consumer_variants as driver
        arms = driver_arms = GRID_ARMS
        frozen = json.loads(FROZEN_CHOICES.read_text())
        # The two default cells ship with the eight original choices. A different
        # grid cell can use node B's full tuning receipt on a compatible node.
        if args.slt != FROZEN_CHOICES and sha(args.slt) != frozen["source_sha256"]:
            raise ValueError("use the bundled choices or the archived 2026-11-27 node B work/slt.json")
        if args.slt == FROZEN_CHOICES and args.unit not in frozen["cells"]:
            raise ValueError(f"{args.unit} requires the full node B work/slt.json via --slt")
        if sha(args.library) != frozen["library_sha256"]:
            raise ValueError("cuBLASLt bridge differs from the one used with the archived choices")
        driver_args = ["--slt", str(args.slt), "--library", str(args.library), "--rep", "20261127"]
        inputs = {"seed": "20261127", "slt_sha256": sha(args.slt), "library_sha256": sha(args.library)}

    # Collect the original source token -> expert IDs, before the driver transforms
    # them into its own pointer tables. The independent snapshot oracle uses these.
    rank_ids = None
    layout = snapshots.layout

    def record_layout(ids, live, local):
        nonlocal rank_ids
        rank_ids = ids
        return layout(ids, live, local)

    fault = OmitLastRow(variant_kernels.launch_copy, variant_kernels.launch_block_copy)

    class Finished(Exception):
        """Leave the archived driver before its timer or performance writer runs."""

    def check_instead_of_timing(paths, _policy, _first_arm, group):
        # Every rank reaches this callback only after admission and graph capture.
        if snapshot and rank_ids is None:
            raise RuntimeError("original routing IDs are unavailable")
        results = {arm: validate_arm(paths, arm, group, rank_ids, fault) for arm in arms}
        ranks = replay.spread(dict(rank=paths.rank, arms=results), group)
        passed = receipt_passes(ranks, arms, snapshot)
        if paths.rank == 0:
            files = [Path(__file__), HERE / "pull_oracle.py", Path(driver.__file__),
                     Path(variant_kernels.__file__), REPLAY / "balanced.py", REPLAY / "replay.py",
                     Path(snapshots.__file__)]
            receipt = dict(schema=SCHEMA, unit=args.unit, status="pass" if passed else "fail",
                           inputs=inputs, gate_sha256=sha(args.gate), gpu_uuids=replay.inventory(),
                           runtime={name: version(name) for name in ("torch", "triton", "vllm")},
                           implementation_sha256={p.name: sha(p) for p in files}, ranks=ranks)
            replay.write_json(args.out, receipt)
        if not passed:
            raise RuntimeError(f"{args.unit}: validation failed; inspect {args.out}")
        raise Finished()

    argv = [driver.__file__, "--gate", str(args.gate), "--unit", args.unit, "--orientation", "forward",
            "--arms", ",".join(driver_arms), "--out", str(driver_out), *driver_args]
    # Patch only the validation process. Normal launches forward all arguments
    # unchanged. Fault injection applies only while capturing the second graph.
    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, "argv", argv))
        stack.enter_context(patch.object(snapshots, "layout", record_layout))
        stack.enter_context(patch.object(replay, "timed", check_instead_of_timing))
        stack.enter_context(patch.object(variant_kernels, "launch_copy", fault.row))
        stack.enter_context(patch.object(variant_kernels, "launch_block_copy", fault.block))
        try:
            driver.main()
        except Finished:
            return
    raise RuntimeError("the archived driver did not reach its prepared replay paths")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--slt", type=Path, default=FROZEN_CHOICES,
                        help="defaults to the bundled choices for the two validation grid sizes")
    parser.add_argument("--library", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--snapshots", type=Path, action="append")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from balanced import cells
    from make_design import ROOT
    from snapshots import snapshot_spec

    if args.unit in cells(ROOT / "design"):
        args.slt = args.slt.resolve()
        if not args.library:
            parser.error("a grid needs --library")
    else:
        try:
            snapshot_spec(ROOT / "design", args.unit)
        except StopIteration:
            parser.error(f"unknown grid or snapshot {args.unit}")
        if not (args.run and args.snapshots):
            parser.error("a snapshot needs --run and --snapshots")
    with TemporaryDirectory() as tmp:
        validate(args, Path(tmp) / "unused-driver-output.json")


if __name__ == "__main__":
    main()
