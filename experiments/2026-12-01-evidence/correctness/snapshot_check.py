#!/usr/bin/env python3
"""Extend the archived graph and omission check to the registered BF16 snapshots."""
import argparse
from contextlib import ExitStack
from importlib.metadata import version
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1]
PROBE = EXPERIMENTS / "2026-11-26-peer-read-probe"
REPLAY = EXPERIMENTS / "2026-11-23-replay"
sys.path[:0] = [str(PROBE), str(REPLAY)]
QUEUE = HERE / "queue.json"
SCHEMA = "edmir.snapshot-correctness.v1"


def direct_reference(expert_order, source_owners):
    """Convert an oracle projection to (source, expert, token, slot) order.

    PullOracle walks the original router ids in (expert, source, token, slot)
    order. Stable grouping by source preserves expert, token and slot order.
    No production route layout, scatter index or pointer table is consulted.
    """
    return expert_order.index_select(0, source_owners.argsort(stable=True))


def inplace_checks(paths, rank_ids, design):
    import torch
    from pull_oracle import PullOracle
    from snapshots import correctness
    from validate_pull import SNAPSHOT_ARM

    # The oracle only reads the shapes of these local workspaces.
    paths.blas_setup()
    oracle = PullOracle(paths, SNAPSHOT_ARM, paths.rank, rank_ids=rank_ids)
    arms = design["inplace_arms"]
    records = {arm: dict(launch_mode=paths.graphs.launch_mode(arm),
                         valid_rows=len(oracle.owners), checks={}) for arm in arms}
    for phase, epoch in design["inplace_epochs"].items():
        source, _, expert_order = oracle.input_and_reference(epoch)
        expected = direct_reference(expert_order, oracle.owners)
        oracle.source.copy_(source)
        for arm in arms:
            if records[arm]["launch_mode"] != "graph":
                raise RuntimeError(f"{arm}: production graph unavailable")
            paths.output.fill_(float("nan"))
            for partial in paths.row_partial.values():
                partial.fill_(float("nan"))
            actual = paths.run(arm)
            torch.cuda.synchronize()
            error, nonfinite = correctness(actual, expected)
            records[arm]["checks"][phase] = dict(
                source_epoch=epoch, scaled_max_err=error, nonfinite=nonfinite,
                passed=nonfinite == 0 and error is not None and error <= design["scaled_max_error_limit"])
    return records


def receipt_passes(ranks, case, design):
    from validate_pull import SNAPSHOT_ARM, receipt_passes as pull_passes

    if len(ranks) != 8 or {r["rank"] for r in ranks} != set(range(8)):
        return False
    if case["pull"]:
        pull_ranks = [dict(rank=r["rank"], arms={SNAPSHOT_ARM: r["pull"]}) for r in ranks]
        if not pull_passes(pull_ranks, [SNAPSHOT_ARM], snapshot=True):
            return False
    for rank in ranks:
        if not case["pull"] and rank["pull"] is not None:
            return False
        if set(rank["inplace"]) != set(design["inplace_arms"]):
            return False
        for record in rank["inplace"].values():
            if record["launch_mode"] != "graph" or record["valid_rows"] <= 0:
                return False
            if set(record["checks"]) != set(design["inplace_epochs"]):
                return False
            for phase, check in record["checks"].items():
                if check["source_epoch"] != design["inplace_epochs"][phase] or check["passed"] is not True:
                    return False
    return True


def validate(args):
    import replay
    import snapshot_variants as driver
    import snapshots
    import variant_kernels
    from make_design import sha
    from validate_pull import OmitLastRow, SNAPSHOT_ARM, validate_arm

    design = json.loads(QUEUE.read_text())
    case = next(c for c in design["cases"] if c["unit"] == args.unit)
    run_file = args.run / "RUN.json"
    snapshot_digest = json.loads(run_file.read_text())["inputs"][args.unit + ":real"]
    # The archived snapshot driver uses the registered arm for its original admission.
    arms = ["D_Q1_G2_R", *design["inplace_arms"]]
    if case["pull"]:
        arms.append(SNAPSHOT_ARM)
    fault = OmitLastRow(variant_kernels.launch_copy, variant_kernels.launch_block_copy)
    layout = snapshots.layout
    rank_ids = None

    admissions = []
    spread = replay.spread

    def observe_admission(value, group):
        ranks = spread(value, group)
        if isinstance(value, dict) and ("ok" in value or set(value) == {"error"}):
            admissions.append(ranks)
        return ranks

    def record_layout(ids, live, local):
        nonlocal rank_ids
        rank_ids = ids
        return layout(ids, live, local)

    class Finished(Exception):
        pass

    def check_prepared_paths(paths, _policy, _arm, group):
        if rank_ids is None:
            raise ValueError("original per-source routing IDs are unavailable")
        if len(admissions) != len(arms):
            raise RuntimeError("incomplete archived admissions")
        for name, rank_checks in zip(arms, admissions, strict=True):
            if any(not r.get("ok") or r.get("nans") != 0 or r.get("err") is None
                   or r["err"] > design["scaled_max_error_limit"] for r in rank_checks):
                raise RuntimeError(f"{name}: archived admission failed: {rank_checks}")
        if any(paths.graphs.launch_mode(arm) != "graph" for arm in arms):
            raise ValueError("a required archived graph is unavailable")
        pull = validate_arm(paths, SNAPSHOT_ARM, group, rank_ids, fault) if case["pull"] else None
        direct = inplace_checks(paths, rank_ids, design)
        ranks = replay.spread(dict(rank=paths.rank, pull=pull, inplace=direct), group)
        passed = receipt_passes(ranks, case, design)
        if paths.rank == 0:
            files = [Path(__file__), QUEUE, PROBE / "pull_oracle.py", PROBE / "validate_pull.py",
                     Path(driver.__file__), Path(variant_kernels.__file__), REPLAY / "balanced.py",
                     REPLAY / "gate_up.py", REPLAY / "replay.py", Path(snapshots.__file__)]
            replay.write_json(args.out, dict(
                schema=SCHEMA, unit=args.unit, status="pass" if passed else "fail", ranks=ranks,
                input_sha256=snapshot_digest, run_sha256=sha(run_file), gate_sha256=sha(args.gate),
                runtime={name: version(name) for name in ("torch", "triton", "vllm")},
                admission=dict(zip(arms, admissions, strict=True)), gpu_uuids=replay.inventory(),
                implementation_sha256={p.name: sha(p) for p in files}))
        if not passed:
            raise RuntimeError(f"{args.unit}: correctness failure; inspect {args.out}")
        raise Finished()

    argv = [str(driver.__file__), "--unit", args.unit, "--arms", ",".join(arms), "--orientation", "forward",
            "--gate", str(args.gate), "--snapshots", str(args.snapshots), "--run", str(args.run),
            "--out", str(args.out.with_suffix(".not-a-check.json"))]
    with ExitStack() as stack:
        stack.enter_context(patch.object(sys, "argv", argv))
        stack.enter_context(patch.object(snapshots, "layout", record_layout))
        stack.enter_context(patch.object(replay, "timed", check_prepared_paths))
        stack.enter_context(patch.object(replay, "spread", observe_admission))
        stack.enter_context(patch.object(variant_kernels, "launch_copy", fault.row))
        try:
            driver.main()
        except Finished:
            return
    raise RuntimeError("the archived driver did not reach its admitted replay paths")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", required=True, type=Path)
    parser.add_argument("--unit", required=True, choices=[c["unit"] for c in json.loads(QUEUE.read_text())["cases"]])
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--snapshots", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    validate(parser.parse_args())


if __name__ == "__main__":
    main()
