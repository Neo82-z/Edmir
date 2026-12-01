#!/usr/bin/env python3
"""Collect full-path NVLink payloads on only admitted archived FP16 grid arms."""
import argparse
import json
from pathlib import Path
import sys
from time import sleep
from unittest.mock import patch

from nvlink import delta, read_counters

HERE = Path(__file__).resolve().parent
PROBE = HERE.parents[1] / "2026-11-26-peer-read-probe"
REPLAY = HERE.parents[1] / "2026-11-23-replay"
sys.path[:0] = [str(PROBE), str(REPLAY)]
DESIGN = HERE / "queue.json"


def measure(args):
    import torch
    import torch.distributed as dist
    import replay
    import consumer_variants as driver
    from make_design import sha

    policy = json.loads(DESIGN.read_text())
    plan = policy["ncu_smoke"] if args.ncu_smoke else None
    arms = [plan["arm"]] if plan else policy["arms"]
    units = [plan["unit"]] if plan else policy["units"]
    if args.unit not in units:
        raise ValueError(f"{args.unit} outside the frozen set")
    suffix = ".ncu" if plan else ""
    basename = args.unit + suffix

    class Finished(Exception):
        pass

    def replace_timer(paths, _policy, first, group):
        if first != arms[0]:
            raise RuntimeError("first requested arm was not admitted")
        if len(admissions) != len(arms):
            raise RuntimeError("incomplete original admissions")
        for name, ranks in zip(arms, admissions, strict=True):
            if any("result" not in r or r["result"][0] is None or r["result"][0] > .02 or
                   r["result"][1] != 0 or not r["result"][2] for r in ranks):
                raise RuntimeError(f"{name}: admission failed: {ranks}")
            if name != "SLT" and paths.graphs.launch_mode(name) != "graph":
                raise RuntimeError(f"{name}: expected production graph")

        if plan:
            # Admit and warm the original implementation, then bypass the graph
            # only inside this one profiling process on every rank.
            with patch.object(paths.graphs, "run", side_effect=lambda arm, fn: fn()):
                for _ in range(2):
                    paths.run(first)
                    torch.cuda.synchronize()
                dist.barrier(group=group)
                if paths.rank == 0:
                    torch.cuda.nvtx.range_push("edmir_ncu")
                paths.run(first)
                torch.cuda.synchronize()
                if paths.rank == 0:
                    torch.cuda.nvtx.range_pop()
            raise Finished()

        info = dict(schema="edmir.nvlink-payload.v1", unit=args.unit, shape=[paths.m, paths.k, paths.n],
                    hardware_sha256=sha(args.gate), gpu_uuids=replay.inventory(), seed=policy["seed"],
                    inputs_sha256={p.name: sha(p) for p in [DESIGN, Path(__file__), HERE / "nvlink.py",
                        Path(driver.__file__), PROBE / "variant_kernels.py", REPLAY / "balanced.py",
                        REPLAY / "replay.py", args.slt, args.library]},
                    warmup=policy["warmup"], iterations=policy["iterations"])
        def sample():
            # Every rank finishes its GPU work. While rank zero reads all GPUs,
            # other ranks wait only on CPU/Gloo, leaving the links idle.
            torch.cuda.synchronize()
            dist.barrier(group=group)
            record, error = None, None
            if paths.rank == 0:
                try:
                    record = read_counters()
                    if set(record["gpus"]) != set(info["gpu_uuids"]):
                        raise ValueError("NVML UUID inventory differs from the replay")
                except Exception as exc:
                    error = repr(exc)
            errors = spread(error, group)
            if any(errors):
                raise RuntimeError(f"counter read failed: {errors}")
            return record

        for name, admission in zip(arms, admissions, strict=True):
            for _ in range(policy["warmup"]):
                paths.run(name)
                torch.cuda.synchronize()
            idle = sample()
            sleep(.05)
            before = sample()
            for _ in range(policy["iterations"]):
                paths.run(name)
                torch.cuda.synchronize()
            after = sample()
            error = None
            if paths.rank == 0:
                path = args.output / f"{basename}-{name}.json"
                receipt = dict(**info, arm=name, admission=admission, launch_mode=paths.graphs.launch_mode(name),
                               idle=idle, before=before, after=after)
                try:
                    receipt["idle_50ms"] = delta(idle, before, 1)
                    endpoint = receipt["payload"] = delta(before, after, policy["iterations"])
                    if any(e["rx_bytes_per_iteration"] <= 0 or e["tx_bytes_per_iteration"] <= 0
                           for e in endpoint.values()):
                        raise ValueError("a GPU reported no RX or TX despite a full eight-rank exchange")
                    receipt["status"] = "measured"
                except ValueError as exc:
                    receipt.update(status="inconclusive", error=str(exc))
                    error = str(exc)
                replay.write_json(path, receipt)
            errors = spread(error, group)
            if any(errors):
                raise RuntimeError(f"inconclusive counter run: {errors}")
        raise Finished()

    spread, admissions = replay.spread, []
    def with_admission(value, group):
        ranks = spread(value, group)
        if isinstance(value, dict) and ("result" in value or set(value) == {"error"}):
            admissions.append(ranks)
        return ranks

    argv = [str(driver.__file__), "--unit", args.unit, "--gate", str(args.gate), "--slt", str(args.slt),
            "--library", str(args.library), "--rep", policy["seed"], "--arms", ",".join(arms),
            "--orientation", "forward", "--out", str(args.output / f"{basename}.unused")]
    with patch.object(sys, "argv", argv), patch.object(replay, "timed", replace_timer), patch.object(replay, "spread", with_admission):
        try:
            driver.main()
        except Finished:
            return
    raise RuntimeError("the original driver did not reach admitted arms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("gate", "slt", "library", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--ncu-smoke", action="store_true")
    measure(parser.parse_args())
