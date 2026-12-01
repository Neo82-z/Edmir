#!/usr/bin/env python3
"""Exercise the production snapshot tables and validation on eight emulated ranks.

Each frozen case uses bounded deterministic CPU fixtures with the model's expert
count and top-k, live/padded tokens, and both projection configurations. The
archived CPU emulator substitutes tensor operations for GPU kernels and graph
launches. All generated inputs and timings are excluded from the GPU evidence.
"""
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import ModuleType
from unittest.mock import patch

import torch
import snapshot_check as check

# Mac CPU wheels omit Triton. Only kernel definitions need its decorator at
# import; the archived CPU emulator then replaces every invoked launch.
try:
    import triton.language
except ImportError:
    lang = ModuleType("triton.language")
    lang.constexpr = int
    triton = ModuleType("triton")
    triton.language = lang
    triton.jit = lambda fn=None, **kwargs: fn if fn is not None else (lambda function: function)
    sys.modules.update({"triton": triton, "triton.language": lang})

import balanced
import cpu_emulation as sim
import replay
import snapshot_variants
import snapshots
import validate_pull
import variant_kernels
from make_design import ROOT


def fixture(unit):
    spec = snapshots.snapshot_spec(ROOT / "design", unit)
    spec.update(k=64, n=16)
    sources = 3 if unit.endswith("DECODE") else 19
    live = [sources + r for r in range(8)]
    sizes = [count + (i % 2) for i, count in enumerate(live)]
    receipts = [dict(tokens=list(range(count)), padded_sizes=sizes, native_config={}, native_tune="fixture")
                for count in live]
    rng = torch.Generator().manual_seed(20261201)
    payloads = []
    for owner, size in enumerate(sizes):
        ids = [[(owner * spec["local"] + row * 17 + slot * 13) % spec["experts"]
                for slot in range(spec["top_k"])] for row in range(size)]
        empty = torch.zeros(1, dtype=torch.int32)
        payloads.append(dict(hidden=torch.randn(size, spec["k"], generator=rng).bfloat16(),
                             expert_weights=(torch.randn(spec["local"], spec["n"], spec["k"],
                                                         generator=rng) / 24).bfloat16(),
                             ids=torch.tensor(ids), sorted_token_ids=empty, expert_ids=empty,
                             num_tokens_post_padded=empty))
    return spec, receipts, payloads


def simulate(case, design):
    unit = case["unit"]
    spec, receipts, payloads = fixture(unit)
    world = sim.World()
    sim.install(world)
    cpu_graphs = balanced.ConsumerGraphs
    row_kernel = variant_kernels.launch_copy

    class CapturedFault(cpu_graphs):
        # CPU graphs replay Python callables. Snapshot the fault setting during
        # prepare so that their replay emulates the by-value GPU launch size.
        def prepare(self, launches, group="consumer"):
            destination = sim.me.fault.destination
            def freeze(fn):
                def launch():
                    saved = sim.me.fault.destination
                    try:
                        sim.me.fault.destination = destination
                        fn()
                    finally:
                        sim.me.fault.destination = saved
                return launch
            super().prepare({arm: freeze(fn) for arm, fn in launches.items()}, group)
    balanced.ConsumerGraphs = replay.ConsumerGraphs = CapturedFault

    class Completed(Exception):
        pass

    rank_ids = [p["ids"].tolist() for p in payloads]
    rank_results = [None] * 8

    def check_paths(paths, _policy, _arm, group):
        pull = validate_pull.validate_arm(paths, validate_pull.SNAPSHOT_ARM, group, rank_ids,
                                          sim.me.fault) if case["pull"] else None
        rank_results[paths.rank] = dict(rank=paths.rank, pull=pull, inplace=check.inplace_checks(paths, rank_ids, design))
        raise Completed()

    def run_rank(rank):
        sim.me.rank = rank
        sim.me.fault = validate_pull.OmitLastRow(row_kernel, None)
        try:
            snapshot_variants.main()
        except Completed:
            return
        except BaseException as exc:
            errors.append((rank, exc))
            world.barrier.abort()

    arms = ["D_Q1_G2_R", *design["inplace_arms"]] + ([validate_pull.SNAPSHOT_ARM] if case["pull"] else [])
    errors = []
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "RUN.json").write_text("{}")
        argv = ["emulate", "--unit", unit, "--gate", "emulated", "--run", tmp,
                "--snapshots", tmp, "--out", str(Path(tmp) / "unused"), "--arms", ",".join(arms)]
        with (patch.object(sys, "argv", argv),
              patch.object(snapshots, "snapshot_spec", return_value=spec),
              patch.object(replay, "snapshot_receipts", return_value=(None, receipts)),
              patch.object(snapshots, "load_rank", side_effect=lambda *args: payloads[sim.me.rank]),
              patch.object(replay, "timed", check_paths),
              patch.object(variant_kernels, "launch_copy", lambda *args: sim.me.fault.row(*args))):
            threads = [threading.Thread(target=run_rank, args=(rank,)) for rank in range(8)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
    if errors:
        raise RuntimeError(f"{unit}: {errors[:2]}") from errors[0][1]
    if not check.receipt_passes(rank_results, case, design):
        raise ValueError(f"{unit}: CPU fixture validation failed: {rank_results}")
    print(f"{unit}: passed, 8 emulated ranks", flush=True)


if __name__ == "__main__":
    # One process per case keeps all process-local emulator patches independent.
    import subprocess
    design = json.loads(check.QUEUE.read_text())
    if len(sys.argv) == 1:
        for case in design["cases"]:
            subprocess.run([sys.executable, __file__, case["unit"]], check=True)
    else:
        simulate(next(c for c in design["cases"] if c["unit"] == sys.argv[1]), design)
