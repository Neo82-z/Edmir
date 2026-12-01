"""Use the archived eight-thread CPU emulator and original drivers with small synthetic shapes.

CUDA and Triton are never executed. The simulator checks routing/tile addressing, output
order and numerical equivalence. No timing produced by this program is experimental data.
"""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
import types
from unittest.mock import patch

from geometry import HERE, arms
sys.path.insert(0, str(HERE.parent / "submission"))
import measure as submission
from design import variants
from snapshot import arm_graphs, admission


def triton_stub():
    # cpu_emulation.install substitutes each kernel entry point before a launch.
    # macOS lacks the CUDA Triton package; stubs permit import of the declarations.
    try:
        import triton
    except ImportError:
        triton = types.ModuleType("triton")
        lang = types.ModuleType("triton.language")
        lang.constexpr = object
        triton.jit = lambda fn=None, **kw: (lambda f: f) if fn is None else fn
        triton.language = lang
        sys.modules.update({"triton": triton, "triton.language": lang})


def run(grid, folder):
    import torch
    import balanced
    import consumer_variants
    import snapshot_variants
    import snapshots
    import cpu_emulation as emu
    import replay
    from make_design import ROOT
    unit = "GLM_M0001" if grid else "GLM_DECODE"
    driver = consumer_variants if grid else snapshot_variants
    world = emu.World()
    emu.install(world)
    k, n, local = 512, 32, 2
    sizes = [8+i%3 for i in range(8)]
    spec = dict(k=k, n=n, top_k=2, local=local, layer=1)
    receipts = [dict(tokens=[{}]*s, padded_sizes=sizes, native_config={}, native_tune={}) for s in sizes]
    gate = folder / "gate.json"
    gate.write_text("{}")
    slt = folder / "slt.json"
    slt.write_text(json.dumps({"cells":{unit:[{"selected":"00"}]*8}}))
    (folder / "RUN.json").write_text("{}")
    completed = []

    def payload(_root, _unit, _receipt, _spec):
        rank = emu.me.rank
        g = torch.Generator().manual_seed(809+rank)
        ids = torch.tensor([[(rank+i)%16,(rank+i+7)%16] for i in range(sizes[rank])])
        return dict(hidden=(torch.randn(sizes[rank],k,generator=g)*.12).bfloat16(),
                    expert_weights=(torch.randn(local,n,k,generator=g)*.12).bfloat16(), ids=ids,
                    sorted_token_ids=torch.empty(0),expert_ids=torch.empty(0),num_tokens_post_padded=torch.zeros(1))

    class Completed(Exception):
        pass

    def probe(path, policy, first, group):
        ordered = variants(unit)
        old = path.graphs
        eager = balanced.ConsumerGraphs(path.torch, None)
        path.prepare_graphs([arm for arm, mode in ordered if mode == "graph"])
        rows, ref = submission.references(path, grid)
        checked = []
        for arm, mode in ordered:
            path.graphs = old if mode == "graph" else eager
            assert path.graphs.launch_mode(arm) == mode
            check = submission.check(path, arm, grid, rows, ref)
            assert check["passed"], (arm, emu.me.rank, check)
            checked.append((arm, mode))
        path.graphs = old
        if not grid:
            captured = arm_graphs(path, group)
            for name, arm, _warp in arms():
                path.graphs = captured[name]
                check = admission(path, arm, rows, ref)
                assert check["passed"], (name, emu.me.rank, check)
                if arm != "PULL_BLAS_R":
                    if arm.startswith("BNEW_"):
                        path.materialize(path.hidden, True)
                    path.output.fill_(float("nan"))
                    captured[name].graphs[arm].replay()
                    err, nans = snapshots.correctness(path.output, ref)
                    assert err is not None and err<=.02 and nans==0, name
                checked.append(name)
        completed.append((emu.me.rank, len(checked)))
        raise Completed()

    args = ([driver.__file__, "--slt", str(slt), "--library", str(slt), "--arms", "SLT"] if grid else
            [driver.__file__, "--run", str(folder), "--snapshots", str(folder), "--arms", "D_Q1_G2_R"])
    args.extend(["--gate", str(gate), "--unit", unit, "--orientation", "forward", "--out", str(folder/"unused.json")])
    errors = []

    def rank_main(rank):
        emu.me.rank = rank
        try:
            driver.main()
        except Completed:
            return
        except BaseException as exc:
            errors.append((rank, repr(exc)))
            world.barrier.abort()

    with ExitStack() as ctx:
        ctx.enter_context(patch.object(sys, "argv", args))
        ctx.enter_context(patch.object(replay, "timed", probe))
        ctx.enter_context(patch.object(balanced, "cells", lambda _: {unit:(2,k,n)}))
        ctx.enter_context(patch.object(replay, "snapshot_receipts", lambda *args: (folder,receipts)))
        ctx.enter_context(patch.object(snapshots, "snapshot_spec", lambda *_:spec))
        ctx.enter_context(patch.object(snapshots, "load_rank", payload))
        threads = [threading.Thread(target=rank_main,args=(r,)) for r in range(8)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    if errors or len(completed) != 8:
        raise AssertionError((unit, errors, completed))
    print(unit, sorted(completed))


if __name__ == "__main__":
    import torch
    import torch.distributed._symmetric_memory
    triton_stub()
    with TemporaryDirectory() as tmp:
        run(sys.argv[1] == "grid", Path(tmp))
