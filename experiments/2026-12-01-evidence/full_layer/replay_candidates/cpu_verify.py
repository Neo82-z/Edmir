"""Eight-rank arithmetic/layout verification of every candidate on a fixture or an actual v4 capture."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace, ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from replay_candidates import ARMS, build
import torch
import snapshots
from validate_cpu import load, reference


def enable_cpu_emulator():
    import torch.distributed._symmetric_memory
    try:
        import triton
    except ImportError:
        # macOS has no supported CUDA Triton package. No JIT function can run
        # under this fixture: the archived CPU simulator replaces all launches.
        triton = ModuleType("triton")
        lang = ModuleType("triton.language")
        lang.constexpr = object
        triton.jit = lambda fn=None, **kw: (lambda f: f) if fn is None else fn
        triton.language = lang
        sys.modules.update({"triton":triton,"triton.language":lang})
    import cpu_emulation
    world = cpu_emulation.World()
    cpu_emulation.install(world)
    return world


def synthetic():
    g = torch.Generator().manual_seed(9771)
    k, mid, local, top = 512,32,2,2
    # Seven ranks have no live source tokens but send actual dummy routes.
    sizes, live = [7,1,1,1,1,1,1,1], [7,0,0,0,0,0,0,0]
    rows = [dict(padded_sizes=sizes,tokens=[{}]*n,native_config={},native_tune={}) for n in live]
    spec = dict(k=k,n=mid*2,expert=16,local=local,top_k=top,layer=3)
    sources, extras = [], []
    for r, size in enumerate(sizes):
        rand = lambda shape:(torch.randn(shape,generator=g)*.08).bfloat16()
        ids = torch.tensor([[(2*i+r)%16,(2*i+r+3)%16] for i in range(size)])
        sources.append(dict(hidden=rand((size,k)),expert_weights=rand((local,mid*2,k)),ids=ids,
                            router_weights=torch.rand((size,top),generator=g),sorted_token_ids=torch.empty(0),
                            expert_ids=torch.empty(0),num_tokens_post_padded=torch.zeros(1)))
        extras.append(dict(down_weights=rand((local,k,mid)),live_source_token_index=torch.arange(live[r])))
    return sources,extras,rows,spec


def replay(workers=None, unit="DSV2L_DECODE"):
    import replay, snapshot_variants
    from make_design import ROOT
    from snapshots import correctness, snapshot_spec, load_receipts
    if workers:
        sources, extras = load(workers,unit)
        rows = load_receipts(workers/"snapshots",ROOT/"design",unit)
        spec = snapshot_spec(ROOT/"design",unit)
    else:
        sources, extras, rows, spec = synthetic()
    target = reference(sources,extras)
    world = enable_cpu_emulator()
    import cpu_emulation as emu
    by_rank = {}
    failures = []
    original_layout = snapshots.layout
    class Done(Exception):
        pass

    def check_paths(path,_policy,_arm,group):
        rank = emu.me.rank
        ctx = SimpleNamespace(paths=path,group=group,source=sources[rank],extra=extras[rank])
        assert sum(path.send)==path.sizes[rank]*path.top_k
        results = {}
        for label in ARMS:
            fn = build(label,ctx)
            fn.poison()
            y = fn()
            detail = fn.check_rows()
            if not detail["passed"] or y.shape != (path.sizes[rank],spec["k"]):
                raise ValueError((rank,label,detail,tuple(y.shape)))
            live = len(rows[rank]["tokens"])
            error, nonfinite = correctness(y[:live],target[rank])
            report=dict(fp32_error=error,nonfinite=nonfinite,row_checks=detail)
            if error is None or error > .02 or nonfinite:
                raise ValueError((rank,label,report))
            if workers:
                captured=extras[rank]["native_routed_output"][:live]
                err,nan=correctness(y[:live],captured.float())
                report.update(captured_native_error=err,captured_nonfinite=nan)
                if err is None or err > .02 or nan:
                    raise ValueError((rank,label,report))
            results[label]=report
        by_rank[rank]=dict(rank=rank,padded_source=path.sizes[rank],live_source=len(rows[rank]["tokens"]),
                           assignments_at_owner=sum(path.receive),arms=results)
        raise Done()

    def worker(rank):
        emu.me.rank = rank
        try:
            snapshot_variants.main()
        except Done:
            return
        except BaseException as exc:
            import traceback
            failures.append((rank,traceback.format_exc()))
            world.barrier.abort()

    with TemporaryDirectory() as tmp, ExitStack() as stack:
        folder = Path(tmp)
        (folder/"RUN.json").write_text("{}")
        argv=[snapshot_variants.__file__, "--run",str(folder),"--snapshots",str(folder),"--gate",str(folder/"unused"),
              "--unit",unit,"--orientation","forward","--arms","D_Q1_G2_R","--out",str(folder/"unused.json")]
        stack.enter_context(patch.object(sys,"argv",argv))
        stack.enter_context(patch.object(snapshots,"layout",lambda ids,live,l:original_layout(ids,[len(r) for r in ids],l)))
        stack.enter_context(patch.object(replay,"snapshot_receipts",lambda *_: (folder,rows)))
        stack.enter_context(patch.object(snapshots,"load_rank",lambda *_:sources[emu.me.rank]))
        stack.enter_context(patch.object(snapshots,"snapshot_spec",lambda *_:spec))
        stack.enter_context(patch.object(replay,"timed",check_paths))
        ts=[threading.Thread(target=worker,args=(r,)) for r in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
    if failures or set(by_rank)!=set(range(8)):
        raise RuntimeError(f"CPU ranks failed {failures}, completed {sorted(by_rank)}")
    return dict(origin="eight_thread_cpu_emulation",unit=unit if workers else "synthetic", arms=list(ARMS),
                torch=torch.__version__,ranks=[by_rank[i] for i in range(8)])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=Path)
    ap.add_argument("--unit",default="DSV2L_DECODE")
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    receipt=replay(args.workers,args.unit)
    if args.out:
        args.out.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    print(receipt["unit"],"verified",len(receipt["ranks"]),"ranks ×",len(ARMS),"paths")
