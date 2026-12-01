"""Eight CPU-emulated ranks exercise the actual workload extraction, copy, GEMMs and FP32 oracle."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading
from unittest.mock import patch
from overlap import workloads,copy_rows,gemms,check_outputs,submission
from protocol import HERE,UNIT
sys.path.insert(0,str(HERE.parent/"factorial"))
import importlib.util
spec=importlib.util.spec_from_file_location("existing_fixture",HERE.parent/"factorial/cpu_preflight.py")
fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)


def run(root):
    import torch
    import torch.distributed._symmetric_memory
    fixture.triton_stub()
    import snapshot_variants as driver
    import snapshots,replay,cpu_emulation as emu
    world=emu.World();emu.install(world)
    k,n,local=512,32,2;sizes=[6+i%3 for i in range(8)]
    spec=dict(k=k,n=n,top_k=2,local=local,layer=1)
    receipts=[dict(tokens=[{}]*s,padded_sizes=sizes,native_config={},native_tune={}) for s in sizes]
    gate=root/"gate.json";gate.write_text("{}");(root/"RUN.json").write_text("{}")
    def payload(_root,_unit,_receipt,_spec):
        i=emu.me.rank;g=torch.Generator().manual_seed(1083+i)
        ids=torch.tensor([[(i+j)%16,(i+j+7)%16] for j in range(sizes[i])])
        return dict(hidden=(torch.randn(sizes[i],k,generator=g)*.12).bfloat16(),
                    expert_weights=(torch.randn(local,n,k,generator=g)*.12).bfloat16(),ids=ids,
                    sorted_token_ids=torch.empty(0),expert_ids=torch.empty(0),num_tokens_post_padded=torch.zeros(1))
    completed=[];errors=[]
    class Done(Exception):pass
    def prepared(path,*_):
        bs=workloads(path)
        refs=[submission.references(b[0],False) for b in bs]
        assert not torch.equal(refs[0][0],refs[1][0])
        for idx in (0,1):
            copy_rows(bs[idx]);gemms(bs[idx])
        checked=check_outputs(bs,refs)
        assert all(x["passed"] for x in checked)
        a,b=bs[0][0],bs[1][0]
        b.blas_rows.copy_(a.blas_rows);b.blas_out.copy_(a.blas_out)
        bad=check_outputs(bs,refs)
        assert bad[0]["passed"] and not bad[1]["copy_exact"] and not bad[1]["passed"] and bad[1]["scaled_max_err"]>.02
        for i,(part,_,_) in enumerate(bs):part.resident[:len(part.hidden)].copy_(bs[1-i][0].hidden)
        world.exchange()
        for batch in bs:copy_rows(batch);gemms(batch)
        swapped=check_outputs(bs,refs[::-1])
        assert all(s["passed"] for s in swapped)
        completed.append((path.rank,[v["scaled_max_err"] for v in checked+swapped]))
        raise Done()
    def worker(i):
        emu.me.rank=i
        try:driver.main()
        except Done:return
        except BaseException as exc:errors.append((i,repr(exc)));world.barrier.abort()
    argv=[driver.__file__,"--gate",str(gate),"--run",str(root),"--snapshots",str(root),
          "--unit",UNIT,"--arms","D_Q1_G2_R","--orientation","forward","--out",str(root/"unused.json")]
    with ExitStack() as ctx:
        for module,field,value in ((sys,"argv",argv),(replay,"snapshot_receipts",lambda *a:(root,receipts)),
            (snapshots,"snapshot_spec",lambda *a:spec),(snapshots,"load_rank",payload),(replay,"timed",prepared)):
            ctx.enter_context(patch.object(module,field,value))
        ts=[threading.Thread(target=worker,args=(i,)) for i in range(8)]
        for t in ts:t.start()
        for t in ts:t.join()
    if errors or len(completed)!=8:raise AssertionError((errors,completed))
    print(json.dumps(dict(emulated_ranks=len(completed),exact_and_fp32_checks=4*len(completed),
                          wrong_microbatch_negatives=len(completed),max_err=max(max(x[1]) for x in completed))))


if __name__=="__main__":
    with TemporaryDirectory() as tmp:run(Path(tmp))
