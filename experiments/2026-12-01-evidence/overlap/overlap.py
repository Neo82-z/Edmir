"""Eight-rank matched serial/pipeline diagnostic for two separate first projections."""
import argparse
import copy
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from unittest.mock import patch
from protocol import HERE,POLICY,SCHEMA,SNAPSHOT_SHA,UNIT,filename,interval_overlap,jobs,order,sha,sources,summarize_trace

sys.path.insert(0,str(HERE.parent/"submission"))
import measure as submission


def workloads(path):
    """Keep original expert GEMMs and row-copy addressing and allocate two disjoint slots."""
    path.blas_setup()
    other=copy.copy(path)
    other.hidden=-path.hidden
    other.row_source={}
    other.row_wide={}
    other.blas_rows=path.torch.empty_like(path.blas_rows)
    other.blas_out=path.torch.empty_like(path.blas_out)
    result=[]
    for p in (path,other):
        base=p.source("D_GATHER")[0]
        held=p.wide("D_GATHER")
        result.append((p,base,held))
    for attr in ("resident","blas_rows","blas_out"):
        if getattr(path,attr).data_ptr()==getattr(other,attr).data_ptr():
            raise ValueError(f"microbatches share storage: {attr}")
    return result


def copy_rows(batch):
    from variant_kernels import launch_copy,WIDE
    p,base,held=batch
    launch_copy(base,held,p.blas_rows,WIDE)


def gemms(batch):
    p=batch[0]
    for start,count,expert in p.blas_slices:
        sl=slice(start,start+count)
        p.torch.mm(p.blas_rows[sl],p.weight_t[expert],out=p.blas_out[sl])


def check_outputs(batches,refs):
    from snapshots import correctness
    checks=[]
    for (p,_,_), (inputs,ref) in zip(batches,refs,strict=True):
        exact=p.torch.equal(p.blas_rows.view(p.torch.int16),inputs.view(p.torch.int16))
        err,nan=correctness(p.canonical("PULL_BLAS_R",p.blas_out),ref)
        checks.append(dict(rank=p.rank,rows=len(inputs),copy_exact=exact,scaled_max_err=err,
                           nonfinite=nan,passed=bool(exact and err is not None and err<=.02 and nan==0)))
    return checks


def graphs(batches):
    cuda=batches[0][0].torch.cuda
    for p,_,_ in batches:p.resident_handle.barrier(0,60_000)
    cuda.synchronize()
    capture_stream=cuda.Stream()
    capture_stream.wait_stream(cuda.current_stream())
    with cuda.stream(capture_stream):
        for batch in batches:
            copy_rows(batch);gemms(batch)
    capture_stream.synchronize()
    result=[]
    for batch in batches:
        each=[]
        for fn in (copy_rows,gemms):
            g=cuda.CUDAGraph()
            with cuda.graph(g,stream=capture_stream):
                fn(batch)
            each.append(g)
        result.append(each)
    cuda.synchronize()
    return result


class Schedule:
    def __init__(self, batches, captured):
        self.bs=batches
        self.g=captured
        self.cuda=batches[0][0].torch.cuda
        self.main=self.cuda.current_stream()
        self.copy=self.cuda.Stream()
        self.compute=self.cuda.Stream()
        self.ev={name:self.cuda.Event(enable_timing=True) for name in
                 ("start","ready","c0s","c0e","g0s","g0e","c1s","c1e","g1s","g1e","end")}

    def issue(self, mode):
        cuda=self.cuda;main=self.main
        copy_stream=self.copy
        compute_stream=self.compute if mode=="pipeline" else copy_stream
        e=self.ev
        e["start"].record(main)
        for p,_,_ in self.bs:p.resident_handle.barrier(0,60_000)
        e["ready"].record(main)
        copy_stream.wait_event(e["ready"]);compute_stream.wait_event(e["ready"])
        for i,(c,g) in enumerate(self.g):
            with cuda.stream(copy_stream):
                e[f"c{i}s"].record();c.replay();e[f"c{i}e"].record()
            with cuda.stream(compute_stream):
                compute_stream.wait_event(e[f"c{i}e"])
                e[f"g{i}s"].record();g.replay();e[f"g{i}e"].record()
        main.wait_event(e["c1e"]);main.wait_event(e["g1e"])
        for p,_,_ in self.bs:p.resident_handle.barrier(0,60_000)
        e["end"].record(main)

    def one(self, mode):
        import torch.distributed as dist
        # Rank rendezvous and a preceding-work drain are outside the time.
        # Both publish/release pairs and the terminal synchronization are inside.
        dist.barrier()
        self.cuda.synchronize()
        start=time.perf_counter_ns()
        self.issue(mode)
        e=self.ev
        e["end"].synchronize()
        wall=(time.perf_counter_ns()-start)/1e6
        t={k:e["start"].elapsed_time(v) for k,v in e.items() if k!="start"}
        return dict(wall_ms=wall,event_ms=t["end"],timeline_ms=t,
                    event_overlap_ms=interval_overlap((t["c1s"],t["c1e"]),(t["g0s"],t["g0e"])))


def profile(schedule,mode):
    """One untimed Kineto run per rank. Preserve a capability failure separately."""
    torch=schedule.bs[0][0].torch
    prof=None; message=None
    try:
        if torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities():
            prof=torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA])
            prof.start()
        else:
            message="CUDA profiler activity unavailable"
    except Exception as exc:
        prof=None;message=repr(exc)
    sample=schedule.one(mode)
    result=dict(status="profiler unavailable",reason=message,overlap_us=None)
    if prof is not None:
        try:
            prof.stop()
            with tempfile.TemporaryDirectory() as tmp:
                f=Path(tmp)/"trace.json";prof.export_chrome_trace(str(f))
                result=summarize_trace(json.loads(f.read_text())["traceEvents"])
        except Exception as exc:
            result=dict(status="trace export unavailable",reason=repr(exc),overlap_us=None)
    return dict(rank=schedule.bs[0][0].rank,untimed_event_sample=sample,trace=result)


def perform(job,path,group,identity,out):
    from replay import spread,write_json
    if identity["snapshot"]!=SNAPSHOT_SHA:raise ValueError("wrong GLM prefill input")
    bs=workloads(path)
    per_rank=spread(dict(rank=path.rank,source_rows=len(path.hidden),routed_rows=len(path.blas_rows),
                         projection_width=path.blas_out.shape[1],hidden_width=path.hidden.shape[1],
                         dtype=str(path.hidden.dtype),expert_slices=path.blas_slices,
                         microbatch_inputs=["captured_bf16","negated_captured_bf16"],
                         copies_per_replay=2,gemms_per_replay=2*len(path.blas_slices)),group)
    refs=[submission.references(p,False) for p,_,_ in bs]
    if path.torch.equal(refs[0][0],refs[1][0]):raise ValueError("microbatch payloads must differ")
    cap=graphs(bs);sched=Schedule(bs,cap)
    checks={};rows=[]
    for mode in order(job):
        for p,_,_ in bs:
            p.blas_rows.fill_(float("nan"));p.blas_out.fill_(float("nan"))
        sched.one(mode)
        checks[mode]=spread(check_outputs(bs,refs),group)
        if not all(c["passed"] for ranks in checks[mode] for c in ranks):
            raise ValueError(f"failed admission {mode}: {checks[mode]}")
    del refs
    for mode in order(job):
        samples=[]
        for i in range(POLICY["warmup"]+POLICY["timed"]):
            r=sched.one(mode)
            if i>=POLICY["warmup"]:samples.append(r)
        ranked=spread(samples,group)
        rows.append(dict(mode=mode,samples_by_rank=ranked,
                         wall_ms=statistics.median(max(r["wall_ms"] for r in it) for it in zip(*ranked,strict=True))))
    traces={mode:spread(profile(sched,mode),group) for mode in order(job)}
    refs=[submission.references(p,False) for p,_,_ in bs]
    for i,(p,_,_) in enumerate(bs):
        p.resident[:len(p.hidden)].copy_(bs[1-i][0].hidden)
    after={}
    for mode in order(job):
        for p,_,_ in bs:
            p.blas_rows.fill_(float("nan"));p.blas_out.fill_(float("nan"))
        sched.one(mode)
        after[mode]=spread(check_outputs(bs,refs[::-1]),group)
        if not all(c["passed"] for rank in after[mode] for c in rank):
            raise ValueError("post-capture source replacement was not consumed")
    if path.rank==0:
        write_json(out,dict(schema=SCHEMA,purpose="diagnostic",job=job,policy=POLICY,identity=identity,
                            sources=sources(),workload_by_rank=per_rank,admission=checks,after_source_swap=after,rows=rows,untimed_profiles=traces))


def main():
    import argparse
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--process",required=True);ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args();job=next(j for j in jobs() if j["process"]==a.process)
    if a.out.name!=filename(job):ap.error("unexpected output name")
    sources()
    old=next(j for j in submission.queue() if j["unit"]==UNIT and j["pair"]==job["pair"] and j["orientation"]==job["orientation"])
    def run(original,path,group,timer,identity,unused):
        if original!=old:raise ValueError("wrong original snapshot registration")
        perform(job,path,group,identity,a.out)
    with tempfile.TemporaryDirectory() as tmp:
        argv=[submission.__file__,"--process",old["process"],"--out",str(Path(tmp)/submission.filename(old))]
        with patch.object(sys,"argv",argv),patch.object(submission,"measure",run):submission.main()


if __name__=="__main__":
    main()
