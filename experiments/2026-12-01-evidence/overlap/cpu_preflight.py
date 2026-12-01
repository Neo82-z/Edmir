"""Check the production issue DAG and actual-kernel trace parser with deterministic CPU fixtures."""
from contextlib import contextmanager
from types import SimpleNamespace
from protocol import interval_overlap,jobs,order,summarize_trace
from overlap import Schedule


class Stream:
    def __init__(self):
        self.at=0.
    def wait_event(self,event):
        self.at=max(self.at,event.at)


class Cuda:
    def __init__(self):
        self.main=Stream()
        self.active=self.main
    def current_stream(self):
        return self.main
    def Stream(self):
        return Stream()
    def Event(self,enable_timing=True):
        class Event:
            def record(event,s=None):
                event.at=(s or self.active).at
        return Event()
    @contextmanager
    def stream(self,stream):
        previous=self.active;self.active=stream
        try:
            yield
        finally:
            self.active=previous


def issue_cpu(mode):
    c=Cuda();torch=SimpleNamespace(cuda=c)
    barriers=[]
    def barrier(ch,ms):
        assert ch==0 and ms==60_000
        barriers.append(ch);c.main.at+=.1
    p=SimpleNamespace(torch=torch,resident_handle=SimpleNamespace(barrier=barrier))
    runs=[]
    def action(stage,slot,ms):
        def run():
            runs.append((stage,slot));c.active.at+=ms
        return SimpleNamespace(replay=run)
    captures=[[action("copy",i,2),action("gemm",i,5)] for i in range(2)]
    sched=Schedule([(p,None,None),(p,None,None)],captures);sched.issue(mode)
    t={k:e.at for k,e in sched.ev.items()}
    assert runs==[("copy",0),("gemm",0),("copy",1),("gemm",1)] and len(barriers)==4
    assert len({id(g) for gs in captures for g in gs})==4
    overlap=interval_overlap((t["c1s"],t["c1e"]),(t["g0s"],t["g0e"]))
    return t,overlap


def profile_cpu():
    names=["copy_rows", "ampere_bf16_gemm", "copy_rows", "cutlass_gemm", "irrelevant"]
    def traces(t):
        return [{"name":n,"cat":"kernel","ph":"X","ts":a,"dur":b,"args":{"stream":i%2,"device":0}}
                for i,(n,(a,b)) in enumerate(zip(names,t))]
    overlapped=traces([(0,2),(2,4),(2,2),(6,4),(0,1)])
    assert summarize_trace(overlapped)["overlap_us"]==2
    assert summarize_trace(traces([(0,2),(2,4),(6,2),(8,4),(0,1)]))["overlap_us"]==0
    assert summarize_trace(overlapped[:2])["overlap_us"] is None
    overlapped[2]["args"]["device"]=1
    assert summarize_trace(overlapped)["overlap_us"]==0


if __name__=="__main__":
    assert all(order(j)==(("serial","pipeline") if j["orientation"]=="forward" else ("pipeline","serial")) for j in jobs())
    a,x=issue_cpu("serial");b,y=issue_cpu("pipeline")
    assert abs(a["end"]-14.4)<1e-8 and x==0
    assert abs(b["end"]-12.4)<1e-8 and abs(y-2.)<1e-8
    profile_cpu()
    print("PASS 2 matched issue DAGs, four peer barriers, dependency ordering, 4 actual-kernel trace controls; no GPU")
