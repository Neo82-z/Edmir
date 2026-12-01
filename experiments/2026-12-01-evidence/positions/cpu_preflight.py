"""Exercise the production diagnostic loop and receipt checks with an instrumented CPU fixture."""
from contextlib import ExitStack
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from position_design import HERE, digest, filename, is_grid, jobs, original_queue, variants, verified_sources
from check_positions import summarize, validate
from positions import measure_positions, submission
import balanced
import replay


class GraphTable:
    def __init__(self, *unused):
        self.captured = set()

    def launch_mode(self, arm):
        return "graph" if arm in self.captured else "eager"


class FixturePath:
    def __init__(self):
        self.rank = 0
        self.graphs = GraphTable()
        self.torch = None

    def prepare_graphs(self, arms):
        self.graphs.captured.update(arms)


def simulate(job, folder):
    unit=job["unit"]
    original=next(j for j in original_queue() if j["process"]==job["original_process"])
    ready=[]
    calls=[]
    p=FixturePath()
    captured=p.graphs
    def check(path, arm, grid, *unused):
        assert path is p
        ready.append((arm, path.graphs.launch_mode(arm)))
        return dict(rank=0, copy_exact=True if not grid or arm=="SLT" or arm.startswith("PULL") else None,
                    scaled_max_err=.001, nonfinite=0, passed=True)
    def timer(path, policy, arm, group):
        assert ready==variants(unit) and (arm,path.graphs.launch_mode(arm))==(job["arm"],job["mode"])
        assert policy=={"warmup":20,"timed":100}
        calls.append(arm)
        return [dict(host=[1.+rank+len(calls)/10.+i/1000. for i in range(policy["timed"])],
                     event=[.4]*policy["timed"],enqueue=[.2]*policy["timed"]) for rank in range(8)]
    gate=folder/"gate.json"
    uuids=[f"synthetic-rank-{i}" for i in range(8)]
    gate.write_text(json.dumps(dict(verdict="PASS",gpu_uuids=uuids)))
    source_hashes={Path(f).name:h for f,h in verified_sources().items() if
                   "/submission/" in f or "/2026-11-23-replay/" in f or
                   Path(f).name in ("variant_kernels.py","consumer_variants.py" if is_grid(unit) else "snapshot_variants.py")}
    identity=dict(uuids=uuids,gate_sha256=digest(gate),sha256=source_hashes,
                  slt_sha256="a"*64,library_sha256="b"*64,snapshot="c"*64)
    file=folder/filename(job)
    with ExitStack() as s:
        s.enter_context(patch.object(balanced,"ConsumerGraphs",GraphTable))
        s.enter_context(patch.object(submission,"references",return_value=(None,None)))
        s.enter_context(patch.object(submission,"check",check))
        s.enter_context(patch.object(replay,"spread",lambda r,_:[dict(r, rank=i) for i in range(8)]))
        measure_positions(job,original,p,None,timer,identity,file)
    assert p.graphs is captured and len(calls)==job["positions"]
    d=json.loads(file.read_text())
    validate(d,job,gate)
    for failure in ("arm","position","missing_rank","mode","wrong_median"):
        invalid=deepcopy(d)
        row=invalid["rows"][0]
        if failure=="arm":row["arm"]="wrong"
        if failure=="position":row["position"]+=1
        if failure=="missing_rank":row["wall_ms_by_rank"].pop()
        if failure=="mode":row["mode"]="other"
        if failure=="wrong_median":row["wall_ms"]+=1
        try:
            validate(invalid,job,gate)
        except ValueError:
            continue
        raise AssertionError(f"negative control passed: {failure}")


if __name__=="__main__":
    with TemporaryDirectory() as tmp:
        folder=Path(tmp)
        for job in jobs():
            simulate(job,folder)
        summarize(folder,folder/"gate.json")
        result=json.loads((folder/"summary.json").read_text())
        assert result["completed"]==6 and sum(j["job"]["positions"] for j in result["units"])==33
        print("PASS 6 diagnostic processes, 33 timing slots, 8 rank vectors per slot, 30 detected invalid controls (synthetic CPU)")
