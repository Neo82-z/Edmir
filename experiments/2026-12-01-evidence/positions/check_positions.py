"""Validate and summarize diagnostic position measurements separately from path comparisons."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
from position_design import (PINNED, POLICY, SCHEMA, digest, filename, is_grid, jobs, key,
                             original_queue, variants, verified_sources)


def validate(d, job, gate=None):
    unit = job["unit"]
    original = next(j for j in original_queue() if j["process"] == job["original_process"])
    slots = [key(a,m) for a,m in variants(unit)]
    ident = d["identity"]
    if (d["schema"], d["purpose"], d["job"], d["original_job"], d["policy"]) != (SCHEMA,"diagnostic",job,original,POLICY):
        raise ValueError("diagnostic protocol or job changed")
    sources = verified_sources()
    if d["sources"] != sources or digest(PINNED) != d["manifest_sha256"]:
        raise ValueError("diagnostic source identity mismatch")
    src_base="experiments/2026-12-01-evidence/submission/"
    replay_base="experiments/2026-11-23-replay/"
    probe_base="experiments/2026-11-26-peer-read-probe/"
    driver="consumer_variants.py" if is_grid(unit) else "snapshot_variants.py"
    original_paths=([src_base+n for n in ("measure.py","design.py","diagnose.py","queue.csv")]
                    +[replay_base+n for n in ("balanced.py","replay.py","snapshots.py")]
                    +[probe_base+driver,probe_base+"variant_kernels.py"])
    if ident["sha256"]!={Path(f).name:sources[f] for f in original_paths}:
        raise ValueError("submission implementation identities differ")
    if len(set(ident["uuids"])) != 8 or len(ident["gate_sha256"]) != 64:
        raise ValueError("invalid hardware identity")
    if gate is not None:
        g=json.loads(gate.read_text())
        if g["verdict"]!="PASS" or g["gpu_uuids"]!=ident["uuids"] or digest(gate)!=ident["gate_sha256"]:
            raise ValueError("GPU identities differ from hardware receipt")
    if is_grid(unit):
        if any(len(ident[k])!=64 for k in ("slt_sha256","library_sha256")):
            raise ValueError("missing grid inputs")
    elif len(ident["snapshot"])!=64:
        raise ValueError("missing captured input")
    if list(d["admission"])!=slots or len(d["rows"])!=len(slots):
        raise ValueError("incomplete admissions or positions")
    for (a,m),slot in zip(variants(unit),slots,strict=True):
        checks=d["admission"][slot]
        copy=True if not is_grid(unit) or a=="SLT" or a.startswith("PULL") else None
        if [c["rank"] for c in checks]!=list(range(8)) or any(
            not c["passed"] or c["resolved_mode"]!=m or c["copy_exact"] is not copy
            or c["nonfinite"]!=0 or not 0<=c["scaled_max_err"]<=.02 for c in checks):
            raise ValueError("invalid admission: "+slot)
    for pos,(r,slot) in enumerate(zip(d["rows"],slots,strict=True),1):
        if (r["position"],r["original_slot"],r["arm"],r["mode"]) != (pos,slot,job["arm"],job["mode"]):
            raise ValueError("position identity mismatch")
        for k in ("wall_ms_by_rank","enqueue_ms_by_rank","device_ms_by_rank"):
            ranks=r[k]
            if len(ranks)!=8 or any(len(row)!=POLICY["timed"] or any(not math.isfinite(t) or t<=0 for t in row) for row in ranks):
                raise ValueError("invalid rank timing: "+k)
        w=r["wall_ms_by_rank"]
        if r["wall_ms"]!=median(max(ts) for ts in zip(*w,strict=True)) or any(
            e>wall for er,wr in zip(r["enqueue_ms_by_rank"],w,strict=True) for e,wall in zip(er,wr,strict=True)):
            raise ValueError("wall timing mismatch")


def summarize(folder, gate=None, only=None):
    rows=[]
    for j in jobs():
        p=folder/filename(j)
        if only and j["process"]!=only:
            continue
        if not p.exists() and only:
            raise FileNotFoundError(p)
        if not p.exists():
            continue
        d=json.loads(p.read_text())
        validate(d,j,gate)
        ms=[r["wall_ms"] for r in d["rows"]]
        rows.append(dict(job=j,position_wall_ms=ms,last_over_first=ms[-1]/ms[0],max_over_min=max(ms)/min(ms),
                         rank_median_wall_ms_by_position=[[median(rank) for rank in r["wall_ms_by_rank"]] for r in d["rows"]],
                         receipt_sha256=digest(p)))
    if only:
        return
    tmp=folder/"summary.tmp"
    tmp.write_text(json.dumps(dict(purpose="diagnostic",expected=6,completed=len(rows),units=rows),indent=2,allow_nan=False)+"\n")
    tmp.replace(folder/"summary.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--gate",type=Path)
    p.add_argument("--check",choices=[j["process"] for j in jobs()])
    a=p.parse_args()
    summarize(a.folder,a.gate,a.check)
