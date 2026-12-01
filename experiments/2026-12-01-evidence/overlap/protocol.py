"""Frozen diagnostic design for two independent, route-identical microbatches."""
from pathlib import Path
import csv
import hashlib
import math
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
UNIT="GLM_PREFILL"
SNAPSHOT_SHA="7584a23874f46a847d7d49fc7879ebc5fadd33212407644ec1d55281a5da0483"
POLICY={"warmup":20,"timed":100}
SCHEMA="edmir.two-microbatch-pull-overlap.v1"
SCHEDULES=("serial","pipeline")


def jobs():
    return [dict(process=f"O{2*(p-1)+i+1:04d}",unit=UNIT,pair=p,orientation=o)
            for p in range(1,4) for i,o in enumerate(("forward","reverse"))]


def order(job):
    return SCHEDULES if job["orientation"]=="forward" else SCHEDULES[::-1]


def filename(job):
    return f"{job['process']}-{UNIT}-p{job['pair']}-{job['orientation']}.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    result={}
    for line in (HERE/"SOURCE_SHA256").read_text().splitlines():
        expected,name=line.split("  ",1)
        if sha(ROOT/name)!=expected:
            raise ValueError(f"source digest mismatch: {name}")
        result[name]=expected
    return result


def interval_overlap(a,b):
    return max(0.,min(a[1],b[1])-max(a[0],b[0]))


def summarize_trace(events):
    kernels=[e for e in events if e.get("cat")=="kernel" and e.get("ph")=="X" and e.get("dur",0)>0]
    copies=sorted((e for e in kernels if "copy_rows" in e["name"]),key=lambda e:e["ts"])
    gems=[e for e in kernels if any(k in e["name"].lower() for k in ("gemm","gemv","matmul","cutlass","xmma"))]
    selected=copies+gems
    spans=[dict(name=e["name"],start_us=e["ts"],duration_us=e["dur"],
                stream=e.get("args",{}).get("stream"),device=e.get("args",{}).get("device")) for e in selected]
    result=dict(kernels=spans,all_kernel_names=sorted(set(e["name"] for e in kernels)),copy_count=len(copies),gemm_count=len(gems))
    if len(copies)!=2 or not gems:
        return dict(result,status="kernel intervals unavailable",overlap_us=None)
    c=copies[1];lo,hi=c["ts"],c["ts"]+c["dur"]
    pieces=[]
    for g in gems:
        if g.get("args",{}).get("device")!=c.get("args",{}).get("device"):continue
        a=max(lo,g["ts"]);b=min(hi,g["ts"]+g["dur"])
        if a<b:pieces.append((a,b))
    end=-math.inf
    union=0.
    for a,b in sorted(pieces):
        union+=max(0.,b-max(a,end));end=max(end,b)
    return dict(result,status="two copy kernels and GEMMs identified",overlap_us=union)


if __name__=="__main__":
    w=csv.DictWriter(sys.stdout,("process","unit","pair","orientation"),lineterminator="\n")
    w.writeheader();w.writerows(jobs())
