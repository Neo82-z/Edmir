"""Verify all rank-wise admissions, dependency timestamps and matched timing receipts."""
import argparse
import json
import math
from pathlib import Path
from statistics import geometric_mean,median
from protocol import POLICY,SCHEMA,SNAPSHOT_SHA,filename,interval_overlap,jobs,order,sha,sources

def validate(d,j,gate=None):
    if (d["schema"],d["purpose"],d["job"],d["policy"],d["sources"])!=(SCHEMA,"diagnostic",j,POLICY,sources()):
        raise ValueError("diagnostic configuration mismatch")
    ident=d["identity"]
    if len(set(ident["uuids"]))!=8 or ident["snapshot"]!=SNAPSHOT_SHA or len(ident["gate_sha256"])!=64:
        raise ValueError("missing input or GPU identity")
    if gate:
        hw=json.loads(gate.read_text())
        if hw["verdict"]!="PASS" or sha(gate)!=ident["gate_sha256"] or hw["gpu_uuids"]!=ident["uuids"]:
            raise ValueError("hardware gate mismatch")
    work=d["workload_by_rank"]
    if [r["rank"] for r in work]!=list(range(8)):raise ValueError("incomplete workload")
    for r in work:
        if (r["microbatch_inputs"]!=["captured_bf16","negated_captured_bf16"] or r["copies_per_replay"]!=2 or
            r["gemms_per_replay"]!=2*len(r["expert_slices"]) or r["dtype"]!="torch.bfloat16" or
            sum(s[1] for s in r["expert_slices"])!=r["routed_rows"]):
            raise ValueError("different microbatch work")
    if [r["mode"] for r in d["rows"]]!=list(order(j)):raise ValueError("incorrect schedule order")
    for row in d["rows"]:
        mode=row["mode"]
        checks=d["admission"][mode]
        after=d["after_source_swap"][mode]
        if len(checks)!=8 or len(after)!=8:raise ValueError("missing rank")
        for rank,cc in [*enumerate(checks),*enumerate(after)]:
            if len(cc)!=2 or cc[0]["rows"]!=cc[1]["rows"] or any(
                c["rank"]!=rank or c["rows"]<=0 or c["copy_exact"] is not True or not c["passed"] or
                c["nonfinite"] or not 0<=c["scaled_max_err"]<=.02 for c in cc):
                raise ValueError("microbatch admission failed")
        ranks=row["samples_by_rank"]
        if len(ranks)!=8 or any(len(samples)!=POLICY["timed"] for samples in ranks):
            raise ValueError("unexpected rank sample counts")
        for samples in ranks:
            for x in samples:
                t=x["timeline_ms"]
                if not all(math.isfinite(v) and v>=0 for v in t.values()) or not math.isfinite(x["wall_ms"]) or x["wall_ms"]<=0:
                    raise ValueError("invalid timestamp")
                deps=[("ready","c0s"),("c0s","c0e"),("c0e","c1s"),("c0e","g0s"),("g0s","g0e"),
                      ("c1s","c1e"),("c1e","g1s"),("g0e","g1s"),("g1s","g1e"),("g1e","end")]
                if mode=="serial":deps.append(("g0e","c1s"))
                if any(t[a]>t[b]+.005 for a,b in deps) or t["end"]!=x["event_ms"] or t["end"]<=0:
                    raise ValueError("measured dependency order invalid")
                if interval_overlap((t["c1s"],t["c1e"]),(t["g0s"],t["g0e"]))!=x["event_overlap_ms"]:
                    raise ValueError("wrong event overlap calculation")
        if row["wall_ms"]!=median(max(x["wall_ms"] for x in s) for s in zip(*ranks,strict=True)):
            raise ValueError("wrong critical-rank wall time")
        if [v["rank"] for v in d["untimed_profiles"][mode]]!=list(range(8)):
            raise ValueError("missing profile status")


def report(out,gate=None,only=None):
    completed={};sums=[]
    for j in jobs():
        f=out/filename(j)
        if only and j["process"]!=only:continue
        if not f.is_file() and not only:continue
        d=json.loads(f.read_text());validate(d,j,gate)
        records={r["mode"]:r for r in d["rows"]}
        ratio=records["serial"]["wall_ms"]/records["pipeline"]["wall_ms"]
        completed.setdefault(j["pair"],{})[j["orientation"]]=(ratio,d["identity"])
        modes={}
        for m,rec in records.items():
            phases=[median(x["event_overlap_ms"] for x in rank) for rank in rec["samples_by_rank"]]
            tr=[v["trace"] for v in d["untimed_profiles"][m]]
            modes[m]=dict(wall_ms=rec["wall_ms"],median_event_overlap_ms_each_rank=phases,
                          profiled_kernel_overlap_us_each_rank=[v["overlap_us"] for v in tr],
                          profile_statuses=[v["status"] for v in tr])
        sums.append(dict(job=j,modes=modes,serial_over_pipeline=ratio,receipt_sha256=sha(f)))
    if only:return
    ratios=[]
    for i,orient in sorted(completed.items()):
        if set(orient)=={"forward","reverse"}:
            f,r=orient["forward"],orient["reverse"]
            if f[1]!=r[1]:raise ValueError("incompatible process identities")
            ratios.append(dict(pair=i,serial_over_pipeline=geometric_mean((f[0],r[0]))))
    tmp=out/"summary.tmp"
    tmp.write_text(json.dumps(dict(purpose="diagnostic",expected_processes=6,completed_processes=len(sums),
                                   complete_pairs=len(ratios),pairs=ratios,
                                   median_serial_over_pipeline=median(p["serial_over_pipeline"] for p in ratios) if len(ratios)==3 else None,processes=sums),indent=2,allow_nan=False)+"\n")
    tmp.replace(out/"summary.json")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path)
    p.add_argument("--gate",type=Path);p.add_argument("--check")
    a=p.parse_args();report(a.out,a.gate,a.check)
