import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

from matrix import HERE,ARMS,POLICY,cells,filename,historical,queue

sys.path.insert(0,str(HERE.parents[2]/"2026-11-27-confirm"))
from judge import decide


def validate(result,job):
    unit=job["unit"]
    if (result["schema"]!="edmir.prediction-grid.v1" or result["job"]!=job or result["policy"]!=POLICY or
            result["shape"]!=list(cells()[unit]) or len(set(result["identity"]["uuids"]))!=8):
        raise ValueError("grid identity, shape or policy mismatch")
    rows=result["rows"]
    if [r["arm"] for r in rows]!=list(ARMS if job["orientation"]=="forward" else ARMS[::-1]):
        raise ValueError("incorrect arm order")
    for row in rows:
        a=row["arm"]
        ranks=result["admission"][a]
        if (row["mode"]!=("eager" if a=="SLT" else "graph") or [r["rank"] for r in ranks]!=list(range(8))
            or not all(r["passed"] and r["nonfinite"]==0 and 0<=r["scaled_max_err"]<=.02
                       and r["copy_exact"] is (None if a.startswith("D_") else True) for r in ranks)):
            raise ValueError(f"grid admission failed: {a}")
        for field in ("wall_ms_by_rank","device_ms_by_rank"):
            raw=row[field]
            if (len(raw)!=8 or any(len(ts)!=100 for ts in raw) or
                    any(not math.isfinite(t) or t<=0 for ts in raw for t in ts)):
                raise ValueError("invalid timing")
        if row["wall_ms"] != median(max(ts) for ts in zip(*row["wall_ms_by_rank"])):
            raise ValueError("incorrect wall aggregation")


def summarize(folder):
    units={}
    identities={}
    for j in queue():
        f=folder/filename(j)
        if not f.exists():
            continue
        obj=json.loads(f.read_text())
        validate(obj,j)
        u=j["unit"]
        identity=json.dumps(obj["identity"],sort_keys=True)
        if identities.setdefault(u,identity)!=identity:
            raise ValueError(f"incompatible process identities in {u}")
        units.setdefault(u,{}).setdefault(j["pair"],{})[j["orientation"]]={r["arm"]:r["wall_ms"] for r in obj["rows"]}
    pred=json.loads((HERE.parent/"predictions.json").read_text())
    predictions={(r["m"],r["n"]):r for r in pred["predictions"]}
    rows=[]
    for unit,(m,_,n) in cells().items():
        pairs=[p for p in units.get(unit,{}).values() if len(p)==2]
        for shape,a in (("small",ARMS[3]),("large",ARMS[4])):
            ratios=[math.sqrt((p["forward"]["PULLW_SLT"]/p["forward"][a])*
                              (p["reverse"]["PULLW_SLT"]/p["reverse"][a])) for p in pairs]
            result=decide(ratios,1.03)
            expected=predictions[m,n][shape+"_direction"]
            measured={"candidate":"in_place","baseline":"pull"}.get(result,result)
            if len(pairs)<3:
                score="incomplete"
            elif expected=="no_direction":
                score="unscored"
            elif measured in ("tie","undecided"):
                score="unresolved"
            else:
                score="hit" if measured==expected else "miss"
            rows.append(dict(unit=unit,n=n,m=m,config=shape,matched_training_geometry=historical(unit),
                             observed_pull_over_direct=ratios,median_ratio=median(ratios) if len(ratios)==3 else None,
                             predicted_pull_over_direct=predictions[m,n][shape+"_pull_over_direct"],
                             expected=expected,measured=measured,score=score))
    out=folder/"summary.json"
    tmp=out.with_suffix(".tmp")
    count=sum(len(p) for u in units.values() for p in u.values())
    tmp.write_text(json.dumps(dict(total=120,completed=count,comparisons=rows),indent=2)+"\n")
    tmp.replace(out)
    return count


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    ap.add_argument("--check")
    a=ap.parse_args()
    if a.check:
        j=next(j for j in queue() if j["process"]==a.check)
        validate(json.loads((a.folder/filename(j)).read_text()),j)
    else:
        print(summarize(a.folder),"/ 120 complete processes")
