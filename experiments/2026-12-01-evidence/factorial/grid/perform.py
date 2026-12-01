"""One exact-shape, accuracy-admitted predictor-validation orientation using production paths."""
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

from matrix import HERE, ARMS, POLICY, cells, filename, historical, queue
sys.path.insert(0,str(HERE.parents[1]/"submission"))
from measure import PROBE, REPLAY, references, check
from tune import validate as validate_tune


def run(job,path,group,timer,identity,out):
    from replay import spread,write_json
    from statistics import median
    arms=ARMS if job["orientation"]=="forward" else ARMS[::-1]
    path.prepare_graphs(arms)
    if any(path.graphs.launch_mode(a)!=("eager" if a=="SLT" else "graph") for a in arms):
        raise ValueError(f"capture failed: {path.graphs.errors}")
    inputs,ref=references(path,True)
    checks={}
    for arm in arms:
        checks[arm]=spread(check(path,arm,True,inputs,ref),group)
        if not all(c["passed"] for c in checks[arm]):
            raise ValueError(f"failed numerical admission {job['unit']} {arm}, {checks[arm]}")
    del inputs,ref
    rows=[]
    for arm in arms:
        ranks=timer(path,POLICY,arm,group)
        host=[r["host"] for r in ranks]
        ev=[r["event"] for r in ranks]
        rows.append(dict(arm=arm, mode=path.graphs.launch_mode(arm),wall_ms_by_rank=host,
                         device_ms_by_rank=ev,wall_ms=median(max(ts) for ts in zip(*host,strict=True))))
    if path.rank==0:
        write_json(out,dict(schema="edmir.prediction-grid.v1",job=job,policy=POLICY,identity=identity,
                            shape=list(cells()[job["unit"]]),admission=checks,rows=rows))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--process",required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--slt",type=Path,required=True)
    ap.add_argument("--gate",type=Path,default=Path("/receipts/gate.json"))
    ap.add_argument("--library",type=Path,default=Path("/work/libedmir_replay.so"))
    a=ap.parse_args()
    jobs={j["process"]:j for j in queue()}
    job=jobs[a.process]
    if a.out.name != filename(job):
        ap.error("wrong receipt filename")
    from make_design import sha
    import balanced,consumer_variants as driver,replay
    unit=job["unit"]
    frozen=json.loads((PROBE/"validate_pull_slt.json").read_text())
    uuids=replay.inventory()
    lib=sha(a.library)
    if lib != frozen["library_sha256"]:
        raise ValueError("bridge SHA-256 mismatch")
    if historical(unit):
        if sha(a.slt)!=frozen["source_sha256"] or balanced.cells(REPLAY/"design")[unit] != cells()[unit]:
            raise ValueError("original shape / choices differ")
    else:
        validate_tune(json.loads(a.slt.read_text()),unit,sha(a.gate),lib,uuids)
    identity=dict(uuids=uuids,gate_sha256=sha(a.gate),slt_sha256=sha(a.slt),library_sha256=lib,
                  tuning_source="historical exact shape" if historical(unit) else "new exact shape",
                  sha256={p.name:sha(p) for p in (HERE/"matrix.py",HERE/"queue.csv",HERE/"perform.py",HERE/"tune.py",
                     HERE.parent/"predictions.json",HERE.parents[1]/"submission"/"measure.py",Path(driver.__file__),
                     PROBE/"variant_kernels.py",REPLAY/"replay.py",REPLAY/"balanced.py")})
    timer=replay.timed
    class Done(Exception):
        pass
    def prepared(path,_policy,_first,group):
        run(job,path,group,timer,identity,a.out)
        raise Done()
    argv=[driver.__file__,"--unit",unit,"--orientation","forward","--arms","SLT","--rep",job["rep"],
          "--slt",str(a.slt),"--library",str(a.library),"--gate",str(a.gate),"--out",str(a.out.with_suffix(".unused"))]
    with patch.object(sys,"argv",argv), patch.object(balanced,"cells",lambda _:cells()), patch.object(replay,"timed",prepared):
        try:
            driver.main()
        except Done:
            return
    raise RuntimeError("registered initialization failed")


if __name__=="__main__":
    main()
