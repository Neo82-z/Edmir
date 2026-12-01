"""Run the archived accuracy-screened cuBLASLt tuner on one exact new (8M,K,N)."""
import argparse
import json
import math
from pathlib import Path
import sys

from matrix import HERE, cells, historical

E=HERE.parents[2]
sys.path.insert(0,str(E/"2026-11-23-replay"))


def validate(choice, unit, gate_sha, library_sha, uuids):
    from make_design import sha
    from balanced import __file__ as tuner_source
    if choice.get("schema")!="edmir.grid-local-choice.v1" or choice.get("shape") != list(cells()[unit]):
        raise ValueError("tuning shape mismatch")
    if (choice.get("gate_sha256"),choice.get("library_sha256"),choice.get("uuids"),
        choice.get("tuner_sha256")) != (gate_sha,library_sha,uuids,sha(Path(tuner_source))):
        raise ValueError("tuning environment differs from the measurement")
    choices = choice["cells"][unit]
    if len(choices) != 8:
        raise ValueError("missing rank-specific tuning")
    for r in choices:
        ok = [x for x in r["algorithms"] if "event_ms" in x]
        if not ok or r["selected"] != min(ok,key=lambda x:x["event_ms"])["algorithm"]:
            raise ValueError("no validated, fastest exact-shape choice")
        best=next(x for x in ok if x["algorithm"]==r["selected"])
        if not 0 <= best["scaled_max_err"] <= .02 or not (math.isfinite(best["event_ms"]) and best["event_ms"] > 0):
            raise ValueError("invalid tuning candidate")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unit",choices=list(cells()),required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--gate",type=Path,default=Path("/receipts/gate.json"))
    ap.add_argument("--library",type=Path,default=Path("/work/libedmir_replay.so"))
    a=ap.parse_args()
    if historical(a.unit):
        ap.error("this exact cell must reuse its archived choices")
    from make_design import sha
    import balanced
    from replay import gpu_session, hardware, inventory, spread, write_json
    hardware(a.gate)
    uuids=inventory()
    frozen=json.loads((E/"2026-11-26-peer-read-probe"/"validate_pull_slt.json").read_text())
    if sha(a.library)!=frozen["library_sha256"]:
        raise ValueError("wrong cuBLASLt bridge")
    with gpu_session(uuids) as (rank,device,group):
        path=balanced.BalancedPaths(a.unit,"tune-only",cells()[a.unit],rank,device,a.library,None)
        try:
            r=path.tune()
        finally:
            path.close()
        ranked=spread(r,group)
        choice=dict(schema="edmir.grid-local-choice.v1", shape=list(cells()[a.unit]), uuids=uuids,
                    library_sha256=sha(a.library), gate_sha256=sha(a.gate), tuner_sha256=sha(Path(balanced.__file__)),
                    cells={a.unit:ranked})
        validate(choice,a.unit,sha(a.gate),sha(a.library),uuids)
        if rank==0:
            write_json(a.out,choice)


if __name__=="__main__":
    main()
