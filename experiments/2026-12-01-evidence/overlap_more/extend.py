"""Bind the frozen GLM overlap diagnostic to two named original prefill snapshots."""
import argparse
import csv
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ORIGINAL=HERE.parent/"overlap"
sys.path.insert(0,str(ORIGINAL))
import protocol as base
import overlap as driver
import check_overlap as checks

UNITS=json.loads((HERE/"units.json").read_text())
SCOPE="exploratory follow-up after observing GLM overlap results"
RAW_VALIDATE=checks.validate


def source_identity():
    identities=base.sources()
    for line in (HERE/"SOURCE_SHA256").read_text().splitlines():
        expected,name=line.split("  ",1)
        if base.sha(ROOT/name)!=expected:
            raise ValueError(f"extension source identity differs: {name}")
        if name in identities and identities[name]!=expected:
            raise ValueError(f"conflicting original identity: {name}")
        identities[name]=expected
    return identities


def queue(unit):
    return [dict(process=f"{UNITS[unit]['prefix']}{2*(p-1)+i+1:04d}",unit=unit,pair=p,orientation=o,
                 study_scope=SCOPE) for p in range(1,4) for i,o in enumerate(("forward","reverse"))]


def validate(data,job,gate=None):
    RAW_VALIDATE(data,job,gate)
    spec=UNITS[job["unit"]]
    for i,w in enumerate(data["workload_by_rank"]):
        if (w["rank"],w["source_rows"],w["routed_rows"],w["hidden_width"],w["projection_width"])!=(
            i,spec["source_rows_each_rank"],spec["destination_rows"][i],spec["hidden_width"],spec["projection_width"]):
            raise ValueError("source geometry differs from original snapshot")
        if any(not 0<=s[2]<spec["experts_each_rank"] for s in w["expert_slices"]):
            raise ValueError("expert exceeds captured local dimension")


@contextmanager
def bind(unit):
    """Change input registration, diagnostic identifiers and provenance only."""
    spec=UNITS[unit]
    with ExitStack() as ctx:
        for mod,changes in ((base,{"UNIT":unit}),
                            (driver,{"UNIT":unit,"SNAPSHOT_SHA":spec["sha256"],"jobs":lambda:queue(unit),"sources":source_identity}),
                            (checks,{"SNAPSHOT_SHA":spec["sha256"],"jobs":lambda:queue(unit),"sources":source_identity,"validate":validate})):
            for name,value in changes.items():
                ctx.enter_context(patch.object(mod,name,value))
        yield


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("queue","measure","report"))
    parser.add_argument("--unit",choices=UNITS)
    parser.add_argument("--process")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--gate",type=Path)
    args=parser.parse_args()
    if args.action=="queue":
        writer=csv.DictWriter(sys.stdout,("process","unit","pair","orientation","study_scope"),lineterminator="\n")
        writer.writeheader()
        for unit in UNITS:writer.writerows(queue(unit))
        return
    if not args.unit or not args.out:parser.error("--unit and --out are required")
    if args.process and args.process not in {j["process"] for j in queue(args.unit)}:parser.error("incorrect process identity")
    source_identity()
    with bind(args.unit):
        if args.action=="report":
            checks.report(args.out,args.gate,args.process)
        else:
            if not args.process:parser.error("--process is required for measure")
            argv=[driver.__file__,"--process",args.process,"--out",str(args.out)]
            with patch.object(sys,"argv",argv):driver.main()


if __name__=="__main__":
    main()
