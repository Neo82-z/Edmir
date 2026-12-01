"""Exercise all twelve adapted entry points and reject changed captured row geometry."""
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
import extend


def main():
    seen=[]
    original=(extend.base.UNIT,extend.driver.UNIT,extend.checks.SNAPSHOT_SHA)
    with TemporaryDirectory() as tmp:
        for unit,spec in extend.UNITS.items():
            assert len(spec["destination_rows"])==8 and min(spec["destination_rows"])>0
            with extend.bind(unit):
                assert extend.checks.SNAPSHOT_SHA==extend.driver.SNAPSHOT_SHA==spec["sha256"]
                assert extend.base.UNIT==extend.driver.UNIT==unit
                assert extend.driver.sources()==extend.checks.sources()==extend.source_identity()
                for j in extend.queue(unit):
                    old=next(x for x in extend.driver.submission.queue()
                             if (x["unit"],x["pair"],x["orientation"])==(unit,j["pair"],j["orientation"]))
                    out=Path(tmp)/extend.base.filename(j)
                    def startup():
                        assert sys.argv[sys.argv.index("--process")+1]==old["process"]
                        extend.driver.submission.measure(old,None,None,None,None,None)
                    def verify(job,*args):
                        assert job==j and args[-1]==out
                        seen.append(job["process"])
                    with patch.object(extend.driver.submission,"main",startup),patch.object(extend.driver,"perform",verify),\
                         patch.object(sys,"argv",["overlap.py","--process",j["process"],"--out",str(out)]):
                        extend.driver.main()
                    workload=[dict(rank=i,source_rows=spec["source_rows_each_rank"],routed_rows=n,
                                   hidden_width=spec["hidden_width"],projection_width=spec["projection_width"],expert_slices=[])
                              for i,n in enumerate(spec["destination_rows"])]
                    with patch.object(extend,"RAW_VALIDATE",lambda *a:None):
                        extend.validate({"workload_by_rank":workload},j)
                        bad=deepcopy(workload);bad[0]["routed_rows"]+=1
                        try:extend.validate({"workload_by_rank":bad},j)
                        except ValueError:pass
                        else:raise AssertionError("changed rows passed")
            assert (extend.base.UNIT,extend.driver.UNIT,extend.checks.SNAPSHOT_SHA)==original
    assert len(seen)==len(set(seen))==12
    print("PASS twelve real adapter entry points, distinct registrations, per-rank geometry negatives and restored GLM bindings")


if __name__=="__main__":main()
