from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from matrix import HERE, ARMS, cells, historical, queue
sys.path.insert(0,str(HERE.parent))
import cpu_preflight
from report_grid import summarize

if __name__=="__main__":
    import torch
    import torch.distributed._symmetric_memory
    cpu_preflight.triton_stub()
    cpu_preflight.variants=lambda unit:[(arm,"eager" if arm=="SLT" else "graph") for arm in ARMS]
    with TemporaryDirectory() as d:
        cpu_preflight.run(True,Path(d))
        assert summarize(Path(d))==0
    from tune import validate
    import balanced
    from make_design import sha
    u="N1536_M0008"
    choice=dict(schema="edmir.grid-local-choice.v1",shape=list(cells()[u]),uuids=list(range(8)),gate_sha256="gate",
                library_sha256="library",tuner_sha256=sha(Path(balanced.__file__)),cells={u:[
                    dict(selected="a",algorithms=[dict(algorithm="a",event_ms=.3,scaled_max_err=.001)]) for _ in range(8)]})
    validate(choice,u,"gate","library",list(range(8)))
    choice["shape"][2]=2048
    try:
        validate(choice,u,"gate","library",list(range(8)))
    except ValueError:
        pass
    else:
        raise AssertionError("wrong-width tuning record was accepted")
    assert len(cells())==20 and sum(historical(u) for u in cells())==9 and len(queue())==120
    assert subprocess.check_output([sys.executable,HERE/"matrix.py"])==(HERE/"queue.csv").read_bytes()
    print("20 exact shapes, 9 archived/11 require fresh tuning, 120 fresh processes")
