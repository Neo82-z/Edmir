"""Offline structural and receipt regression checks; no samples from this test are experiments."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from design import HERE, POLICY, SCHEMA, filename, is_grid, key, queue, variants
from results import summarize, validate


def fake(job):
    modes = variants(job["unit"])
    if job["orientation"] == "reverse":
        modes.reverse()
    rows, diag, checks = [], {}, {}
    for arm, mode in modes:
        label = key(arm, mode)
        t = 2.0 if arm in ("SLT", "BNEW_BLAS_R") else (1.1 if mode == "eager" else 1.0)
        rows.append(dict(arm=arm, mode=mode, wall_ms=t, wall_ms_by_rank=[[t]*100]*8,
                         enqueue_ms_by_rank=[[0.5]*100]*8))
        checks[label] = [dict(rank=r, passed=True, scaled_max_err=0., nonfinite=0,
                              copy_exact=None if arm.startswith("D_") else True) for r in range(8)]
        if arm in ("SLT", "BNEW_BLAS_R"):
            calls = ["all_to_all_single"]
        else:
            calls = ["peer_barrier", "peer_barrier"]
        if mode == "graph":
            calls.append("cuda_graph_replay")
        elif arm == "PULLW_SLT":
            calls.append("copy_rows")
        elif arm == "PULLR_SLT":
            calls.extend(["copy_block"]*8)
        elif arm.startswith("D_"):
            calls.extend(["project_rows", "merge_parts"])
        if is_grid(job["unit"]) and arm.endswith("SLT"):
            calls.append("cuBLASLt")
        calls.append("final_synchronize")
        diag[label] = [[dict(call=c, elapsed_ns=10) for c in calls] for _ in range(8)]
    return dict(schema=SCHEMA, job=job, policy=POLICY, rows=rows, admission=checks,
                diagnostics=diag, identity={"uuids": list(range(8))})


def main():
    jobs = queue()
    assert len(jobs) == len({j["process"] for j in jobs}) == 126
    assert len({j["unit"] for j in jobs}) == 21
    assert sum(is_grid(j["unit"]) for j in jobs) == 90
    generated = subprocess.check_output([sys.executable, HERE / "design.py"])
    assert generated == (HERE / "queue.csv").read_bytes()
    for job in jobs:
        validate(fake(job), job)
    broken = fake(jobs[0])
    broken["rows"][0]["wall_ms"] += 1
    try:
        validate(broken, jobs[0])
    except ValueError:
        pass
    else:
        raise AssertionError("accepted wrong wall median")
    with TemporaryDirectory() as dst:
        folder = Path(dst)
        for j in jobs[:5]:
            (folder / filename(j)).write_text(json.dumps(fake(j)))
        partial = summarize(folder)
        first = partial["comparisons"][0]
        assert first["complete_pairs"] == 2 and first["eager_outcome"] == "incomplete"
        j = jobs[5]
        (folder / filename(j)).write_text(json.dumps(fake(j)))
        first = summarize(folder)["comparisons"][0]
        assert first["complete_pairs"] == 3 and first["eager_outcome"] == "candidate"
        assert abs(first["median_share"] - 0.1) < 1e-12
        assert first["sealed_expectation"]
    print("PASS: 126 process identities, queue, all grid/snapshot modes, rank/host checks, ratio and partial-cell accounting")


if __name__ == "__main__":
    main()
