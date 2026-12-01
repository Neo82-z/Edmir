"""Run one frozen factorial orientation on the archived snapshot paths."""
import argparse
import json
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

from geometry import HERE, POLICY, WARPS, ProjectionLaunch, arms, filename, queue
sys.path.insert(0, str(HERE.parent / "submission"))
from measure import PROBE, REPLAY, references


class ResidentConsumer:
    """Workload for the prepositioned comparison. All input placement precedes replay.timed."""
    def __init__(self, paths, graph):
        self.paths, self.graph = paths, graph

    def run(self, arm, mark):
        self.graph.replay()

    def counts(self, arm):
        return {"rows": len(self.paths.output)}


def arm_graphs(path, group):
    from balanced import ConsumerGraphs
    from replay import spread
    path.materialize(path.hidden, True)
    captured = {}
    for label, base, warp in arms():
        token = WARPS.set(warp)
        try:
            graph = ConsumerGraphs(path.torch, lambda error: spread(error, group))
            graph.prepare({base: path.consumer(base)}, group=base)
            if graph.launch_mode(base) != "graph":
                raise RuntimeError(f"{label} capture failed: {graph.errors}")
            captured[label] = graph
        finally:
            WARPS.reset(token)
    return captured


def admission(path, base, row_expected, ref):
    from snapshots import correctness
    if base == "PULL_BLAS_R":
        path.blas_rows.fill_(float("nan"))
        path.blas_out.fill_(float("nan"))
    else:
        path.output.fill_(float("nan"))
    result = path.canonical(base, path.run(base))
    err, nonfinite = correctness(result, ref)
    exact = (None if base != "PULL_BLAS_R" else
             path.torch.equal(path.blas_rows.view(path.torch.int16), row_expected.view(path.torch.int16)))
    return dict(rank=path.rank, scaled_max_err=err, nonfinite=nonfinite, copy_exact=exact,
                passed=bool(err is not None and err <= .02 and not nonfinite and exact is not False))


def summary(samples):
    wall = [s["host"] for s in samples]
    event = [s["event"] for s in samples]
    return dict(wall_ms=statistics.median(max(ts) for ts in zip(*wall, strict=True)),
                device_ms=statistics.median(max(ts) for ts in zip(*event, strict=True)),
                wall_ms_by_rank=wall, device_ms_by_rank=event)


def measure(job, path, group, timer, identity, outfile):
    from replay import spread, write_json
    old = path.graphs
    try:
        graphs = arm_graphs(path, group)
        ordering = arms() if job["orientation"] == "forward" else arms()[::-1]
        expected_rows, ref = references(path, False)
        checks = {}
        for label, base, _ in ordering:
            path.graphs = graphs[label]
            checks[label] = spread(admission(path, base, expected_rows, ref), group)
            if not all(r["passed"] for r in checks[label]):
                raise ValueError(f"{label} failed: {checks[label]}")
        del expected_rows, ref
        rows = []
        for label, base, _ in ordering:
            path.graphs = graphs[label]
            ranks = timer(path, POLICY, base, group)
            rows.append({"label":label, "full":summary(ranks)})
        # Materialize **once**, then keep all rows immutable. Both consumers use the
        # same outer rank barrier and synchronize-to-completion timer; the measured
        # call contains just the same projection/merge graph for each address table.
        path.materialize(path.hidden, True)
        path.resident_handle.barrier(0, 60_000)
        path.torch.cuda.synchronize()
        for (label, base, _), row in zip(ordering, rows, strict=True):
            if base != "PULL_BLAS_R":
                resident = ResidentConsumer(path, graphs[label].graphs[base])
                row["resident"] = summary(timer(resident, POLICY, base, group))
        if path.rank == 0:
            write_json(outfile, dict(schema="edmir.snapshot-factorial.v1", job=job, policy=POLICY,
                                     identity=identity, admission=checks, rows=rows))
    finally:
        path.graphs = old


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--process", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gate", type=Path, default=Path("/receipts/gate.json"))
    ap.add_argument("--run", type=Path, default=Path("/work/run"))
    ap.add_argument("--capture", type=Path, default=Path("/capture"))
    a = ap.parse_args()
    job = next((j for j in queue() if j["process"]==a.process), None)
    if job is None or a.out.name != filename(job):
        ap.error("unknown process or mismatched result filename")
    import replay
    import snapshot_variants as driver
    import variant_kernels
    from make_design import sha
    unit = job["unit"]
    identity = dict(gate_sha256=sha(a.gate), uuids=replay.inventory(),
                    snapshot=json.loads((a.run/"RUN.json").read_text())["inputs"][unit+":real"],
                    sha256={p.name:sha(p) for p in
                            (HERE/"snapshot.py", HERE/"geometry.py", HERE/"queue.csv",
                             HERE/"predictions.json", HERE.parent/"submission"/"measure.py",
                             Path(driver.__file__), PROBE/"variant_kernels.py", REPLAY/"balanced.py",
                             REPLAY/"replay.py", REPLAY/"snapshots.py")})
    timer = replay.timed
    class Done(Exception):
        pass

    def prepared(path, _policy, _arm, group):
        measure(job, path, group, timer, identity, a.out)
        raise Done()
    directory = a.capture / unit.split("_")[0] / "workers" / "snapshots"
    argv = [driver.__file__, "--gate", str(a.gate), "--unit", unit, "--run", str(a.run),
            "--snapshots", str(directory), "--arms", "D_Q1_G2_R", "--orientation", "forward",
            "--out", str(a.out.with_suffix(".unused"))]
    with patch.object(sys, "argv", argv), patch.object(replay, "timed", prepared), \
         patch.object(variant_kernels, "project_rows", ProjectionLaunch(variant_kernels.project_rows)):
        try:
            driver.main()
        except Done:
            return
    raise RuntimeError("registered preparation arm did not pass")


if __name__ == "__main__":
    main()
