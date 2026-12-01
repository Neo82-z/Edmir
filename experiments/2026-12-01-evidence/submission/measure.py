#!/usr/bin/env python3
"""Measure an orientation on the original initialized eight-rank replay paths."""
import argparse
import json
from pathlib import Path
import statistics
import sys
from unittest.mock import patch

from design import HERE, POLICY, SCHEMA, filename, is_grid, key, queue, variants
from diagnose import host_calls

EXPERIMENTS = HERE.parent.parent
REPLAY = EXPERIMENTS / "2026-11-23-replay"
PROBE = EXPERIMENTS / "2026-11-26-peer-read-probe"
sys.path[:0] = [str(REPLAY), str(PROBE)]


def references(path, grid):
    import torch
    from snapshots import reference

    if grid:
        path.dist.all_to_all_single(path.recv, path.send)
        rows = path.recv.clone()
        return rows, rows.float() @ path.weight.float().T
    original = []
    for src, size in enumerate(path.sizes):
        buf = path.hidden if src == path.rank else path.hidden.new_empty((size, path.hidden.shape[1]))
        if size:
            path.dist.broadcast(buf, src=src)
        original.append(buf)
    canonical = reference(original, path.weight, path.routes, path.rank)
    # Enumerate the capture's routes in expert order directly; do not use the pull offsets.
    pieces = []
    for expert in range(len(path.routes[0][path.rank])):
        for src, routes in enumerate(path.routes):
            tokens = [token for token, _ in routes[path.rank][expert]]
            if tokens:
                pieces.append(original[src].index_select(0, torch.tensor(tokens, device=path.device)))
    shape = (0, path.hidden.shape[1])
    return (torch.cat(pieces) if pieces else path.hidden.new_empty(shape)), canonical


def check(path, arm, grid, expected_rows, expected_output):
    import torch
    from snapshots import correctness

    if grid:
        dest = path.recv if arm == "SLT" or arm.startswith("PULL") else None
        out = path.out
    else:
        dest, out = path.blas_rows, path.blas_out
    if dest is not None:
        dest.fill_(float("nan"))
    out.fill_(float("nan"))
    result = path.run(arm)
    if not grid:
        result = path.canonical(arm, result)
    error, nonfinite = correctness(result, expected_output, dtype=out.dtype)
    matches = dest is None or torch.equal(dest.view(torch.int16), expected_rows.view(torch.int16))
    return dict(rank=path.rank, copy_exact=bool(matches) if dest is not None else None,
                scaled_max_err=error, nonfinite=nonfinite,
                passed=bool(matches and error is not None and error <= .02 and nonfinite == 0))


def measure(job, paths, group, timer, identity, output):
    from balanced import ConsumerGraphs
    from replay import spread, write_json

    unit = job["unit"]
    grid = is_grid(unit)
    ordered = variants(unit)
    captured = paths.graphs
    eager = ConsumerGraphs(paths.torch, None)
    modes = {"graph": captured, "eager": eager}
    try:
        paths.prepare_graphs([arm for arm, mode in ordered if mode == "graph"])
        missing = [arm for arm, mode in ordered if mode == "graph" and captured.launch_mode(arm) != mode]
        if missing:
            raise RuntimeError(f"requested graph unavailable for {missing}: {captured.errors}")
        if job["orientation"] == "reverse":
            ordered = ordered[::-1]
        expected_rows, expected_output = references(paths, grid)
        admissions = {}
        for arm, mode in ordered:
            paths.graphs = modes[mode]
            assert paths.graphs.launch_mode(arm) == mode
            checks = spread(check(paths, arm, grid, expected_rows, expected_output), group)
            admissions[key(arm, mode)] = checks
            if not all(entry["passed"] for entry in checks):
                raise ValueError(f"{unit} {arm}@{mode} admission: {checks}")
        del expected_rows, expected_output
        rows = []
        for arm, mode in ordered:
            paths.graphs = modes[mode]
            samples = timer(paths, POLICY, arm, group)
            hosts = [rank["host"] for rank in samples]
            ranks_max = [max(it) for it in zip(*hosts, strict=True)]
            rows.append(dict(arm=arm, mode=mode, wall_ms=statistics.median(ranks_max),
                             wall_ms_by_rank=hosts, enqueue_ms_by_rank=[rank["enqueue"] for rank in samples]))
        # Timed loops have all returned before the first individual call is instrumented.
        diagnostics = {}
        for arm, mode in ordered:
            paths.graphs = modes[mode]
            diagnostics[key(arm, mode)] = spread(host_calls(paths, arm), group)
        if paths.rank == 0:
            write_json(output, dict(schema=SCHEMA, job=job, policy=POLICY, identity=identity,
                                    admission=admissions, rows=rows, diagnostics=diagnostics))
    finally:
        paths.graphs = captured


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--process", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gate", type=Path, default=Path("/receipts/gate.json"))
    ap.add_argument("--slt", type=Path, default=Path("/work/slt.json"))
    ap.add_argument("--library", type=Path, default=Path("/work/libedmir_replay.so"))
    ap.add_argument("--run", type=Path, default=Path("/work/run"))
    ap.add_argument("--capture", type=Path, default=Path("/capture"))
    a = ap.parse_args()
    jobs = {job["process"]: job for job in queue()}
    if a.process not in jobs:
        ap.error("unknown process identifier")
    job = jobs[a.process]
    if a.out.name != filename(job):
        ap.error("result filename must agree with the sealed process")
    import replay
    from make_design import sha

    unit = job["unit"]
    identity = dict(gate_sha256=sha(a.gate), uuids=replay.inventory())
    if is_grid(unit):
        import consumer_variants as driver
        frozen = json.loads((PROBE / "validate_pull_slt.json").read_text())
        identity.update(slt_sha256=sha(a.slt), library_sha256=sha(a.library))
        if (identity["slt_sha256"], identity["library_sha256"]) != (frozen["source_sha256"], frozen["library_sha256"]):
            raise ValueError("grid requires original full node B tuning record and bridge")
        driver_args = ["--slt", str(a.slt), "--library", str(a.library), "--rep", job["rep"], "--arms", "SLT"]
    else:
        import snapshot_variants as driver
        identity["snapshot"] = json.loads((a.run / "RUN.json").read_text())["inputs"][unit + ":real"]
        directory = a.capture / unit.split("_")[0] / "workers" / "snapshots"
        driver_args = ["--run", str(a.run), "--snapshots", str(directory), "--arms", "D_Q1_G2_R"]
    files = [Path(driver.__file__), PROBE / "variant_kernels.py", REPLAY / "balanced.py",
             REPLAY / "replay.py", REPLAY / "snapshots.py", HERE / "measure.py",
             HERE / "design.py", HERE / "diagnose.py", HERE / "queue.csv"]
    identity["sha256"] = {p.name: sha(p) for p in files}
    timer = replay.timed
    finished = False

    class Finished(Exception):
        pass

    def prepared(paths, _policy, _arm, group):
        nonlocal finished
        measure(job, paths, group, timer, identity, a.out)
        finished = True
        raise Finished()

    # As in the archived pull validator, intercept only the driver's entry into
    # measurement. Its original runtime, preparation and path methods are reused.
    argv = [driver.__file__, "--unit", unit, "--orientation", "forward", "--gate", str(a.gate),
            "--out", str(a.out.with_suffix(".unused")), *driver_args]
    with patch.object(sys, "argv", argv), patch.object(replay, "timed", prepared):
        try:
            driver.main()
        except Finished:
            pass
    if not finished:
        raise RuntimeError("archive driver failed to admit its preparation arm")


if __name__ == "__main__":
    main()
