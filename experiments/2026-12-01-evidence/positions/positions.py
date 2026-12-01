"""Replay one fixed production arm in every wall-time position of the original experiment."""
import argparse
from pathlib import Path
import statistics
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

from position_design import (HERE, PINNED, POLICY, SCHEMA, digest, filename, is_grid, jobs, key,
                             original_queue, variants, verified_sources)
import measure as submission


def measure_positions(job, original, paths, group, timer, identity, output):
    from balanced import ConsumerGraphs
    from replay import spread, write_json

    unit = job["unit"]
    slots = variants(unit)
    captured = paths.graphs
    modes = {"graph": captured, "eager": ConsumerGraphs(paths.torch, None)}
    arm, mode = job["arm"], job["mode"]
    try:
        # Keep capture and pre-timing admissions in their original forward order.
        paths.prepare_graphs([a for a, m in slots if m == "graph"])
        expected_rows, reference = submission.references(paths, is_grid(unit))
        admission = {}
        for a, m in slots:
            paths.graphs = modes[m]
            if paths.graphs.launch_mode(a) != m:
                raise RuntimeError(f"requested {a}@{m} unavailable on rank {paths.rank}")
            one = submission.check(paths, a, is_grid(unit), expected_rows, reference)
            one["resolved_mode"] = paths.graphs.launch_mode(a)
            ranks = spread(one, group)
            if not all(c["passed"] for c in ranks):
                raise ValueError(f"{unit} admission failed for {a}@{m}: {ranks}")
            admission[key(a, m)] = ranks
        del expected_rows, reference
        rows = []
        paths.graphs = modes[mode]
        for pos, (slot_arm, slot_mode) in enumerate(slots, 1):
            actual = paths.graphs.launch_mode(arm)
            if actual != mode:
                raise RuntimeError(f"{unit} position {pos} resolved to {actual}")
            samples = timer(paths, POLICY, arm, group)
            host = [r["host"] for r in samples]
            rows.append(dict(position=pos, original_slot=key(slot_arm, slot_mode), arm=arm, mode=actual,
                             wall_ms=statistics.median(max(x) for x in zip(*host, strict=True)),
                             wall_ms_by_rank=host, enqueue_ms_by_rank=[r["enqueue"] for r in samples],
                             device_ms_by_rank=[r["event"] for r in samples]))
        if paths.rank == 0:
            manifest = verified_sources()
            write_json(output, dict(schema=SCHEMA, purpose="diagnostic", job=job, original_job=original,
                                    policy=POLICY, identity=identity, sources=manifest, manifest_sha256=digest(PINNED),
                                    admission=admission, rows=rows))
    finally:
        paths.graphs = captured


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--process", choices=[j["process"] for j in jobs()], required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    job = next(j for j in jobs() if j["process"] == a.process)
    if a.out.name != filename(job):
        ap.error("unexpected diagnostic filename")
    verified_sources()
    old = next(j for j in original_queue() if j["process"] == job["original_process"])

    def prepared(original, paths, group, timer, identity, output):
        if original != old:
            raise ValueError("underlying submission job changed")
        measure_positions(job, old, paths, group, timer, identity, a.out)

    # The archived entry point owns real asset/hardware checks and eight-rank initialization.
    with TemporaryDirectory() as tmp:
        argv = [submission.__file__, "--process", old["process"], "--out", str(Path(tmp)/submission.filename(old))]
        with patch.object(sys, "argv", argv), patch.object(submission, "measure", prepared):
            submission.main()


if __name__ == "__main__":
    main()
