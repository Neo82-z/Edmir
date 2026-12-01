"""Validate process receipts; report complete pairs and submission-mode contrasts."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

from design import HERE, POLICY, SCHEMA, filename, is_grid, key, queue, variants

sys.path.insert(0, str(HERE.parent.parent / "2026-11-27-confirm"))
from judge import decide


def validate(data, job):
    if data["schema"] != SCHEMA or data["job"] != job or data["policy"] != POLICY:
        raise ValueError(f"receipt identity/policy mismatch: {job}")
    expected = variants(job["unit"])
    if job["orientation"] == "reverse":
        expected.reverse()
    rows = data["rows"]
    if [(r["arm"], r["mode"]) for r in rows] != expected:
        raise ValueError("formal arm/mode order mismatch")
    if len(set(data["identity"]["uuids"])) != 8:
        raise ValueError("missing eight GPU identities")
    for row in rows:
        arm, mode = row["arm"], row["mode"]
        label = key(arm, mode)
        checks = data["admission"][label]
        if [r["rank"] for r in checks] != list(range(8)) or not all(r["passed"] for r in checks):
            raise ValueError("missing admission")
        for rank in checks:
            if (rank["nonfinite"] != 0 or not 0 <= rank["scaled_max_err"] <= .02 or
                    rank["copy_exact"] is not (None if arm.startswith("D_") else True)):
                raise ValueError("incorrect numerical/copy admission")
        for field in ("wall_ms_by_rank", "enqueue_ms_by_rank"):
            samples = row[field]
            if (len(samples) != 8 or any(len(r) != POLICY["timed"] for r in samples) or
                    any(not (math.isfinite(t) and t > 0) for r in samples for t in r)):
                raise ValueError(f"invalid {field}")
        if row["wall_ms"] != median(max(ts) for ts in zip(*row["wall_ms_by_rank"])):
            raise ValueError("wall summary differs from rank samples")
        calls = data["diagnostics"][label]
        if len(calls) != 8:
            raise ValueError("missing call trace ranks")
        for trace in calls:
            names = [c["call"] for c in trace]
            if (not trace or names[-1] != "final_synchronize" or
                    any(c["elapsed_ns"] < 0 for c in trace) or
                    names.count("cuda_graph_replay") != int(mode == "graph")):
                raise ValueError(f"invalid host call trace: {label} {names}")
            if arm in ("SLT", "BNEW_BLAS_R") and names.count("all_to_all_single") != 1:
                raise ValueError("missing collective")
            if arm.startswith(("PULL", "D_")) and names.count("peer_barrier") != 2:
                raise ValueError("missing publish/release")
            if is_grid(job["unit"]):
                if arm.endswith("SLT") and names.count("cuBLASLt") != 1:
                    raise ValueError("missing grid GEMM")
                if mode == "eager":
                    required = {"PULLW_SLT": {"copy_rows": 1}, "PULLR_SLT": {"copy_block": 8},
                                "D_MRG16_Q8_G2_K64_W": {"project_rows": 1, "merge_parts": 1}}
                    if any(names.count(k) != n for k, n in required.get(arm, {}).items()):
                        raise ValueError("missing eager kernel launch")


def contrasts(unit):
    if is_grid(unit):
        stage = key("SLT", "eager")
        return [(arm, stage, key(arm, "graph"), stage, key(arm, "eager"))
                for arm in ("PULLW_SLT", "PULLR_SLT", "D_MRG16_Q8_G2_K64_W")]
    return [("PULL_BLAS_R", key("BNEW_BLAS_R", "graph"), key("PULL_BLAS_R", "graph"),
             key("BNEW_BLAS_R", "eager"), key("PULL_BLAS_R", "eager"))]


def paired(rows):
    return {label: math.sqrt(rows["forward"][label] * rows["reverse"][label]) for label in rows["forward"]}


def write_csv(path, records, columns):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)


def summarize(folder):
    units = defaultdict(lambda: defaultdict(dict))
    coverage = defaultdict(list)
    host = []
    ids = defaultdict(set)
    for job in queue():
        unit = job["unit"]
        file = folder / filename(job)
        if not file.exists():
            coverage[unit].append(job["process"])
            continue
        data = json.loads(file.read_text())
        validate(data, job)
        ids[unit].add(json.dumps(data["identity"], sort_keys=True))
        units[unit][job["pair"]][job["orientation"]] = {
            key(r["arm"], r["mode"]): r["wall_ms"] for r in data["rows"]}
        for arm_mode, traces in data["diagnostics"].items():
            for rank, trace in enumerate(traces):
                for index, call in enumerate(trace):
                    host.append(dict(process=job["process"], unit=unit, pair=job["pair"],
                                     orientation=job["orientation"], arm_mode=arm_mode, rank=rank,
                                     ordinal=index+1, call=call["call"], host_us=call["elapsed_ns"]/1000))
    summary = []
    for unit in dict.fromkeys(job["unit"] for job in queue()):
        if len(ids[unit]) > 1:
            raise ValueError(f"mixed implementation / input configuration or hardware identity in {unit}")
        pairs = [paired(p) for p in units[unit].values() if len(p) == 2]
        for arm, bg, cg, be, ce in contrasts(unit):
            graph = [p[bg]/p[cg] for p in pairs]
            eager = [p[be]/p[ce] for p in pairs]
            delta_g = [p[bg]-p[cg] for p in pairs]
            delta_e = [p[be]-p[ce] for p in pairs]
            shares = [(g-e)/g if g > 0 else None for g, e in zip(delta_g, delta_e)]
            summary.append(dict(unit=unit, arm=arm, complete_pairs=len(pairs),
                                graph_baseline=bg, eager_baseline=be,
                                graph_ratios=graph, eager_ratios=eager,
                                graph_outcome=decide(graph, 1.03), eager_outcome=decide(eager, 1.03),
                                median_graph_ratio=median(graph) if len(pairs)==3 else None,
                                median_eager_ratio=median(eager) if len(pairs)==3 else None,
                                graph_gain_ms=delta_g, eager_gain_ms=delta_e, share_of_graph_gain=shares,
                                median_share=median(shares) if len(pairs)==3 and None not in shares else None,
                                sealed_expectation=(is_grid(unit) and int(unit.split("_M")[1]) <= 8
                                                    and arm == "PULLW_SLT"), missing=coverage[unit]))
    report = {"completed_processes": sum(len(p) for u in units.values() for p in u.values()),
              "total_processes": len(queue()), "comparisons": summary}
    path = folder / "summary.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)
    write_csv(folder / "host-calls.csv", host, ("process", "unit", "pair", "orientation", "arm_mode",
                                               "rank", "ordinal", "call", "host_us"))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", help="check just one process before resuming")
    args = parser.parse_args()
    if args.check:
        job = next(j for j in queue() if j["process"] == args.check)
        validate(json.loads((args.folder / filename(job)).read_text()), job)
    else:
        print(summarize(args.folder)["completed_processes"], "/", len(queue()), "processes")
