"""Verify per-rank evidence and reconstruct complete-cell, order-balanced comparisons."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

from geometry import HERE, POLICY, arms, filename, queue

sys.path.insert(0, str(HERE.parent.parent / "2026-11-27-confirm"))
from judge import decide


def validate(data, job):
    if data["schema"] != "edmir.snapshot-factorial.v1" or data["job"] != job or data["policy"] != POLICY:
        raise ValueError("mismatched receipt")
    names = [label for label, _, _ in arms()]
    if job["orientation"] == "reverse":
        names.reverse()
    if [r["label"] for r in data["rows"]] != names or len(set(data["identity"]["uuids"])) != 8:
        raise ValueError("incorrect arm order or GPU identities")
    for row in data["rows"]:
        label = row["label"]
        ranks = data["admission"][label]
        if [r["rank"] for r in ranks] != list(range(8)) or not all(
            r["passed"] and r["nonfinite"] == 0 and 0 <= r["scaled_max_err"] <= .02
            and r["copy_exact"] is (True if label == "PULL_BLAS_R" else None) for r in ranks):
            raise ValueError("incorrect admission")
        for scope in (["full"] if label == "PULL_BLAS_R" else ["full", "resident"]):
            s = row[scope]
            for metric in ("wall_ms", "device_ms"):
                raw = s[metric+"_by_rank"]
                if len(raw) != 8 or any(len(rank) != 100 for rank in raw):
                    raise ValueError(f"{label}: missing samples")
                if any(not math.isfinite(t) or t <= 0 for rank in raw for t in rank):
                    raise ValueError(f"{label}: invalid samples")
                if s[metric] != median(max(ts) for ts in zip(*raw)):
                    raise ValueError(f"{label}: sample/median mismatch")


def summarize(folder):
    by_unit = {}
    identities = {}
    for job in queue():
        file = folder / filename(job)
        if file.exists():
            obj = json.loads(file.read_text())
            validate(obj, job)
            unit = job["unit"]
            ident = json.dumps(obj["identity"],sort_keys=True)
            if identities.setdefault(unit, ident) != ident:
                raise ValueError("mixed input, hardware or implementation")
            pair = by_unit.setdefault(unit, {}).setdefault(job["pair"], {})
            pair[job["orientation"]] = {r["label"]: r for r in obj["rows"]}

    reports = []
    for unit in dict.fromkeys(j["unit"] for j in queue()):
        pairs = [p for p in by_unit.get(unit, {}).values() if len(p)==2]
        for remote, _, _ in arms():
            if not remote.startswith("D_GATHER"):
                continue
            local = remote.replace("D_GATHER", "BNEW_GATHER", 1)
            for base, candidate, scope, metric in (("PULL_BLAS_R", remote, "full", "wall_ms"),
                                                   (local, remote, "full", "wall_ms"),
                                                   (remote, local, "resident", "device_ms"),
                                                   (remote, local, "resident", "wall_ms")):
                def paired(p, label):
                    return math.sqrt(p["forward"][label][scope][metric]*p["reverse"][label][scope][metric])
                bg = [paired(p,base) for p in pairs]
                cg = [paired(p,candidate) for p in pairs]
                ratios = [b/c for b,c in zip(bg,cg)]
                reports.append(dict(unit=unit, baseline=base, candidate=candidate, scope=scope, metric=metric,
                                    pairs=len(ratios), ratios=ratios, baseline_ms=bg, candidate_ms=cg,
                                    median_ratio=median(ratios) if len(ratios)==3 else None,
                                    verdict=decide(ratios,1.03)))
    count = sum(len(p) for u in by_unit.values() for p in u.values())
    out = folder / "summary.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(total=36,completed=count,comparisons=reports),indent=2)+"\n")
    tmp.replace(out)
    return count


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--check")
    a = ap.parse_args()
    if a.check:
        job = next(j for j in queue() if j["process"] == a.check)
        validate(json.loads((a.folder/filename(job)).read_text()), job)
    else:
        print(summarize(a.folder),"/ 36 complete processes")
