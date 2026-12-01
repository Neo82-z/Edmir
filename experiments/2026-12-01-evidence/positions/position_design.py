"""Single-process diagnostic units for repetition at every original submission slot."""
from pathlib import Path
import csv
import hashlib
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SUBMISSION = HERE.parent / "submission"
sys.path.insert(0, str(SUBMISSION))
from design import MODELS, POLICY, is_grid, key, queue as original_queue, variants

SCHEMA = "edmir.repeated-position-diagnostic.v1"
FIELDS = ("process", "unit", "original_process", "arm", "mode", "positions")
PINNED = HERE / "SOURCE_SHA256"


def jobs():
    original = {j["unit"]: j for j in original_queue() if j["pair"] == 1 and j["orientation"] == "forward"}
    units = [m + "_PREFILL" for m in MODELS] + [m + "_M0008" for m in MODELS]
    rows = []
    for pos, unit in enumerate(units, 1):
        arm, mode = ("SLT", "eager") if is_grid(unit) else ("PULL_BLAS_R", "graph")
        rows.append(dict(process=f"P{pos:04d}", unit=unit, original_process=original[unit]["process"],
                         arm=arm, mode=mode, positions=len(variants(unit))))
    return rows


def filename(j):
    return f"{j['process']}-{j['unit']}.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_sources():
    entries = {}
    for line in PINNED.read_text().splitlines():
        expected, relative = line.split("  ", 1)
        if digest(ROOT / relative) != expected:
            raise ValueError(f"frozen source differs: {relative}")
        entries[relative] = expected
    return entries


if __name__ == "__main__":
    writer = csv.DictWriter(sys.stdout, FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(jobs())
