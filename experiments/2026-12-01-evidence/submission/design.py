"""Frozen, cell-major submission-mode queue. No CUDA imports."""
from pathlib import Path
import csv
import sys

HERE = Path(__file__).resolve().parent
MODELS = ("GLM", "QWEN35", "DSV2L")
GRID = ("SLT", "PULLW_SLT", "PULLR_SLT", "D_MRG16_Q8_G2_K64_W")
SNAPSHOT = ("BNEW_BLAS_R", "PULL_BLAS_R")
SEEDS = ("20261127", "20261128", "20261129")
POLICY = {"warmup": 20, "timed": 100}
SCHEMA = "edmir.submission-modes.v1"
FIELDNAMES = ("process", "unit", "pair", "rep", "orientation")


def is_grid(unit):
    return "_M" in unit


def variants(unit):
    arms = GRID if is_grid(unit) else SNAPSHOT
    return [(arm, mode) for arm in arms for mode in (("eager",) if arm == "SLT" else ("graph", "eager"))]


def key(arm, mode):
    return f"{arm}@{mode}"


def queue():
    small = [f"{model}_M{m:04d}" for m in (1, 8) for model in MODELS]
    captures = [f"{model}_{phase}" for model in MODELS for phase in ("DECODE", "PREFILL")]
    large = [f"{model}_M{m:04d}" for m in (64, 256, 1024) for model in MODELS]
    units = small + captures + large
    jobs = []
    for unit in units:
        for pair, seed in enumerate(SEEDS, 1):
            for orientation in ("forward", "reverse"):
                jobs.append(dict(process=f"S{len(jobs)+1:04d}", unit=unit, pair=pair,
                                 rep=seed if is_grid(unit) else str(pair), orientation=orientation))
    return jobs


def filename(job):
    return f"{job['process']}-{job['unit']}-p{job['pair']}-{job['orientation']}.json"


if __name__ == "__main__":
    writer = csv.DictWriter(sys.stdout, FIELDNAMES, lineterminator="\n")
    writer.writeheader()
    writer.writerows(queue())
