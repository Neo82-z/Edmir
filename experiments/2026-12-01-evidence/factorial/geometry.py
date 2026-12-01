from contextvars import ContextVar
import csv
import itertools
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
WARPS = ContextVar("projection_warps", default=None)
SNAPSHOTS = ("QWEN35_PREFILL", "GLM_PREFILL", "DSV2L_PREFILL", "QWEN35_DECODE", "GLM_DECODE", "DSV2L_DECODE")
POLICY = {"warmup":20, "timed":100}


class ProjectionLaunch:
    """Change only num_warps in the original project_rows dispatch during graph capture."""
    def __init__(self, original):
        self.original = original

    def __getitem__(self, grid):
        fn = self.original[grid]

        def issue(*args, **kwargs):
            forced = WARPS.get()
            if forced is not None:
                kwargs["num_warps"] = forced
            return fn(*args, **kwargs)
        return issue


def arms():
    result = [("PULL_BLAS_R", "PULL_BLAS_R", None)]
    settings = [(*cfg, 8) for cfg in itertools.product((16,64), (256,512), (1,8))]
    settings.append((16,256,8,4))
    for m, n, q, warps in settings:
        for prefix in ("D_GATHER", "BNEW_GATHER"):
            base = f"{prefix}{m}_Q{q}_G{n//128}_K64_W_R"
            result.append((f"{base}@warps{warps}", base, warps))
    return result


def queue():
    jobs = []
    for unit in SNAPSHOTS:
        for pair in (1, 2, 3):
            for ori in ("forward", "reverse"):
                jobs.append(dict(process=f"F{len(jobs)+1:04d}", unit=unit, pair=pair, orientation=ori))
    return jobs


def filename(j):
    return f"{j['process']}-{j['unit']}-p{j['pair']}-{j['orientation']}.json"


if __name__ == "__main__":
    rows = queue()
    writer = csv.DictWriter(sys.stdout, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
