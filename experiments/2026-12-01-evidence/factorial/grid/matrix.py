"""Frozen prediction-grid dimensions and independent process orientations."""
import csv
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STANDARD = {3072:"GLM", 1024:"QWEN35", 2816:"DSV2L"}
SEEDS = ("20261127","20261128","20261129")
ARMS = ("SLT", "PULLW_SLT", "PULLR_SLT", "D_MRG16_Q8_G2_K64_W", "D_MRG64_Q1_G4_K64_W")
POLICY = dict(warmup=20,timed=100)


def cells():
    result = {}
    # New widths come first to retain genuinely unseen geometries on a short lease.
    for n in (1536,2048,1024,2816,3072):
        for m in (8,64,1024,4096):
            result[f"{STANDARD.get(n, f'N{n}')}_M{m:04d}"] = (m,2048,n)
    return result


def historical(unit):
    m, _, n = cells()[unit]
    return m != 4096 and n in STANDARD


def queue():
    jobs = []
    for unit in cells():
        for pair, seed in enumerate(SEEDS,1):
            for orientation in ("forward","reverse"):
                jobs.append(dict(process=f"G{len(jobs)+1:04d}",unit=unit,pair=pair,rep=seed,orientation=orientation))
    return jobs


def filename(j):
    return f"{j['process']}-{j['unit']}-p{j['pair']}-{j['orientation']}.json"


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--source":
        print("archive" if historical(sys.argv[2]) else "tune")
    else:
        jobs=queue()
        w=csv.DictWriter(sys.stdout, jobs[0], lineterminator="\n")
        w.writeheader()
        w.writerows(jobs)
