"""Check payload arithmetic and exercise all selected arms with the archive's CPU emulator."""
import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from nvlink import delta

HERE = Path(__file__).resolve().parent


def check_delta():
    base = {"gpus": {f"gpu-{r}": {str(i): dict(tx_kib=4, rx_kib=3, tx_sample_us=10, rx_sample_us=10)
                                  for i in range(12)} for r in range(8)}}
    end = copy.deepcopy(base)
    for g in end["gpus"].values():
        for l in g.values():
            l.update(tx_kib=9, rx_kib=5, tx_sample_us=20, rx_sample_us=20)
    value = delta(base, end, 2)["gpu-0"]
    assert value["tx_bytes_per_iteration"] == 12 * 5 * 1024 / 2
    assert value["rx_bytes_per_iteration"] == 12 * 2 * 1024 / 2
    for field, bad in [("tx_sample_us", 0), ("rx_kib", 1)]:
        broken = copy.deepcopy(end)
        broken["gpus"]["gpu-0"]["0"][field] = bad
        try:
            delta(base, broken, 2)
        except ValueError:
            continue
        raise AssertionError("invalid counter accepted")


def emulate(unit, arms):
    sys.path.insert(0, str(HERE.parent / "correctness"))
    # Import the same host-only Triton shim and archived eight-rank emulator.
    import importlib.util
    spec = importlib.util.spec_from_file_location("snapshot_cpu_fixture", HERE.parent / "correctness/cpu_check.py")
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    import balanced
    import cpu_emulation
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        slt = tmp / "slt.json"
        slt.write_text(json.dumps({"cells": {unit: [{"selected": "01"}] * 8}}))
        out = tmp / "emulation.json"
        # Keep expert width/model names, but bound all tensor sizes for CPU runs.
        n = {"GLM": 48, "DSV2L": 44, "QWEN35": 16}[unit.split("_")[0]]
        argv = ["emu", "variants", "--unit", unit, "--gate", str(tmp / "dummy-gate"), "--slt", str(slt),
                "--library", "cpu-only", "--arms", ",".join(arms), "--orientation", "forward",
                "--rep", "20261127", "--out", str(out)]
        (tmp / "dummy-gate").touch()
        with patch.object(sys, "argv", argv), patch.object(balanced, "cells", return_value={unit: (2, 64, n)}):
            cpu_emulation.main()
        data = json.loads(out.read_text())
        assert {k for k, result in data["admission"].items() if result["status"] == "ok"} == set(arms)
        print(f"{unit}: all {len(arms)} CPU emulated arm admissions passed", flush=True)


if __name__ == "__main__":
    design = json.loads((HERE / "queue.json").read_text())
    check_delta()
    if len(sys.argv) == 1:
        for unit in design["units"]:
            subprocess.run([sys.executable, __file__, unit], check=True)
    else:
        emulate(sys.argv[1], design["arms"])
