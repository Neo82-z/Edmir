#!/usr/bin/env python3
"""Publish independently exportable model-phase manifests as soon as all ranks commit."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import socket
from tempfile import NamedTemporaryFile
import time

from capture_extension import SCHEMA as SIDECAR_SCHEMA, BOUNDARY

HERE = Path(__file__).resolve().parent


def digest(path):
    total = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            total.update(chunk)
    return total.hexdigest()


def atomic_json(path, data):
    with NamedTemporaryFile("w", dir=path.parent, prefix=path.name + ".", suffix=".partial", delete=False) as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")
        tmp = Path(out.name)
    os.replace(tmp, path)


def begin(attempt, model, gate_path):
    gate = json.loads(gate_path.read_text())
    if gate.get("verdict") != "PASS" or len(set(gate.get("gpu_uuids", []))) != 8:
        raise ValueError("eight-rank hardware qualification required")
    note = dict(schema="edmir.routed-capture-attempt.v1", model=model, node=socket.gethostname(),
                gate_sha256=digest(gate_path), gpu_uuids=gate["gpu_uuids"], driver=gate["driver"],
                boundary=BOUNDARY, source_sha256={p.name: digest(p) for p in HERE.iterdir()
                if p.suffix in (".py", ".sh")}, created_unix=time.time())
    atomic_json(attempt / "attempt.json", note)


def freeze(attempt, model, phase):
    unit = f"{model}_{phase}"
    ready = attempt / (unit + ".ready.json")
    if ready.is_file():
        return True
    workers = attempt / model / "workers"
    stems = [(workers / "snapshots" / unit / f"rank-{rank}", workers / "full-routed" / unit / f"rank-{rank}")
             for rank in range(8)]
    if not all(stem.with_suffix(".json").is_file() for pair in stems for stem in pair):
        return False
    specs = HERE.parents[1] / "2026-11-23-replay/design/snapshots.csv"
    with specs.open() as f:
        spec = next(s for s in csv.DictReader(f) if s["snapshot_id"] == unit)
    files = {}
    # All paths in this record are relative to the attempt directory so it can
    # move from the GPU host to the CPU holder without rewriting any identity.
    def add(path):
        item = dict(bytes=path.stat().st_size, sha256=digest(path))
        files[str(path.relative_to(attempt))] = item
        return item["sha256"]
    add(attempt / "attempt.json")
    add(attempt / model / "capture-config.json")
    session = None
    for rank, pair in enumerate(stems):
        base_stem, side_stem = pair
        base = json.loads(base_stem.with_suffix(".json").read_text())
        side = json.loads(side_stem.with_suffix(".json").read_text())
        identity = (base["run_id"], base["step"], base["source_lock_sha256"], base["request_sha256"],
                    tuple(base["padded_sizes"]))
        if session and session != identity:
            raise ValueError("capture mixes rank identities")
        session = identity
        if (base["schema"] != "edmir.gate-up-snapshot.v3" or side["schema"] != SIDECAR_SCHEMA
                or side["boundary"] != BOUNDARY or base["snapshot"] != unit or base["rank"] != rank
                or base["layer"] != int(spec["layer_index"]) or base["phase"] != spec["category"]
                or base["phase_ordinal"] != int(spec["step_ordinal"]) or base["model"] != spec["model"]
                or base["model_revision"] != spec["model_revision"]
                or any(base[k] != side[k] for k in ("rank", "run_id", "step", "snapshot", "layer",
                                                   "source_lock_sha256", "request_sha256"))):
            raise ValueError(f"{unit} rank {rank}: source/sidecar identity mismatch")
        if (add(base_stem.with_suffix(".pt")) != base["snapshot_sha256"]
                or base["snapshot_sha256"] != side["gate_up_sha256"]
                or add(base_stem.with_suffix(".json")) != side["gate_up_receipt_sha256"]
                or add(side_stem.with_suffix(".pt")) != side["payload_sha256"]):
            raise ValueError(f"{unit} rank {rank}: invalid file digest")
        add(side_stem.with_suffix(".json"))
    atomic_json(ready, dict(schema="edmir.routed-moe-capture.v4", unit=unit, rank_count=8,
                run_id=session[0], step=session[1], files=files, validation="file identities and metadata",
                fp32_reference="run validate_cpu.py on the CPU holder"))
    return True


def verify(ready):
    spec = json.loads(ready.read_text())
    if spec["schema"] != "edmir.routed-moe-capture.v4" or spec["rank_count"] != 8:
        raise ValueError("unknown or incomplete capture")
    for path, data in spec["files"].items():
        rel = Path(path)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("invalid capture path")
        stored = ready.parent / rel
        if stored.stat().st_size != data["bytes"] or digest(stored) != data["sha256"]:
            raise ValueError(f"file changed: {rel}")
    print(f"{spec['unit']}: {len(spec['files'])} file digests verified")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    for mode in ("begin", "watch", "finalize"):
        c = sub.add_parser(mode)
        c.add_argument("attempt", type=Path)
        c.add_argument("model", choices=("DSV2L", "GLM", "QWEN35"))
        if mode == "begin":
            c.add_argument("gate", type=Path)
    sub.add_parser("verify").add_argument("ready", type=Path)
    a = ap.parse_args()
    if a.mode == "begin":
        begin(a.attempt, a.model, a.gate)
    elif a.mode == "verify":
        verify(a.ready)
    else:
        while True:
            done = [freeze(a.attempt, a.model, p) for p in ("PREFILL", "DECODE")]
            if all(done):
                break
            if a.mode == "finalize":
                raise ValueError(f"missing complete capture: {done}")
            time.sleep(3)
