"""Package the selected Node C records from the verified export. Python 3.10+."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED


# Counts describe this completed run, including the single incomplete submission cell.
SELECTION = [
    ("full-layer-processes/*/*/measure-*/receipt.json", 36, "sublayer"),
    ("results/results/submission/out/S*.json", 73, "submission"),
    ("results/results/factorial/out/F*.json", 18, "factorial"),
    ("results/results/prediction-grid/out/G*.json", 66, "prediction-grid"),
    ("results/results/extra-layers/C*.json", 48, "additional-layers"),
    ("results/results/positions/out/P*.json", 6, "position-diagnostic"),
    ("results/results/overlap/out/O*.json", 6, "overlap-diagnostic"),
    ("results/results/overlap-more/*/out/X*.json", 12, "additional-overlap-diagnostic"),
    ("results/results/overlap/out/summary.json", 1, "overlap-summary"),
    ("results/results/overlap-more/*/out/summary.json", 2, "overlap-summary"),
    ("results/evidence/counters/level1-*/*_M1024-*.json", 21, "link-counters"),
    ("results/evidence/correctness/*.json", 6, "correctness"),
    ("results/evidence/full-layer/*/*/smoke-*/receipt.json", 6, "sublayer-smoke"),
    ("results/evidence/full-layer/*/*/references/ready.json", 6, "reference-digests"),
    ("results/results/prediction-grid/choices/*.json", 11, "grid-tuning"),
    ("results/receipts/phase-admission/*-DECODE.json", 4, "phase-admission"),
    ("results/receipts/phase-admission/*-PREFILL.json", 4, "phase-admission"),
    ("results/receipts/gate.json", 1, "hardware"),
    ("results/receipts/nccl-ep-readiness.json", 1, "nccl-ep-gate"),
    ("nccl-ep-check/official-v2.30.4-make-sm80.json", 1, "build-gate"),
    ("nccl-ep-check/official-initial-make-sm80.json", 1, "build-gate"),
    ("lease-final.json", 1, "export-check"),
    ("remote-sha256.json", 1, "original-export-index"),
]


def digest(b):
    return hashlib.sha256(b).hexdigest()


def encode(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def project(kind, raw, indexed):
    if kind == "export-check":
        return dict(instance_type=raw["instance_type"],
                    pre_deletion_exports=raw["pre_deletion_exports"]), "scientific export and hardware fields"
    if kind == "hardware":
        out = {k: raw[k] for k in ("schema", "verdict", "driver", "runtime", "gpu_uuids")}
        checks = raw["a100_checks"]
        out["a100_checks"] = {k: checks[k] for k in ("topology","p2p_read","p2p_write","verdict")}
        out["a100_checks"]["fields"] = {k: checks["fields"][k] for k in
                                        ("index", "name", "memory.total", "mig.mode.current")}
        return out, "hardware and software checks"
    if kind == "phase-admission":
        out = {k:v for k,v in raw.items() if k not in
               {"output", "original_completion", "original_collector_log"}}
        if "phases" in out:
            for row in out["phases"].values():
                row.pop("cpu_receipt", None)
        return out, "phase admission without storage paths"
    if kind == "build-gate":
        return {k:raw[k] for k in ("git_ref","exit","stderr","files_sha256")}, "upstream build identification and outcome"
    if kind == "nccl-ep-gate":
        return {k:raw[k] for k in ("schema","status","benchmark_executed","dispatch_timing_ms",
                                   "combine_timing_ms","correctness_checks_run","gate_sha256","devices","evidence")}, "compatibility check and device ranks"
    if kind == "original-export-index":
        return {key:raw[key] for key in sorted(indexed)}, "original checksums for released on-node records"
    return raw, ""


def on_node_key(path):
    if path.startswith("full-layer-processes/"):
        return "evidence/full-layer/" + path.removeprefix("full-layer-processes/")
    if path.startswith("results/"):
        return path.removeprefix("results/")
    return None


def build(raw, out):
    original_index = json.loads((raw / "remote-sha256.json").read_bytes())
    devices = json.loads((raw / "results/receipts/gate.json").read_bytes())["gpu_uuids"]
    if len(devices) != 8 or len(set(devices)) != 8:
        raise ValueError("unexpected device registration")
    selected = {}
    for pattern, count, group in SELECTION:
        paths = sorted(raw.glob(pattern))
        if len(paths) != count:
            raise ValueError(f"{pattern}: expected {count}, found {len(paths)}")
        for path in paths:
            name = path.relative_to(raw).as_posix()
            if name in selected:
                raise ValueError(f"duplicate {name}")
            selected[name] = group
    indexed = {key for name in selected if (key := on_node_key(name)) is not None}
    files = {}
    archive = out / "node-c-receipts.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for name, group in sorted(selected.items()):
            source = (raw / name).read_bytes()
            original = digest(source)
            key = on_node_key(name)
            if key is not None and original_index[key] != original:
                raise ValueError(f"archival checksum mismatch: {name}")
            data, change = project(group, json.loads(source), indexed)
            before_rank_labels = encode(data) if change else source
            public = before_rank_labels
            for rank, uuid in enumerate(devices):
                if uuid.encode() in public:
                    public = public.replace(uuid.encode(), f"node-c-rank-{rank}".encode())
            if public != before_rank_labels:
                change = (change + "; " if change else "") + "GPU UUIDs replaced by registered rank labels"
            if re.search(rb"GPU-[a-fA-F0-9]{8}-|/(?:Users|home|root|srv|private|tmp)/|BEGIN [A-Z ]*PRIVATE KEY", public):
                raise ValueError(f"unexpected operational metadata in {name}")
            entry = ZipInfo(name, date_time=(2026,12,1,0,0,0))
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, public, compress_type=ZIP_DEFLATED, compresslevel=6)
            files[name] = dict(original_sha256=original, public_sha256=digest(public),
                               transformation=change or "unchanged", group=group)
    manifest = dict(schema="edmir.publication-manifest.v1", archive=archive.name,
                    archive_sha256=digest(archive.read_bytes()), files=files)
    (out / "publication-manifest.json").write_bytes(encode(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("verified_export", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    build(args.verified_export, args.output)
