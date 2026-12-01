"""Load linked gate/up and complete routed-expert captures; check original live tokens in FP32."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from capture_extension import SCHEMA, BOUNDARY

REPLAY = Path(__file__).resolve().parents[2] / "2026-11-23-replay"
sys.path.insert(0, str(REPLAY))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(workers, unit):
    from snapshots import load_receipts, snapshot_spec, validate_alignment
    from make_design import ROOT

    records = load_receipts(workers / "snapshots", ROOT / "design", unit)
    spec = snapshot_spec(ROOT / "design", unit)
    sources, extras = [], []
    for rank, primary in enumerate(records):
        base = workers / "snapshots" / unit / f"rank-{rank}"
        side = workers / "full-routed" / unit / f"rank-{rank}"
        note = json.loads(side.with_suffix(".json").read_text())
        keys = ("rank", "run_id", "snapshot", "layer", "step", "source_lock_sha256", "request_sha256")
        if (any(primary[key] != note[key] for key in keys) or note["schema"] != SCHEMA
                or note["boundary"] != BOUNDARY or note["gate_up_receipt_sha256"] != sha(base.with_suffix(".json"))
                or not primary["snapshot_sha256"] == note["gate_up_sha256"] == sha(base.with_suffix(".pt"))
                or note["payload_sha256"] != sha(side.with_suffix(".pt"))):
            raise ValueError(f"{unit} rank {rank}: inconsistent source/sidecar identity")
        get = lambda p: torch.load(p.with_suffix(".pt"), weights_only=True, map_location="cpu", mmap=True)
        src, extra = get(base), get(side)
        live = len(primary["tokens"])
        padded = primary["padded_sizes"][rank]
        if (src["hidden"].shape != (padded, spec["k"]) or src["hidden"].dtype != torch.bfloat16
                or src["expert_weights"].shape != (spec["local"], spec["n"], spec["k"])
                or src["expert_weights"].dtype != torch.bfloat16 or src["ids"].shape != (padded, spec["top_k"])
                or src["ids"].dtype not in (torch.int32, torch.int64)
                or src["router_weights"].shape != src["ids"].shape or src["router_weights"].dtype != torch.float32
                or src["ids"].lt(0).any() or src["ids"].ge(spec["experts"]).any()
                or src["ids"][:live].sort(dim=1).values.diff(dim=1).eq(0).any()
                or not torch.isfinite(src["router_weights"][:live]).all()
                or extra["down_weights"].shape != (spec["local"], spec["k"], spec["n"] // 2)
                or extra["down_weights"].dtype != torch.bfloat16
                or extra["native_routed_output"].shape != (padded, spec["k"])
                or extra["native_routed_output"].dtype != torch.bfloat16
                or not torch.equal(extra["live_source_token_index"], torch.arange(live, dtype=torch.int64))):
            raise ValueError(f"{unit} rank {rank}: invalid routed capture")
        validate_alignment(extra["down_alignment"], note["down_config"], sum(primary["padded_sizes"]) * spec["top_k"], spec["local"])
        sources.append(src)
        extras.append(extra)
    return sources, extras


def reference(sources, extras):
    # Read original routes token by token position. Evaluate ordinary gated
    # expert MLPs in FP32 and sum each token's weighted expert contributions.
    local = len(sources[0]["expert_weights"])
    output = []
    for src, extra in zip(sources, extras, strict=True):
        live = len(extra["live_source_token_index"])
        hidden = src["hidden"][:live].float()
        ids = src["ids"][:live]
        weights = src["router_weights"][:live]
        y = torch.zeros_like(hidden)
        for expert in ids.unique().tolist():
            owner, index = divmod(expert, local)
            token, slot = (ids == expert).nonzero(as_tuple=True)
            gate_up = hidden[token] @ sources[owner]["expert_weights"][index].float().T
            gate, up = gate_up.chunk(2, dim=-1)
            value = (F.silu(gate) * up) @ extras[owner]["down_weights"][index].float().T
            y.index_add_(0, token, value * weights[token, slot, None])
        output.append(y)
    return output


def compare(sources, extras):
    from snapshots import correctness

    torch.set_float32_matmul_precision("highest")
    results = []
    with torch.inference_mode():
        for rank, (target, record) in enumerate(zip(reference(sources, extras), extras, strict=True)):
            result = record["native_routed_output"][:len(target)]
            err, nonfinite = correctness(result, target)
            results.append(dict(rank=rank, live_tokens=len(target), scaled_max_err=err, nonfinite=nonfinite,
                                passed=nonfinite == 0 and err is not None and err <= .02))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("workers", type=Path)
    ap.add_argument("unit")
    ap.add_argument("--identity-only", action="store_true", help="verify file identities and geometry only")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    src, ext = load(args.workers, args.unit)
    ranks = None if args.identity_only else compare(src, ext)
    status = "identity-only" if ranks is None else "pass" if all(r["passed"] for r in ranks) else "fail"
    temp = args.out.with_suffix(".partial")
    temp.write_text(json.dumps(dict(unit=args.unit, status=status, boundary=BOUNDARY, ranks=ranks), indent=2) + "\n")
    temp.replace(args.out)
    sys.exit(1 if status == "fail" else 0)
