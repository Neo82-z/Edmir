"""CPU fixtures for the v4 sidecar hooks, complete expert arithmetic, row layouts and combine."""
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import torch
import torch.nn.functional as F

from capture_extension import capture_down, save_output
from validate_cpu import compare, reference, sha
from freeze import freeze, verify
from make_design import ROOT
from snapshots import snapshot_spec


def other_layout(srcs, exts, layout):
    # Three delivery/output layouts. Each materialized assignment retains its
    # (source, token, top-k slot); the same return-and-sum code serves every path.
    local = len(srcs[0]["expert_weights"])
    slots = [s["hidden"].new_zeros((len(ext["live_source_token_index"]), s["ids"].shape[1],
                                      s["hidden"].shape[1]), dtype=torch.float32) for s, ext in zip(srcs, exts)]
    for owner in range(8):
        rows = []
        for src, (s, slot_buf) in enumerate(zip(srcs, slots)):
            for token, experts in enumerate(s["ids"][:len(slot_buf)].tolist()):
                for slot, e in enumerate(experts):
                    if e // local == owner:
                        rows.append((src, token, slot, e % local))
        if layout in ("pull", "inplace-regroup"):
            rows.sort(key=lambda r: (r[3], r[0], r[1], r[2]))
        else:
            rows.sort(key=lambda r: (r[0], r[3], r[1], r[2]))
        # Keep the tiny reference independently row-oriented: the normal CPU
        # verifier batches by expert within each source using matrix products.
        for src, token, slot, e in rows:
            hidden = srcs[src]["hidden"][token].float()
            a, b = srcs[owner]["expert_weights"][e].float().mv(hidden).chunk(2)
            y = exts[owner]["down_weights"][e].float().mv(F.silu(a) * b)
            slots[src][token, slot] = y
    return [(s["router_weights"][:len(v), :, None] * v).sum(1) for s, v in zip(srcs, slots)]


def hooks_and_projection(model, top_k, local, phase):
    rng = torch.Generator().manual_seed(top_k * local)
    k, mid = 8, 6
    live = [(2 if phase == "DECODE" else 12) + rank % 3 for rank in range(8)]
    sizes = [count + rank % 2 for rank, count in enumerate(live)]
    srcs, exts = [], []
    for rank in range(8):
        ids = [[(rank * local + token * 3 + slot * 13) % (8 * local) for slot in range(top_k)]
               for token in range(sizes[rank])]
        rweights = torch.rand((sizes[rank], top_k), generator=rng).softmax(dim=-1)
        w = lambda shape: torch.randn(shape, generator=rng).mul(.3).bfloat16()
        srcs.append(dict(hidden=w((sizes[rank], k)), expert_weights=w((local, 2 * mid, k)),
                         ids=torch.tensor(ids), router_weights=rweights))
        exts.append(dict(down_weights=w((local, k, mid)), live_source_token_index=torch.arange(live[rank])))
    expected = reference(srcs, exts)
    for layout in ("staging", "pull", "inplace-regroup", "inplace-indexed-down"):
        for a, b in zip(other_layout(srcs, exts, layout), expected):
            torch.testing.assert_close(a, b, atol=.00001, rtol=.00001)
    all_weights = torch.cat([src["router_weights"] for src in srcs])
    with TemporaryDirectory() as tmp:
        attempt = Path(tmp)
        out = attempt / model / "workers"
        out.mkdir(parents=True)
        (attempt / "attempt.json").write_text("{}")
        (out.parent / "capture-config.json").write_text("{}")
        save = lambda path, data: path.write_text(json.dumps(data))
        unit = model + "_" + phase
        spec = snapshot_spec(ROOT / "design", unit)
        for rank, (src, ext, target) in enumerate(zip(srcs, exts, expected)):
            fields = dict(rank=rank, run_id="synthetic-test", snapshot=unit, layer=spec["layer"], step=8)
            primary = out / "snapshots" / unit / f"rank-{rank}"
            primary.parent.mkdir(parents=True, exist_ok=True)
            torch.save(src, primary.with_suffix(".pt"))
            save(primary.with_suffix(".json"), dict(schema="edmir.gate-up-snapshot.v3", **fields,
                 model=spec["model"], model_revision=spec["revision"], padded_sizes=sizes,
                 phase=spec["phase"], phase_ordinal=spec["ordinal"], source_lock_sha256="a"*64, request_sha256="b"*64, tokens=list(range(live[rank])),
                 snapshot_sha256=sha(primary.with_suffix(".pt"))))
            layer = NS(activation="silu", apply_router_weight_on_input=False, layer_id=spec["layer"],
                       runner=NS(shared_experts=object() if rank % 2 else None))
            state = NS(rank=rank, out=out, config={"run_id": fields["run_id"]}, torch=torch,
                       current={"sizes": sizes, "snapshot": unit, "step": 8})
            args = dict(B=ext["down_weights"], A=torch.zeros((sum(sizes)*top_k, mid), dtype=torch.bfloat16),
                        C=torch.zeros((sum(sizes),top_k,k),dtype=torch.bfloat16), top_k=1, mul_routed_weight=True,
                        compute_type=NS(name="bf16"), topk_weights=all_weights, config={}, sorted_token_ids=torch.zeros(1),
                        expert_ids=torch.zeros(1), num_tokens_post_padded=torch.zeros(1))
            capture_down(state, layer, args, dict(down=(k, mid)), top_k)
            y = torch.zeros_like(src["hidden"])
            y[:len(target)] = target.bfloat16()
            result = (torch.full_like(y, 99), y) if rank % 2 else y
            save_output(state, layer, result, sha, save)
            payload = torch.load(out / "full-routed" / unit / f"rank-{rank}.pt", weights_only=True)
            assert torch.equal(payload["native_routed_output"], y)
            exts[rank] = payload
        assert freeze(attempt, model, phase)
        marker = attempt / (unit + ".ready.json")
        verify(marker)
        with (out / "full-routed" / unit / "rank-0.pt").open("ab") as changed:
            changed.write(b"unexpected")
        try:
            verify(marker)
        except ValueError:
            pass
        else:
            raise AssertionError("changed transfer accepted")
        assert all(r["passed"] for r in compare(srcs, exts))
        exts[0]["native_routed_output"][0] += 8
        assert not compare(srcs, exts)[0]["passed"]
    print(f"{unit}: eight source ranks, sidecar identity, routed-only target, four layout simulations and wrong-output control passed")


if __name__ == "__main__":
    torch.set_num_threads(1)
    for model, top_k, local in (("GLM", 4, 8), ("QWEN35", 8, 32), ("DSV2L", 6, 8)):
        for phase in ("DECODE", "PREFILL"):
            hooks_and_projection(model, top_k, local, phase)
