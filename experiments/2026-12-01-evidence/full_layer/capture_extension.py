"""Attach routed-subtree capture to the locked vLLM 0.20.1 diagnostic worker."""
import functools
import json
from pathlib import Path

SCHEMA = "edmir.routed-experts-after-combine.v1"
BOUNDARY = "given top-k routes; routed output after native combine, before shared add or outer scale"


def selected(state, layer, profile):
    return (state.mode == "routes" and state.current and state.current.get("selected")
            and state.current.get("snapshot") and layer is not None
            and state.layer is layer and layer.layer_id == profile["snapshot_layer"])


def capture_down(state, layer, args, profile, top_k):
    torch = state.torch
    weight = args["B"]
    if tuple(weight.shape[-2:]) != tuple(profile["down"]):
        return
    if "full_routed_down" in state.current:
        raise ValueError("multiple down calls in the target step")
    act = getattr(layer.activation, "value", layer.activation)
    if (act != "silu" or layer.apply_router_weight_on_input or args["top_k"] != 1
            or not args["mul_routed_weight"] or args["compute_type"].name != "bf16"
            or any(args.get(k) for k in ("use_fp8_w8a8", "use_int8_w8a8", "use_int8_w8a16",
                                         "use_int4_w4a16", "per_channel_quant", "block_shape"))
            or any(args.get(k) is not None for k in ("A_scale", "B_scale", "B_bias"))
            or weight.dtype != torch.bfloat16 or args["A"].dtype != torch.bfloat16
            or args["C"].dtype != torch.bfloat16):
        raise ValueError("unsupported activation, projection or weighting contract")
    sizes = state.current["sizes"]
    router = args["topk_weights"]
    if (tuple(router.shape) != (sum(sizes), top_k) or router.dtype != torch.float32
            or len(args["A"]) != sum(sizes) * top_k):
        raise ValueError("down call expects all padded source tokens and top-k slots")
    lo = sum(sizes[:state.rank])
    state.current["full_routed_down"] = dict(
        down_weights=weight.detach().cpu().contiguous(),
        down_alignment={key: args[key].detach().cpu().contiguous().clone()
                        for key in ("sorted_token_ids", "expert_ids", "num_tokens_post_padded")},
        applied_weights=router[lo:lo + sizes[state.rank]].detach().cpu().contiguous().clone(),
        down_config={k: v for k, v in args["config"].items() if type(v) in (str, int, float, bool)})


def save_output(state, layer, result, file_sha, save):
    import torch

    snapshot = state.current["snapshot"]
    data = state.current.pop("full_routed_down")
    shared = layer.runner.shared_experts is not None
    if shared:
        if not isinstance(result, tuple) or len(result) != 2:
            raise ValueError("locked runner should return (shared, routed)")
        output = result[1]
    else:
        output = result
    root = state.out / "snapshots" / snapshot
    stem = root / f"rank-{state.rank}"
    base = json.loads(stem.with_suffix(".json").read_text())
    fields = dict(rank=state.rank, run_id=state.config["run_id"], snapshot=snapshot,
                  layer=layer.layer_id, step=state.current["step"])
    if (base["schema"] != "edmir.gate-up-snapshot.v3" or any(base[k] != v for k, v in fields.items())
            or base["snapshot_sha256"] != file_sha(stem.with_suffix(".pt"))):
        raise ValueError("gate/up capture does not bind this call")
    source = torch.load(stem.with_suffix(".pt"), weights_only=True, map_location="cpu", mmap=True)
    size, k = source["hidden"].shape
    local, n, _ = source["expert_weights"].shape
    if (not isinstance(output, torch.Tensor) or output.dtype != torch.bfloat16 or tuple(output.shape) != (size, k)
            or tuple(data["down_weights"].shape) != (local, k, n // 2)
            or not torch.equal(data["applied_weights"], source["router_weights"])):
        raise ValueError("down weights, effective routing weights or source-output geometry differ")
    out = output.detach().cpu().contiguous().clone()
    if not torch.isfinite(out[:len(base["tokens"])]).all():
        raise ValueError("nonfinite routed output for a live source token")
    directory = state.out / "full-routed" / snapshot
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / stem.name
    if target.with_suffix(".json").exists() or target.with_suffix(".pt").exists():
        raise ValueError("duplicate routed snapshot")
    payload = dict(down_weights=data["down_weights"], down_alignment=data["down_alignment"], native_routed_output=out,
                   live_source_token_index=torch.arange(len(base["tokens"]), dtype=torch.int64))
    torch.save(payload, target.with_suffix(".partial"))
    target.with_suffix(".partial").replace(target.with_suffix(".pt"))
    save(target.with_suffix(".json"), dict(
        schema=SCHEMA, **fields, boundary=BOUNDARY, native_return="tuple[1]" if shared else "tensor",
        gate_up_sha256=base["snapshot_sha256"], gate_up_receipt_sha256=file_sha(stem.with_suffix(".json")),
        payload_sha256=file_sha(target.with_suffix(".pt")), source_lock_sha256=base["source_lock_sha256"],
        request_sha256=base["request_sha256"], down_config=data["down_config"],
        capture_extension_sha256=file_sha(Path(__file__)), native_backend=getattr(state, "full_native_backend", {}),
        activation="silu(gate) * up",
        weighting="down projection applies router weight once", shared_present=shared))


def enable(base):
    original_kernel = base.CaptureState.kernel
    @functools.wraps(original_kernel)
    def kernel(self, args):
        original_kernel(self, args)
        if selected(self, self.layer, base.PROFILE):
            capture_down(self, self.layer, args, base.PROFILE, base.TOP_K)
    base.CaptureState.kernel = kernel

    original_install = base.install
    @functools.wraps(original_install)
    def install(runner, config):
        state = original_install(runner, config)
        layers = [layer for _, layer in runner.model.named_modules() if hasattr(layer, "w13_weight")
                  and hasattr(layer, "router") and hasattr(layer, "runner")
                  and layer.layer_id == base.PROFILE["snapshot_layer"]]
        if len(layers) != 1:
            raise ValueError("expected one target FusedMoE")
        layer = layers[0]
        method = layer.runner.quant_method
        native_kernel = getattr(method, "moe_kernel", None)
        typename = lambda x: None if x is None else type(x).__module__ + "." + type(x).__qualname__
        state.full_native_backend = dict(
            method=typename(method), kernel=typename(native_kernel),
            prepare_finalize=typename(getattr(native_kernel, "prepare_finalize", None)),
            experts=typename(getattr(native_kernel, "fused_experts", None)),
            kernel_owns_shared=getattr(native_kernel, "owns_shared_experts", None),
            runner_dispatch_before_router=layer.runner.do_naive_dispatch_combine,
            world_ep=state.ep.world_size, world_dp=state.dp.world_size, world_tp=state.tp.world_size)
        original = layer.runner._maybe_combine
        @functools.wraps(original)
        def capture_after_combine(*args, **kwargs):
            result = original(*args, **kwargs)
            if selected(state, layer, base.PROFILE):
                state.safe(lambda: save_output(state, layer, result, base.file_sha, base.save))
            return result
        layer.runner._maybe_combine = capture_after_combine
        return state
    base.install = install
