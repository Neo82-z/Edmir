"""Observe exactly one separate replay per arm and mode, after all formal timings."""
from contextlib import ExitStack
from time import perf_counter_ns
from unittest.mock import patch


class MethodView:
    def __init__(self, obj, method, replacement):
        self.obj = obj
        setattr(self, method, replacement)

    def __getattr__(self, name):
        return getattr(self.obj, name)


class LaunchView:
    def __init__(self, kernel, name, wrap):
        self.kernel, self.name, self.wrap = kernel, name, wrap

    def __getitem__(self, grid):
        return self.wrap(self.name, self.kernel[grid])


def host_calls(path, arm):
    import torch
    import variant_kernels as kernels

    calls = []

    def wrap(name, fn):
        def measure(*args, **kwargs):
            start = perf_counter_ns()
            result = fn(*args, **kwargs)
            calls.append({"call": name, "elapsed_ns": perf_counter_ns() - start})
            return result
        return measure

    path.dist.barrier()
    torch.cuda.synchronize()
    with ExitStack() as ctx:
        for name in ("handle", "resident_handle"):
            handle = getattr(path, name, None)
            if handle is not None:
                proxy = MethodView(handle, "barrier", wrap("peer_barrier", handle.barrier))
                ctx.enter_context(patch.object(path, name, proxy))
        if getattr(path, "lt", None) is not None:
            ctx.enter_context(patch.object(path.lt, "execute", wrap("cuBLASLt", path.lt.execute)))
        graph = path.graphs.graphs.get(arm)
        if graph is not None:
            replay = MethodView(graph, "replay", wrap("cuda_graph_replay", graph.replay))
            ctx.enter_context(patch.dict(path.graphs.graphs, {arm: replay}))
        for obj, name in ((torch, "mm"), (torch, "index_select"), (path.dist, "all_to_all_single")):
            ctx.enter_context(patch.object(obj, name, wrap(name, getattr(obj, name))))
        for name in ("copy_rows", "copy_block", "project_rows", "merge_parts"):
            ctx.enter_context(patch.object(kernels, name, LaunchView(getattr(kernels, name), name, wrap)))
        path.run(arm)
        wrap("final_synchronize", torch.cuda.synchronize)()
    return calls
