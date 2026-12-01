"""Stock vLLM 0.20.1 routed MoE after expert selection on an external torchrun world."""
from contextlib import contextmanager
from importlib import import_module, metadata
import inspect
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch


def typename(value):
    return type(value).__module__ + '.' + type(value).__qualname__


@contextmanager
def runtime(rank, device):
    from vllm.config.compilation import CUDAGraphMode, CompilationMode
    from vllm.config import (CompilationConfig, DeviceConfig, KernelConfig, ParallelConfig,
                             SchedulerConfig, VllmConfig, set_current_vllm_config)
    from vllm.distributed import (destroy_model_parallel, init_distributed_environment,
                                  initialize_model_parallel)
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    if metadata.version('vllm') != '0.20.1':
        raise ValueError('vLLM 0.20.1 is required')
    parallel = ParallelConfig(data_parallel_size=8, data_parallel_size_local=8, tensor_parallel_size=1,
                              pipeline_parallel_size=1, enable_expert_parallel=True, enable_eplb=False,
                              enable_dbo=False, all2all_backend='allgather_reducescatter', is_moe_model=True,
                              distributed_executor_backend='external_launcher')
    if parallel.data_parallel_rank != rank:
        raise ValueError('vLLM rank differs from torchrun rank')
    cfg = VllmConfig(parallel_config=parallel, device_config=DeviceConfig(device='cuda'),
                     compilation_config=CompilationConfig(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.NONE),
                     scheduler_config=SchedulerConfig.default_factory(max_num_seqs=32, max_model_len=4608, async_scheduling=False,
                                                                      max_num_batched_tokens=4096),
                     kernel_config=KernelConfig(moe_backend='triton'))
    with set_current_vllm_config(cfg):
        init_distributed_environment(world_size=8, rank=rank, local_rank=rank, backend='nccl')
        initialize_model_parallel(1, 1, backend='nccl')
        try:
            init_workspace_manager(device)
            yield cfg
        finally:
            reset_workspace_manager()
            destroy_model_parallel()


class Native:
    def __init__(self, cfg, spec, rank, device, source, extra, receipt, side):
        from vllm.distributed import get_dp_group, get_ep_group, get_tp_group
        from vllm.model_executor.layers.fused_moe.layer import FusedMoE
        from reference_files import file_sha

        lock = Path(__file__).resolve().parents[3] / '2026-11-17-real-moe-local' / 'vllm-source-lock.json'
        if file_sha(lock) != receipt['source_lock_sha256']:
            raise ValueError('vLLM source-lock identity differs from capture')
        dist = metadata.distribution('vllm')
        for filename, expected in json.loads(lock.read_text())['files'].items():
            if file_sha(Path(dist.locate_file(filename))) != expected:
                raise ValueError(f'installed vLLM source differs from the lock: {filename}')
        fm = import_module('vllm.model_executor.layers.fused_moe.fused_moe')
        basename = fm.get_config_file_name(spec['local'], spec['n'] // 2, None)
        tune = Path(os.environ['VLLM_TUNED_CONFIG_FOLDER']) / basename
        if file_sha(tune) != receipt['native_tune']['sha256']:
            raise ValueError('native tune differs from the capture')
        with torch.device(device):
            self.layer = FusedMoE(num_experts=spec['experts'], top_k=spec['top_k'], hidden_size=spec['k'],
                                  intermediate_size=spec['n'] // 2, params_dtype=torch.bfloat16,
                                  prefix=f"model.layers.{spec['layer']}.mlp.experts", activation='silu')
        layer = self.layer
        # Captures with a shared expert disable output aliasing for the routed kernel. The
        # shared expert's separate computation is outside the after-top-k interface.
        if side['shared_present']:
            layer.moe_config.disable_inplace = True
        layer.w13_weight.copy_(source['expert_weights'])
        layer.w2_weight.copy_(extra['down_weights'])
        layer.quant_method.process_weights_after_loading(layer)
        method = layer.runner.quant_method
        kernel = method.moe_kernel
        actual = dict(method=typename(method), kernel=typename(kernel), prepare_finalize=typename(kernel.prepare_finalize),
                      experts=typename(kernel.fused_experts), kernel_owns_shared=kernel.owns_shared_experts,
                      runner_dispatch_before_router=layer.runner.do_naive_dispatch_combine,
                      world_ep=get_ep_group().world_size, world_dp=get_dp_group().world_size, world_tp=get_tp_group().world_size)
        if (side['native_backend'] != actual or actual['kernel_owns_shared'] or actual['runner_dispatch_before_router']
                or actual['world_ep'] != 8 or actual['world_dp'] != 8 or actual['world_tp'] != 1
                or get_ep_group().rank_in_group != rank or get_dp_group().rank_in_group != rank
                or layer.expert_map.tolist() != receipt['expert_map'] or layer.apply_router_weight_on_input):
            raise ValueError(f'capture and replay use different stock MoE paths: {actual}')
        communication = get_ep_group().device_communicator.all2all_manager
        if type(communication).__name__ != 'AgRsAll2AllManager':
            raise ValueError(f'wrong native dispatch/combine: {typename(communication)}')
        self.backend = dict(**actual, communication=typename(communication), inplace=bool(kernel.impl.inplace))
        self.cfg = cfg
        self.sizes = torch.tensor(receipt['padded_sizes'], dtype=torch.int32, device='cpu')
        self.hidden = source['hidden'].to(device)
        self.input = self.hidden.clone() if kernel.impl.inplace else self.hidden
        self.ids = source['ids'].to(device)
        self.weights = source['router_weights'].to(device)
        self.method = method
        self.gate_config = receipt['native_config']
        self.down_config = side['down_config']
        self.spec = spec

    def reset(self):
        if self.hidden is not self.input:
            self.input.copy_(self.hidden)

    def __call__(self):
        with self.layer.runner._sequence_parallel_context():
            return self.method.apply(self.layer, self.input, self.weights, self.ids, shared_experts_input=None)

    def geometry_context(self):
        from vllm.forward_context import set_forward_context
        return set_forward_context(None, self.cfg, num_tokens=len(self.input), num_tokens_across_dp=self.sizes)

    def check_launches(self):
        """Observe one untimed stock call. Both projections must match observed native settings."""
        fm = import_module('vllm.model_executor.layers.fused_moe.fused_moe')
        issue = fm.invoke_fused_moe_triton_kernel
        signature = inspect.signature(issue)
        seen = []
        def observe(*args, **kwargs):
            bound = signature.bind(*args, **kwargs).arguments
            cfg = {k:v for k,v in bound['config'].items() if type(v) in (str, bool, int, float)}
            seen.append((list(bound['B'].shape), cfg, bool(bound['mul_routed_weight'])))
            return issue(*args, **kwargs)
        self.reset()
        with patch.object(fm, 'invoke_fused_moe_triton_kernel', observe):
            self()
        e, k, n = (self.spec[s] for s in ('local', 'k', 'n'))
        if seen != [([e, n, k], self.gate_config, False), ([e, k, n//2], self.down_config, True)]:
            raise ValueError(f'stock launch geometry or tuning differs: {seen}')
        self.reset()
        return seen
