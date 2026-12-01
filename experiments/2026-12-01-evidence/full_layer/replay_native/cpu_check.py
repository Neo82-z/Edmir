"""Exercise the benchmark's real masking, numerical gates and rank-reference export on CPU."""
from contextlib import nullcontext
from importlib import metadata
import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

import benchmark
import reference_files
from stock import Native


def main():
    queue = json.loads((benchmark.HERE / 'queue.json').read_text())
    assert len({(c['unit'], c['pair'], c['orientation']) for c in queue['cases']}) == len(queue['cases']) == 36
    assert tuple(queue['arms']) == ('NATIVE', *benchmark.ARMS)
    assert queue['policy'] == {'warmup':20, 'timed':100}
    # Source padding may contain arbitrary values, but only declared live rows count.
    for live, physical in ((0, 1), (3, 4), (4, 4)):
        expected = torch.arange(physical * 4, dtype=torch.float32).view(physical, 4)
        output = expected.bfloat16()
        output[live:] = float('nan')
        assert benchmark.numerical(output, expected[:live], expected, physical)['passed']
        if live:
            output[0, 0] = 100
            assert not benchmark.numerical(output, expected[:live], expected, physical)['passed']
            output[0, 0] = float('nan')
            assert not benchmark.numerical(output, expected[:live], expected, physical)['passed']
    mock = Native.__new__(Native)
    mock.hidden = torch.tensor([[100., 4.]]).bfloat16()
    mock.input = mock.hidden.clone()
    mock.ids, mock.weights = torch.tensor([[1]]), torch.ones((1,1))
    mock.layer = SimpleNamespace(runner=SimpleNamespace(_sequence_parallel_context=nullcontext))
    def apply(layer, x, weights, ids, shared_experts_input):
        assert layer is mock.layer and weights is mock.weights and ids is mock.ids and shared_experts_input is None
        return x.add_(1)
    mock.method = SimpleNamespace(apply=apply)
    assert torch.equal(mock(), mock.hidden+1)
    mock.reset()
    assert torch.equal(mock.input, mock.hidden)
    # The actual numerical checker must compare against both independent references.
    assert not benchmark.numerical(torch.ones(1,2).bfloat16(), torch.ones(1,2),torch.zeros(1,2),1)['passed']
    with TemporaryDirectory() as tmp:
        root = Path(tmp); ready = root/'DSV2L_PREFILL.ready.json'
        ready.write_text(json.dumps(dict(unit='DSV2L_PREFILL')))
        src = [{'hidden':torch.ones((2,2))} for _ in range(8)]
        refs = [torch.ones((2 if i == 5 else 0, 2)) for i in range(8)]
        ext = [{'native_routed_output':torch.ones(2, 2).bfloat16()} for _ in range(8)]
        with (patch.object(reference_files, 'verify'), patch.object(reference_files, 'load', return_value=(src,ext)),
              patch.object(reference_files, 'reference', return_value=refs)):
            out = root / 'out'
            reference_files.prepare(ready,out)
            reference_files.prepare(ready,out)
            ranks = json.loads((out/'ready.json').read_text())['ranks']
            assert [r['live_rows'] for r in ranks] == [0,0,0,0,0,2,0,0]
            (out/'rank-0.pt').write_bytes(b'broken')
            try:
                reference_files.prepare(ready,out)
            except ValueError:
                pass
            else:
                raise AssertionError('corrupt published reference accepted')
    dist = metadata.distribution('vllm')
    assert dist.version == '0.20.1'
    # Read the installed wheel directly so this API preflight runs on a CPU-only holder.
    api = {
       'vllm/model_executor/layers/fused_moe/unquantized_fused_moe_method.py':
           ('UnquantizedFusedMoEMethod', 'apply', ['self', 'layer', 'x', 'topk_weights', 'topk_ids', 'shared_experts_input']),
       'vllm/model_executor/layers/fused_moe/runner/moe_runner.py': ('MoERunner', '_sequence_parallel_context', ['self']),
       'vllm/distributed/device_communicators/all2all.py':
           ('AgRsAll2AllManager', 'combine', ['self','hidden_states','is_sequence_parallel'])}
    for path, (cls, method, arguments) in api.items():
        tree = ast.parse(Path(dist.locate_file(path)).read_text())
        klass = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls)
        fn = next(node for node in klass.body if isinstance(node, ast.FunctionDef) and node.name == method)
        assert [a.arg for a in fn.args.args] == arguments
    print('36 cases; FP32/captured-source dual gates, padding, fault injection, native input restore, reference export PASS')


if __name__ == '__main__':
    main()
