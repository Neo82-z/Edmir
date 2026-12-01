"""Publish the independently computed FP32 source-token reference for one frozen phase."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from freeze import atomic_json, verify
from validate_cpu import load, reference
from snapshots import correctness


def file_sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def prepare(ready, out):
    verify(ready)
    unit = json.loads(ready.read_text())['unit']
    model = unit.split('_')[0]
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'ready.json'
    if target.exists():
        data = json.loads(target.read_text())
        if (data['input_sha256'] != file_sha(ready) or len(data['ranks']) != 8
                or any(file_sha(out / r['file']) != r['sha256'] for r in data['ranks'])):
            raise ValueError('previously published reference differs')
        return
    source, side = load(ready.parent / model / 'workers', unit)
    torch.set_float32_matmul_precision('highest')
    ranks = []
    with torch.inference_mode():
        for rank, y in enumerate(reference(source, side)):
            live = len(y)
            err, nf = correctness(side[rank]['native_routed_output'][:live], y)
            if nf or err is None or err > .02:
                raise ValueError(f'{unit} rank {rank}: captured native fails FP32 ({nf}, {err})')
            path = out / f'rank-{rank}.pt'
            partial = path.with_suffix('.partial')
            torch.save(y, partial)
            partial.replace(path)
            ranks.append(dict(rank=rank, file=path.name, sha256=file_sha(path), live_rows=live,
                              padded_rows=len(source[rank]['hidden']), native_capture_error=err))
    atomic_json(target, dict(schema='edmir.routed-fp32.v1', unit=unit, input_sha256=file_sha(ready),
                             source_file_sha256=file_sha(HERE.parent / 'validate_cpu.py'), ranks=ranks))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('ready', type=Path)
    p.add_argument('out', type=Path)
    a = p.parse_args()
    prepare(a.ready, a.out)
