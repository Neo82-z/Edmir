"""One new process per model, phase, repetition and orientation; all seven arms share admissions."""
import argparse
from importlib import metadata
import json
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

import torch
import torch.distributed as dist

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from reference_files import file_sha
from freeze import atomic_json, BOUNDARY
from stock import Native, runtime
from replay_candidates import ARMS, build, build_paths
from make_design import ROOT
from replay import gpu_session, hardware, spread
from snapshots import correctness, load_receipts, snapshot_spec


def numerical(result, truth, captured, physical):
    if result.shape != (physical, truth.shape[1]):
        raise ValueError('all arms must return a source-local matrix containing all physical token rows')
    live = result[:len(truth)]
    direct, nf = correctness(live, truth)
    native, native_nf = correctness(live, captured[:len(truth)].float())
    return dict(live=len(live), padded=physical, fp32_error=direct, captured_native_error=native,
                nonfinite=nf, captured_comparison_nonfinite=native_nf,
                passed=nf == 0 and native_nf == 0 and direct is not None and direct <= .02
                       and native is not None and native <= .02)


def samples(fn, reset, group, policy):
    values = []
    for i in range(policy['warmup'] + policy['timed']):
        if reset:
            reset()
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        fn()
        torch.cuda.synchronize()
        if i >= policy['warmup']:
            values.append((time.perf_counter_ns() - start) / 1e6)
    ranks = spread(values, group)
    maximum = list(map(max, zip(*ranks, strict=True)))
    return dict(wall_ms_by_rank=ranks, max_rank_wall_ms=maximum, median_max_rank_wall_ms=statistics.median(maximum))


def run(args):
    gate = hardware(args.gate)
    plan = json.loads((HERE / 'queue.json').read_text())
    case = next(c for c in plan['cases'] if c['id'] == args.case)
    unit, model = case['unit'], case['unit'].split('_')[0]
    ready = args.attempt / (unit + '.ready.json')
    input_spec = json.loads(ready.read_text())
    refs = json.loads((args.refs / 'ready.json').read_text())
    if (refs['unit'] != unit or refs['schema'] != 'edmir.routed-fp32.v1' or refs['input_sha256'] != file_sha(ready)
            or refs['source_file_sha256'] != file_sha(HERE.parent / 'validate_cpu.py') or input_spec['unit'] != unit
            or input_spec['schema'] != 'edmir.routed-moe-capture.v4' or len(refs['ranks']) != 8):
        raise ValueError('missing or inconsistent capture and reference')
    workers = args.attempt / model / 'workers'
    receipts = load_receipts(workers / 'snapshots', ROOT / 'design', unit)
    spec = snapshot_spec(ROOT / 'design', unit)
    arms = tuple(plan['arms'])
    if arms != ('NATIVE', *ARMS):
        raise ValueError('candidate list differs from sealed schedule')
    order = arms if case['orientation'] == 'forward' else arms[::-1]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.no_grad(), gpu_session(gate['gpu_uuids']) as (rank, device, group):
        def captured(kind, suffix):
            p = workers / kind / unit / f'rank-{rank}.{suffix}'
            if file_sha(p) != input_spec['files'][str(p.relative_to(args.attempt))]['sha256']:
                raise ValueError('captured ' + kind + ' digest mismatch')
            return json.loads(p.read_text()) if suffix == 'json' else torch.load(p, map_location='cpu', weights_only=True, mmap=True)
        source = captured('snapshots', 'pt')
        extra = captured('full-routed', 'pt')
        input_note = captured('snapshots', 'json')
        side = captured('full-routed', 'json')
        if input_note != receipts[rank] or side['boundary'] != BOUNDARY:
            raise ValueError('routed-output boundary or rank receipt mismatch')
        ref = refs['ranks'][rank]
        ref_path = args.refs / ref['file']
        if (ref['rank'] != rank or ref['live_rows'] != len(input_note['tokens']) or ref['padded_rows'] != len(source['hidden'])
                or file_sha(ref_path) != ref['sha256']):
            raise ValueError('FP32 rank reference mismatch')
        truth = torch.load(ref_path, map_location='cpu', weights_only=True).to(device)
        capture_y = extra['native_routed_output'].to(device)
        paths = build_paths(workers, unit, spec['layer'], rank, device, group, args.gate)
        workload = spread(dict(rank=rank, physical_source=len(source['hidden']), live_source=len(input_note['tokens']),
                               source_assignment_counts_by_destination=paths.send, assignments_at_owner=sum(paths.receive)), group)
        if sum(x['assignments_at_owner'] for x in workload) != sum(x['physical_source'] for x in workload) * spec['top_k']:
            raise ValueError('physical expert assignment volume differs from recorded top-k scope')
        ctx = SimpleNamespace(paths=paths, source=source, extra=extra, group=group)
        funcs = {arm:build(arm, ctx) for arm in ARMS}
        source_hashes = {str(p.relative_to(HERE.parent)):file_sha(p) for p in sorted(HERE.glob('*.py'))}
        source_hashes.update({str(p.relative_to(HERE.parent)):file_sha(p) for p in sorted((HERE.parent / 'replay_candidates').glob('*.py'))})
        with runtime(rank, device) as cfg:
            native = Native(cfg, spec, rank, device, source, extra, input_note, side)
            funcs['NATIVE'] = native
            with native.geometry_context():
                launches = native.check_launches()
                admission = {}
                for arm in arms:
                    fn = funcs[arm]
                    if arm == 'NATIVE':
                        native.reset()
                    else:
                        fn.poison()
                    y = fn()
                    torch.cuda.synchronize()
                    checks = numerical(y, truth, capture_y, len(source['hidden']))
                    checked_rows = None if arm == 'NATIVE' else fn.check_rows()
                    checks['rows'] = checked_rows
                    checks['rank'] = rank
                    admission[arm] = spread(checks, group)
                ok = all(r['passed'] and (r['rows'] is None or r['rows']['passed']) for rs in admission.values() for r in rs)
                metadata_fields = dict(schema='edmir.full-routed-benchmark.v1', case=case, mode='admission' if args.admit_only else 'formal',
                                      boundary=BOUNDARY, input_sha256=file_sha(ready), reference_sha256=file_sha(args.refs / 'ready.json'),
                                      queue_sha256=file_sha(HERE / 'queue.json'), gate_sha256=file_sha(args.gate), sources=source_hashes,
                                      units='milliseconds', metric='synchronized host wall time, max across ranks per iteration',
                                      input_policy='all physical slots are computed; numerical comparisons use only captured live source tokens',
                                      backend=native.backend, observed_native_launches=launches, workload=workload, admission=admission,
                                      policy=plan['policy'], versions={s:metadata.version(s) for s in ('vllm','torch','triton')})
                measured = {}
                if ok and not args.admit_only:
                    for arm in order:
                        measured[arm] = samples(funcs[arm], native.reset if arm == 'NATIVE' else None, group, plan['policy'])
                if rank == 0:
                    atomic_json(args.out, dict(**metadata_fields, status='pass' if ok else 'admission_failed', arm_order=order, measurements=measured))
                if not ok:
                    raise RuntimeError('M2 full-layer admission failed; timings suppressed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate', type=Path, required=True)
    parser.add_argument('--attempt', type=Path, required=True)
    parser.add_argument('--refs', type=Path, required=True)
    parser.add_argument('--case', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--admit-only', action='store_true')
    run(parser.parse_args())
