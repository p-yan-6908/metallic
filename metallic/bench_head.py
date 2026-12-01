"""Compare real-size logits projections to mlx-dspark's already-optimized BF16 head."""
import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx_dspark.inkling_kernels import head_f32

from .projection import head
from .timing import device_info, interleaved


def run(args):
    mx.random.seed(38)
    # Deterministic synthetic values; actual checkpoint weights are not needed for this isolated op.
    w = mx.random.normal((args.vocab, args.hidden), dtype=mx.bfloat16)
    mx.eval(w)
    out = {'env': device_info(), 'vocab': args.vocab, 'hidden': args.hidden,
           'repeats':args.repeats, 'inner':args.inner, 'results':{}}
    for r in args.rows:
        x = mx.random.normal((r, args.hidden), dtype=mx.bfloat16)
        mx.eval(x)
        base = lambda: head_f32(x, w)
        calls = {'dspark': base}
        for o, s in args.tiles:
            calls[f'{o}x{s}'] = lambda o=o,s=s: head(x, w, outs=o, simds=s)
        ref = base()
        for key, fn in calls.items():
            if not mx.array_equal(ref, fn()).item():
                raise ArithmeticError(f'{key} differs at width {r}')
        del ref
        result = interleaved(calls, args.repeats, args.inner)
        out['results'][str(r)] = result
        print(f'rows={r}', ' '.join(f'{k}:{v["median_ms"]:.3f}ms' for k,v in result.items()), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2)+'\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--vocab', type=int, default=201024)
    ap.add_argument('--hidden', type=int, default=2304)
    ap.add_argument('--rows', nargs='+', type=int, default=[1, 3, 4, 5, 7])
    ap.add_argument('--tiles', nargs='+', type=lambda v: tuple(map(int,v.split('x'))), default=[(1,4),(2,4),(4,4)])
    ap.add_argument('--repeats', type=int, default=7)
    ap.add_argument('--inner', type=int, default=3)
    ap.add_argument('--json')
    run(ap.parse_args())
