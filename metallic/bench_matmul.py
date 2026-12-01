"""Compare skinny BF16 attention projections to public MLX matmul; rotate >SLC weights."""
import argparse
import json
from pathlib import Path

import mlx.core as mx
from .matmul import skinny
from .timing import device_info, interleaved


def run(a):
    mx.random.seed(47)
    out={'env':device_info(),'repeats':a.repeats,'inner':a.inner,'rotate_mib':a.rotate_mib,'results':{}}
    for n,k in a.shapes:
        count=max(1,(a.rotate_mib*2**20 + n*k*2-1)//(n*k*2))
        weights=[mx.random.normal((n,k),dtype=mx.bfloat16) for _ in range(count)]
        mx.eval(weights)
        for rows in a.rows:
            x=mx.random.normal((rows,k),dtype=mx.bfloat16); mx.eval(x)
            # For numerical validation use fp32 reference, not rounded BF16 logits.
            ref=x.astype(mx.float32) @ weights[0].astype(mx.float32).T
            calls={'stock':lambda w:x @ w.T}
            for s in a.splits:
                raw=skinny(x,weights[0],split=s,out_dtype=mx.float32,aligned=True)
                if not mx.allclose(raw,ref,atol=2e-3,rtol=3e-4).item():
                    raise ArithmeticError(f'MMA mismatch at {n}x{k} R{rows}, split={s}')
                calls[str(s)]=lambda w,s=s:skinny(x,w,split=s,aligned=True)
            def cycle(fn):
                i=0
                def go():
                    nonlocal i
                    w=weights[i]; i=(i+1)%count
                    return fn(w)
                return go
            res=interleaved({k:cycle(fn) for k,fn in calls.items()},a.repeats,a.inner or count)
            out['results'][f'{n}x{k}r{rows}']=res
            print(f'{n}x{k} R{rows}:',' '.join(f'{name}:{v["median_ms"]:.3f}ms' for name,v in res.items()),flush=True)
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--shapes',type=lambda s:tuple(map(int,s.split('x'))),nargs='+',default=[(3072,2304),(1024,2304),(2304,3072)])
    ap.add_argument('--rows',type=int,nargs='+',default=[1,4,5,7]); ap.add_argument('--splits',type=int,nargs='+',default=[2,4,8,16])
    ap.add_argument('--rotate-mib',type=int,default=96); ap.add_argument('--repeats',type=int,default=7)
    ap.add_argument('--inner',type=int,default=0,help='0 = one whole weight ring'); ap.add_argument('--json'); run(ap.parse_args())
