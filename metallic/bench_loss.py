"""Time forward + reverse loss/gradient vs a compiled MLX reference, not an entire LLM step."""
import argparse
import json
from pathlib import Path

import mlx.core as mx

from .dispatch import loss_backend
from .loss import cross_entropy
from .timing import device_info, interleaved


def run(a):
    mx.random.seed(29)
    out={'env':device_info(),'rows':a.rows,'dtype':a.dtype,'repeats':a.repeats,'inner':a.inner,'results':{}}
    for v in a.vocab:
        x=mx.random.normal((a.rows,v),dtype=getattr(mx,a.dtype))
        y=mx.random.randint(0,v,(a.rows,)).astype(mx.int32)
        mx.eval(x,y)
        for c in a.softcap:
            def make(f):
                def obj(z,ids): return f(z,ids,c).mean()
                return mx.compile(mx.value_and_grad(obj))
            stock = make(lambda z, ids, cap: cross_entropy(z, ids, cap, backend='native'))
            custom = make(lambda z, ids, cap: cross_entropy(z, ids, cap, backend='metal'))
            l0,g0=stock(x,y); l1,g1=custom(x,y)
            if not mx.allclose(l0,l1,rtol=2e-5,atol=2e-5).item() or not mx.allclose(g0.astype(mx.float32),g1.astype(mx.float32),rtol=0.01,atol=1e-7).item():
                raise ArithmeticError('value or gradient check failed')
            calls={'mlx_compiled':lambda:stock(x,y),'metallic':lambda:custom(x,y)}
            if a.bounded:
                from .bounded_loss import bounded_cross_entropy
                bounded=make(bounded_cross_entropy); lb,gb=bounded(x,y)
                if not mx.allclose(lb,l1,atol=5e-6,rtol=2e-5).item() or not mx.allclose(gb.astype(mx.float32),g1.astype(mx.float32),atol=1e-7,rtol=.01).item():
                    raise ArithmeticError('bounded value or gradient check failed')
                del gb
                calls['bounded']=lambda:bounded(x,y)
            del g0,g1
            res=interleaved(calls,a.repeats,a.inner)
            selected = loss_backend(x.shape, x.dtype, c)
            out['results'][f'v{v}_cap{c:g}']={**res, 'auto_backend':selected}
            if 'bounded' in res: print(f'bounded: {res["bounded"]["median_ms"]:.3f} ms',flush=True)
            speed=res['mlx_compiled']['median_ms']/res['metallic']['median_ms']
            print(f'v={v} cap={c:g}: MLX {res["mlx_compiled"]["median_ms"]:.3f} ms, Metallic {res["metallic"]["median_ms"]:.3f} ms, {speed:.2f}x (auto: {selected})',flush=True)
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rows',type=int,default=128)
    ap.add_argument('--vocab',type=int,nargs='+',default=[32768,200058])
    ap.add_argument('--softcap',type=float,nargs='+',default=[0,30])
    ap.add_argument('--dtype',choices=['float16','bfloat16','float32'],default='bfloat16')
    ap.add_argument('--repeats',type=int,default=7)
    ap.add_argument('--inner',type=int,default=3)
    ap.add_argument('--bounded',action='store_true',help='also benchmark the label-shifted bounded kernel'); ap.add_argument('--json')
    run(ap.parse_args())
