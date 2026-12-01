"""Compare batch-dispatched attention projections (>SLC weight ring); gate on identical FP32 sums."""
import argparse
import json
from pathlib import Path

import mlx.core as mx

from .matmul import skinny
from .packed import pack, project
from .timing import device_info, interleaved


def run(a):
    mx.random.seed(102)
    res={'env':device_info(),'repeats':a.repeats,'results':{}}
    for n,k in ((3072,2304),(1024,2304),(2304,3072)):
        count=max(8,(96*2**20+n*k*2-1)//(n*k*2))
        raw=[mx.random.normal((n,k),dtype=mx.bfloat16) for _ in range(count)]
        tiles=[pack(w) for w in raw]; stripes=[pack(w,stripe=True) for w in raw]
        mx.eval(raw,tiles,stripes)
        for rows in (3,5,7):
            x=mx.random.normal((rows,k),dtype=mx.bfloat16); mx.eval(x)
            ref=skinny(x,raw[0],aligned=True,out_dtype=mx.float32)
            for stripe,ws in ((False,tiles),(True,stripes)):
                z=project(x,ws[0],stripe=stripe,aligned=True,out_dtype=mx.float32)
                if not mx.array_equal(z,ref).item(): raise ArithmeticError('changed FP32 sums')
            calls={'v1':lambda:[skinny(x,w,aligned=True) for w in raw],
                   'tile':lambda:[project(x,w,aligned=True) for w in tiles],
                   'stripe':lambda:[project(x,w,stripe=True,aligned=True) for w in stripes]}
            ms=interleaved(calls,repeats=a.repeats,inner=2)
            res['results'][f'{n}x{k}r{rows}']={'count':count,'ms_per_ring':ms}
            print(n,k,rows,*[f'{key}={v["median_ms"]*1e3/count:.1f}us' for key,v in ms.items()],flush=True)
    if a.json: Path(a.json).write_text(json.dumps(res,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--repeats',type=int,default=9); ap.add_argument('--json'); run(ap.parse_args())
