"""Opt-in, reversible M1 Max attention projection dispatch for one loaded Inkling instance."""
from contextlib import contextmanager

import mlx.core as mx
import mlx.nn as nn

from .matmul import skinny

# Only released, bias-free dense attention shapes measured in bench_matmul.
_SHAPES=frozenset({(3072,2304),(1024,2304),(2304,3072)})
_NAMES=('q_proj','k_proj','v_proj','gate_proj','o_proj')


class _Projection(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base=base  # share, never copy, mutate or quantize checkpoint weights
        self.train(base.training)

    def __call__(self,x):
        if (not self.training and x.dtype==mx.bfloat16 and x.ndim==3 and x.shape[0]==1
                and 2<=x.shape[1]<=8 and mx.default_device()==mx.gpu):
            return skinny(x[0],self.base.weight,aligned=True)[None]
        return self.base(x)


@contextmanager
def attention_kernel(language_model, *, enabled=True):
    """Only use on a privately owned, eval-mode model. Restore even on exceptions."""
    changed=[]
    try:
        if enabled:
            if not mx.metal.is_available() or mx.device_info().get('device_name')!='Apple M1 Max':
                raise RuntimeError('the integration is profiled only on Apple M1 Max')
            for layer in language_model.model.layers:
                attn=getattr(layer,'self_attn',None)
                for name in _NAMES:
                    lin=getattr(attn,name,None)
                    if (type(lin) is nn.Linear and not lin.training and 'bias' not in lin
                            and lin.weight.dtype==mx.bfloat16 and lin.weight.shape in _SHAPES):
                        setattr(attn,name,_Projection(lin))
                        changed.append((attn,name,lin))
            if not changed:
                raise RuntimeError('no supported BF16 eval-mode Inkling attention weights; refusing a no-op benchmark')
        yield len(changed)
    finally:
        for attn,name,lin in reversed(changed): setattr(attn,name,lin)
