"""Experiment: compile the frozen, stateless routed-expert subgraph; never capture KV state."""
from contextlib import contextmanager
import mlx.core as mx
import mlx.nn as nn


class _CompiledMoE(nn.Module):
    def __init__(self,base):
        super().__init__(); self.base=base; self.eval()
        self._fn=mx.compile(lambda x:base(x))

    def __call__(self,x):
        if (self.training or self.base.training or x.ndim!=3 or x.shape[0]!=1 or not 1<=x.shape[1]<=8
                or x.dtype!=mx.bfloat16 or mx.default_device()!=mx.gpu): return self.base(x)
        return self._fn(x)


@contextmanager
def compiled_experts(lm):
    replaced=[]
    try:
        for layer in lm.model.layers:
            mlp=getattr(layer,'mlp',None)
            if mlp is None or mlp.training or not hasattr(mlp,'switch_mlp'): continue
            wrapper=_CompiledMoE(mlp)
            layer.mlp=wrapper; replaced.append((layer,mlp))
        if not replaced: raise ValueError('expected frozen eval-mode routed experts')
        yield len(replaced)
    finally:
        for layer,mlp in reversed(replaced): layer.mlp=mlp
