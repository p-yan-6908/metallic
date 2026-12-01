"""Reversible target-only large-vocabulary integration. No process-global patch or head quantization."""
from contextlib import contextmanager
from types import MethodType
import mlx.core as mx
import mlx.nn as nn
from .wide_head import wide_head


@contextmanager
def verify_head(lm):
    from mlx_dspark.inkling_kernels import dense_head
    lin=getattr(lm,'lm_head',None); v=getattr(lm.config,'unpadded_vocab_size',None)
    if (mx.device_info().get('device_name')!='Apple M1 Max' or type(lin) is not nn.Linear or 'bias' in lin
            or lin.weight.dtype!=mx.bfloat16 or lin.weight.shape!=(201024,2304) or v!=200058 or lm.training
            or lm.model.embed_norm.weight.dtype!=mx.bfloat16 or dense_head(lm) is not None or getattr(lm,'sharding_group',None) is not None):
        raise ValueError('requires private eval-mode released BF16 Inkling head on one M1 Max GPU')
    raw=lin.weight; weight=raw[:v]; orig=lm._logits_from_norm
    local='_logits_from_norm' in vars(lm) or '_logits_from_norm' in lm
    calls=[0]
    def project(self,h):
        if (h.ndim!=3 or h.shape[0]!=1 or not 3<=h.shape[1]<=8 or self.training or lin.weight is not raw
                or self.lm_head is not lin or mx.default_device()!=mx.gpu): return orig(h)
        calls[0]+=1
        logits=wide_head(h[0].astype(mx.bfloat16),weight)[None]
        cap=self.config.final_logit_softcapping
        return mx.tanh(logits/cap)*cap if cap else logits
    lm._logits_from_norm=MethodType(project,lm)
    try: yield calls
    finally:
        if local: lm._logits_from_norm=orig
        else: delattr(lm,'_logits_from_norm')
