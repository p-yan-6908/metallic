"""Portable, revision-checked head-only adapter for the frozen Inkling target (not its drafter)."""
from contextlib import contextmanager
from pathlib import Path
from types import MethodType
import mlx.core as mx
import mlx.nn as nn
from .wide_head import wide_head


def save_adapter(path,revision,a,b):
    path=Path(path)
    if path.suffix!='.npz': raise ValueError('expected a new .npz adapter')
    # Exclusive open also closes the existence-check/write race. Only the adapter is serialized.
    with path.open('xb') as f:
        mx.savez(f,a=a,b=b,metallic_format=mx.array([1],mx.int32),revision_utf8=mx.array(list(revision.encode('utf-8')),mx.uint8))


def load_adapter(path,revision,k,v):
    data=mx.load(str(path))
    if not isinstance(data,dict) or not {'a','b','metallic_format','revision_utf8'}<=data.keys(): raise ValueError('not a metallic.fit_head adapter')
    raw=data['revision_utf8']
    if (data['metallic_format'].shape!=(1,) or data['metallic_format'].item()!=1 or raw.ndim!=1 or raw.dtype!=mx.uint8
            or raw.size>4096 or bytes(raw.tolist())!=revision.encode('utf-8')): raise ValueError('wrong adapter format or checkpoint revision')
    a,b=data['a'],data['b']
    if (a.ndim!=2 or b.ndim!=2 or a.shape[0]!=k or b.shape[1]!=v or not a.shape[1] or a.shape[1]!=b.shape[0]
            or a.dtype!=mx.float32 or b.dtype!=mx.float32 or not mx.all(mx.isfinite(a)).item() or not mx.all(mx.isfinite(b)).item()):
        raise ValueError('wrong head adapter dimensions, dtype, or nonfinite weights')
    return a,b


def apply_delta(raw,h,a,b,cap):
    logits=raw+(h.astype(mx.float32)@a)@b
    return mx.tanh(logits/cap)*cap if cap else logits


@contextmanager
def adapted_readout(lm,ab,*,wide=False):
    from mlx_dspark.inkling_kernels import dense_head,head_f32
    lin=getattr(lm,'lm_head',None); v=lm.config.unpadded_vocab_size; a,b=ab
    if (type(lin) is not nn.Linear or 'bias' in lin or lin.weight.dtype!=mx.bfloat16 or lm.training
            or dense_head(lm) is not None or getattr(lm,'sharding_group',None) is not None
            or a.shape[0]!=lin.weight.shape[1] or b.shape!=(a.shape[1],v) or lm.model.embed_norm.weight.dtype!=mx.bfloat16):
        raise ValueError('adapter needs frozen unsharded BF16 Inkling output head and matching A/B shapes')
    orig=lm._logits_from_norm; local='_logits_from_norm' in vars(lm) or '_logits_from_norm' in lm
    k=a.shape[0]; w=lin.weight[:v]; promoted=None; calls=[0]
    def readout(self,h):
        nonlocal promoted
        if self.training: raise ValueError('adapted readout is for a privately owned frozen model')
        z=h.astype(mx.bfloat16).reshape(-1,k); rows=z.shape[0]; calls[0]+=1
        if rows<=16 and k%256==0 and mx.metal.is_available() and mx.default_device()==mx.gpu:
            base=wide_head(z,w) if wide and 3<=rows<=8 and mx.device_info().get('device_name')=='Apple M1 Max' else head_f32(z,w)
        else:
            if promoted is None: promoted=w.astype(mx.float32)
            base=z.astype(mx.float32)@promoted.T
        return apply_delta(base,z,a,b,self.config.final_logit_softcapping).reshape(*h.shape[:-1],v)
    lm._logits_from_norm=MethodType(readout,lm)
    try: yield calls
    finally:
        if local: lm._logits_from_norm=orig
        else: delattr(lm,'_logits_from_norm')
