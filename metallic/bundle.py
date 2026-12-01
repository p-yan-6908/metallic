"""One Metal launch for the Q, output gate, K and V verify projections (v1 arithmetic).

Scoped to a privately owned, frozen Inkling model already using Metallic attention.
All four weight matrices remain in their original buffers. No persistent packing.
"""
from contextlib import contextmanager
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

from .inkling import _Projection
from .matmul import _HDR

_NAMES=('q_proj','gate_proj','k_proj','v_proj')
_STATE='_metallic_bundle_scope'
_SRC=r'''
    const uint t=threadgroup_position_in_grid.x;
    const uint nq=wq_shape[0], nk=wk_shape[0], ksize=wq_shape[1];
    uint offset, n;
    const device XTYPE *xp,*wp;
    device XTYPE *yp;
    if(t<nq/8){offset=t; n=nq; xp=q; wp=wq; yp=oq;}
    else if(t<2*nq/8){offset=t-nq/8; n=nq; xp=q; wp=wg; yp=og;}
    else if(t<(2*nq+nk)/8){offset=t-2*nq/8; n=nk; xp=k; wp=wk; yp=ok;}
    else {offset=t-(2*nq+nk)/8; n=nk; xp=v; wp=wv; yp=ov;}
    const uint n0=offset*8, rows=q_shape[1];
    const uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
    const uint vr=((lane>>4)<<2) | ((lane>>1)&3);
    const uint tc=((lane>>3)&1)*4 + (lane&1)*2;
    const device XTYPE* wt=wp+size_t(n0+vr)*ksize;
    const device XTYPE* xa=xp+size_t(min(tc,rows-1))*ksize;
    const device XTYPE* xb=xp+size_t(min(tc+1,rows-1))*ksize;
    simdgroup_matrix<float,8,8> acc(0.0f);
    for(uint block=sg*64;block<ksize;block+=8*64){
        const uint4 w0=load8<ALIGN>(wt+block+tc*8), w1=load8<ALIGN>(wt+block+(tc+1)*8);
        const uint4 x0=load8<ALIGN>(xa+block+vr*8), x1=load8<ALIGN>(xb+block+vr*8);
        #pragma clang loop unroll(full)
        for(uint j=0;j<8;++j){
            simdgroup_matrix<float,8,8> a,b;
            a.thread_elements()[0]=expand_b(w0,j); a.thread_elements()[1]=expand_b(w1,j);
            b.thread_elements()[0]=expand_b(x0,j); b.thread_elements()[1]=expand_b(x1,j);
            simdgroup_multiply_accumulate(acc,a,b,acc);
        }
    }
    threadgroup float2 part[8*32];
    part[sg*32+lane]=float2(acc.thread_elements()[0],acc.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0){
        float2 sum=0;
        for(uint i=0;i<8;++i) sum+=part[i*32+lane];
        if(tc<rows) yp[size_t(tc)*n+n0+vr]=XTYPE(sum.x);
        if(tc+1<rows) yp[size_t(tc+1)*n+n0+vr]=XTYPE(sum.y);
    }
'''


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(name='metallic_quad_proj',input_names=['q','k','v','wq','wg','wk','wv'],
                                output_names=['oq','og','ok','ov'],source=_SRC,header=_HDR,
                                compile_options={'math_mode':'safe'})


def four(q,k,v,wq,wg,wk,wv,*,aligned=False):
    if q.ndim!=3 or q.shape[0]!=1 or not 1<=q.shape[1]<=8 or q.shape!=k.shape or q.shape!=v.shape:
        raise ValueError('expected three [1,1..8,K] input arrays')
    if any(w.ndim!=2 or w.shape[1]!=q.shape[-1] or not w.shape[0] or w.shape[0]%8 for w in (wq,wg,wk,wv)) or wq.shape!=wg.shape or wk.shape!=wv.shape or not q.shape[-1] or q.shape[-1]%64:
        raise ValueError('incompatible Q/G/K/V weight shapes')
    inputs=[q,k,v,wq,wg,wk,wv]
    if any(z.dtype!=mx.bfloat16 for z in inputs): raise TypeError('four requires BF16 tensors')
    sizes=[w.shape[0] for w in inputs[3:]]
    return _kernel()(inputs=inputs,template=[('XTYPE',q.dtype),('ALIGN',aligned)],
                     grid=(sum(sizes)//8*256,1,1),threadgroup=(256,1,1),
                     output_shapes=[(1,q.shape[1],n) for n in sizes],output_dtypes=[q.dtype]*4)


class _Port(nn.Module):
    def __init__(self,prior,scope,i):
        super().__init__(); self.prior=prior; self.eval()
        self.__dict__['_scope']=scope; self.__dict__['_i']=i

    def __call__(self,x):
        live=self._scope.live
        if live is not None and live[0][self._i] is x:
            return live[1][self._i]
        return self.prior(x)


class _Scope:
    def __init__(self,projs):
        self.live=None
        self.weights=tuple(p.base.weight for p in projs)


@lru_cache(maxsize=8)
def _bundled_class(base):
    def call(self,x,*args,**kwargs):
        scope=self.__dict__[_STATE]
        def opt(i,name): return args[i] if len(args)>i else kwargs.get(name)
        k=opt(0,'key_input'); v=opt(1,'value_input')
        k=x if k is None else k; v=x if v is None else v
        if (self.training or x.ndim!=3 or x.shape[0]!=1 or not 2<=x.shape[1]<=8 or x.shape!=k.shape
                or x.shape!=v.shape or any(z.dtype!=mx.bfloat16 for z in (x,k,v)) or mx.default_device()!=mx.gpu):
            return base.__call__(self,x,*args,**kwargs)
        previous=scope.live
        try:
            scope.live=((x,x,k,v),four(x,k,v,*scope.weights,aligned=True))
            return base.__call__(self,x,*args,**kwargs)
        finally:
            scope.live=previous
    return type('MetallicBundle'+base.__name__,(base,),{'__call__':call})


@contextmanager
def bundled_attention(lm):
    """Nest INSIDE attention_kernel. No activation can survive one attention call."""
    changes=[]
    try:
        for layer in lm.model.layers:
            attn=getattr(layer,'self_attn',None)
            ps=[getattr(attn,name,None) for name in _NAMES]
            if not all(type(p) is _Projection for p in ps): continue
            if attn.training or _STATE in attn.__dict__: raise ValueError('need an unshared eval attention instance')
            scope=_Scope(ps); original=type(attn)
            changes.append((attn,original,ps)); attn.__dict__[_STATE]=scope
            for i,name in enumerate(_NAMES): setattr(attn,name,_Port(ps[i],scope,i))
            attn.__class__=_bundled_class(original)
        if not changes: raise ValueError('no Metallic Q/G/K/V projections to bundle')
        yield len(changes)
    finally:
        for attn,original,ps in reversed(changes):
            attn.__class__=original
            for name,p in zip(_NAMES,ps): setattr(attn,name,p)
            attn.__dict__.pop(_STATE,None)
