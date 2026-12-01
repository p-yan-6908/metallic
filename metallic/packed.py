"""Exact BF16 re-layout for Metallic's 8-way split-K verify projection (experimental)."""
from functools import lru_cache

import mlx.core as mx

from .matmul import _HDR


def pack(w, *, stripe=False):
    """Full, immutable [N,K] BF16 -> contiguous 512-element lane tiles; same bytes, no requantization."""
    if w.ndim != 2 or w.dtype != mx.bfloat16:
        raise ValueError('expected BF16 [N,K] weights')
    n,k = w.shape
    if not n or not k or n%8 or k%64:
        raise ValueError('expected N%8=0 and K%64=0')
    # [v_tile, v_hi, v_lo, k_block, tc_hi, tc_lo, pair, k_in_pair]
    x=w.reshape(n//8,2,4,k//64,2,2,2,8)
    # Metal fragment lane bits [v_hi, tc_hi, v_lo[1:0], tc_lo].
    axes=(3,0,1,4,2,5,6,7) if stripe else (0,3,1,4,2,5,6,7)
    a,b=(k//64,n//8) if stripe else (n//8,k//64)
    return mx.contiguous(x.transpose(*axes)).reshape(a,b,512)


_SOURCE = r'''
    const uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
    const uint vr=((lane>>4)<<2) | ((lane>>1)&3);
    const uint tc=((lane>>3)&1)*4 + (lane&1)*2;
    const uint nt=STRIPE ? w_shape[1] : w_shape[0];
    const uint nb=STRIPE ? w_shape[0] : w_shape[1];
    const uint vt=threadgroup_position_in_grid.x, k=nb*64, rows=x_shape[0];
    const device XTYPE* x0=x+size_t(min(tc,rows-1))*k+vr*8;
    const device XTYPE* x1=x+size_t(min(tc+1,rows-1))*k+vr*8;
    simdgroup_matrix<float,8,8> acc(0.0f);
    for (uint b=sg; b<nb; b+=8) {
        const size_t tile=STRIPE ? size_t(b)*nt+vt : size_t(vt)*nb+b;
        const device uint4* wp=reinterpret_cast<const device uint4*>(w+tile*512+lane*16);
        const uint4 w0=wp[0], w1=wp[1];
        const uint4 xa=load8<ALIGNED>(x0+b*64), xb=load8<ALIGNED>(x1+b*64);
        #pragma clang loop unroll(full)
        for(uint j=0;j<8;++j){
            simdgroup_matrix<float,8,8> a,h;
            a.thread_elements()[0]=expand_b(w0,j); a.thread_elements()[1]=expand_b(w1,j);
            h.thread_elements()[0]=expand_b(xa,j); h.thread_elements()[1]=expand_b(xb,j);
            simdgroup_multiply_accumulate(acc,a,h,acc);
        }
    }
    threadgroup float2 part[8*32];
    part[sg*32+lane]=float2(acc.thread_elements()[0],acc.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0){
        float2 z=0;
        for(uint i=0;i<8;++i) z+=part[i*32+lane];
        if(tc<rows) out[size_t(tc)*nt*8+vt*8+vr]=OTYPE(z.x);
        if(tc+1<rows) out[size_t(tc+1)*nt*8+vt*8+vr]=OTYPE(z.y);
    }
'''


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(name='metallic_packed_verify',input_names=['x','w'],output_names=['out'],
                                source=_SOURCE,header=_HDR,compile_options={'math_mode':'safe'})


def project(x,w,*,stripe=False,out_dtype=None,aligned=False):
    """Only pass the contiguous buffer returned by pack(..., stripe=stripe)."""
    if x.ndim!=2 or w.ndim!=3 or w.shape[-1]!=512 or not 1<=x.shape[0]<=8:
        raise ValueError('expected x[1..8,K] and packed weights')
    nt,nb=(w.shape[1],w.shape[0]) if stripe else w.shape[:2]
    if not nt or not nb or x.shape[1]!=nb*64 or x.dtype!=mx.bfloat16 or w.dtype!=mx.bfloat16:
        raise ValueError('incompatible packed projection')
    dtype=x.dtype if out_dtype is None else out_dtype
    if dtype not in (mx.float32,mx.bfloat16): raise ValueError('expected BF16 or FP32 output')
    return _kernel()(inputs=[x,w],template=[('STRIPE',stripe),('ALIGNED',aligned),('XTYPE',x.dtype),('OTYPE',dtype)],
                     grid=(nt*256,1,1),threadgroup=(256,1,1),output_shapes=[(x.shape[0],nt*8)],output_dtypes=[dtype])[0]
