"""Narrow BF16-by-BF16 -> FP32 large-vocabulary head on M1; no FP32 weight shadow.

The vocabulary may end mid-tile (Inkling has 200,058 real classes). Each SIMD group
owns a class tile. The no-split variant avoids shared-memory stores/barriers entirely.
Arithmetic is numerically close to, not bit-identical to, native FP32 GEMM.
"""
from functools import lru_cache
import mlx.core as mx
from .matmul import _HDR

_SRC=r'''
    const uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
    const uint vr=((lane>>4)<<2)|((lane>>1)&3), tc=((lane>>3)&1)*4+(lane&1)*2;
    const uint c0=threadgroup_position_in_grid.x*8,r0=threadgroup_position_in_grid.y*8;
    const uint k=w_shape[1],v=w_shape[0],m=x_shape[0];
    const device T* wt=w+size_t(min(c0+vr,v-1))*k;
    const device T* a0=x+size_t(min(r0+tc,m-1))*k;
    const device T* a1=x+size_t(min(r0+tc+1,m-1))*k;
    simdgroup_matrix<float,8,8> acc(0.0f);
    for(uint i=sg*64;i<k;i+=SPLIT*64){
        const uint4 w0=load8<false>(wt+i+tc*8), w1=load8<false>(wt+i+(tc+1)*8);
        const uint4 x0=load8<false>(a0+i+vr*8), x1=load8<false>(a1+i+vr*8);
        #pragma clang loop unroll(full)
        for(uint j=0;j<8;++j){
            simdgroup_matrix<float,8,8> wa,xb;
            wa.thread_elements()[0]=expand_b(w0,j); wa.thread_elements()[1]=expand_b(w1,j);
            xb.thread_elements()[0]=expand_b(x0,j); xb.thread_elements()[1]=expand_b(x1,j);
            simdgroup_multiply_accumulate(acc,wa,xb,acc);
        }
    }
    float2 val(acc.thread_elements()[0],acc.thread_elements()[1]);
    if constexpr(SPLIT>1){
        threadgroup float2 part[SPLIT*32]; part[sg*32+lane]=val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(sg!=0) return;
        val=part[lane];
        #pragma clang loop unroll(full)
        for(uint s=1;s<SPLIT;++s) val+=part[32*s+lane];
    }
    if(c0+vr<v){
        if(r0+tc<m) out[size_t(r0+tc)*v+c0+vr]=val.x;
        if(r0+tc+1<m) out[size_t(r0+tc+1)*v+c0+vr]=val.y;
    }
'''

@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(name='metallic_wide_bf16_head',input_names=['x','w'],output_names=['out'],
                                source=_SRC,header=_HDR,compile_options={'math_mode':'safe'})


def wide_head(x,w,split=1):
    if (x.ndim!=2 or w.ndim!=2 or not 1<=x.shape[0]<=16 or x.shape[1]!=w.shape[1] or not w.size or w.shape[1]%64
            or w.dtype!=mx.bfloat16 or x.dtype!=w.dtype or split not in (1,2,4,8)):
        raise ValueError('expected 1..16 BF16 rows, W[V,K] BF16, K%64==0 and split in 1,2,4,8')
    m,v=x.shape[0],w.shape[0]
    return _kernel()(inputs=[x,w],template=[('SPLIT',split),('T',x.dtype)],grid=(((v+7)//8)*32*split,(m+7)//8,1),
                     threadgroup=(32*split,1,1),output_shapes=[(m,v)],output_dtypes=[mx.float32])[0]
