"""Skinny BF16 dense projection on M1: use SIMD matrices with FP32 accumulators.

A SIMD group computes 8 output columns by <=8 token rows. Split K across SIMD
 groups for parallelism even on a 1024-column attention projection. Unlike the
 scalar logits experiment this changes summation order: not a bit-exact path.
"""
from functools import lru_cache
import mlx.core as mx

_MMA = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint vr = ((lane >> 4) << 2) | ((lane >> 1) & 3);
    const uint tc = ((lane >> 3) & 1)*4 + (lane & 1)*2;
    const uint n0 = threadgroup_position_in_grid.x * 8;
    const uint ksize = w_shape[1], n = w_shape[0], rows = x_shape[0];
    const device XTYPE* wt = w + size_t(n0+vr)*ksize;
    const device XTYPE* xa = x + size_t(min(tc,rows-1))*ksize;
    const device XTYPE* xb = x + size_t(min(tc+1,rows-1))*ksize;
    simdgroup_matrix<float,8,8> acc(0.0f);
    for (uint block=sg*64; block<ksize; block+=SPLIT*64) {
        const uint4 w0=load8<ALIGNED>(wt+block+tc*8);
        const uint4 w1=load8<ALIGNED>(wt+block+(tc+1)*8);
        const uint4 x0=load8<ALIGNED>(xa+block+vr*8);
        const uint4 x1=load8<ALIGNED>(xb+block+vr*8);
        #pragma clang loop unroll(full)
        for (uint j=0;j<8;++j) {
            simdgroup_matrix<float,8,8> a,b;
            a.thread_elements()[0]=expand_b(w0,j);
            a.thread_elements()[1]=expand_b(w1,j);
            b.thread_elements()[0]=expand_b(x0,j);
            b.thread_elements()[1]=expand_b(x1,j);
            simdgroup_multiply_accumulate(acc,a,b,acc);
        }
    }
    threadgroup float2 partial[SPLIT*32];
    partial[sg*32+lane]=float2(acc.thread_elements()[0],acc.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg==0) {
        float2 sum=0;
        for (uint p=0;p<SPLIT;++p) sum+=partial[p*32+lane];
        if(tc<rows) out[size_t(tc)*n+n0+vr]=OTYPE(sum.x);
        if(tc+1<rows) out[size_t(tc+1)*n+n0+vr]=OTYPE(sum.y);
    }
'''
_HDR = r'''
template <bool ALIGNED, class T> inline uint4 load8(const device T* p) {
    if constexpr (ALIGNED) return *reinterpret_cast<const device uint4*>(p);
    const device packed_ushort4* q=reinterpret_cast<const device packed_ushort4*>(p);
    return uint4(as_type<uint2>(ushort4(q[0])),as_type<uint2>(ushort4(q[1])));
}
inline float expand_b(uint4 word, uint j) {
    uint u=word[j/2];
    return as_type<float>((j&1) ? u&0xffff0000u : u<<16);
}
'''


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(name='metallic_skinny_bf16_mma',input_names=['x','w'],
                                output_names=['out'],source=_MMA,header=_HDR,
                                compile_options={'math_mode':'safe'})


def skinny(x,w,*,split=8,out_dtype=None,aligned=False):
    """Dense BF16 W[N,K] and x[R,K], N%8=K%64=0; returns [R,N]. Inference only.

    Generic loads support even offset/sliced views. Set aligned=True only for
    tensors known to start on a 16-byte boundary (the full Inkling projections).
    """
    out_dtype = x.dtype if out_dtype is None else out_dtype
    if x.ndim!=2 or w.ndim!=2 or x.shape[1]!=w.shape[1]:
        raise ValueError('expected x[R,K], W[N,K]')
    r,k=x.shape; n=w.shape[0]
    if not (1<=r<=8 and n>0 and n%8==0 and k>0 and k%64==0 and split in (1,2,4,8,16,32)):
        raise ValueError('requires 1..8 rows, N%8=0, K%64=0 and a supported SIMD split')
    if x.dtype!=mx.bfloat16 or w.dtype!=mx.bfloat16 or out_dtype not in (mx.bfloat16,mx.float32):
        raise TypeError('requires BF16 inputs and BF16/FP32 output')
    return _kernel()(inputs=[x,w],template=[('SPLIT',split),('ALIGNED',aligned),('XTYPE',mx.bfloat16),('OTYPE',out_dtype)],
                     grid=(n//8*32*split,1,1),threadgroup=(32*split,1,1),
                     output_shapes=[(r,n)],output_dtypes=[out_dtype])[0]
