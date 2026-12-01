"""Experimental fused BF16 adapter projection + residual; first-order reverse mode."""
from functools import lru_cache
import mlx.core as mx

_SRC=r'''
    const uint col=thread_position_in_grid.x, r0=thread_position_in_grid.y*4;
    const uint n=base_shape[1], rows=base_shape[0];
    if(col>=n) return;
    float acc[4]={};
    #pragma clang loop unroll(full)
    for(uint j=0;j<RANK;++j){
        const float weight=float(b[size_t(j)*n+col]);
        #pragma clang loop unroll(full)
        for(uint i=0;i<4;++i){
            const uint row=min(r0+i,rows-1);
            acc[i]=fma(float(h[size_t(row)*RANK+j]),weight,acc[i]);
        }
    }
    for(uint i=0;i<4 && r0+i<rows;++i){
        const size_t ix=size_t(r0+i)*n+col;
        // Two BF16 rounding points: the low-rank projection, then residual addition.
        out[ix]=T(float(base[ix])+float(T(acc[i])));
    }
'''


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(name='metallic_adapter_add',input_names=['base','h','b'],output_names=['out'],
                                source=_SRC,compile_options={'math_mode':'safe'})


@mx.custom_function
def _fused(base,h,b):
    rows,n=base.shape
    return _kernel()(inputs=[base,h,b],template=[('RANK',h.shape[1]),('T',h.dtype)],grid=(n,(rows+3)//4,1),
                     threadgroup=(min(n,128),1,1),output_shapes=[base.shape],output_dtypes=[base.dtype])[0]


@_fused.vjp
def _back(primals,dy,outputs):
    base,h,b=primals
    return dy,dy@b.T,h.T@dy


def lora_add(base,h,b):
    if (base.ndim!=2 or h.ndim!=2 or b.ndim!=2 or h.shape[0]!=base.shape[0]
            or b.shape!=(h.shape[1],base.shape[1])): raise ValueError('expected base[M,N], H[M,K], B[K,N]')
    if (base.dtype==h.dtype==b.dtype==mx.bfloat16 and h.shape[1] in (4,8,16) and base.size
            and mx.metal.is_available() and mx.default_device()==mx.gpu): return _fused(base,h,b)
    return base+h@b
