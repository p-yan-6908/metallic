"""Label-shifted softcapped cross entropy; opt-in first-order Metal kernel.

For |score|<=c and 2c+log(V)<80, even the worst sum exp(score[j]-score[y])
fits FP32. Exclude the label and use log1p; no per-tile max or second exp pass.
"""
import math
from functools import lru_cache

import mlx.core as mx
from .loss import cross_entropy

_TILE=r'''
    const uint lane=thread_index_in_simdgroup, tile=thread_position_in_grid.x/32;
    const uint row=thread_position_in_grid.y, v=x_shape[1], n=(v+255)/256;
    if(tile>=n) return;
    const int y=ids[row];
    float sum=0;
    if(uint(y)<v){
        const size_t off=size_t(row)*v;
        const float anchor=capval(float(x[off+uint(y)]),cap);
        for(uint j=0;j<8;++j){
            const uint i=tile*256+lane+j*32;
            if(i<v && i!=uint(y)) sum+=metal::precise::exp(capval(float(x[off+i]),cap)-anchor);
        }
        sum=simd_sum(sum);
    }
    if(lane==0) parts[size_t(row)*n+tile]=sum;
'''
_ROW=r'''
    const uint row=threadgroup_position_in_grid.y, t=thread_position_in_threadgroup.x;
    const uint lane=thread_index_in_simdgroup, sg=simdgroup_index_in_threadgroup;
    const uint n=parts_shape[1], v=x_shape[1];
    float z=0;
    for(uint i=t;i<n;i+=128) z+=parts[size_t(row)*n+i];
    z=simd_sum(z);
    threadgroup float buf[4];
    if(lane==0) buf[sg]=z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0){
        z=simd_sum(lane<4?buf[lane]:0.0f);
        if(lane==0){
            const int y=ids[row];
            const float iz=1.0f/(1.0f+z);
            const float one=1.0f+z;
            // Compensated log1p: Metal has no precise::log1p(float) on M1.
            loss[row]=(one==1.0f)? z : metal::precise::log(one)*(z/(one-1.0f));
            stats[3*row]=uint(y)<v?capval(float(x[size_t(row)*v+uint(y)]),cap):0;
            stats[3*row+1]=iz; stats[3*row+2]=-z*iz;
        }
    }
'''
_GRAD=r'''
    const uint first=thread_position_in_grid.x*4, row=thread_position_in_grid.y;
    const uint v=x_shape[1];
    const int y=ids[row];
    for(uint j=0;j<4;++j){
        const uint c=first+j;
        if(c<v){
            const size_t i=size_t(row)*v+c;
            if(uint(y)>=v){dx[i]=T(0); continue;}
            const float h=metal::precise::tanh(float(x[i])/cap);
            const float d=(c==uint(y))?stats[3*row+2]:metal::precise::exp(h*cap-stats[3*row])*stats[3*row+1];
            dx[i]=T(d*(1.0f-h*h)*dy[row]);
        }
    }
'''
_HDR='inline float capval(float x,float c){return metal::precise::tanh(x/c)*c;}'


@lru_cache(maxsize=1)
def _kernels():
    def mk(n,ins,outs,src):
        return mx.fast.metal_kernel(name='metallic_bounded_ce_'+n,input_names=ins,output_names=outs,
                                    source=src,header=_HDR,compile_options={'math_mode':'safe'})
    return (mk('tile',['x','ids','cap'],['parts'],_TILE),mk('row',['x','ids','cap','parts'],['loss','stats'],_ROW),
            mk('grad',['x','ids','cap','stats','dy'],['dx'],_GRAD))


@lru_cache(maxsize=16)
def _op(c):
    tile,row,grad=_kernels(); cap=mx.array(c,mx.float32)
    @mx.custom_function
    def loss(x,ids):
        r,v=x.shape; n=(v+255)//256
        partial=tile(inputs=[x,ids,cap],grid=((n+3)//4*128,r,1),threadgroup=(128,1,1),
                     output_shapes=[(r,n)],output_dtypes=[mx.float32])[0]
        return tuple(row(inputs=[x,ids,cap,partial],grid=(128,r,1),threadgroup=(128,1,1),
                         output_shapes=[(r,),(r,3)],output_dtypes=[mx.float32,mx.float32]))
    @loss.vjp
    def bwd(primals,cots,outs):
        x,ids=primals; r,v=x.shape; w=(v+3)//4
        dx=grad(inputs=[x,ids,cap,outs[1],cots[0]],template=[('T',x.dtype)],grid=(w,r,1),
                threadgroup=(min(w,256),1,1),output_shapes=[x.shape],output_dtypes=[x.dtype])[0]
        return dx,mx.zeros_like(ids)
    return loss


def bounded_cross_entropy(logits,targets,softcap=0.0):
    """Same finite-logit, padding, shape and first-order contract as cross_entropy.

    For uncapped/large-cap, unsupported inputs and CPU, delegate to the existing
    implementation (which also performs the public API's validation).
    """
    c=float(softcap)
    if (not (0<c<=32) or logits.ndim<1 or logits.shape[-1]<1 or logits.shape[:-1]!=targets.shape
            or not targets.size or 2*c+math.log(logits.shape[-1])>=80 or not mx.metal.is_available()
            or mx.default_device()!=mx.gpu or targets.dtype!=mx.int32 or logits.dtype not in (mx.float16,mx.bfloat16,mx.float32)):
        return cross_entropy(logits,targets,c)
    loss,_=_op(c)(logits.reshape(-1,logits.shape[-1]),targets.reshape(-1))
    return loss.reshape(targets.shape)
