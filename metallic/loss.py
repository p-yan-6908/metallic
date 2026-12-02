"""Fused token cross-entropy with optional logit softcap, FP32 reductions, and a first-order VJP."""
from functools import lru_cache
import math

import mlx.core as mx
import mlx.nn as nn

from .dispatch import loss_backend

# Stage 1: a SIMD group owns 256 consecutive classes in one row; 4 independent
# groups per threadgroup, no threadgroup memory or barriers. Masked rows exit early.
_BLOCK = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint group = thread_position_in_grid.x / 32;
    const uint row = thread_position_in_grid.y;
    const uint v = x_shape[1], blocks = (v + 255) / 256;
    if (group >= blocks) return;
    const size_t off = (size_t(row) * blocks + group) * 2;
    if (uint(ids[row]) >= v) {
        if (lane == 0) { pairs[off] = -INFINITY; pairs[off + 1] = 0.0f; }
        return;
    }
    const uint col = group * 256 + lane;
    const size_t row_base = size_t(row) * v;
    float a[8];
    float m = -INFINITY;
    if (group * 256 + 256 <= v) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8; ++j) {
            a[j] = cap_value<SOFT>(float(x[row_base + col + j * 32]), cap);
            m = max(m, a[j]);
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8; ++j) {
            const uint i = col + j * 32;
            a[j] = i < v ? cap_value<SOFT>(float(x[row_base + i]), cap) : -INFINITY;
            m = max(m, a[j]);
        }
    }
    m = simd_max(m);
    float z = 0;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 8; ++j) z += metal::precise::exp(a[j] - m);
    z = simd_sum(z);
    if (lane == 0) {
        pairs[off] = m; pairs[off + 1] = z;
    }
'''
# Stage 2: collapse the stable (max, shifted-sum) pairs and gather the label.
_ROW = r'''
    const uint row=threadgroup_position_in_grid.y, t=thread_position_in_threadgroup.x;
    const uint sg=simdgroup_index_in_threadgroup, lane=thread_index_in_simdgroup;
    const uint n=pairs_shape[1], v=x_shape[1];
    const int y=ids[row];
    if(uint(y)>=v) {
        if(t==0) { loss[row]=0.0f; stats[row*2]=0.0f; stats[row*2+1]=0.0f; }
        return;
    }
    const auto p=pairs+size_t(row)*n*2;
    threadgroup float scratch[8];
    float m=-INFINITY;
    for(uint j=t; j<n; j+=256) m=max(m,p[2*j]);
    m=simd_max(m);
    if(lane==0) scratch[sg]=m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m=simd_max(lane<8 ? scratch[lane] : -INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float z=0;
    for(uint j=t; j<n; j+=256) z += p[2*j+1] * metal::precise::exp(p[2*j]-m);
    z=simd_sum(z);
    if(lane==0) scratch[sg]=z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg==0) {
        z=simd_sum(lane<8 ? scratch[lane] : 0.0f);
        if(lane==0) {
            loss[row]=(m-cap_value<SOFT>(float(x[size_t(row)*v+uint(y)]),cap)) + metal::precise::log(z);
            stats[row*2]=m; stats[row*2+1]=1.0f/z;
        }
    }
'''
# Backward: 4 consecutive classes per thread so row metadata is loaded once per 4 logits.
_GRAD = r'''
    const uint c0 = thread_position_in_grid.x * 4;
    const uint row = thread_position_in_grid.y;
    const uint v = x_shape[1];
    if (c0 >= v) return;
    const size_t base = size_t(row) * v + c0;
    const int y = ids[row];
    if (uint(y) >= v) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) if (c0 + j < v) dx[base + j] = T(0);
        return;
    }
    const float m = stats[row * 2];
    const float inv_z = stats[row * 2 + 1];
    const float dl = dloss[row];
    const uint yu = uint(y);
    if (c0 + 4 <= v) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            const float raw = float(x[base + j]);
            float score = raw, deriv = 1.0f;
            if constexpr (SOFT) {
                const float h = metal::precise::tanh(raw / cap);
                score = h * cap; deriv = 1.0f - h * h;
            }
            const float p = metal::precise::exp(score - m) * inv_z;
            dx[base + j] = T((p - float(yu == c0 + j)) * deriv * dl);
        }
    } else {
        for (uint j = 0; j < 4 && c0 + j < v; ++j) {
            const float raw = float(x[base + j]);
            float score = raw, deriv = 1.0f;
            if constexpr (SOFT) {
                const float h = metal::precise::tanh(raw / cap);
                score = h * cap; deriv = 1.0f - h * h;
            }
            const float p = metal::precise::exp(score - m) * inv_z;
            dx[base + j] = T((p - float(yu == c0 + j)) * deriv * dl);
        }
    }
'''
_HEADER = r'''
template <bool SOFT> inline float cap_value(float x, float c) {
    if constexpr (SOFT) return metal::precise::tanh(x/c)*c;
    else return x;
}
'''


@lru_cache(maxsize=1)
def _kernels():
    def kernel(name, ins, outs, code):
        return mx.fast.metal_kernel(name='metallic_ce_'+name, input_names=ins,
                                    output_names=outs, source=code, header=_HEADER,
                                    compile_options={'math_mode':'safe'})
    return (kernel('blocks',['x','ids','cap'],['pairs'],_BLOCK),
            kernel('rows',['x','cap','ids','pairs'],['loss','stats'],_ROW),
            kernel('grad',['x','cap','ids','stats','dloss'],['dx'],_GRAD))


@lru_cache(maxsize=16)
def _op(softcap):
    blk, row, grad = _kernels()
    cap = mx.array(softcap, mx.float32)
    spec = [('SOFT', bool(softcap))]

    @mx.custom_function
    def calculate(x, ids):
        rows, v = x.shape
        n = (v+255)//256
        pairs = blk(inputs=[x,ids,cap], template=spec, grid=(((n+3)//4)*128,rows,1),
                    threadgroup=(128,1,1), output_shapes=[(rows,n,2)], output_dtypes=[mx.float32])[0]
        return tuple(row(inputs=[x,cap,ids,pairs], template=spec, grid=(256,rows,1),
                         threadgroup=(256,1,1), output_shapes=[(rows,), (rows,2)],
                         output_dtypes=[mx.float32,mx.float32]))

    @calculate.vjp
    def backward(primals, cotangents, outputs):
        x, ids = primals
        rows,v = x.shape
        w = (v + 3) // 4
        dx = grad(inputs=[x,cap,ids,outputs[1],cotangents[0]], template=spec+[('T',x.dtype)],
                  grid=(w,rows,1), threadgroup=(min(w,256),1,1), output_shapes=[x.shape],
                  output_dtypes=[x.dtype])[0]
        return dx, mx.zeros_like(ids)
    return calculate


def reference(logits, targets, softcap=0.0):
    """Differentiable MLX reference (including the same padding convention)."""
    x = logits.astype(mx.float32)
    if not targets.size:
        return x.sum(axis=-1)  # empty leading dimensions; logsumexp rejects empty input
    if softcap:
        x = softcap * mx.tanh(x / softcap)
    valid = (targets>=0) & (targets<x.shape[-1])
    loss = nn.losses.cross_entropy(x, mx.where(valid, targets, 0), reduction='none')
    return mx.where(valid, loss, 0.0)


def cross_entropy(logits, targets, softcap=0.0, *, backend=None):
    """Per-token FP32 loss on finite logits. All out-of-vocabulary IDs are masked (zero loss/gradient).

    Supports integer class indices (int32), not probability targets. Returns the
    shape of `targets`; take your own sum/mean (exclude padding from the divisor).
    GPU: one FP32 pair per 256 classes plus two floats per row; backward recomputes
    probabilities directly into the logits gradient. First-order reverse-mode only.

    backend='auto' only uses measured M1 Max signatures, 'native' uses MLX,
    and 'metal' requires a Metal GPU for nonempty input. When omitted, retain
    the original behavior: use Metal on GPU and native MLX elsewhere.
    """
    if logits.ndim<1 or logits.shape[-1]==0 or logits.shape[:-1]!=targets.shape:
        raise ValueError('expected logits [..., vocab>0] and matching targets [...]')
    if targets.dtype!=mx.int32 or logits.dtype not in (mx.float16,mx.bfloat16,mx.float32):
        raise TypeError('expected int32 targets and FP16, BF16 or FP32 logits')
    softcap=float(softcap)
    if not math.isfinite(softcap) or softcap<0:
        raise ValueError('softcap must be finite and >= 0 (0 disables)')
    if loss_backend(logits.shape, logits.dtype, softcap, backend=backend) == 'native':
        return reference(logits, targets, softcap)
    v=logits.shape[-1]
    losses,_ = _op(softcap)(logits.reshape(-1,v), targets.reshape(-1))
    return losses.reshape(targets.shape)
