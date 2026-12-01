"""Small-row BF16 linear -> FP32 logits. No weight repacking or target quantization."""
from functools import lru_cache

import mlx.core as mx

# Per SIMD lane, preserve 8 consecutive FMAs, one add per K/256 block, then
# simd_sum. This matches the installed Inkling head's reduction order. Vector
# load 16 B at a time and expand BF16 with integer shifts (including subnormals).
_SOURCE = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint group = thread_position_in_grid.x / 32;
    const uint v0 = group * OUTS;
    const uint ksize = w_shape[1], vocab = w_shape[0];
    if (v0 >= vocab) return;
    float total[OUTS][ROWS] = {};
    for (uint k = lane * 8; k < ksize; k += 256) {
        float tmp[ROWS][8];
        for (uint r = 0; r < ROWS; ++r) {
            const device float4* a = reinterpret_cast<const device float4*>(x + r*ksize + k);
            const float4 lo = a[0], hi = a[1];
            for (uint j=0; j<4; ++j) { tmp[r][j]=lo[j]; tmp[r][j+4]=hi[j]; }
        }
        for (uint o = 0; o < OUTS; ++o) {
            const size_t offset = size_t(min(v0+o, vocab-1)) * ksize + k;
            const device packed_ushort4* wb = reinterpret_cast<const device packed_ushort4*>(w + offset);
            const uint4 b = uint4(as_type<uint2>(ushort4(wb[0])),as_type<uint2>(ushort4(wb[1])));
            float vals[8];
            for (uint j=0; j<4; ++j) {
                vals[2*j] = as_type<float>(b[j] << 16);
                vals[2*j+1] = as_type<float>(b[j] & 0xffff0000u);
            }
            for (uint r = 0; r < ROWS; ++r) {
                float s = 0;
                for (uint j=0; j<8; ++j) s = fma(vals[j], tmp[r][j], s);
                total[o][r] += s;
            }
        }
    }
    for (uint o=0; o<OUTS; ++o) for (uint r=0; r<ROWS; ++r) {
        const float s = simd_sum(total[o][r]);
        if (lane == 0 && v0+o < vocab) y[size_t(r)*vocab+v0+o] = s;
    }
'''


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(name='metallic_bf16_head', input_names=['x', 'w'],
                                output_names=['y'], source=_SOURCE,
                                compile_options={'math_mode': 'safe'})


def head(x, w, *, outs=2, simds=4):
    """Experimental exact-order projection for the Inkling BF16 head; no weight copy.

    x [rows, hidden], w [vocab, hidden]. MLX handles noncontiguous strides;
    packed weight loads also support an odd BF16 element offset.
    """
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError('expected x[R,K] and w[V,K]')
    rows, k = x.shape
    v = w.shape[0]
    if (not 1 <= rows <= 16 or not v or not k or k % 256 or
            x.dtype != mx.bfloat16 or w.dtype != mx.bfloat16):
        raise ValueError('requires BF16, 1..16 rows, V>0, K a positive multiple of 256')
    if outs not in (1, 2, 4, 8) or simds not in (1, 2, 4, 8):
        raise ValueError('unsupported tile')
    groups = (v + outs * simds - 1) // (outs * simds)
    return _kernel()(inputs=[x.astype(mx.float32), w], template=[('ROWS', rows), ('OUTS', outs)],
                     grid=(groups * 32 * simds, 1, 1), threadgroup=(32*simds, 1, 1),
                     output_shapes=[(rows, v)], output_dtypes=[mx.float32])[0]
