"""Compressed-domain quantized scaled dot-product attention for Apple Metal.

The MMA kernels dequantize 2/4/8-bit affine KV tiles on chip and use online
softmax: none writes dequantized KV or a [B, H, L, S] score matrix to DRAM.

* Decode and short cached chunks: pack (GQA head, query token) rows sharing a
  KV head into one 8-row tile. Split the KV scan for parallelism, then merge
  FP32 partials; a single partition writes the final result directly.
* Long prefill at D=64/128: each SIMD group owns eight complete query rows.
  Keep Q, scores, softmax and output fragments private; share only K/V tiles.
* Other prefill (including D=256): split the matrix work across SIMD groups
  and exchange scores via threadgroup memory to limit register pressure.

See RESEARCH.md for the Flash-Decoding, FlashInfer and FlashAttention-2
references, schedule boundaries and M1 Max measurements.
"""
from contextlib import contextmanager
from functools import lru_cache
import threading
from typing import Optional

import mlx.core as mx

_SUPPORTED_BITS = frozenset({2, 4, 8})
_SUPPORTED_GROUP_SIZES = frozenset({32, 64, 128})
_SUPPORTED_HEAD_DIMS = frozenset({64, 128, 256})
_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16)

_PATCH_LOCK = threading.Lock()
_PATCH_DEPTH = 0
_ORIG_MLX_LM_QSDPA = None


# Shared addressing for sliced QuantizedKVCache views (strides are in elements).
_KV_BASES = """
    const device uint32_t* kw_base = kw + (size_t)b * kw_strides[0] + (size_t)hkv * kw_strides[1];
    const device T* ks_base = ks + (size_t)b * ks_strides[0] + (size_t)hkv * ks_strides[1];
    const device T* kb_base = kb + (size_t)b * kb_strides[0] + (size_t)hkv * kb_strides[1];
    const device uint32_t* vw_base = vw + (size_t)b * vw_strides[0] + (size_t)hkv * vw_strides[1];
    const device T* vs_base = vs + (size_t)b * vs_strides[0] + (size_t)hkv * vs_strides[1];
    const device T* vb_base = vb + (size_t)b * vb_strides[0] + (size_t)hkv * vb_strides[1];
    const size_t kw_s_str = (size_t)kw_strides[2];
    const size_t ks_s_str = (size_t)ks_strides[2];
    const size_t kb_s_str = (size_t)kb_strides[2];
    const size_t vw_s_str = (size_t)vw_strides[2];
    const size_t vs_s_str = (size_t)vs_strides[2];
    const size_t vb_s_str = (size_t)vb_strides[2];
"""


def _vec_dequant_loop(
    bits: int,
    gs: int,
    d: int,
    n_threads: int,
    kv: str,
    tile: str,
) -> str:
    """Emit vectorized cooperative dequant for K or V into a 32-row half tile.

    Uses 128-bit ``uint4`` loads for 4-bit (32 vals/vec) and 8-bit (16 vals/vec),
    and 64-bit ``uint2`` loads for 2-bit (32 vals/vec). Every vector stays within
    one quantization group (since ``gs >= 32``), cutting scale/bias loads 2-4x.
    """
    vals_per_word = 32 // bits
    words_per_row = d // vals_per_word
    vec_words = 2 if bits == 2 else 4
    vals_per_vec = vec_words * vals_per_word  # 32 for 2/4-bit, 16 for 8-bit
    vecs_per_row = words_per_row // vec_words
    total_vecs = 32 * vecs_per_row
    vecs_per_group = gs // vals_per_vec

    if bits == 4:
        unpack = """
            const uint4 vw_v = *reinterpret_cast<const device uint4*>(w_row + v * 4);
            #pragma clang loop unroll(full)
            for (uint wi = 0; wi < 4; ++wi) {
                const uchar4 b4 = as_type<uchar4>(vw_v[wi]);
                const half4 ev = fma(half4(b4 & uchar4(0x0Fu)), q_sc, q_bi);
                const half4 od = fma(half4(b4 >> 4), q_sc, q_bi);
                threadgroup half* d_p = dst + wi * 8;
                d_p[0] = ev.x; d_p[1] = od.x; d_p[2] = ev.y; d_p[3] = od.y;
                d_p[4] = ev.z; d_p[5] = od.z; d_p[6] = ev.w; d_p[7] = od.w;
            }"""
        zero_vec = """
            #pragma clang loop unroll(full)
            for (uint wi = 0; wi < 4; ++wi) {
                *reinterpret_cast<threadgroup uint4*>(dst + wi * 8) = uint4(0);
            }"""
    elif bits == 8:
        unpack = """
            const uint4 vw_v = *reinterpret_cast<const device uint4*>(w_row + v * 4);
            #pragma clang loop unroll(full)
            for (uint wi = 0; wi < 4; ++wi) {
                const uchar4 b4 = as_type<uchar4>(vw_v[wi]);
                const half4 hv = fma(half4(b4), q_sc, q_bi);
                threadgroup half* d_p = dst + wi * 4;
                d_p[0] = hv.x; d_p[1] = hv.y; d_p[2] = hv.z; d_p[3] = hv.w;
            }"""
        zero_vec = """
            *reinterpret_cast<threadgroup uint4*>(dst) = uint4(0);
            *reinterpret_cast<threadgroup uint4*>(dst + 8) = uint4(0);"""
    elif bits == 2:
        unpack = """
            const uint2 vw_v = *reinterpret_cast<const device uint2*>(w_row + v * 2);
            #pragma clang loop unroll(full)
            for (uint wi = 0; wi < 2; ++wi) {
                const uchar4 b4 = as_type<uchar4>(vw_v[wi]);
                const half4 v0 = fma(half4(b4 & uchar4(0x03u)), q_sc, q_bi);
                const half4 v1 = fma(half4((b4 >> 2) & uchar4(0x03u)), q_sc, q_bi);
                const half4 v2 = fma(half4((b4 >> 4) & uchar4(0x03u)), q_sc, q_bi);
                const half4 v3 = fma(half4(b4 >> 6), q_sc, q_bi);
                threadgroup half* d_p = dst + wi * 16;
                d_p[0] = v0.x;  d_p[1] = v1.x;  d_p[2] = v2.x;  d_p[3] = v3.x;
                d_p[4] = v0.y;  d_p[5] = v1.y;  d_p[6] = v2.y;  d_p[7] = v3.y;
                d_p[8] = v0.z;  d_p[9] = v1.z;  d_p[10] = v2.z; d_p[11] = v3.z;
                d_p[12] = v0.w; d_p[13] = v1.w; d_p[14] = v2.w; d_p[15] = v3.w;
            }"""
        zero_vec = """
            #pragma clang loop unroll(full)
            for (uint wi = 0; wi < 4; ++wi) {
                *reinterpret_cast<threadgroup uint4*>(dst + wi * 8) = uint4(0);
            }"""
    else:
        raise ValueError(f"unsupported bits: {bits}")

    return f"""
        #pragma clang loop unroll(full)
        for (uint idx = tid; idx < {total_vecs}u; idx += {n_threads}u) {{
            const uint n = idx / {vecs_per_row}u;
            const uint v = idx - n * {vecs_per_row}u;
            threadgroup half* dst = {tile} + n * D_PAD + v * {vals_per_vec}u;
            if (n < valid_n) {{
                const size_t s_abs = (size_t)s0 + n;
                const uint g = v / {vecs_per_group}u;
                const half q_sc = half({kv}s_base[s_abs * {kv}s_s_str + g]);
                const half q_bi = half({kv}b_base[s_abs * {kv}b_s_str + g]);
                const device uint32_t* w_row = {kv}w_base + s_abs * {kv}w_s_str;
                {unpack}
            }} else {{
                {zero_vec}
            }}
        }}"""


@lru_cache(maxsize=None)
def _decode_split_kernel(d: int, bits: int, gs: int, single_split: bool):
    """Split KV across threadgroups; pack (query head, token) into 8-row MMA tiles."""
    bn = 32
    d_pad = d + 8
    d_tiles = d // 8
    d_sg = d // 4
    d_sg_tiles = d_sg // 8  # 2 for D=64, 4 for D=128, 8 for D=256

    o_decls = "\n".join(
        f"    simdgroup_matrix<float, 8, 8> o{i}(0.0f);"
        for i in range(d_sg_tiles)
    )
    o_rescale = "\n".join(
        f"                o{i}.thread_elements()[0] *= a_row; o{i}.thread_elements()[1] *= a_row;"
        for i in range(d_sg_tiles)
    )
    pv_body = []
    for i in range(0, d_sg_tiles, 2):
        pv_body.append(
            f"""
            simdgroup_load(v0, KVs + (kt * 8) * D_PAD + d_off + {i * 8}, D_PAD);
            simdgroup_load(v1, KVs + (kt * 8) * D_PAD + d_off + {(i + 1) * 8}, D_PAD);
            simdgroup_multiply_accumulate(o{i}, pm, v0, o{i});
            simdgroup_multiply_accumulate(o{i + 1}, pm, v1, o{i + 1});"""
        )
    # With one partition the accumulator is already final. Normalize and cast
    # once here rather than writing FP32 partials and launching a merge.
    if single_split:
        out_type, out_row = "T", "row"
        norm = "(tg_l[mat_row] > 0.0f) ? 1.0f / tg_l[mat_row] : 0.0f"
        store_ml = ""
    else:
        out_type, out_row, norm = "float", "(row * n_splits + split_idx)", "1.0f"
        store_ml = """
        if (tid < row_count) {
            size_t ml_off = ((out_row0 + tid) * n_splits + split_idx) * 2u;
            part_ml[ml_off] = tg_m[tid];
            part_ml[ml_off + 1u] = tg_l[tid];
        }"""
    o_store = "\n".join(
        f"        dst[{i * 8 + j}] = {out_type}(o{i}.thread_elements()[{j}] * norm);"
        for i in range(d_sg_tiles) for j in range(2)
    )

    deq_k = _vec_dequant_loop(bits, gs, d, 128, "k", "KVs")
    deq_v = _vec_dequant_loop(bits, gs, d, 128, "v", "KVs")

    src = f"""
    constexpr uint BN = {bn};
    constexpr uint D = {d};
    constexpr uint D_PAD = {d_pad};
    constexpr uint D_TILES = {d_tiles};
    constexpr uint D_SG = {d_sg};
    constexpr float LOG2E = 1.4426950408889634f;

    const uint split_idx = threadgroup_position_in_grid.x;
    const uint n_splits = threadgroups_per_grid.x;
    const uint block_y = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint Hq = q_shape[1];
    const uint Hkv = kw_shape[1];
    const uint S = kw_shape[2];
    const uint G = Hq / Hkv;
    // At L=1 the compiler folds away all token indexing and masking. Otherwise
    // consecutive rows are (head, token) in the same order as the final output.
    const uint L = MULTI_TOKEN ? q_shape[2] : 1u;
    const uint rows_per_kv = G * L;
    const uint tiles_per_kv = (rows_per_kv + 7u) >> 3;
    const uint kv_bh = block_y / tiles_per_kv;
    const uint b = kv_bh / Hkv;
    const uint hkv = kv_bh - b * Hkv;
    const uint row0 = (block_y % tiles_per_kv) * 8u;
    const uint row_count = min(8u, rows_per_kv - row0);
    const size_t out_row0 = (size_t)kv_bh * rows_per_kv + row0;

    // Split S on BN=32 boundaries so every split except the last has full tiles.
    const uint total_tiles = (S + BN - 1u) / BN;
    const uint tiles_per_split = (total_tiles + n_splits - 1u) / n_splits;
    const uint s_start = split_idx * tiles_per_split * BN;
    const uint s_end = min(S, s_start + tiles_per_split * BN);
    const float scale = params[0] * LOG2E;

    threadgroup half Qs[8 * D_PAD];
    threadgroup half KVs[BN * D_PAD];
    threadgroup float Ss[8 * 36];
    threadgroup half Ps[8 * 36];
    threadgroup float tg_m[8], tg_l[8], tg_alpha[8];

    const size_t q_b_off = (size_t)b * q_strides[0];
    const size_t q_h_str = (size_t)q_strides[1];
    const size_t q_d_str = (size_t)q_strides[3];
    for (uint idx = tid; idx < 8u * D; idx += 128u) {{
        uint r = idx / D;
        uint c = idx - r * D;
        const uint row = row0 + r;
        const size_t q_off = q_b_off + (hkv * G + row / L) * q_h_str
            + (size_t)(row % L) * q_strides[2];
        Qs[r * D_PAD + c] = (r < row_count)
            ? half(float(q[q_off + (size_t)c * q_d_str]) * scale) : half(0.0f);
    }}
    if (tid < 8u) {{
        tg_m[tid] = -INFINITY;
        tg_l[tid] = 0.0f;
        tg_alpha[tid] = 0.0f;
    }}

{o_decls}

{_KV_BASES}

    const uint mat_row = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    const uint d_off = sg * D_SG;
    const uint k_col0 = sg * 8u;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s0 = s_start; s0 < s_end; s0 += BN) {{
        const uint valid_n = min(BN, s_end - s0);

        // 1. Vectorized cooperative dequant K -> KVs
        {deq_k}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Q @ K^T with 4-way ILP accumulators (sg owns 8 keys [k_col0..+7])
        simdgroup_matrix<float, 8, 8> s0_m(0.0f), s1_m(0.0f), s2_m(0.0f), s3_m(0.0f);
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; dt += 4u) {{
            simdgroup_matrix<half, 8, 8> mq0, mq1, mq2, mq3, mk0, mk1, mk2, mk3;
            simdgroup_load(mq0, Qs + (dt + 0u) * 8u, D_PAD);
            simdgroup_load(mk0, KVs + k_col0 * D_PAD + (dt + 0u) * 8u, D_PAD, ulong2(0, 0), true);
            simdgroup_load(mq1, Qs + (dt + 1u) * 8u, D_PAD);
            simdgroup_load(mk1, KVs + k_col0 * D_PAD + (dt + 1u) * 8u, D_PAD, ulong2(0, 0), true);
            simdgroup_load(mq2, Qs + (dt + 2u) * 8u, D_PAD);
            simdgroup_load(mk2, KVs + k_col0 * D_PAD + (dt + 2u) * 8u, D_PAD, ulong2(0, 0), true);
            simdgroup_load(mq3, Qs + (dt + 3u) * 8u, D_PAD);
            simdgroup_load(mk3, KVs + k_col0 * D_PAD + (dt + 3u) * 8u, D_PAD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0_m, mq0, mk0, s0_m);
            simdgroup_multiply_accumulate(s1_m, mq1, mk1, s1_m);
            simdgroup_multiply_accumulate(s2_m, mq2, mk2, s2_m);
            simdgroup_multiply_accumulate(s3_m, mq3, mk3, s3_m);
        }}
        s0_m.thread_elements()[0] += s1_m.thread_elements()[0] + s2_m.thread_elements()[0] + s3_m.thread_elements()[0];
        s0_m.thread_elements()[1] += s1_m.thread_elements()[1] + s2_m.thread_elements()[1] + s3_m.thread_elements()[1];
        simdgroup_store(s0_m, Ss + k_col0, 36);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Softmax (Ss -> Ps) + Vectorized dequant V (-> KVs) in ONE barrier phase!
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2u; ++i) {{
            const uint r = sg + 4u * i;
            if (r < row_count) {{
                // MLX causal masks are right-aligned in a cached chunk (S >= L).
                const bool keep = lane < valid_n && (!CAUSAL || s0 + lane <= S - L + (row0 + r) % L);
                float val = keep ? Ss[r * 36u + lane] : -INFINITY;
                float bm = simd_max(val);
                float prev_m = tg_m[r];
                float new_m = max(prev_m, bm);
                float alpha = (prev_m == -INFINITY) ? 0.0f : metal::fast::exp2(prev_m - new_m);
                float p = (keep && new_m != -INFINITY) ? metal::fast::exp2(val - new_m) : 0.0f;
                float bl = simd_sum(p);
                Ps[r * 36u + lane] = half(p);
                if (lane == 0u) {{
                    tg_m[r] = new_m;
                    tg_l[r] = fma(tg_l[r], alpha, bl);
                    tg_alpha[r] = alpha;
                }}
            }} else {{
                Ps[r * 36u + lane] = half(0);
            }}
        }}

        {deq_v}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale o and accumulate P @ V (sg owns cols [d_off .. d_off + D_SG - 1])
        if (s0 > s_start) {{
            float a_row = tg_alpha[mat_row];
            if (simd_any(a_row != 1.0f)) {{
{o_rescale}
            }}
        }}
        #pragma clang loop unroll(full)
        for (uint kt = 0; kt < 4u; ++kt) {{
            simdgroup_matrix<half, 8, 8> pm, v0, v1;
            simdgroup_load(pm, Ps + kt * 8u, 36);
            {"".join(pv_body)}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (mat_row < row_count) {{
        const uint mat_col0 = ((lane & 1u) << 1) | ((lane & 8u) >> 1);
        const size_t row = out_row0 + mat_row;
        device {out_type}* dst = out + {out_row} * D + d_off + mat_col0;
        const float norm = {norm};
{o_store}
    }}
    {store_ml}
    """
    return mx.fast.metal_kernel(
        name=f"qsdpa_dec_d{d}_b{bits}_g{gs}_{'direct' if single_split else 'split'}",
        input_names=["q", "kw", "ks", "kb", "vw", "vs", "vb", "params"],
        output_names=["out"] if single_split else ["out", "part_ml"],
        source=src,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=None)
def _decode_combine_kernel(d: int):
    """Merge Split-S partial (part_o, part_ml) via 32-lane vectorized float4 reduction."""
    # D in {64, 128, 256}: vecs_per_lane = D // (32 * 4) if D >= 128 else 2 floats/lane for D=64
    if d == 64:
        vec_body = """
        float2 acc(0.0f);
        const size_t o_base = (size_t)bh * n_splits * 64u + lane * 2u;
        if (gm != -INFINITY) {
            for (uint s = 0; s < n_splits; ++s) {
                float ms = part_ml[ml_base + s * 2u];
                float ls = part_ml[ml_base + s * 2u + 1u];
                if (ms != -INFINITY && ls > 0.0f) {
                    float w = metal::fast::exp2(ms - gm);
                    gl += ls * w;
                    acc = fma(*reinterpret_cast<const device float2*>(part_o + o_base + (size_t)s * 64u), w, acc);
                }
            }
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        const size_t out_base = (size_t)bh * 64u + lane * 2u;
        out[out_base]     = T(acc.x * inv_l);
        out[out_base + 1] = T(acc.y * inv_l);
        """
    elif d == 128:
        vec_body = """
        float4 acc(0.0f);
        const size_t o_base = (size_t)bh * n_splits * 128u + lane * 4u;
        if (gm != -INFINITY) {
            for (uint s = 0; s < n_splits; ++s) {
                float ms = part_ml[ml_base + s * 2u];
                float ls = part_ml[ml_base + s * 2u + 1u];
                if (ms != -INFINITY && ls > 0.0f) {
                    float w = metal::fast::exp2(ms - gm);
                    gl += ls * w;
                    acc = fma(*reinterpret_cast<const device float4*>(part_o + o_base + (size_t)s * 128u), w, acc);
                }
            }
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        const size_t out_base = (size_t)bh * 128u + lane * 4u;
        out[out_base]     = T(acc.x * inv_l);
        out[out_base + 1] = T(acc.y * inv_l);
        out[out_base + 2] = T(acc.z * inv_l);
        out[out_base + 3] = T(acc.w * inv_l);
        """
    else:  # d == 256
        vec_body = """
        float4 acc0(0.0f), acc1(0.0f);
        const size_t o_base = (size_t)bh * n_splits * 256u + lane * 4u;
        if (gm != -INFINITY) {
            for (uint s = 0; s < n_splits; ++s) {
                float ms = part_ml[ml_base + s * 2u];
                float ls = part_ml[ml_base + s * 2u + 1u];
                if (ms != -INFINITY && ls > 0.0f) {
                    float w = metal::fast::exp2(ms - gm);
                    gl += ls * w;
                    acc0 = fma(*reinterpret_cast<const device float4*>(part_o + o_base + (size_t)s * 256u), w, acc0);
                    acc1 = fma(*reinterpret_cast<const device float4*>(part_o + o_base + (size_t)s * 256u + 128u), w, acc1);
                }
            }
        }
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        const size_t out_base = (size_t)bh * 256u + lane * 4u;
        out[out_base]       = T(acc0.x * inv_l); out[out_base + 1]   = T(acc0.y * inv_l);
        out[out_base + 2]   = T(acc0.z * inv_l); out[out_base + 3]   = T(acc0.w * inv_l);
        out[out_base + 128] = T(acc1.x * inv_l); out[out_base + 129] = T(acc1.y * inv_l);
        out[out_base + 130] = T(acc1.z * inv_l); out[out_base + 131] = T(acc1.w * inv_l);
        """
    src = f"""
    const uint lane = thread_index_in_simdgroup;
    const uint bh = threadgroup_position_in_grid.x;
    const uint n_splits = part_ml_shape[1];
    const size_t ml_base = (size_t)bh * n_splits * 2u;

    float gm = -INFINITY;
    for (uint s = lane; s < n_splits; s += 32u) {{
        gm = max(gm, part_ml[ml_base + s * 2u]);
    }}
    gm = simd_max(gm);
    float gl = 0.0f;
    {vec_body}
    """
    return mx.fast.metal_kernel(
        name=f"qsdpa_comb_d{d}",
        input_names=["part_o", "part_ml"],
        output_names=["out"],
        source=src,
    )


@lru_cache(maxsize=None)
def _prefill_kernel(d: int, bits: int, gs: int):
    """Build fused quantized FlashAttention prefill kernel for L >= 2."""
    bn = 32
    d_pad = d + 8
    d_tiles = d // 8

    if d in (64, 128):
        bl = 32
        n_sg_m = 4
        n_sg_x = 2
    else:
        # D == 256: BL=16, 2x4 = 8 simdgroups -> 28.5 KiB smem, 8 o accumulators/sg
        bl = 16
        n_sg_m = 2
        n_sg_x = 4

    n_sg = n_sg_m * n_sg_x  # 8 simdgroups = 256 threads
    n_threads = n_sg * 32
    d_sg = d // n_sg_x
    d_sg_tiles = d_sg // 8
    n_sg_tiles = (bn // n_sg_x) // 8
    rows_per_sm = bl // n_sg

    qk_decls = "\n".join(
        f"        simdgroup_matrix<float, 8, 8> sm_{i}(0.0f);"
        for i in range(n_sg_tiles)
    )
    qk_loads = "\n".join(
        f"            simdgroup_matrix<half, 8, 8> k_{i}; simdgroup_load(k_{i}, KVs + (n_col0 + {i * 8}u) * D_PAD + dt * 8u, D_PAD, ulong2(0, 0), true);"
        for i in range(n_sg_tiles)
    )
    qk_mmas = "\n".join(
        f"            simdgroup_multiply_accumulate(sm_{i}, qm, k_{i}, sm_{i});"
        for i in range(n_sg_tiles)
    )
    qk_stores = "\n".join(
        f"        simdgroup_store(sm_{i}, Sbuf + sg_r0 * BN + n_col0 + {i * 8}u, BN);"
        for i in range(n_sg_tiles)
    )

    o_decls = "\n".join(
        f"    simdgroup_matrix<float, 8, 8> o{i}(0.0f);"
        for i in range(d_sg_tiles)
    )
    o_rescale = "\n".join(
        f"                o{i}.thread_elements()[0] *= a_row; o{i}.thread_elements()[1] *= a_row;"
        for i in range(d_sg_tiles)
    )
    pv_body = []
    for i in range(0, d_sg_tiles, 2):
        pv_body.append(
            f"""
            simdgroup_load(v0, KVs + (kt * 8u) * D_PAD + d_off + {i * 8}u, D_PAD);
            simdgroup_load(v1, KVs + (kt * 8u) * D_PAD + d_off + {(i + 1) * 8}u, D_PAD);
            simdgroup_multiply_accumulate(o{i}, pm, v0, o{i});
            simdgroup_multiply_accumulate(o{i + 1}, pm, v1, o{i + 1});"""
        )
    o_store = "\n".join(
        f"""        o_row[{i * 8}u + mat_col0]      = T(o{i}.thread_elements()[0] * inv_l);
        o_row[{i * 8}u + mat_col0 + 1u] = T(o{i}.thread_elements()[1] * inv_l);"""
        for i in range(d_sg_tiles)
    )

    deq_k = _vec_dequant_loop(bits, gs, d, n_threads, "k", "KVs")
    deq_v = _vec_dequant_loop(bits, gs, d, n_threads, "v", "KVs")

    src = f"""
    constexpr uint BL = {bl};
    constexpr uint BN = {bn};
    constexpr uint D = {d};
    constexpr uint D_PAD = {d_pad};
    constexpr uint D_TILES = {d_tiles};
    constexpr uint N_SG_X = {n_sg_x};
    constexpr uint D_SG = {d_sg};
    constexpr uint N_SG = {bn // n_sg_x};
    constexpr uint ROWS_PER_SM = {rows_per_sm};
    constexpr uint N_THREADS = {n_threads};
    constexpr float LOG2E = 1.4426950408889634f;

    const uint q_blk = threadgroup_position_in_grid.x;
    const uint bh = threadgroup_position_in_grid.y;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg_m = sg / N_SG_X;
    const uint sg_x = sg - sg_m * N_SG_X;

    const uint Hq = q_shape[1];
    const uint L = q_shape[2];
    const uint Hkv = kw_shape[1];
    const uint S = kw_shape[2];
    const uint b = bh / Hq;
    const uint hq = bh - b * Hq;
    const uint hkv = hq / (Hq / Hkv);
    const uint l0 = q_blk * BL;
    const float scale = params[0] * LOG2E;
    const bool causal = (params[1] > 0.5f);
    const uint s_offset = S - L;
    const uint max_q_pos = min(L - 1u, l0 + BL - 1u);
    const uint s_limit = causal ? min(S, s_offset + max_q_pos + 1u) : S;

    threadgroup half Qs[BL * D_PAD];
    threadgroup half KVs[BN * D_PAD];
    threadgroup float Sbuf[BL * BN];
    threadgroup half Pbuf[BL * BN];
    threadgroup float alpha_buf[BL];
    threadgroup float l_buf[BL];

    const device T* q_base = q + (size_t)b * q_strides[0] + (size_t)hq * q_strides[1];
    const size_t q_l_str = (size_t)q_strides[2];
    const size_t q_d_str = (size_t)q_strides[3];
    for (uint idx = tid; idx < BL * D; idx += N_THREADS) {{
        uint r = idx / D;
        uint c = idx - r * D;
        uint gl = l0 + r;
        Qs[r * D_PAD + c] = (gl < L) ? half(float(q_base[(size_t)gl * q_l_str + (size_t)c * q_d_str]) * scale) : half(0.0f);
    }}

    float m_row[ROWS_PER_SM];
    float l_row[ROWS_PER_SM];
    for (uint rr = 0; rr < ROWS_PER_SM; ++rr) {{
        m_row[rr] = -INFINITY;
        l_row[rr] = 0.0f;
    }}
{o_decls}

{_KV_BASES}

    const uint mat_row = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    const uint mat_col0 = ((lane & 1u) << 1) | ((lane & 8u) >> 1);
    const uint sg_r0 = sg_m * 8u;
    const uint d_off = sg_x * D_SG;
    const uint n_col0 = sg_x * N_SG;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s0 = 0; s0 < s_limit; s0 += BN) {{
        const uint valid_n = min(BN, s_limit - s0);

        // 1. Vectorized cooperative dequant K -> KVs
        {deq_k}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Q @ K^T -> Sbuf
{qk_decls}
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) {{
            simdgroup_matrix<half, 8, 8> qm;
            simdgroup_load(qm, Qs + sg_r0 * D_PAD + dt * 8u, D_PAD);
{qk_loads}
{qk_mmas}
        }}
{qk_stores}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Softmax (Sbuf -> Pbuf) + Vectorized dequant V (-> KVs) in ONE barrier phase!
        const uint row_base = sg * ROWS_PER_SM;
        const bool need_mask = (valid_n < BN) || (causal && (s0 + BN > s_offset + l0));
        const uint key_pos = s0 + lane;
        for (uint rr = 0; rr < ROWS_PER_SM; ++rr) {{
            uint r = row_base + rr;
            float v = Sbuf[r * BN + lane];
            if (need_mask && (lane >= valid_n || (causal && key_pos > s_offset + l0 + r))) {{
                v = -INFINITY;
            }}
            float blk_m = simd_max(v);
            float prev_m = m_row[rr];
            float new_m = max(prev_m, blk_m);
            float alpha = (prev_m == -INFINITY) ? 0.0f : metal::fast::exp2(prev_m - new_m);
            float p = (new_m == -INFINITY) ? 0.0f : metal::fast::exp2(v - new_m);
            float blk_l = simd_sum(p);
            m_row[rr] = new_m;
            l_row[rr] = fma(l_row[rr], alpha, blk_l);
            Pbuf[r * BN + lane] = half(p);
            if (lane == 0u) alpha_buf[r] = alpha;
        }}
        {deq_v}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale o and accumulate P @ V
        if (s0 > 0u) {{
            float a_row = alpha_buf[sg_r0 + mat_row];
            if (simd_any(a_row != 1.0f)) {{
{o_rescale}
            }}
        }}
        #pragma clang loop unroll(full)
        for (uint kt = 0; kt < 4u; ++kt) {{
            simdgroup_matrix<half, 8, 8> pm, v0, v1;
            simdgroup_load(pm, Pbuf + sg_r0 * BN + kt * 8u, BN);
            {"".join(pv_body)}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (lane == 0u) {{
        for (uint rr = 0; rr < ROWS_PER_SM; ++rr) {{
            l_buf[sg * ROWS_PER_SM + rr] = l_row[rr];
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device T* o_base = out + ((size_t)bh * L) * D;
    const uint g_r = l0 + sg_r0 + mat_row;
    if (g_r < L) {{
        float inv_l = l_buf[sg_r0 + mat_row];
        inv_l = (inv_l > 0.0f) ? (1.0f / inv_l) : 0.0f;
        device T* o_row = o_base + (size_t)g_r * D + d_off;
{o_store}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"qsdpa_pre_d{d}_b{bits}_g{gs}",
        input_names=["q", "kw", "ks", "kb", "vw", "vs", "vb", "params"],
        output_names=["out"],
        source=src,
        ensure_row_contiguous=False,
    ), bl, n_threads


@lru_cache(maxsize=None)
def _sliced_q_prefill_kernel(d: int, bits: int, gs: int):
    """FlashAttention-2 sliced-Q: one SIMD group owns eight complete query rows."""
    if d not in (64, 128):
        raise ValueError("sliced-Q requires D=64 or 128 to fit both KV tiles on chip")
    bl = 32
    n_threads = 128  # four SIMD groups; four 8x8 score fragments per group
    dt = range(d // 8)
    st = range(4)
    # Emit named MMA fragments so Q and the persistent output stay in registers.
    q_load = "\n".join(f"""
    simdgroup_matrix<half, 8, 8> q{i};
    q{i}.thread_elements()[0] = half(float(q_row[({8*i}u + col) * q_ds]) * scale);
    q{i}.thread_elements()[1] = half(float(q_row[({8*i+1}u + col) * q_ds]) * scale);""" for i in dt)
    o_decl = "\n".join(f"simdgroup_matrix<float, 8, 8> o{i}(0.0f);" for i in dt)
    s_decl = "\n".join(f"simdgroup_matrix<float, 8, 8> sm{j}(0.0f);" for j in st)
    qk = "\n".join(f"""
        simdgroup_load(kt, Ks + {8*j}u * D_PAD + {8*i}u, D_PAD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(sm{j}, q{i}, kt, sm{j});""" for i in dt for j in st)
    mask_scores = "\n".join(
        f"if (s0 + col + {8*j+k}u >= end) sm{j}.thread_elements()[{k}] = -INFINITY;"
        for j in st for k in range(2)
    )
    maxima = "\n".join(f"m = max(m, sm{j}.thread_elements()[{k}]);" for j in st for k in range(2))
    probs = "\n".join(f"""
        simdgroup_matrix<half, 8, 8> p{j};
        for (uint k = 0; k < 2; ++k) {{
            float p = metal::fast::exp2(sm{j}.thread_elements()[k] - m);
            p{j}.thread_elements()[k] = half(p);
            tile_l += p;
        }}""" for j in st)
    rescale = "\n".join(f"o{i}.thread_elements()[{k}] *= alpha;" for i in dt for k in range(2))
    pv = "\n".join(f"""
        simdgroup_load(vt, Vs + {8*j}u * D_PAD + {8*i}u, D_PAD);
        simdgroup_multiply_accumulate(o{i}, p{j}, vt, o{i});""" for j in st for i in dt)
    store = "\n".join(f"dst[{8*i+k}] = T(o{i}.thread_elements()[{k}] * inv_l);" for i in dt for k in range(2))

    src = f"""
    constexpr uint BL = {bl}, BN = 32, D = {d}, D_PAD = {d+8};
    const uint bh = threadgroup_position_in_grid.y;
    const uint l0 = threadgroup_position_in_grid.x * BL;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint Hq = q_shape[1], L = q_shape[2], Hkv = kw_shape[1], S = kw_shape[2];
    const uint b = bh / Hq, hq = bh % Hq, hkv = hq / (Hq / Hkv);
    const uint row = l0 + sg * 8u + (((lane >> 4) << 2) | ((lane >> 1) & 3u));
    const uint col = ((lane & 1u) << 1) | ((lane & 8u) >> 1);
    const bool causal = params[1] > 0.5f;
    const float scale = params[0] * 1.4426950408889634f;
    // Padded rows duplicate the last real row; they participate in MMA/barriers
    // but never store. Each real row has a valid key in the first block.
    const uint q_pos = min(row, L - 1u);
    const uint end = causal ? S - L + q_pos + 1u : S;
    const uint first_end = causal ? S - L + l0 + 1u : S;
    const uint block_end = causal ? S - L + min(l0 + BL, L) : S;
    const device T* q_row = q + (size_t)b * q_strides[0] + (size_t)hq * q_strides[1]
                              + (size_t)q_pos * q_strides[2];
    const size_t q_ds = q_strides[3];
    threadgroup half Ks[BN * D_PAD], Vs[BN * D_PAD];
    {_KV_BASES}
    {q_load}
    {o_decl}
    float m = -INFINITY, l = 0.0f;
    for (uint s0 = 0; s0 < block_end; s0 += BN) {{
        const uint valid_n = min(BN, block_end - s0);
        {_vec_dequant_loop(bits, gs, d, n_threads, "k", "Ks")}
        {_vec_dequant_loop(bits, gs, d, n_threads, "v", "Vs")}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {s_decl}
        simdgroup_matrix<half, 8, 8> kt;
        {qk}
        if (s0 + BN > first_end) {{ {mask_scores} }}
        // A fragment row spans two elements in each of four lanes. The lanes
        // differ only in bits 0 and 3, so row max/sum need two shuffles each.
        float prev_m = m;
        {maxima}
        m = max(m, simd_shuffle_xor(m, 1));
        m = max(m, simd_shuffle_xor(m, 8));
        float alpha = metal::fast::exp2(prev_m - m);
        float tile_l = 0.0f;
        {probs}
        tile_l += simd_shuffle_xor(tile_l, 1);
        tile_l += simd_shuffle_xor(tile_l, 8);
        l = fma(l, alpha, tile_l);
        if (s0 > 0u && simd_any(alpha != 1.0f)) {{ {rescale} }}
        simdgroup_matrix<half, 8, 8> vt;
        {pv}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
    if (row < L) {{
        device T* dst = out + ((size_t)bh * L + row) * D + col;
        float inv_l = 1.0f / l;
        {store}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"qsdpa_sliced_q_d{d}_b{bits}_g{gs}",
        input_names=["q", "kw", "ks", "kb", "vw", "vs", "vb", "params"],
        output_names=["out"], source=src, ensure_row_contiguous=False,
    ), bl, n_threads


def _choose_decode_splits(b: int, hkv: int, tiles_per_kv: int, seq_len: int) -> int:
    """Choose Split-S partition count targeting high GPU occupancy on M1 Max."""
    total_tiles = (seq_len + 31) // 32
    if total_tiles <= 2:
        return 1
    base_tgs = max(1, b * hkv * tiles_per_kv)
    # Target ~128 threadgroups (2 waves of 2 TG/core across 32 M1 Max cores),
    # keeping at least 4 KV tiles (128 tokens) per split.
    target = max(1, min(32, (128 + base_tgs - 1) // base_tgs))
    max_by_work = max(1, total_tiles // 4)
    return max(1, min(target, max_by_work))


def supports_fused_qsdpa(
    queries: mx.array,
    q_keys: tuple[mx.array, mx.array, mx.array],
    q_values: tuple[mx.array, mx.array, mx.array],
    mask: Optional[object],
    group_size: int,
    bits: int,
) -> bool:
    """Return True if the fused Metal quantized SDPA kernels support these inputs."""
    if not mx.metal.is_available() or mx.default_device() != mx.Device(mx.gpu):
        return False
    if queries.ndim != 4 or queries.dtype not in _SUPPORTED_DTYPES:
        return False
    if bits not in _SUPPORTED_BITS or group_size not in _SUPPORTED_GROUP_SIZES:
        return False
    if mask is not None and not (isinstance(mask, str) and mask == "causal"):
        return False
    b, hq, l, d = queries.shape
    if b < 1 or l < 1 or d not in _SUPPORTED_HEAD_DIMS or d < group_size:
        return False
    if not (isinstance(q_keys, (tuple, list)) and len(q_keys) == 3
            and isinstance(q_values, (tuple, list)) and len(q_values) == 3):
        return False
    kw, ks, kb = q_keys
    vw, vs, vb = q_values
    if kw.ndim != 4 or vw.ndim != 4 or kw.shape != vw.shape:
        return False
    if kw.dtype != mx.uint32 or vw.dtype != mx.uint32:
        return False
    if ks.dtype != queries.dtype or kb.dtype != queries.dtype or vs.dtype != queries.dtype or vb.dtype != queries.dtype:
        return False
    kb_b, hkv, s, kw_words = kw.shape
    if kb_b != b or s < 1 or hkv < 1 or hq < 1 or hq % hkv != 0:
        return False
    if mask == "causal" and s < l:  # right-aligned rows with no valid keys
        return False
    if kw_words != (d * bits) // 32:
        return False
    expected_g_shape = (b, hkv, s, d // group_size)
    if ks.shape != expected_g_shape or kb.shape != expected_g_shape or vs.shape != expected_g_shape or vb.shape != expected_g_shape:
        return False
    return True


def _reference_qsdpa(
    queries: mx.array,
    q_keys: tuple[mx.array, mx.array, mx.array],
    q_values: tuple[mx.array, mx.array, mx.array],
    scale: float,
    mask: Optional[object],
    group_size: int,
    bits: int,
) -> mx.array:
    """Stock MLX quantized SDPA (does not mutate ``queries`` in place)."""
    b, n_q_heads, l, d = queries.shape
    n_kv_heads = q_keys[0].shape[-3]
    n_repeats = n_q_heads // n_kv_heads
    q = queries * scale
    if n_repeats > 1:
        q = mx.reshape(q, (b, n_kv_heads, n_repeats, l, d))
        q_keys = tuple(mx.expand_dims(x, axis=-3) for x in q_keys)
        q_values = tuple(mx.expand_dims(x, axis=-3) for x in q_values)
    scores = mx.quantized_matmul(q, *q_keys, transpose=True, group_size=group_size, bits=bits)
    if mask is not None:
        if isinstance(mask, str):
            ql, kl = scores.shape[-2:]
            mask = mx.arange(kl - ql, kl)[:, None] >= mx.arange(kl)[None]
        if n_repeats > 1 and mask.ndim > 3:
            mask = mx.expand_dims(mask, -3)
        if mask.dtype == mx.bool_:
            scores = mx.where(mask, scores, mx.finfo(scores.dtype).min)
        else:
            scores = scores + mask
    probs = mx.softmax(scores, axis=-1, precise=True)
    out = mx.quantized_matmul(probs, *q_values, transpose=False, group_size=group_size, bits=bits)
    if n_repeats > 1:
        out = mx.reshape(out, (b, n_q_heads, l, d))
    return out


def quantized_scaled_dot_product_attention(
    queries: mx.array,
    q_keys: tuple[mx.array, mx.array, mx.array],
    q_values: tuple[mx.array, mx.array, mx.array],
    scale: float,
    mask: Optional[object] = None,
    group_size: int = 64,
    bits: int = 8,
    *,
    num_splits: Optional[int] = None,
) -> mx.array:
    """Fused quantized SDPA, with a stock-operator fallback for unsupported inputs.

    ``num_splits`` overrides KV partitioning on decode and short cached chunks;
    regular tiled prefill does not split KV.
    """
    if not supports_fused_qsdpa(queries, q_keys, q_values, mask, group_size, bits):
        return _reference_qsdpa(queries, q_keys, q_values, scale, mask, group_size, bits)
    return _fused_qsdpa(queries, q_keys, q_values, scale, mask, group_size, bits, num_splits=num_splits)


def _fused_qsdpa(queries, q_keys, q_values, scale, mask, group_size, bits, *, num_splits=None):
    """Launch after the public entry point or MLX-LM adapter has checked support."""
    b, hq, l, d = queries.shape
    _, hkv, s, _ = q_keys[0].shape

    # Small cached chunks leave a full prefill tile mostly empty and cannot
    # parallelize its long KV scan. Keep D=256 on its lower-register prefill tile.
    if l == 1 or (l <= 16 and s >= 1024 and d <= 128):
        tiles_per_kv = ((hq // hkv) * l + 7) // 8
        rows = b * hq * l
        ns = _choose_decode_splits(b, hkv, tiles_per_kv, s) if num_splits is None else max(1, int(num_splits))
        params = mx.array([float(scale)], dtype=mx.float32)
        single_split = ns == 1
        split_kern = _decode_split_kernel(d, bits, group_size, single_split)
        outs = split_kern(
            inputs=[queries, *q_keys, *q_values, params],
            template=[("T", queries.dtype), ("MULTI_TOKEN", l > 1), ("CAUSAL", l > 1 and mask == "causal")],
            grid=(ns * 128, b * hkv * tiles_per_kv, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[queries.shape] if single_split else [(rows, ns, d), (rows, ns, 2)],
            output_dtypes=[queries.dtype] if single_split else [mx.float32, mx.float32],
        )
        if single_split:
            return outs[0]
        part_o, part_ml = outs
        comb_kern = _decode_combine_kernel(d)
        return comb_kern(
            inputs=[part_o, part_ml],
            template=[("T", queries.dtype)],
            grid=(rows * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[queries.shape],
            output_dtypes=[queries.dtype],
        )[0]

    return _tiled_prefill(
        queries, q_keys, q_values, scale, mask, group_size, bits,
        sliced_q=(l >= 128 and d <= 128),
    )


def _tiled_prefill(queries, q_keys, q_values, scale, mask, group_size, bits, *, sliced_q):
    b, hq, l, d = queries.shape
    params = mx.array([float(scale), float(mask == "causal")], dtype=mx.float32)
    build = _sliced_q_prefill_kernel if sliced_q else _prefill_kernel
    pre_kern, bl, n_threads = build(d, bits, group_size)
    n_q_blocks = (l + bl - 1) // bl
    return pre_kern(
        inputs=[queries, *q_keys, *q_values, params],
        template=[("T", queries.dtype)],
        grid=(n_q_blocks * n_threads, b * hq, 1),
        threadgroup=(n_threads, 1, 1),
        output_shapes=[queries.shape],
        output_dtypes=[queries.dtype],
    )[0]


def _mlx_lm_attention_module():
    """Return the installed mlx_lm module defining quantized_scaled_dot_product_attention."""
    try:
        import mlx_lm.layers.attention as mod
        if hasattr(mod, "quantized_scaled_dot_product_attention"):
            return mod
    except ModuleNotFoundError:
        pass
    import mlx_lm.models.base as mod
    return mod


@contextmanager
def use_fused_qsdpa(*, enabled: bool = True):
    """Opt-in, exception-safe context manager routing MLX-LM quantized KV attention to Metallic.

    Never modifies installed package files on disk; temporarily rebinds
    ``quantized_scaled_dot_product_attention`` in MLX-LM's attention module
    (supporting both ``mlx_lm.layers.attention`` and ``mlx_lm.models.base``,
    including nested contexts) and restores it cleanly on exit.
    """
    global _PATCH_DEPTH, _ORIG_MLX_LM_QSDPA
    if not enabled:
        yield False
        return
    if not mx.metal.is_available() or mx.default_device() != mx.Device(mx.gpu):
        raise RuntimeError("fused quantized SDPA requires an active MLX Metal GPU")

    attn_mod = _mlx_lm_attention_module()

    with _PATCH_LOCK:
        if _PATCH_DEPTH == 0:
            _ORIG_MLX_LM_QSDPA = attn_mod.quantized_scaled_dot_product_attention

            def _dispatch(queries, q_keys, q_values, scale, mask, group_size=64, bits=8):
                if supports_fused_qsdpa(queries, q_keys, q_values, mask, group_size, bits):
                    return _fused_qsdpa(
                        queries, q_keys, q_values, scale=scale, mask=mask, group_size=group_size, bits=bits,
                    )
                return _ORIG_MLX_LM_QSDPA(
                    queries, q_keys, q_values, scale=scale, mask=mask, group_size=group_size, bits=bits,
                )

            attn_mod.quantized_scaled_dot_product_attention = _dispatch
        _PATCH_DEPTH += 1
    try:
        yield True
    finally:
        with _PATCH_LOCK:
            _PATCH_DEPTH -= 1
            if _PATCH_DEPTH == 0 and _ORIG_MLX_LM_QSDPA is not None:
                attn_mod.quantized_scaled_dot_product_attention = _ORIG_MLX_LM_QSDPA
                _ORIG_MLX_LM_QSDPA = None
