"""Compressed-domain quantized scaled dot-product attention for Apple Metal.

The kernels dequantize 2/4/8-bit affine KV tiles on chip and use online
softmax: none writes dequantized KV or a [B, H, L, S] score matrix to DRAM.

* Narrow-GQA / MHA decode (L=1, G<=2, or D=256 with bits<=4 and G<=4):
  FOSCAR-style affine-folded wide-load Flash-Decoding. Uses 100%-coalesced
  64/128-bit loads across 2/4/8 parallel token streams per SIMD group with
  zero threadgroup memory, zero barriers, affine scale/bias folding, and
  pure warp-shuffle reduction.
* Wide-GQA decode (L=1, G>=3, D in {64, 128}): 1-SIMD-group (32-thread)
  register-resident MMA Split-KV Flash-Decoding (BN=16, 4 KiB KVs,
  simdgroup_barrier, vectorized half4 threadgroup stores).
* Very small cached chunks (L>=2, G*L<=16, D<=128) and D=256 wide-GQA decode:
  4-SIMD-group 8-row packed MMA Split-KV kernel.
* Cached chunks and prefill (L>=2, G*L>16, D in {64, 128}): unified FlashInfer
  (tok, g_head) GQA-packed Sliced-Q kernel with BL=32/64 (BN=64 at D=64),
  LeanAttention-style Split-KV when base threadgroups < 64, Longest-Processing-
  Time causal block reversal, and FlashAttention-4 conditional softmax rescaling.
* Wide-head prefill (D=256, L>=2): cooperative multi-SIMD-group prefill tile
  to bound per-thread register usage.

See RESEARCH.md for the Flash-Decoding, FlashInfer, FlashAttention-2/4,
FOSCAR, and Open-TQ-Metal references, schedule boundaries, and M1 Max results.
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
    *,
    bn: int = 32,
    tid_var: str = "tid",
) -> str:
    """Emit vectorized cooperative dequant for K or V into a ``bn``-row half tile.

    Uses 128-bit ``uint4`` loads for 4-bit (32 vals/vec) and 8-bit (16 vals/vec),
    64-bit ``uint2`` loads for 2-bit (32 vals/vec), and vectorized ``half4``
    threadgroup stores. Every vector stays within one quantization group
    (``gs >= 32``), cutting scale/bias loads 2-4x.
    """
    vals_per_word = 32 // bits
    words_per_row = d // vals_per_word
    vec_words = 2 if bits == 2 else 4
    vals_per_vec = vec_words * vals_per_word  # 32 for 2/4-bit, 16 for 8-bit
    vecs_per_row = words_per_row // vec_words
    total_vecs = bn * vecs_per_row
    vecs_per_group = gs // vals_per_vec

    if bits == 4:
        unpack = """
            const uint4 vw_v = *reinterpret_cast<const device uint4*>(w_row + v * 4);
            #pragma clang loop unroll(full)
            for (uint wi = 0; wi < 4; ++wi) {
                const uchar4 b4 = as_type<uchar4>(vw_v[wi]);
                const half4 ev = fma(half4(b4 & uchar4(0x0Fu)), q_sc, q_bi);
                const half4 od = fma(half4(b4 >> 4), q_sc, q_bi);
                *reinterpret_cast<threadgroup half4*>(dst + wi * 8)     = half4(ev.x, od.x, ev.y, od.y);
                *reinterpret_cast<threadgroup half4*>(dst + wi * 8 + 4) = half4(ev.z, od.z, ev.w, od.w);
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
                *reinterpret_cast<threadgroup half4*>(dst + wi * 4) = fma(half4(b4), q_sc, q_bi);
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
                *reinterpret_cast<threadgroup half4*>(dst + wi * 16 + 0)  = half4(v0.x, v1.x, v2.x, v3.x);
                *reinterpret_cast<threadgroup half4*>(dst + wi * 16 + 4)  = half4(v0.y, v1.y, v2.y, v3.y);
                *reinterpret_cast<threadgroup half4*>(dst + wi * 16 + 8)  = half4(v0.z, v1.z, v2.z, v3.z);
                *reinterpret_cast<threadgroup half4*>(dst + wi * 16 + 12) = half4(v0.w, v1.w, v2.w, v3.w);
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
        for (uint idx = {tid_var}; idx < {total_vecs}u; idx += {n_threads}u) {{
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
def _foscar_wide_decode_kernel(d: int, bits: int, gs: int, single_split: bool):
    """FOSCAR affine-folded wide-load zero-TG zero-barrier Flash-Decoding (L=1).

    Processes 2/4/8 tokens concurrently per SIMD group using coalesced 32/64/128-bit
    loads (16 or 32 elements/lane), folds per-group K scale/bias onto precomputed
    group Q-sums and V scale/bias onto softmax weights + scalar bias accumulators,
    uses FlashAttention-4 conditional rescaling (tau=8.0), and merges parallel token
    streams purely via ``simd_shuffle_xor`` with zero threadgroup memory.
    """
    if d == 64:
        lanes_per_tok = 4
    elif d == 128:
        lanes_per_tok = 8 if bits == 8 else 4
    else:  # d == 256
        lanes_per_tok = 16 if bits == 8 else 8

    elems = d // lanes_per_tok  # 16 or 32
    toks_per_sg = 32 // lanes_per_tok  # 8, 4, or 2
    n_f4 = elems // 4  # 4 or 8
    lanes_per_grp = gs // elems  # 1, 2, 4, or 8

    within, step = [], 1
    while step < lanes_per_grp:
        within.append(step)
        step <<= 1
    across = []
    while step < lanes_per_tok:
        across.append(step)
        step <<= 1
    merge_masks, sh = [], lanes_per_tok
    while sh < 32:
        merge_masks.append(sh)
        sh <<= 1

    def unpack_wide(pfx: str, ptr: str) -> str:
        if bits == 4 and elems == 32:
            return f"""
        const uint4 {pfx}w = reinterpret_cast<const device uint4*>({ptr})[d_lane];
        float4 {pfx}0, {pfx}1, {pfx}2, {pfx}3, {pfx}4, {pfx}5, {pfx}6, {pfx}7;
        {{
            uchar4 b = as_type<uchar4>({pfx}w.x);
            {pfx}0 = float4(b.x & 15u, b.x >> 4, b.y & 15u, b.y >> 4);
            {pfx}1 = float4(b.z & 15u, b.z >> 4, b.w & 15u, b.w >> 4);
            b = as_type<uchar4>({pfx}w.y);
            {pfx}2 = float4(b.x & 15u, b.x >> 4, b.y & 15u, b.y >> 4);
            {pfx}3 = float4(b.z & 15u, b.z >> 4, b.w & 15u, b.w >> 4);
            b = as_type<uchar4>({pfx}w.z);
            {pfx}4 = float4(b.x & 15u, b.x >> 4, b.y & 15u, b.y >> 4);
            {pfx}5 = float4(b.z & 15u, b.z >> 4, b.w & 15u, b.w >> 4);
            b = as_type<uchar4>({pfx}w.w);
            {pfx}6 = float4(b.x & 15u, b.x >> 4, b.y & 15u, b.y >> 4);
            {pfx}7 = float4(b.z & 15u, b.z >> 4, b.w & 15u, b.w >> 4);
        }}"""
        if bits == 4 and elems == 16:
            return f"""
        const uint2 {pfx}w = reinterpret_cast<const device uint2*>({ptr})[d_lane];
        float4 {pfx}0, {pfx}1, {pfx}2, {pfx}3;
        {{
            uchar4 b = as_type<uchar4>({pfx}w.x);
            {pfx}0 = float4(b.x & 15u, b.x >> 4, b.y & 15u, b.y >> 4);
            {pfx}1 = float4(b.z & 15u, b.z >> 4, b.w & 15u, b.w >> 4);
            b = as_type<uchar4>({pfx}w.y);
            {pfx}2 = float4(b.x & 15u, b.x >> 4, b.y & 15u, b.y >> 4);
            {pfx}3 = float4(b.z & 15u, b.z >> 4, b.w & 15u, b.w >> 4);
        }}"""
        if bits == 2 and elems == 32:
            return f"""
        const uint2 {pfx}w = reinterpret_cast<const device uint2*>({ptr})[d_lane];
        float4 {pfx}0, {pfx}1, {pfx}2, {pfx}3, {pfx}4, {pfx}5, {pfx}6, {pfx}7;
        {{
            uchar4 b = as_type<uchar4>({pfx}w.x);
            {pfx}0 = float4(b.x & 3u, (b.x >> 2) & 3u, (b.x >> 4) & 3u, b.x >> 6);
            {pfx}1 = float4(b.y & 3u, (b.y >> 2) & 3u, (b.y >> 4) & 3u, b.y >> 6);
            {pfx}2 = float4(b.z & 3u, (b.z >> 2) & 3u, (b.z >> 4) & 3u, b.z >> 6);
            {pfx}3 = float4(b.w & 3u, (b.w >> 2) & 3u, (b.w >> 4) & 3u, b.w >> 6);
            b = as_type<uchar4>({pfx}w.y);
            {pfx}4 = float4(b.x & 3u, (b.x >> 2) & 3u, (b.x >> 4) & 3u, b.x >> 6);
            {pfx}5 = float4(b.y & 3u, (b.y >> 2) & 3u, (b.y >> 4) & 3u, b.y >> 6);
            {pfx}6 = float4(b.z & 3u, (b.z >> 2) & 3u, (b.z >> 4) & 3u, b.z >> 6);
            {pfx}7 = float4(b.w & 3u, (b.w >> 2) & 3u, (b.w >> 4) & 3u, b.w >> 6);
        }}"""
        if bits == 2 and elems == 16:
            return f"""
        const uchar4 {pfx}b = as_type<uchar4>(({ptr})[d_lane]);
        float4 {pfx}0 = float4({pfx}b.x & 3u, ({pfx}b.x >> 2) & 3u, ({pfx}b.x >> 4) & 3u, {pfx}b.x >> 6);
        float4 {pfx}1 = float4({pfx}b.y & 3u, ({pfx}b.y >> 2) & 3u, ({pfx}b.y >> 4) & 3u, {pfx}b.y >> 6);
        float4 {pfx}2 = float4({pfx}b.z & 3u, ({pfx}b.z >> 2) & 3u, ({pfx}b.z >> 4) & 3u, {pfx}b.z >> 6);
        float4 {pfx}3 = float4({pfx}b.w & 3u, ({pfx}b.w >> 2) & 3u, ({pfx}b.w >> 4) & 3u, {pfx}b.w >> 6);"""
        if bits == 8 and elems == 16:
            return f"""
        const uint4 {pfx}w = reinterpret_cast<const device uint4*>({ptr})[d_lane];
        float4 {pfx}0 = float4(as_type<uchar4>({pfx}w.x));
        float4 {pfx}1 = float4(as_type<uchar4>({pfx}w.y));
        float4 {pfx}2 = float4(as_type<uchar4>({pfx}w.z));
        float4 {pfx}3 = float4(as_type<uchar4>({pfx}w.w));"""
        raise ValueError(f"unsupported wide decode config: bits={bits}, elems={elems}")

    q_loads = "\n".join(
        f"    half4 q{f} = half4(float(qp[(d0+{4*f}u)*qd])*scale, float(qp[(d0+{4*f+1}u)*qd])*scale, "
        f"float(qp[(d0+{4*f+2}u)*qd])*scale, float(qp[(d0+{4*f+3}u)*qd])*scale);"
        for f in range(n_f4)
    )
    q_sum = " + ".join(f"(float(q{f}.x)+float(q{f}.y)+float(q{f}.z)+float(q{f}.w))" for f in range(n_f4))
    q_sum_sh = "\n".join(f"    q_sum += simd_shuffle_xor(q_sum, {m});" for m in within)
    o_decls = "\n".join(f"    float4 o{f} = float4(0.0f);" for f in range(n_f4))
    dots = " + ".join(f"dot(float4(q{f}), k{f})" for f in range(n_f4))
    k_within = "\n".join(f"        sc += simd_shuffle_xor(sc, {m});" for m in within)
    k_across = "\n".join(f"        sc += simd_shuffle_xor(sc, {m});" for m in across)
    o_rescale = " ".join(f"o{f} *= alpha;" for f in range(n_f4))
    v_acc = "\n".join(f"        o{f} = fma(v{f}, ps, o{f});" for f in range(n_f4))
    add_vb = " ".join(f"o{f} += vb_acc;" for f in range(n_f4))
    merge_gm = "\n".join(f"    gm = max(gm, simd_shuffle_xor(gm, {m}));" for m in merge_masks)
    merge_gl = "\n".join(f"    gl += simd_shuffle_xor(gl, {m});" for m in merge_masks)
    merge_o = "\n".join(f"    o{f} += simd_shuffle_xor(o{f}, {m});" for m in merge_masks for f in range(n_f4))

    if single_split:
        store_o = "\n".join(
            f"        dst[{4*f}u]=T(o{f}.x*inv_l); dst[{4*f+1}u]=T(o{f}.y*inv_l); "
            f"dst[{4*f+2}u]=T(o{f}.z*inv_l); dst[{4*f+3}u]=T(o{f}.w*inv_l);"
            for f in range(n_f4)
        )
        epilogue = f"""
    if (sub_id == 0u) {{
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        device T* dst = out + (size_t)bh * {d}u + d0;
{store_o}
    }}"""
    else:
        store_o = "\n".join(f"        *reinterpret_cast<device float4*>(dst + {4*f}u) = o{f};" for f in range(n_f4))
        epilogue = f"""
    if (sub_id == 0u) {{
        device float* dst = out + ((size_t)bh * n_splits + split_idx) * {d}u + d0;
{store_o}
        if (d_lane == 0u) {{
            size_t ml_off = ((size_t)bh * n_splits + split_idx) * 2u;
            part_ml[ml_off] = gm;
            part_ml[ml_off + 1u] = gl;
        }}
    }}"""

    src = f"""
    constexpr float LOG2E = 1.4426950408889634f;
    const uint split_idx = threadgroup_position_in_grid.x;
    const uint n_splits = threadgroups_per_grid.x;
    const uint bh = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint sub_id = lane / {lanes_per_tok}u;
    const uint d_lane = lane & {lanes_per_tok - 1}u;
    const uint grp_id = d_lane / {lanes_per_grp}u;

    const uint Hq = q_shape[1], Hkv = kw_shape[1], S = kw_shape[2];
    const uint b = bh / Hq, hq = bh - b * Hq, hkv = hq / (Hq / Hkv);
    const uint chunk = (S + n_splits - 1u) / n_splits;
    const uint s_start = split_idx * chunk;
    const uint s_end = min(S, s_start + chunk);
    const float scale = params[0] * LOG2E;

    const device T* qp = q + (size_t)b * q_strides[0] + (size_t)hq * q_strides[1];
    const size_t qd = (size_t)q_strides[3];
    const uint d0 = d_lane * {elems}u;
{q_loads}
    float q_sum = {q_sum};
{q_sum_sh}
{_KV_BASES}
{o_decls}
    float vb_acc = 0.0f, m = -INFINITY, l = 0.0f;

    for (uint s = s_start + sub_id; s < s_end; s += {toks_per_sg}u) {{
        const size_t st = (size_t)s;
        const float ks_v = float(ks_base[st * ks_s_str + grp_id]);
        const float kb_v = float(kb_base[st * kb_s_str + grp_id]);
        const device uint32_t* kw_p = kw_base + st * kw_s_str;
        {unpack_wide("k", "kw_p")}
        float sc = {dots};
{k_within}
        sc = fma(sc, ks_v, kb_v * q_sum);
{k_across}
        if (m == -INFINITY) {{
            m = sc;
        }} else if (sc - m > 8.0f) {{
            float alpha = metal::fast::exp2(m - sc);
            m = sc; l *= alpha; vb_acc *= alpha; {o_rescale}
        }}
        const float p = metal::fast::exp2(sc - m);
        l += p;
        const float vs_v = float(vs_base[st * vs_s_str + grp_id]);
        const float vb_v = float(vb_base[st * vb_s_str + grp_id]);
        const device uint32_t* vw_p = vw_base + st * vw_s_str;
        {unpack_wide("v", "vw_p")}
        const float ps = p * vs_v;
        vb_acc = fma(p, vb_v, vb_acc);
{v_acc}
    }}

    {add_vb}
    float gm = m;
{merge_gm}
    float w = (m != -INFINITY && gm != -INFINITY) ? metal::fast::exp2(m - gm) : 0.0f;
    float gl = l * w;
{merge_gl}
    {"".join(f"o{f} *= w; " for f in range(n_f4))}
{merge_o}
{epilogue}
"""
    return mx.fast.metal_kernel(
        name=f"qsdpa_fw_d{d}_b{bits}_g{gs}_{'direct' if single_split else 'split'}",
        input_names=["q", "kw", "ks", "kb", "vw", "vs", "vb", "params"],
        output_names=["out"] if single_split else ["out", "part_ml"],
        source=src,
        ensure_row_contiguous=False,
    )


@lru_cache(maxsize=None)
def _sg1_decode_kernel(d: int, bits: int, gs: int, single_split: bool):
    """1-SIMD-group (32-thread) register-resident MMA Split-KV Flash-Decoding (L=1).

    Keeps Q, S, P, and O in simdgroup_matrix registers with only a single 4 KiB
    (2 KiB at D=64) KVs tile in threadgroup memory and intra-SIMD barriers.
    """
    bn = 16
    d_pad = d
    d_tiles = d // 8
    n_tiles = bn // 8  # 2

    q_load = "\n".join(f"""
    simdgroup_matrix<half, 8, 8> q{i};
    if (mat_row < row_count) {{
        q{i}.thread_elements()[0] = half(float(q_row[({8*i}u + col) * q_ds]) * scale);
        q{i}.thread_elements()[1] = half(float(q_row[({8*i+1}u + col) * q_ds]) * scale);
    }} else {{
        q{i}.thread_elements()[0] = half(0.0f);
        q{i}.thread_elements()[1] = half(0.0f);
    }}""" for i in range(d_tiles))
    o_decl = "\n".join(f"    simdgroup_matrix<float, 8, 8> o{i}(0.0f);" for i in range(d_tiles))
    s_decl = "\n".join(f"        simdgroup_matrix<float, 8, 8> sm{j}(0.0f);" for j in range(n_tiles))
    qk_code = "\n".join(
        f"""        simdgroup_load(kt, KVs + {8*j}u * D_PAD + {8*i}u, D_PAD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(sm{j}, q{i}, kt, sm{j});"""
        for i in range(d_tiles) for j in range(n_tiles)
    )
    mask_scores = "\n".join(
        f"        if ({8*j+k}u + col >= valid_n) sm{j}.thread_elements()[{k}] = -INFINITY;"
        for j in range(n_tiles) for k in range(2)
    )
    maxima = "\n".join(f"        tile_m = max(tile_m, sm{j}.thread_elements()[{k}]);" for j in range(n_tiles) for k in range(2))
    rescale = "\n".join(f"            o{i}.thread_elements()[{k}] *= alpha;" for i in range(d_tiles) for k in range(2))
    probs = "\n".join(f"""
        simdgroup_matrix<half, 8, 8> p{j};
        for (uint k = 0; k < 2; ++k) {{
            float pv = (m == -INFINITY) ? 0.0f : metal::fast::exp2(sm{j}.thread_elements()[k] - m);
            p{j}.thread_elements()[k] = half(pv);
            tile_l += pv;
        }}""" for j in range(n_tiles))
    pv_code = "\n".join(
        f"""        simdgroup_load(vt, KVs + {8*j}u * D_PAD + {8*i}u, D_PAD);
        simdgroup_multiply_accumulate(o{i}, p{j}, vt, o{i});"""
        for j in range(n_tiles) for i in range(d_tiles)
    )

    if single_split:
        store_code = f"""
    if (mat_row < row_count) {{
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        device T* dst = out + (out_row0 + mat_row) * D + col;
        {"".join(f"dst[{8*i}u] = T(o{i}.thread_elements()[0] * inv_l); dst[{8*i+1}u] = T(o{i}.thread_elements()[1] * inv_l); " for i in range(d_tiles))}
    }}"""
    else:
        store_code = f"""
    if (mat_row < row_count) {{
        const size_t row = out_row0 + mat_row;
        device float* dst = out + (row * n_splits + split_idx) * D + col;
        {"".join(f"dst[{8*i}u] = o{i}.thread_elements()[0]; dst[{8*i+1}u] = o{i}.thread_elements()[1]; " for i in range(d_tiles))}
        if (col == 0u) {{
            size_t ml_off = (row * n_splits + split_idx) * 2u;
            part_ml[ml_off] = m;
            part_ml[ml_off + 1u] = l;
        }}
    }}"""

    src = f"""
    constexpr uint BN = {bn}, D = {d}, D_PAD = {d_pad};
    constexpr float LOG2E = 1.4426950408889634f;
    const uint split_idx = threadgroup_position_in_grid.x;
    const uint n_splits = threadgroups_per_grid.x;
    const uint block_y = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;

    const uint Hq = q_shape[1], Hkv = kw_shape[1], S = kw_shape[2];
    const uint G = Hq / Hkv;
    const uint tiles_per_kv = (G + 7u) >> 3;
    const uint kv_bh = block_y / tiles_per_kv;
    const uint b = kv_bh / Hkv;
    const uint hkv = kv_bh - b * Hkv;
    const uint row0 = (block_y % tiles_per_kv) * 8u;
    const uint row_count = min(8u, G - row0);
    const size_t out_row0 = (size_t)kv_bh * G + row0;

    const uint total_tiles = (S + BN - 1u) / BN;
    const uint tiles_per_split = (total_tiles + n_splits - 1u) / n_splits;
    const uint s_start = split_idx * tiles_per_split * BN;
    const uint s_end = min(S, s_start + tiles_per_split * BN);
    const float scale = params[0] * LOG2E;

    const uint mat_row = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    const uint col = ((lane & 1u) << 1) | ((lane & 8u) >> 1);
    const device T* q_row = q + (size_t)b * q_strides[0] + (size_t)(hkv * G + row0 + min(mat_row, row_count - 1u)) * q_strides[1];
    const size_t q_ds = (size_t)q_strides[3];
{_KV_BASES}
    threadgroup half KVs[BN * D_PAD];
{q_load}
{o_decl}
    float m = -INFINITY, l = 0.0f;

    for (uint s0 = s_start; s0 < s_end; s0 += BN) {{
        const uint valid_n = min(BN, s_end - s0);
        {_vec_dequant_loop(bits, gs, d, 32, "k", "KVs", bn=bn, tid_var="lane")}
        simdgroup_barrier(mem_flags::mem_threadgroup);

{s_decl}
        simdgroup_matrix<half, 8, 8> kt;
{qk_code}
        if (valid_n < BN) {{
{mask_scores}
        }}
        float tile_m = -INFINITY;
{maxima}
        tile_m = max(tile_m, simd_shuffle_xor(tile_m, 1));
        tile_m = max(tile_m, simd_shuffle_xor(tile_m, 8));
        float alpha = 1.0f;
        if (tile_m != -INFINITY) {{
            if (m == -INFINITY) {{
                m = tile_m;
                alpha = 0.0f;
            }} else if (tile_m - m > 8.0f) {{
                alpha = metal::fast::exp2(m - tile_m);
                m = tile_m;
            }}
        }}
        l *= alpha;
        if (s0 > s_start && simd_any(alpha != 1.0f)) {{
{rescale}
        }}
        float tile_l = 0.0f;
{probs}
        tile_l += simd_shuffle_xor(tile_l, 1);
        tile_l += simd_shuffle_xor(tile_l, 8);
        l += tile_l;

        {_vec_dequant_loop(bits, gs, d, 32, "v", "KVs", bn=bn, tid_var="lane")}
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<half, 8, 8> vt;
{pv_code}
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }}
{store_code}
"""
    return mx.fast.metal_kernel(
        name=f"qsdpa_sg1_d{d}_b{bits}_g{gs}_{'direct' if single_split else 'split'}",
        input_names=["q", "kw", "ks", "kb", "vw", "vs", "vb", "params"],
        output_names=["out"] if single_split else ["out", "part_ml"],
        source=src,
        ensure_row_contiguous=False,
    )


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
    """Cooperative multi-SIMD-group fused quantized FlashAttention prefill (used for D=256)."""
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

    const bool causal = (params[1] > 0.5f);
    const uint q_blk = causal
        ? (threadgroups_per_grid.x - 1u - threadgroup_position_in_grid.x)
        : threadgroup_position_in_grid.x;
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
def _gqa_sliced_q_kernel(d: int, bits: int, gs: int, bl: int, bn: int, single_split: bool):
    """Unified FlashInfer (tok, g_head) GQA-packed Sliced-Q + Split-KV + FA-4 tau kernel.

    Each SIMD group owns 8 complete query rows in registers while BL/8 SIMD groups
    share one bank-conflict-free Ks/Vs tile (D_PAD = D + 8) in threadgroup memory.
    Ordering rows as (tok, g_head) packs all G heads sharing a KV head tightly so
    each causal tile spans only ceil(BL / G) token positions, eliminates padding
    waste on non-multiple-of-BL query chunks, and launches heaviest causal tiles
    first (LPT reversal) to avoid tail-wave imbalance.
    """
    if d not in (64, 128):
        raise ValueError("sliced-Q requires D=64 or 128 to fit both KV tiles on chip")
    d_pad = d + 8
    n_sg = bl // 8
    n_threads = n_sg * 32
    dt = range(d // 8)
    st = range(bn // 8)

    q_load = "\n".join(f"""
    simdgroup_matrix<half, 8, 8> q{i};
    q{i}.thread_elements()[0] = half(float(q_row[({8*i}u + col) * q_ds]) * scale);
    q{i}.thread_elements()[1] = half(float(q_row[({8*i+1}u + col) * q_ds]) * scale);""" for i in dt)
    o_decl = "\n".join(f"    simdgroup_matrix<float, 8, 8> o{i}(0.0f);" for i in dt)
    s_decl = "\n".join(f"        simdgroup_matrix<float, 8, 8> sm{j}(0.0f);" for j in st)
    qk = "\n".join(f"""
        simdgroup_load(kt, Ks + {8*j}u * D_PAD + {8*i}u, D_PAD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(sm{j}, q{i}, kt, sm{j});""" for i in dt for j in st)
    mask_scores = "\n".join(
        f"        if (s0 + col + {8*j+k}u >= row_end) sm{j}.thread_elements()[{k}] = -INFINITY;"
        for j in st for k in range(2)
    )
    maxima = "\n".join(f"        tile_m = max(tile_m, sm{j}.thread_elements()[{k}]);" for j in st for k in range(2))
    rescale = "\n".join(f"            o{i}.thread_elements()[{k}] *= alpha;" for i in dt for k in range(2))
    probs = "\n".join(f"""
        simdgroup_matrix<half, 8, 8> p{j};
        for (uint k = 0; k < 2; ++k) {{
            float pv = (m == -INFINITY) ? 0.0f : metal::fast::exp2(sm{j}.thread_elements()[k] - m);
            p{j}.thread_elements()[k] = half(pv);
            tile_l += pv;
        }}""" for j in st)
    pv = "\n".join(f"""
        simdgroup_load(vt, Vs + {8*j}u * D_PAD + {8*i}u, D_PAD);
        simdgroup_multiply_accumulate(o{i}, p{j}, vt, o{i});""" for j in st for i in dt)

    if single_split:
        store = "\n".join(f"        dst[{8*i+k}] = T(o{i}.thread_elements()[{k}] * inv_l);" for i in dt for k in range(2))
        epilogue = f"""
    if (local_r < row_count) {{
        const size_t out_row = ((size_t)b * Hq + q_head) * L + q_tok;
        device T* dst = out + out_row * D + col;
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
{store}
    }}"""
    else:
        store = "\n".join(f"        dst[{8*i+k}] = o{i}.thread_elements()[{k}];" for i in dt for k in range(2))
        epilogue = f"""
    if (local_r < row_count) {{
        const size_t out_row = ((size_t)b * Hq + q_head) * L + q_tok;
        device float* dst = out + (out_row * n_splits + split_idx) * D + col;
{store}
        if (col == 0u) {{
            size_t ml_off = (out_row * n_splits + split_idx) * 2u;
            part_ml[ml_off] = m;
            part_ml[ml_off + 1u] = l;
        }}
    }}"""

    src = f"""
    constexpr uint BL = {bl}, BN = {bn}, D = {d}, D_PAD = {d_pad};
    constexpr float LOG2E = 1.4426950408889634f;
    const uint split_idx = threadgroup_position_in_grid.x;
    const uint n_splits = threadgroups_per_grid.x;
    const uint tile_x_raw = threadgroup_position_in_grid.y;
    const uint tiles_per_kv = threadgroups_per_grid.y;
    const uint kv_bh = threadgroup_position_in_grid.z;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint Hq = q_shape[1], L = q_shape[2], Hkv = kw_shape[1], S = kw_shape[2];
    const uint G = Hq / Hkv;
    const uint b = kv_bh / Hkv;
    const uint hkv = kv_bh - b * Hkv;
    const uint rows_per_kv = L * G;
    const uint tile_x = CAUSAL ? (tiles_per_kv - 1u - tile_x_raw) : tile_x_raw;
    const uint row0 = tile_x * BL;
    const uint row_count = min(BL, rows_per_kv - row0);

    const uint local_r = sg * 8u + (((lane >> 4) << 2) | ((lane >> 1) & 3u));
    const uint col = ((lane & 1u) << 1) | ((lane & 8u) >> 1);
    const uint clamped_r = row0 + min(local_r, row_count - 1u);
    const uint q_tok = clamped_r / G;
    const uint q_head = hkv * G + (clamped_r - q_tok * G);
    const float scale = params[0] * LOG2E;

    const uint first_tok = row0 / G;
    const uint last_tok = (row0 + row_count - 1u) / G;
    const uint block_causal_end = CAUSAL ? (S - L + last_tok + 1u) : S;
    const uint first_causal_end = CAUSAL ? (S - L + first_tok + 1u) : S;

    const uint total_tiles = (block_causal_end + BN - 1u) / BN;
    const uint tiles_per_split = (total_tiles + n_splits - 1u) / n_splits;
    const uint s_start = split_idx * tiles_per_split * BN;
    const uint s_end = min(block_causal_end, s_start + tiles_per_split * BN);
    const uint row_end = CAUSAL ? min(s_end, S - L + q_tok + 1u) : s_end;

    const device T* q_row = q + (size_t)b * q_strides[0] + (size_t)q_head * q_strides[1] + (size_t)q_tok * q_strides[2];
    const size_t q_ds = (size_t)q_strides[3];
    threadgroup half Ks[BN * D_PAD], Vs[BN * D_PAD];
{_KV_BASES}
{q_load}
{o_decl}
    float m = -INFINITY, l = 0.0f;

    for (uint s0 = s_start; s0 < s_end; s0 += BN) {{
        const uint valid_n = min(BN, s_end - s0);
        {_vec_dequant_loop(bits, gs, d, n_threads, "k", "Ks", bn=bn)}
        {_vec_dequant_loop(bits, gs, d, n_threads, "v", "Vs", bn=bn)}
        threadgroup_barrier(mem_flags::mem_threadgroup);

{s_decl}
        simdgroup_matrix<half, 8, 8> kt;
{qk}
        if (s0 + BN > min(s_end, first_causal_end)) {{
{mask_scores}
        }}
        // FlashAttention-4 conditional rescaling (tau = 8.0): skip O rescale when
        // tile max stays within 2^8 of running reference m (safe in half & FP32).
        float tile_m = -INFINITY;
{maxima}
        tile_m = max(tile_m, simd_shuffle_xor(tile_m, 1));
        tile_m = max(tile_m, simd_shuffle_xor(tile_m, 8));
        float alpha = 1.0f;
        if (tile_m != -INFINITY) {{
            if (m == -INFINITY) {{
                m = tile_m;
                alpha = 0.0f;
            }} else if (tile_m - m > 8.0f) {{
                alpha = metal::fast::exp2(m - tile_m);
                m = tile_m;
            }}
        }}
        l *= alpha;
        if (s0 > s_start && simd_any(alpha != 1.0f)) {{
{rescale}
        }}
        float tile_l = 0.0f;
{probs}
        tile_l += simd_shuffle_xor(tile_l, 1);
        tile_l += simd_shuffle_xor(tile_l, 8);
        l += tile_l;
        simdgroup_matrix<half, 8, 8> vt;
{pv}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}
{epilogue}
"""
    return mx.fast.metal_kernel(
        name=f"qsdpa_sq_d{d}_b{bits}_g{gs}_bl{bl}_bn{bn}_{'direct' if single_split else 'split'}",
        input_names=["q", "kw", "ks", "kb", "vw", "vs", "vb", "params"],
        output_names=["out"] if single_split else ["out", "part_ml"],
        source=src,
        ensure_row_contiguous=False,
    ), n_threads


def _choose_decode_splits(b: int, hkv: int, tiles_per_kv: int, seq_len: int, *, bn: int = 32, target_tgs: int = 128, max_splits: int = 32) -> int:
    """Choose Split-S partition count targeting high GPU occupancy on M1 Max."""
    total_tiles = (seq_len + bn - 1) // bn
    if total_tiles <= 2:
        return 1
    base_tgs = max(1, b * hkv * tiles_per_kv)
    target = max(1, min(max_splits, (target_tgs + base_tgs - 1) // base_tgs))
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

    ``num_splits`` overrides KV partitioning on decode and Split-KV cached chunks;
    cooperative D=256 prefill does not split KV.
    """
    if not supports_fused_qsdpa(queries, q_keys, q_values, mask, group_size, bits):
        return _reference_qsdpa(queries, q_keys, q_values, scale, mask, group_size, bits)
    return _fused_qsdpa(queries, q_keys, q_values, scale, mask, group_size, bits, num_splits=num_splits)


def _combine_splits(part_o: mx.array, part_ml: mx.array, out_shape, out_dtype) -> mx.array:
    d = out_shape[-1]
    rows = part_o.shape[0]
    comb_kern = _decode_combine_kernel(d)
    return comb_kern(
        inputs=[part_o, part_ml],
        template=[("T", out_dtype)],
        grid=(rows * 32, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[out_dtype],
    )[0]


def _fused_qsdpa(queries, q_keys, q_values, scale, mask, group_size, bits, *, num_splits=None):
    """Launch after the public entry point or MLX-LM adapter has checked support."""
    b, hq, l, d = queries.shape
    _, hkv, s, _ = q_keys[0].shape
    g = hq // hkv
    rows_per_kv = g * l
    rows = b * hq * l

    if l == 1:
        params = mx.array([float(scale)], dtype=mx.float32)
        # 1. Narrow GQA / MHA (G<=2), or D=256 with bits<=4 and G<=4:
        #    FOSCAR affine-folded wide-load zero-TG Flash-Decoding.
        if g <= 2 or (d == 256 and bits <= 4 and g <= 4):
            if num_splits is None:
                ns = 1 if s < 256 else max(1, min(32, (512 + rows - 1) // rows, max(1, s // 128)))
            else:
                ns = max(1, int(num_splits))
            single_split = ns == 1
            kern = _foscar_wide_decode_kernel(d, bits, group_size, single_split)
            outs = kern(
                inputs=[queries, *q_keys, *q_values, params],
                template=[("T", queries.dtype)],
                grid=(ns * 32, rows, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[queries.shape] if single_split else [(rows, ns, d), (rows, ns, 2)],
                output_dtypes=[queries.dtype] if single_split else [mx.float32, mx.float32],
            )
            return outs[0] if single_split else _combine_splits(outs[0], outs[1], queries.shape, queries.dtype)

        # 2. Wide GQA (G>=3) at D=64 or 128: 1-SG register-resident MMA (BN=16, 4 KiB).
        if d <= 128:
            tiles_per_kv = (g + 7) // 8
            if num_splits is None:
                ns = _choose_decode_splits(b, hkv, tiles_per_kv, s, bn=16, target_tgs=256, max_splits=64)
            else:
                ns = max(1, int(num_splits))
            single_split = ns == 1
            kern = _sg1_decode_kernel(d, bits, group_size, single_split)
            outs = kern(
                inputs=[queries, *q_keys, *q_values, params],
                template=[("T", queries.dtype)],
                grid=(ns * 32, b * hkv * tiles_per_kv, 1),
                threadgroup=(32, 1, 1),
                output_shapes=[queries.shape] if single_split else [(rows, ns, d), (rows, ns, 2)],
                output_dtypes=[queries.dtype] if single_split else [mx.float32, mx.float32],
            )
            return outs[0] if single_split else _combine_splits(outs[0], outs[1], queries.shape, queries.dtype)

        # 3. Remaining D=256 wide-GQA decode: 4-SG 8-row MMA Split-KV.
        tiles_per_kv = (g + 7) // 8
        ns = _choose_decode_splits(b, hkv, tiles_per_kv, s) if num_splits is None else max(1, int(num_splits))
        single_split = ns == 1
        split_kern = _decode_split_kernel(d, bits, group_size, single_split)
        outs = split_kern(
            inputs=[queries, *q_keys, *q_values, params],
            template=[("T", queries.dtype), ("MULTI_TOKEN", False), ("CAUSAL", False)],
            grid=(ns * 128, b * hkv * tiles_per_kv, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[queries.shape] if single_split else [(rows, ns, d), (rows, ns, 2)],
            output_dtypes=[queries.dtype] if single_split else [mx.float32, mx.float32],
        )
        return outs[0] if single_split else _combine_splits(outs[0], outs[1], queries.shape, queries.dtype)

    # Very small cached chunks (G * L <= 16, D <= 128): 8-row packed Split-KV stays lowest latency.
    if rows_per_kv <= 16 and d <= 128:
        tiles_per_kv = (rows_per_kv + 7) // 8
        ns = _choose_decode_splits(b, hkv, tiles_per_kv, s) if num_splits is None else max(1, int(num_splits))
        params = mx.array([float(scale)], dtype=mx.float32)
        single_split = ns == 1
        split_kern = _decode_split_kernel(d, bits, group_size, single_split)
        outs = split_kern(
            inputs=[queries, *q_keys, *q_values, params],
            template=[("T", queries.dtype), ("MULTI_TOKEN", True), ("CAUSAL", mask == "causal")],
            grid=(ns * 128, b * hkv * tiles_per_kv, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[queries.shape] if single_split else [(rows, ns, d), (rows, ns, 2)],
            output_dtypes=[queries.dtype] if single_split else [mx.float32, mx.float32],
        )
        return outs[0] if single_split else _combine_splits(outs[0], outs[1], queries.shape, queries.dtype)

    # All larger chunks and prefill at D=64/128: unified FlashInfer (tok, g_head) Sliced-Q + Split-KV.
    if d <= 128:
        return _tiled_prefill(
            queries, q_keys, q_values, scale, mask, group_size, bits,
            sliced_q=True, num_splits=num_splits,
        )

    # Wide heads (D=256) keep cooperative multi-SG prefill to avoid register spilling.
    return _tiled_prefill(queries, q_keys, q_values, scale, mask, group_size, bits, sliced_q=False)


def _tiled_prefill(queries, q_keys, q_values, scale, mask, group_size, bits, *, sliced_q, num_splits=None):
    b, hq, l, d = queries.shape
    if sliced_q:
        _, hkv, s, _ = q_keys[0].shape
        g = hq // hkv
        rows_per_kv = l * g
        bl = 32 if rows_per_kv < 64 else 64
        bn = 64 if (d == 64 and bl == 64 and s >= 64) else 32
        tiles_per_kv = (rows_per_kv + bl - 1) // bl
        base_tgs = b * hkv * tiles_per_kv
        if num_splits is None:
            # Target >=64 threadgroups (2 waves of 8-SG TGs across 32 M1 Max cores) for BL=64,
            # or >=128 threadgroups for BL=32; skip Split-KV once base_tgs already saturates GPU.
            min_tgs = 64 if bl == 64 else 128
            if base_tgs >= min_tgs or s < 512:
                ns = 1
            else:
                ns = _choose_decode_splits(b, hkv, tiles_per_kv, s, bn=bn, target_tgs=min_tgs, max_splits=32)
        else:
            ns = max(1, int(num_splits))
        single_split = ns == 1
        kern, n_threads = _gqa_sliced_q_kernel(d, bits, group_size, bl, bn, single_split)
        params = mx.array([float(scale)], dtype=mx.float32)
        rows = b * hq * l
        outs = kern(
            inputs=[queries, *q_keys, *q_values, params],
            template=[("T", queries.dtype), ("CAUSAL", mask == "causal")],
            grid=(ns * n_threads, tiles_per_kv, b * hkv),
            threadgroup=(n_threads, 1, 1),
            output_shapes=[queries.shape] if single_split else [(rows, ns, d), (rows, ns, 2)],
            output_dtypes=[queries.dtype] if single_split else [mx.float32, mx.float32],
        )
        return outs[0] if single_split else _combine_splits(outs[0], outs[1], queries.shape, queries.dtype)

    params = mx.array([float(scale), float(mask == "causal")], dtype=mx.float32)
    pre_kern, bl, n_threads = _prefill_kernel(d, bits, group_size)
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
