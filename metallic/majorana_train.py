"""Differentiable quantized training engine (Phase 5) for SyzygyResearch/Majorana-1.

Provides verified ``@mx.custom_function`` reverse-mode VJPs that propagate
activation (and router-weight) gradients through frozen Majorana-1 packed
trellis, antipodal-E2M5-LUT, adaptive fast-pool, INT8, E2M5, and NVFP4 layers
without permanently dequantizing the 26B checkpoint:

- ``fwht_block_diff``: exact self-adjoint Paley/Sylvester FWHT VJP (``H^T = H``).
- ``rot_dense_e2m5_diff`` / ``rot_dense_v1_4_diff``: rotated attention backward
  reusing on-the-fly FP16 tile dequant + native MLX GEMM.
- ``routed_expert_dx`` / ``routed_expert_bank_diff``: zero-temp-RAM, coalesced,
  pure-MLX tracer-safe transposed routed expert Metal kernel covering all 14
  Majorana rate IDs (V4 0..7 w/ exact F16 or 1 MiB antipodal E2M5 LUT, V1 8..10,
  NVFP4 11, INT8 12, E2M5 13, and adaptive ``fast_pool``).
- ``fused_moe_mid_diff``: single-launch fused Metal backward for ``H_384`` +
  softcapped SwiGLU (``gate_cap=4``, ``up_cap=25``) + ``H_384(su_d * a)``,
  recomputing activations in registers.
- ``fused_moe_combine_diff``: analytical backward returning ``(dy_rot, dweights)``
  so router weights / loop-conditioned routing biases train cleanly too.
- ``majorana_head_loss``: streaming chunked cross-entropy and sparse top-K KL
  distillation loss + backward over all 200,058 active vocabulary rows (never
  materializing ``[N, 200058]`` logits or ``dlogits``; works on both packed V1
  ``compact`` and expanded ``E2M5`` heads).
- ``majorana_hidden_forward``: gradient-checkpointed (``mx.checkpoint``) looped
  ``TextModel`` forward supporting variable loop counts ``num_passes`` and
  optional rotated-domain Talc / HyperLoRA adapter hooks.
"""
from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import math
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
import numpy as np

from .majorana import CHAT_START, HIDDEN, INTER, NEXP, VOCAB_ACTIVE
from .majorana_kernels import (
    S1_COEFFS,
    _COMMON_HDR,
    _SAFE,
    _dummy_bufs,
    dense_e2m5_project,
    dense_v1_4_project,
    dequant_rot_byte_f16,
    dequant_v1_f16,
    fused_moe_combine,
    fused_moe_mid,
    fwht_block,
)

# ---------------------------------------------------------------------------
# 1. Self-adjoint FWHT VJP (Paley H_12 (x) H_{2^p} satisfies H^T = H = H^-1)
# ---------------------------------------------------------------------------

def fwht_block_diff(
    x: mx.array,
    block: int,
    *,
    pre_scale: mx.array | None = None,
    post_scale: mx.array | None = None,
    out_dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Differentiable ``fwht_block`` w.r.t. ``x`` (scales treated as frozen)."""
    x_dtype = x.dtype

    @mx.custom_function
    def _fn(inp: mx.array) -> mx.array:
        return fwht_block(inp, block, pre_scale=pre_scale, post_scale=post_scale, out_dtype=out_dtype)

    @_fn.vjp
    def _bwd(primals, cotangents, outputs):
        dy = cotangents[0] if isinstance(cotangents, (list, tuple)) else cotangents
        dx = fwht_block(dy, block, pre_scale=post_scale, post_scale=pre_scale, out_dtype=x_dtype)
        return (dx,)

    return _fn(x)


# ---------------------------------------------------------------------------
# 2. Rotated-domain dense attention projection VJPs (frozen W_rot)
# ---------------------------------------------------------------------------

def rot_dense_e2m5_diff(xh: mx.array, w_u8: mx.array, wg_f16: mx.array) -> mx.array:
    """Differentiable ``xh[N, K] @ (E2M5(w) * wg)^T -> [N, M] f32`` w.r.t. ``xh``."""
    in_dtype = xh.dtype

    @mx.custom_function
    def _fn(inp: mx.array) -> mx.array:
        return dense_e2m5_project(inp.astype(mx.float16), w_u8, wg_f16)

    @_fn.vjp
    def _bwd(primals, cotangents, outputs):
        dy = cotangents[0] if isinstance(cotangents, (list, tuple)) else cotangents
        wf = dequant_rot_byte_f16(w_u8, wg_f16, is_e2m5=True)
        dx = (dy.astype(mx.float16) @ wf).astype(in_dtype)
        return (dx,)

    return _fn(xh)


def rot_dense_v1_4_diff(
    xh: mx.array,
    trellis: mx.array,
    t_tab_h: mx.array,
    wg_f16: mx.array,
    m: int,
) -> mx.array:
    """Differentiable ``xh[N, K] @ (V1_4(trellis) * wg)^T -> [N, M] f32`` w.r.t. ``xh``."""
    in_dtype = xh.dtype
    k = int(xh.shape[-1])

    @mx.custom_function
    def _fn(inp: mx.array) -> mx.array:
        return dense_v1_4_project(inp.astype(mx.float16), trellis, t_tab_h, wg_f16, m)

    @_fn.vjp
    def _bwd(primals, cotangents, outputs):
        dy = cotangents[0] if isinstance(cotangents, (list, tuple)) else cotangents
        wf = dequant_v1_f16(trellis, t_tab_h, wg_f16, m, k, 4)
        dx = (dy.astype(mx.float16) @ wf).astype(in_dtype)
        return (dx,)

    return _fn(xh)


# ---------------------------------------------------------------------------
# 3. Coalesced zero-temp-RAM transposed routed expert Metal kernel (rates 0..13)
# ---------------------------------------------------------------------------

_EXPERT_DX_HDR = _COMMON_HDR + r'''
inline float e2m5_scalar(uchar b) {
    ushort u = ((ushort(b) & 127u) << 5) | ((ushort(b) & 128u) << 8);
    return float(as_type<half>(u) * half(8192.0h));
}

inline uint unpack_v4_one(const device ushort* tw, uint s, uint tbits, uint nwords) {
    uint bp = s * tbits;
    uint wi = bp >> 4, sh = bp & 15u;
    uint w0 = tw[wi], w1 = (wi + 1u < nwords) ? tw[wi + 1u] : tw[0];
    return (((w0 << 16) | w1) >> (16u - sh)) & 0xFFFFu;
}
'''

_EXPERT_DX_SRC = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint tc = threadgroup_position_in_grid.x;
    const uint r = threadgroup_position_in_grid.y;
    const int e_i = ids[r];
    const uint m_run = expert_run_len<SMALL_T>(ids, r, uint(R), e_i);
    if (m_run == 0u) return;

    const uint e = uint(e_i);
    uint rate = uint(rate_ids[e]);
    const device uchar* ep = arena + size_t(offsets16[e]) * 16ul;
    if constexpr (USE_FAST_POOL) {
        int sl = fast_slots[e];
        if (sl >= 0) {
            ep = fast_pool + size_t(sl) * (size_t(M) * K);
            rate = 13u;
        }
    }

    const uint c_in_tile = lane & 15u;
    const uint sub = lane >> 4;
    const uint w_id = sg * 2u + sub;
    const uint stride = SPLIT * 2u;
    const uint col = tc * 16u + c_in_tile;
    const float post_ws = (APPLY_WS && rate != 11u) ? ws[e] : 1.0f;

    float acc[8];
    for (uint v = 0; v < m_run; ++v) acc[v] = 0.0f;

    if (rate == 12u || rate == 13u) {
        const device half* wg = wave_gamma + size_t(e) * (RB + CB);
        for (uint tr = w_id; tr < RB; tr += stride) {
            float g = float(wg[wave_idx(tr, tc, RB, CB)]);
            uint row0 = tr * 16u;
            for (uint ri = 0u; ri < 16u; ++ri) {
                uint row = row0 + ri;
                uchar b = ep[size_t(row) * K + col];
                float wv = ((rate == 12u) ? float(as_type<char>(b)) : e2m5_scalar(b)) * g;
                for (uint v = 0u; v < m_run; ++v) {
                    acc[v] = fma(dy_s[size_t(r + v) * M + row], wv, acc[v]);
                }
            }
        }
    } else if (rate == 11u) {
        const device uchar* codes = ep;
        const device uchar* scales = ep + size_t(M) * (K >> 1);
        const float outer = ws[e];
        const uint byte_off = tc * 8u + (c_in_tile >> 1);
        const bool hi_nib = (c_in_tile & 1u) != 0u;
        for (uint tr = w_id; tr < RB; tr += stride) {
            uint row0 = tr * 16u;
            for (uint ri = 0u; ri < 16u; ++ri) {
                uint row = row0 + ri;
                float sc = fp8_e4m3(scales[size_t(row) * CB + tc]) * outer;
                uchar byte = codes[size_t(row) * (K >> 1) + byte_off];
                float wv = fp4_nib(hi_nib ? (byte >> 4) : (byte & 0x0Fu)) * sc;
                for (uint v = 0u; v < m_run; ++v) {
                    acc[v] = fma(dy_s[size_t(r + v) * M + row], wv, acc[v]);
                }
            }
        }
    } else if (rate < 8u) {
        const uint tbits_tab[8] = {2u, 3u, 4u, 5u, 6u, 7u, 9u, 10u};
        const uint tbits = tbits_tab[rate];
        const uint nwords = 4u * tbits;
        const device ushort* tw_all = (const device ushort*)ep;
        const device half* wg = wave_gamma + size_t(e) * (RB + CB);
        const uint c_grp = c_in_tile >> 2;
        const uint c_sub = c_in_tile & 3u;
        for (uint tr = w_id; tr < RB; tr += stride) {
            float g = float(wg[wave_idx(tr, tc, RB, CB)]);
            const device ushort* tw = tw_all + size_t(tr * CB + tc) * nwords;
            uint row0 = tr * 16u;
            for (uint ri = 0u; ri < 16u; ++ri) {
                uint q = unpack_v4_one(tw, ri * 4u + c_grp, tbits, nwords);
                float cv;
                if constexpr (USE_AP_LUT) {
                    const device uchar* lut32 = (const device uchar*)v4_luts + size_t(rate) * (32768ul * 4ul);
                    uchar b = lut32[size_t(q >> 1) * 4ul + c_sub] ^ uchar((q & 1u) ? 0x80u : 0u);
                    cv = e2m5_scalar(b);
                } else {
                    const device half* lut = (const device half*)v4_luts + size_t(rate) * (65536ul * 4ul);
                    cv = float(lut[size_t(q) * 4ul + c_sub]);
                }
                float wv = cv * g;
                uint row = row0 + ri;
                for (uint v = 0u; v < m_run; ++v) {
                    acc[v] = fma(dy_s[size_t(r + v) * M + row], wv, acc[v]);
                }
            }
        }
    } else {
        threadgroup half t_full[128];
        const device half* src_tab = v1_tabs + size_t(rate - 8u) * 128u;
        for (uint i = tid; i < 127u; i += 32u * SPLIT) t_full[i] = src_tab[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint kbits = rate - 6u;
        const uint nwords = 16u * kbits;
        const ushort a0_tab[3] = {0x7AE6u, 0x7474u, 0x6A78u};
        const ushort a1_tab[3] = {0xC8B3u, 0xAB1Du, 0x85CFu};
        const ushort a0 = a0_tab[rate - 8u], a1 = a1_tab[rate - 8u];
        const device ushort* tw_all = (const device ushort*)ep;
        const device half* wg = wave_gamma + size_t(e) * (RB + CB);
        for (uint tr = w_id; tr < RB; tr += stride) {
            float g = float(wg[wave_idx(tr, tc, RB, CB)]);
            const device ushort* tw = tw_all + size_t(tr * CB + tc) * nwords;
            uint row0 = tr * 16u;
            for (uint ri = 0u; ri < 16u; ++ri) {
                uint bp = (ri * 16u + c_in_tile) * kbits;
                uint wi = bp >> 4, sh = bp & 15u;
                uint w0 = tw[wi], w1 = (wi + 1u < nwords) ? tw[wi + 1u] : tw[0];
                ushort q = ushort(((w0 << 16) | w1) >> (16u - sh));
                uint li = (uint(ushort(q * a0)) >> 10) + (uint(ushort(q * a1)) >> 10);
                float wv = float(t_full[li]) * g;
                uint row = row0 + ri;
                for (uint v = 0u; v < m_run; ++v) {
                    acc[v] = fma(dy_s[size_t(r + v) * M + row], wv, acc[v]);
                }
            }
        }
    }

    threadgroup float sh_acc[SPLIT * 16 * 8];
    for (uint v = 0u; v < m_run; ++v) {
        acc[v] += simd_shuffle_xor(acc[v], 16);
        if (sub == 0u) sh_acc[(sg * 16u + c_in_tile) * 8u + v] = acc[v];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && sub == 0u) {
        for (uint v = 0u; v < m_run; ++v) {
            float sum = 0.0f;
            for (uint p = 0u; p < SPLIT; ++p) sum += sh_acc[(p * 16u + c_in_tile) * 8u + v];
            dx_route[size_t(r + v) * K + col] = sum * post_ws;
        }
    }
'''


@lru_cache(maxsize=1)
def _expert_dx_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_expert_dx_v1",
        input_names=[
            "dy_s", "arena", "offsets16", "rate_ids", "wave_gamma", "ws",
            "v4_luts", "v1_tabs", "fast_pool", "fast_slots", "ids",
        ],
        output_names=["dx_route"],
        header=_EXPERT_DX_HDR,
        source=_EXPERT_DX_SRC,
        compile_options=_SAFE,
    )


def routed_expert_dx(
    dy_sorted: mx.array,
    arena: mx.array,
    offsets16: mx.array,
    rate_ids: mx.array,
    wave_gamma: mx.array,
    ws: mx.array,
    ids: mx.array,
    *,
    m: int,
    k: int,
    v4_luts: mx.array | None = None,
    v1_tabs: mx.array | None = None,
    use_ap_lut: bool = False,
    fast_pool: mx.array | None = None,
    fast_slots: mx.array | None = None,
    apply_ws: bool = False,
    n_tokens: int | None = None,
    split: int = 2,
) -> mx.array:
    """Compute per-route ``dx_route[r, :] = dy_sorted[r, :] @ W_eff[ids[r]]`` (float32)."""
    r = int(ids.size)
    if r == 0:
        return mx.zeros((0, k), dtype=mx.float32)
    _, di32, _ = _dummy_bufs()
    use_fp = fast_pool is not None and fast_slots is not None
    small_t = (n_tokens <= 8) if n_tokens is not None else False
    rb, cb = m // 16, k // 16
    return _expert_dx_kernel()(
        inputs=[
            dy_sorted.astype(mx.float32),
            arena, offsets16, rate_ids, wave_gamma, ws,
            v4_luts if v4_luts is not None else (arena if use_ap_lut else wave_gamma),
            v1_tabs if v1_tabs is not None else wave_gamma,
            fast_pool if use_fp else arena,
            fast_slots if use_fp else di32,
            ids.astype(mx.int32),
        ],
        template=[
            ("R", r), ("M", m), ("K", k), ("RB", rb), ("CB", cb),
            ("APPLY_WS", apply_ws), ("SPLIT", split),
            ("USE_AP_LUT", use_ap_lut), ("USE_FAST_POOL", use_fp), ("SMALL_T", small_t),
        ],
        grid=(cb * 32 * split, r, 1),
        threadgroup=(32 * split, 1, 1),
        output_shapes=[(r, k)],
        output_dtypes=[mx.float32],
    )[0]


_EXPERT_DX_E2M5_SRC = r'''
    const uint sg = simdgroup_index_in_threadgroup; // 0..3
    const uint tid = thread_index_in_threadgroup;   // 0..127
    const uint lane = thread_index_in_simdgroup;
    const uint col_blk = threadgroup_position_in_grid.x; // 0..(K/128 - 1)
    const uint e = threadgroup_position_in_grid.y;       // 0..(NEXP - 1)

    const uint r_start = uint(e_bounds[e]);
    const uint r_end = uint(e_bounds[e + 1u]);
    if (r_start >= r_end) return;

    const device uchar* ep = arena + size_t(offsets16[e]) * 16ul;
    const device half* wg = wave_gamma + size_t(e) * (RB + CB);
    const float post_ws = APPLY_WS ? float(ws[e]) : 1.0f;

    const uint tc0 = col_blk * 8u;
    const uint col0 = col_blk * 128u;
    const uint load_row = tid >> 3;  // 0..15
    const uint load_tc = tid & 7u;   // 0..7 (1 uint4 = 16 E2M5 bytes; 128B coalesced row)
    const uint sg_col = sg * 32u;

    threadgroup half sh_w[16 * 128];  // 4 KB
    threadgroup half sh_dy[16 * 16];  // 512 B
    threadgroup float sh_tmp[4 * 64]; // 1 KB

    const uint dy_r = tid >> 2;
    const uint dy_c4 = tid & 3u;
    const uint sr0 = lane >> 3;
    const uint sc = lane & 7u;

    for (uint r0 = r_start; r0 < r_end; r0 += 16u) {
        const uint m_run = min(16u, r_end - r0);
        simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint tr = 0; tr < RB; ++tr) {
            const uint m0 = tr * 16u;
            const device uint4* wp = (const device uint4*)(ep + size_t(m0 + load_row) * K + col0);
            uint4 pk = wp[load_tc];
            half g = wg[wave_idx(tr, tc0 + load_tc, RB, CB)];
            threadgroup half4* sw = (threadgroup half4*)(sh_w + load_row * 128u + load_tc * 16u);
            sw[0] = e2m5x4_h(pk.x) * g;
            sw[1] = e2m5x4_h(pk.y) * g;
            sw[2] = e2m5x4_h(pk.z) * g;
            sw[3] = e2m5x4_h(pk.w) * g;

            if (tid < 64u) {
                threadgroup half4* sd = (threadgroup half4*)(sh_dy + dy_r * 16u);
                if (dy_r < m_run) {
                    const device half4* dp = (const device half4*)(dy_h + size_t(r0 + dy_r) * M + m0);
                    sd[dy_c4] = dp[dy_c4];
                } else {
                    sd[dy_c4] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 2; ++kk) {
                const uint k_off = kk * 8u;
                simdgroup_matrix<half, 8, 8> a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, sh_dy + k_off, 16);
                simdgroup_load(a1, sh_dy + 8u * 16u + k_off, 16);
                simdgroup_load(b0, sh_w + k_off * 128u + sg_col + 0u, 128);
                simdgroup_load(b1, sh_w + k_off * 128u + sg_col + 8u, 128);
                simdgroup_load(b2, sh_w + k_off * 128u + sg_col + 16u, 128);
                simdgroup_load(b3, sh_w + k_off * 128u + sg_col + 24u, 128);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
                simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
                simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* st = sh_tmp + sg * 64u;
        #define STORE_TILE(ACC, RM0, NI) do { \
            simdgroup_store(ACC, st, 8); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            const uint c_out = col0 + sg_col + (NI) * 8u + sc; \
            if ((RM0) + sr0 < m_run) { \
                uint rr = r0 + (RM0) + sr0; \
                dx_route[size_t(rr) * K + c_out] = st[sr0 * 8u + sc] * dy_scale[rr] * post_ws; \
            } \
            if ((RM0) + sr0 + 4u < m_run) { \
                uint rr = r0 + (RM0) + sr0 + 4u; \
                dx_route[size_t(rr) * K + c_out] = st[(sr0 + 4u) * 8u + sc] * dy_scale[rr] * post_ws; \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } while (0)
        STORE_TILE(acc00, 0u, 0u);
        STORE_TILE(acc01, 0u, 1u);
        STORE_TILE(acc02, 0u, 2u);
        STORE_TILE(acc03, 0u, 3u);
        if (m_run > 8u) {
            STORE_TILE(acc10, 8u, 0u);
            STORE_TILE(acc11, 8u, 1u);
            STORE_TILE(acc12, 8u, 2u);
            STORE_TILE(acc13, 8u, 3u);
        }
        #undef STORE_TILE
    }
'''


@lru_cache(maxsize=1)
def _expert_dx_e2m5_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_expert_dx_e2m5_16x128_v1",
        input_names=["dy_h", "dy_scale", "arena", "offsets16", "wave_gamma", "ws", "e_bounds"],
        output_names=["dx_route"],
        header=_COMMON_HDR,
        source=_EXPERT_DX_E2M5_SRC,
        compile_options=_SAFE,
    )


def routed_expert_dx_e2m5(
    dy_sorted: mx.array,
    arena: mx.array,
    offsets16: mx.array,
    wave_gamma: mx.array,
    ws: mx.array,
    ids: mx.array,
    *,
    m: int,
    k: int,
    n_experts: int = NEXP,
    apply_ws: bool = False,
) -> mx.array:
    """Coalesced 16x128 ``simdgroup_half8x8`` MMA transposed E2M5 (rate 13) expert backward.

    Normalizes each route row of ``dy_sorted`` by its FP32 max-abs scale before
    casting to FP16 so tiny gradients never underflow FP16 subnormals.
    """
    r = int(ids.size)
    if r == 0:
        return mx.zeros((0, k), dtype=mx.float32)
    dy_f = dy_sorted.astype(mx.float32)
    amax = mx.max(mx.abs(dy_f), axis=-1)
    nz = amax > 1e-30
    scale = mx.where(nz, amax, mx.array(1.0, dtype=mx.float32))
    dy_h = mx.where(nz[:, None], dy_f / scale[:, None], mx.array(0.0, dtype=mx.float32)).astype(mx.float16)
    counts = mx.zeros((n_experts,), dtype=mx.int32).at[ids.astype(mx.int32)].add(mx.ones((r,), dtype=mx.int32))
    e_bounds = mx.concatenate([mx.zeros((1,), dtype=mx.int32), mx.cumsum(counts, axis=0)], axis=0)
    return _expert_dx_e2m5_kernel()(
        inputs=[dy_h, scale, arena, offsets16, wave_gamma, ws, e_bounds],
        template=[("M", m), ("K", k), ("RB", m // 16), ("CB", k // 16), ("APPLY_WS", bool(apply_ws))],
        grid=((k // 128) * 128, n_experts, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(r, k)],
        output_dtypes=[mx.float32],
    )[0]


def _bank_is_all_e2m5(bank: Any) -> bool:
    cached = bank.__dict__.get("_all_e2m5_cached")
    if cached is not None:
        return bool(cached)
    ok = False
    if getattr(bank, "all_fast", False) and bank.k % 128 == 0 and bank.m % 16 == 0 and bank.m > 0 and bank.k > 0:
        rnp = getattr(bank, "rate_ids_np", None)
        if rnp is not None:
            ok = bool((rnp == 13).all())
        else:
            ok = bool(mx.all(bank.rate_ids == 13).item())
    bank.__dict__["_all_e2m5_cached"] = ok
    return ok


def routed_expert_bank_diff(
    xh: mx.array,
    ids: mx.array,
    src: mx.array,
    dst: mx.array,
    *,
    bank: Any,
    n_tokens: int,
    use_src: bool,
    use_dst: bool,
    apply_ws: bool = False,
) -> mx.array:
    """Differentiable ``_ExpertBank.project`` w.r.t. ``xh`` (all weights frozen)."""
    in_dtype = xh.dtype

    @mx.custom_function
    def _fn(inp: mx.array) -> mx.array:
        return bank.project(
            inp.astype(mx.float16), ids, src, dst,
            n_tokens=n_tokens, use_src=use_src, use_dst=use_dst, apply_ws=apply_ws,
        )

    @_fn.vjp
    def _bwd(primals, cotangents, outputs):
        dy = cotangents[0] if isinstance(cotangents, (list, tuple)) else cotangents
        dy_s = mx.take(dy, dst, axis=0) if use_dst else dy
        if _bank_is_all_e2m5(bank) and int(ids.size) > 0:
            dx_r = routed_expert_dx_e2m5(
                dy_s, bank.arena, bank.offsets16, bank.wave_gamma, bank.ws, ids,
                m=bank.m, k=bank.k, n_experts=int(bank.rate_ids.shape[0]), apply_ws=apply_ws,
            )
        else:
            dx_r = routed_expert_dx(
                dy_s, bank.arena, bank.offsets16, bank.rate_ids, bank.wave_gamma, bank.ws, ids,
                m=bank.m, k=bank.k,
                v4_luts=bank.v4_luts, v1_tabs=bank.v1_tabs,
                use_ap_lut=getattr(bank, "use_ap_lut", False),
                fast_pool=getattr(bank, "fast_pool", None),
                fast_slots=getattr(bank, "fast_slots", None),
                apply_ws=apply_ws, n_tokens=n_tokens,
            )
        if use_src:
            dx = mx.zeros((n_tokens, bank.k), dtype=mx.float32).at[src].add(dx_r)
        else:
            dx = dx_r
        return (dx.astype(in_dtype),)

    return _fn(xh)


# ---------------------------------------------------------------------------
# 4. Fused MoE mid-stage & combine backward (recomputes SwiGLU in registers!)
# ---------------------------------------------------------------------------

_MOE_MID_BWD_SRC = r'''
    const uint tid = thread_index_in_threadgroup; // 128 threads
    const uint blk = threadgroup_position_in_grid.x; // 0..2 (1152 / 384)
    const uint r = threadgroup_position_in_grid.y;   // 0..R-1
    const uint e = uint(ids[r]);
    const uint base = blk * 384u;

    threadgroup float buf[768];

    // 1. Recompute g = H_384(g_rot) * sv_g * ws_g
    const device float* gp = g_rot + size_t(r) * 1152u + base;
    for (uint i = tid; i < 384u; i += 128u) buf[i] = gp[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fwht384_tg(buf, tid);
    const device uchar* svg = sv_g + size_t(e) * 144u;
    const float wsg = ws_g[e];
    float gv[3], sg_val[3];
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 3; ++k) {
        uint i = tid + k * 128u;
        sg_val[k] = sign_bit(svg, base + i) * wsg;
        gv[k] = buf[384u + i] * sg_val[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Recompute u = H_384(u_rot) * sv_u * ws_u
    const device float* up = u_rot + size_t(r) * 1152u + base;
    for (uint i = tid; i < 384u; i += 128u) buf[i] = up[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fwht384_tg(buf, tid);
    const device uchar* svu = sv_u + size_t(e) * 144u;
    const float wsu = ws_u[e];
    float uv[3], su_val[3];
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 3; ++k) {
        uint i = tid + k * 128u;
        su_val[k] = sign_bit(svu, base + i) * wsu;
        uv[k] = buf[384u + i] * su_val[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Transform da_rot -> da (H_384(da_rot) * su_d if trellis down, else da_rot)
    const bool is_fp4 = (down_rate[e] == 11u);
    const device IT* dap = da_rot + size_t(r) * 1152u + base;
    float dav[3];
    if (is_fp4) {
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 3; ++k) dav[k] = float(dap[tid + k * 128u]);
    } else {
        for (uint i = tid; i < 384u; i += 128u) buf[i] = float(dap[i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        fwht384_tg(buf, tid);
        const device uchar* sud = su_d + size_t(e) * 144u;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 3; ++k) {
            uint i = tid + k * 128u;
            dav[k] = buf[384u + i] * sign_bit(sud, base + i);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Analytical softcapped SwiGLU derivatives:
    //    a = (4 * tanh(g/4) * sigmoid(g)) * (25 * tanh(u/25))
    float du_pre[3];
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 3; ++k) {
        float g = gv[k], u = uv[k], da = dav[k];
        float th_g = metal::precise::tanh(g * 0.25f);
        float tg = 4.0f * th_g;
        float sig;
        if (g >= 0.0f) {
            sig = 1.0f / (1.0f + metal::precise::exp(-g));
        } else {
            float eg = metal::precise::exp(g);
            sig = eg / (1.0f + eg);
        }
        float th_u = metal::precise::tanh(u * 0.04f);
        float tu = 25.0f * th_u;
        float dg = da * tu * ((1.0f - th_g * th_g) * sig + tg * sig * (1.0f - sig));
        float du = da * (tg * sig) * (1.0f - th_u * th_u);
        uint i = tid + k * 128u;
        buf[i] = dg * sg_val[k];
        du_pre[k] = du * su_val[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fwht384_tg(buf, tid);
    device float* dgp = dg_rot + size_t(r) * 1152u + base;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 3; ++k) {
        uint i = tid + k * 128u;
        dgp[i] = buf[384u + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint k = 0; k < 3; ++k) {
        uint i = tid + k * 128u;
        buf[i] = du_pre[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fwht384_tg(buf, tid);
    device float* dup = du_rot + size_t(r) * 1152u + base;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 3; ++k) {
        uint i = tid + k * 128u;
        dup[i] = buf[384u + i];
    }
'''


@lru_cache(maxsize=1)
def _moe_mid_bwd_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_moe_mid_bwd_v1",
        input_names=[
            "g_rot", "u_rot", "da_rot", "ids",
            "sv_g", "ws_g", "sv_u", "ws_u", "su_d", "down_rate",
        ],
        output_names=["dg_rot", "du_rot"],
        header=_COMMON_HDR,
        source=_MOE_MID_BWD_SRC,
        compile_options=_SAFE,
    )


def fused_moe_mid_diff(
    g_rot: mx.array,
    u_rot: mx.array,
    ids: mx.array,
    sv_g_bits: mx.array,
    ws_g: mx.array,
    sv_u_bits: mx.array,
    ws_u: mx.array,
    su_d_bits: mx.array,
    down_rate_ids: mx.array,
    *,
    out_dtype: mx.Dtype = mx.float16,
) -> mx.array:
    """Differentiable ``fused_moe_mid`` w.r.t. ``(g_rot, u_rot)``."""

    @mx.custom_function
    def _fn(gr: mx.array, ur: mx.array) -> mx.array:
        return fused_moe_mid(
            gr, ur, ids, sv_g_bits, ws_g, sv_u_bits, ws_u, su_d_bits, down_rate_ids,
            out_dtype=out_dtype,
        )

    @_fn.vjp
    def _bwd(primals, cotangents, outputs):
        gr, ur = primals
        da = cotangents[0] if isinstance(cotangents, (list, tuple)) else cotangents
        r = int(gr.shape[0])
        if r == 0:
            z = mx.zeros_like(gr)
            return (z, z)
        dg, du = _moe_mid_bwd_kernel()(
            inputs=[
                gr.astype(mx.float32), ur.astype(mx.float32), da,
                ids.astype(mx.int32),
                sv_g_bits, ws_g.astype(mx.float32),
                sv_u_bits, ws_u.astype(mx.float32),
                su_d_bits, down_rate_ids,
            ],
            template=[("IT", da.dtype)],
            grid=(3 * 128, r, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(r, INTER), (r, INTER)],
            output_dtypes=[mx.float32, mx.float32],
        )
        return (dg.astype(gr.dtype), du.astype(ur.dtype))

    return _fn(g_rot, u_rot)


def fused_moe_combine_diff(
    y_rot: mx.array,
    e_orig: mx.array,
    weights: mx.array,
    sv_d: mx.array,
    down_rate_ids: mx.array,
    *,
    has_fp4: bool,
    top_k: int = 8,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    """Differentiable ``fused_moe_combine`` returning exact gradients w.r.t. ``(y_rot, weights)``."""

    @mx.custom_function
    def _fn(yr: mx.array, w: mx.array) -> mx.array:
        return fused_moe_combine(
            yr, e_orig, w, sv_d, down_rate_ids,
            has_fp4=has_fp4, top_k=top_k, out_dtype=out_dtype,
        )

    @_fn.vjp
    def _bwd(primals, cotangents, outputs):
        yr, w = primals
        dout = cotangents[0] if isinstance(cotangents, (list, tuple)) else cotangents
        n = int(dout.shape[0])
        if n == 0:
            return (mx.zeros_like(yr), mx.zeros_like(w))
        dout_f = dout.astype(mx.float32)
        ds_rot = fwht_block(dout_f, 768, pre_scale=sv_d, out_dtype=mx.float32)  # [N, 2304]
        yr3 = yr.astype(mx.float32).reshape(n, top_k, HIDDEN)
        w_f = w.astype(mx.float32).reshape(n, top_k, 1)
        if not has_fp4:
            dyr = (w_f * ds_rot[:, None, :]).reshape(n * top_k, HIDDEN)
            dw = mx.sum(yr3 * ds_rot[:, None, :], axis=-1)
        else:
            is_fp4 = (mx.take(down_rate_ids, e_orig.astype(mx.int32), axis=0) == 11).reshape(n, top_k, 1)
            eff_d = mx.where(is_fp4, dout_f[:, None, :], ds_rot[:, None, :])
            dyr = (w_f * eff_d).reshape(n * top_k, HIDDEN)
            dw = mx.sum(yr3 * eff_d, axis=-1)
        return (dyr.astype(yr.dtype), dw.reshape(w.shape).astype(w.dtype))

    return _fn(y_rot, weights)


# ---------------------------------------------------------------------------
# 5. Streaming chunked MajoranaHead CCE & sparse top-K KL distillation loss
# ---------------------------------------------------------------------------

_DEQUANT_HEAD_E2M5_SRC = r'''
    const uint idx = thread_position_in_grid.x;
    const uint total = C * 144u; // 2304 / 16 = 144 uint4s per row
    if (idx >= total) return;
    const uint tc = idx % 144u;
    const uint row = idx / 144u;
    const uint blk = tc >> 4; // 16 tiles = 256 cols -> group 0..8
    const half sc = half(eff_sc[size_t(row) * 9u + blk]);
    const uint4 pk = ((const device uint4*)w_u8)[idx];
    device half4* op = ((device half4*)out) + idx * 4u;
    op[0] = e2m5x4_h(pk.x) * sc;
    op[1] = e2m5x4_h(pk.y) * sc;
    op[2] = e2m5x4_h(pk.z) * sc;
    op[3] = e2m5x4_h(pk.w) * sc;
'''

_DEQUANT_HEAD_V1_SRC = r'''
    const uint idx = thread_position_in_grid.x;
    const uint total = NG * 144u * 64u; // 64 quads per 16x16 tile
    if (idx >= total) return;
    const uint s4 = idx & 63u;
    const uint tile_flat = idx >> 6;
    const uint tc = tile_flat % 144u;
    const uint g = tile_flat / 144u;
    const uint row_in_tile = s4 >> 2;
    const uint col4_in_tile = s4 & 3u;
    const uint row = g * 16u + row_in_tile;
    const uint col4 = tc * 4u + col4_in_tile;
    const half sc = half(eff_sc[size_t(row) * 9u + (tc >> 4)]);

    constexpr uint NWORDS = 16u * KBITS;
    const device ushort* tw = pk + size_t(tile_flat) * NWORDS;
    half4 v;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        uint bp = (s4 * 4u + j) * KBITS;
        uint wi = bp >> 4, sh = bp & 15u;
        uint w0 = tw[wi], w1 = (wi + 1u < NWORDS) ? tw[wi + 1u] : tw[0];
        ushort q = ushort(((w0 << 16) | w1) >> (16u - sh));
        uint li = (uint(ushort(q * ushort(A0))) >> 10) + (uint(ushort(q * ushort(A1))) >> 10);
        v[j] = tab_h[li] * sc;
    }
    ((device half4*)out)[size_t(row) * 576u + col4] = v;
'''


@lru_cache(maxsize=1)
def _dequant_head_e2m5_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_dequant_head_e2m5",
        input_names=["w_u8", "eff_sc"],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_DEQUANT_HEAD_E2M5_SRC,
        compile_options=_SAFE,
    )


@lru_cache(maxsize=1)
def _dequant_head_v1_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_dequant_head_v1",
        input_names=["pk", "tab_h", "eff_sc"],
        output_names=["out"],
        source=_DEQUANT_HEAD_V1_SRC,
        compile_options=_SAFE,
    )


def _head_band_chunks(head: Any, chunk_size: int):
    """Yield ``(band_idx, r0_global, r1_global, dequant_fn)`` across all 200,000 trellis rows."""
    c_align = max(16, (int(chunk_size) // 16) * 16)
    if head.expand_e2m5:
        bounds = [(0, 0, head.b2), (1, head.b2, head.b3), (2, head.b3, CHAT_START)]
        for bi, b0, b1 in bounds:
            for r0 in range(b0, b1, c_align):
                r1 = min(r0 + c_align, b1)
                c = r1 - r0

                def _dq(r0=r0, r1=r1, c=c):
                    return _dequant_head_e2m5_kernel()(
                        inputs=[head.weight_e2m5[r0:r1], head.eff_scales[r0:r1]],
                        template=[("C", c)],
                        grid=(((c * 144 + 255) // 256) * 256, 1, 1),
                        threadgroup=(256, 1, 1),
                        output_shapes=[(c, HIDDEN)],
                        output_dtypes=[mx.float16],
                    )[0]

                yield bi, r0, r1, _dq
    else:
        pks = [head.pk_k2, head.pk_k3, head.pk_k4]
        escs = [head.esc_k2, head.esc_k3, head.esc_k4]
        g_off = 0
        for bi, (pk, esc, kb) in enumerate(zip(pks, escs, head.kbits_list)):
            nrows = int(esc.shape[0])
            a0, a1 = S1_COEFFS[kb]
            tab = head._ne_tabs[kb - 1]
            for lr0 in range(0, nrows, c_align):
                lr1 = min(lr0 + c_align, nrows)
                ng = (lr1 - lr0) // 16

                def _dq(pk=pk, esc=esc, tab=tab, kb=kb, a0=a0, a1=a1, lr0=lr0, lr1=lr1, ng=ng):
                    g0, g1 = lr0 // 16, lr1 // 16
                    return _dequant_head_v1_kernel()(
                        inputs=[pk[g0:g1], tab, esc[lr0:lr1]],
                        template=[("NG", ng), ("KBITS", kb), ("A0", a0), ("A1", a1)],
                        grid=(((ng * 144 * 64 + 255) // 256) * 256, 1, 1),
                        threadgroup=(256, 1, 1),
                        output_shapes=[(ng * 16, HIDDEN)],
                        output_dtypes=[mx.float16],
                    )[0]

                yield bi, g_off + lr0, g_off + lr1, _dq
            g_off += nrows


def _ensure_head_inv_vids(head: Any) -> mx.array:
    """Return cached ``inv_vids[200000]`` mapping vocab_id -> packed band row index."""
    inv = head.__dict__.get("_inv_vids")
    if inv is None:
        vids_np = np.asarray(head.vids, dtype=np.int32)
        inv_np = np.empty(CHAT_START, dtype=np.int32)
        inv_np[vids_np] = np.arange(CHAT_START, dtype=np.int32)
        inv = mx.array(inv_np)
        mx.eval(inv)
        head.__dict__["_inv_vids"] = inv
    return inv


def majorana_head_loss(
    h: mx.array,
    head: Any,
    *,
    targets: mx.array | None = None,
    mask: mx.array | None = None,
    teacher_ids: mx.array | None = None,
    teacher_probs: mx.array | None = None,
    ce_weight: float = 1.0,
    kl_weight: float = 0.0,
    temperature: float = 1.0,
    softcap: float = 30.0,
    chunk_size: int = 8192,
) -> mx.array:
    """Streaming chunked cross-entropy and/or sparse top-K KL loss over ``MajoranaHead``.

    Computes exact log-sum-exp over all ``200,058`` active vocabulary rows in chunks
    of ``chunk_size`` (default 8,192 rows ≈ 36 MiB temporary weights) without ever
    materializing ``[N, 200058]`` logits or ``dlogits``.

    When ``kl_weight > 0``, minimizes ``sum_{j in topK} teacher_probs[j] * (log(teacher_probs[j]) - log_p_S(j))``
    where ``log_p_S(j) = z_S(j)/T - logsumexp_all_200058(z_S/T)`` (scaled by ``T^2``
    for standard distillation gradient magnitude).
    """
    if (ce_weight > 0.0 and targets is None) or (kl_weight > 0.0 and (teacher_ids is None or teacher_probs is None)):
        raise ValueError("targets required when ce_weight>0; teacher_ids/teacher_probs required when kl_weight>0")
    orig = h.shape
    rows = h.size // HIDDEN
    h2 = h.reshape(rows, HIDDEN)
    h_dtype = h.dtype
    inv_vids = _ensure_head_inv_vids(head)
    inv_temp = 1.0 / float(temperature)
    inv_cap = (1.0 / float(softcap)) if softcap and softcap > 0.0 else 0.0
    cap_f = float(softcap) if inv_cap > 0.0 else 0.0

    # Build per-row normalized weights [N]
    if mask is not None:
        m_f = mask.reshape(rows).astype(mx.float32)
    elif targets is not None:
        m_f = (targets.reshape(rows) >= 0).astype(mx.float32)
    else:
        m_f = mx.ones((rows,), dtype=mx.float32)
    denom = mx.maximum(mx.sum(m_f), mx.array(1.0, dtype=mx.float32))
    row_w = m_f / denom  # [N] f32

    # Map targets & teacher_ids into packed row coordinates [0..199999] (trellis) or [200000..200057] (chat)
    def _map_ids(v_ids: mx.array) -> mx.array:
        vi = v_ids.astype(mx.int32)
        in_trellis = (vi >= 0) & (vi < CHAT_START)
        safe = mx.where(in_trellis, vi, 0)
        mapped = mx.take(inv_vids, safe, axis=0)
        return mx.where(in_trellis, mapped, vi)

    tgt_pos = _map_ids(targets.reshape(rows)) if (targets is not None and ce_weight > 0.0) else None
    t_pos = _map_ids(teacher_ids.reshape(rows, -1)) if (teacher_ids is not None and kl_weight > 0.0) else None
    t_pr = teacher_probs.reshape(rows, -1).astype(mx.float32) if (teacher_probs is not None and kl_weight > 0.0) else None
    if t_pr is not None:
        t_ent = -mx.sum(t_pr * mx.log(mx.maximum(t_pr, 1e-12)), axis=-1)  # [N]
    else:
        t_ent = None

    @mx.custom_function
    def _loss_fn(x_in: mx.array) -> mx.array:
        x_f = x_in.astype(mx.float32)
        x_rot = fwht_block(x_f, 256, pre_scale=head.signs, out_dtype=mx.float32)
        xh_b = [(x_rot * head.col_gammas[bi]).astype(mx.float16) for bi in range(3)]

        # Chat 58 rows (vocab 200000..200057)
        raw_chat = x_f @ head.chat_bf16.T  # [N, 58]
        z_chat = cap_f * mx.tanh(raw_chat * inv_cap) if inv_cap > 0.0 else raw_chat

        lse_ce = mx.logsumexp(z_chat, axis=-1) if ce_weight > 0.0 else None
        lse_kl = mx.logsumexp(z_chat * inv_temp, axis=-1) if kl_weight > 0.0 else None

        row_idx = mx.arange(rows, dtype=mx.int32)
        tgt_z = mx.zeros((rows,), dtype=mx.float32)
        if tgt_pos is not None:
            in_ch = (tgt_pos >= CHAT_START) & (tgt_pos < VOCAB_ACTIVE)
            ch_i = mx.where(in_ch, tgt_pos - CHAT_START, 0)
            tgt_z = mx.where(in_ch, z_chat[row_idx, ch_i], tgt_z)

        kl_dot = mx.zeros((rows,), dtype=mx.float32)
        if t_pos is not None and t_pr is not None:
            in_ch = (t_pos >= CHAT_START) & (t_pos < VOCAB_ACTIVE)
            ch_i = mx.where(in_ch, t_pos - CHAT_START, 0)
            vals = mx.take_along_axis(z_chat, ch_i, axis=-1) * inv_temp
            kl_dot = kl_dot + mx.sum(mx.where(in_ch, t_pr * vals, 0.0), axis=-1)

        for bi, r0, r1, dq_fn in _head_band_chunks(head, chunk_size):
            wc = dq_fn()  # [C, 2304] f16
            raw_c = (xh_b[bi] @ wc.T).astype(mx.float32)
            z_c = cap_f * mx.tanh(raw_c * inv_cap) if inv_cap > 0.0 else raw_c
            if lse_ce is not None:
                lse_ce = mx.logaddexp(lse_ce, mx.logsumexp(z_c, axis=-1))
            if lse_kl is not None:
                lse_kl = mx.logaddexp(lse_kl, mx.logsumexp(z_c * inv_temp, axis=-1))
            if tgt_pos is not None:
                in_c = (tgt_pos >= r0) & (tgt_pos < r1)
                ci = mx.where(in_c, tgt_pos - r0, 0)
                tgt_z = mx.where(in_c, z_c[row_idx, ci], tgt_z)
            if t_pos is not None and t_pr is not None:
                in_c = (t_pos >= r0) & (t_pos < r1)
                ci = mx.where(in_c, t_pos - r0, 0)
                vals = mx.take_along_axis(z_c, ci, axis=-1) * inv_temp
                kl_dot = kl_dot + mx.sum(mx.where(in_c, t_pr * vals, 0.0), axis=-1)

        total = mx.zeros((rows,), dtype=mx.float32)
        if lse_ce is not None:
            total = total + float(ce_weight) * (lse_ce - tgt_z)
        if lse_kl is not None and t_ent is not None:
            # KL(p_T || p_S) = -H(p_T) + lse_kl - sum p_T * z_S/T
            total = total + float(kl_weight) * (float(temperature) ** 2) * (lse_kl - kl_dot - t_ent)
        lse_ce_out = lse_ce if lse_ce is not None else mx.zeros((1,), dtype=mx.float32)
        lse_kl_out = lse_kl if lse_kl is not None else mx.zeros((1,), dtype=mx.float32)
        return mx.sum(row_w * total), lse_ce_out, lse_kl_out

    @_loss_fn.vjp
    def _loss_bwd(primals, cotangents, outputs):
        x_in = primals[0] if isinstance(primals, (list, tuple)) else primals
        g_out = cotangents[0] if isinstance(cotangents, (list, tuple)) else cotangents
        g_row = row_w * g_out.astype(mx.float32)  # [N]
        lse_ce = outputs[1] if ce_weight > 0.0 else None
        lse_kl = outputs[2] if kl_weight > 0.0 else None

        x_f = x_in.astype(mx.float32)
        x_rot = fwht_block(x_f, 256, pre_scale=head.signs, out_dtype=mx.float32)
        xh_b = [(x_rot * head.col_gammas[bi]).astype(mx.float16) for bi in range(3)]

        raw_chat = x_f @ head.chat_bf16.T
        th_chat = mx.tanh(raw_chat * inv_cap) if inv_cap > 0.0 else None
        z_chat = cap_f * th_chat if th_chat is not None else raw_chat

        row_idx = mx.arange(rows, dtype=mx.int32)
        kl_scale = float(kl_weight) * float(temperature)  # T^2 * (1/T) = T

        def _chunk_grad(z_c: mx.array, th_c: mx.array | None, r0: int, r1: int) -> mx.array:
            dz = mx.zeros_like(z_c)
            if lse_ce is not None and tgt_pos is not None:
                p_ce = mx.exp(z_c - lse_ce[:, None])
                in_c = (tgt_pos >= r0) & (tgt_pos < r1)
                ci = mx.where(in_c, tgt_pos - r0, 0)
                oh = mx.where(in_c, 1.0, 0.0)
                p_ce = p_ce.at[row_idx, ci].add(-oh)
                dz = dz + (float(ce_weight) * g_row[:, None]) * p_ce
            if lse_kl is not None and t_pos is not None and t_pr is not None:
                p_kl = mx.exp(z_c * inv_temp - lse_kl[:, None])
                in_c = (t_pos >= r0) & (t_pos < r1)
                ci = mx.where(in_c, t_pos - r0, 0)
                w_sub = mx.where(in_c, t_pr, 0.0)
                r_rep = mx.broadcast_to(row_idx[:, None], ci.shape)
                p_kl = p_kl.at[r_rep.reshape(-1), ci.reshape(-1)].add(-w_sub.reshape(-1))
                dz = dz + (kl_scale * g_row[:, None]) * p_kl
            if th_c is not None:
                dz = dz * (1.0 - th_c * th_c)
            return dz

        # Chat gradient directly in unrotated hidden space
        dz_chat = _chunk_grad(z_chat, th_chat, CHAT_START, VOCAB_ACTIVE)
        dx = dz_chat @ head.chat_bf16  # [N, 2304] f32

        # Band gradients in rotated space
        dx_b = [mx.zeros((rows, HIDDEN), dtype=mx.float32) for _ in range(3)]
        for bi, r0, r1, dq_fn in _head_band_chunks(head, chunk_size):
            wc = dq_fn()
            raw_c = (xh_b[bi] @ wc.T).astype(mx.float32)
            th_c = mx.tanh(raw_c * inv_cap) if inv_cap > 0.0 else None
            z_c = cap_f * th_c if th_c is not None else raw_c
            dz_c = _chunk_grad(z_c, th_c, r0, r1)
            dx_b[bi] = dx_b[bi] + (dz_c.astype(mx.float16) @ wc).astype(mx.float32)

        dx_rot = (
            dx_b[0] * head.col_gammas[0]
            + dx_b[1] * head.col_gammas[1]
            + dx_b[2] * head.col_gammas[2]
        )
        dx = dx + fwht_block(dx_rot, 256, post_scale=head.signs, out_dtype=mx.float32)
        return (dx.astype(h_dtype),)

    return _loss_fn(h2)[0]


def majorana_distill_loss(
    h_student: mx.array,
    h_teacher: mx.array,
    head: Any,
    *,
    targets: mx.array | None = None,
    mask: mx.array | None = None,
    ce_weight: float = 0.0,
    kl_weight: float = 1.0,
    jsd_weight: float = 0.0,
    hidden_cos_weight: float = 0.0,
    hidden_mse_weight: float = 0.0,
    temperature: float = 1.0,
    softcap: float = 30.0,
    chunk_size: int = 8192,
) -> mx.array:
    """2-pass exact full-200,058-vocab streaming distillation loss from ``(h_student, h_teacher)``."""
    if ce_weight > 0.0 and targets is None:
        raise ValueError("targets required when ce_weight > 0")
    rows = h_student.size // HIDDEN
    hs2 = h_student.reshape(rows, HIDDEN)
    ht2 = mx.stop_gradient(h_teacher.reshape(rows, HIDDEN))
    h_dtype = h_student.dtype
    inv_temp = 1.0 / float(temperature)
    inv_cap = (1.0 / float(softcap)) if softcap and softcap > 0.0 else 0.0
    cap_f = float(softcap) if inv_cap > 0.0 else 0.0
    need_logits = (ce_weight > 0.0) or (kl_weight > 0.0) or (jsd_weight > 0.0)

    if mask is not None:
        m_f = mask.reshape(rows).astype(mx.float32)
    elif targets is not None:
        m_f = (targets.reshape(rows) >= 0).astype(mx.float32)
    else:
        m_f = mx.ones((rows,), dtype=mx.float32)
    denom = mx.maximum(mx.sum(m_f), mx.array(1.0, dtype=mx.float32))
    row_w = m_f / denom

    out_loss = mx.array(0.0, dtype=mx.float32)
    if hidden_cos_weight > 0.0 or hidden_mse_weight > 0.0:
        hs_f = hs2.astype(mx.float32)
        ht_f = ht2.astype(mx.float32)
        if hidden_cos_weight > 0.0:
            hs_n = hs_f * mx.rsqrt(mx.maximum(mx.sum(hs_f * hs_f, axis=-1, keepdims=True), 1e-12))
            ht_n = ht_f * mx.rsqrt(mx.maximum(mx.sum(ht_f * ht_f, axis=-1, keepdims=True), 1e-12))
            out_loss = out_loss + float(hidden_cos_weight) * mx.sum(row_w * (1.0 - mx.sum(hs_n * ht_n, axis=-1)))
        if hidden_mse_weight > 0.0:
            out_loss = out_loss + float(hidden_mse_weight) * mx.sum(row_w * mx.mean((hs_f - ht_f) ** 2, axis=-1))

    if not need_logits:
        return out_loss

    tgt_pos = None
    if ce_weight > 0.0 and targets is not None:
        inv_vids = _ensure_head_inv_vids(head)
        vi = targets.reshape(rows).astype(mx.int32)
        in_tr = (vi >= 0) & (vi < CHAT_START)
        safe = mx.where(in_tr, vi, 0)
        tgt_pos = mx.where(in_tr, mx.take(inv_vids, safe, axis=0), vi)

    want_kl = (kl_weight > 0.0) or (jsd_weight > 0.0)
    want_jsd = jsd_weight > 0.0

    @mx.custom_function
    def _distill_fn(xs_in: mx.array):
        xs_f = xs_in.astype(mx.float32)
        xt_f = ht2.astype(mx.float32)
        xs_rot = fwht_block(xs_f, 256, pre_scale=head.signs, out_dtype=mx.float32)
        xhs_b = [(xs_rot * head.col_gammas[bi]).astype(mx.float16) for bi in range(3)]
        if want_kl:
            xt_rot = fwht_block(xt_f, 256, pre_scale=head.signs, out_dtype=mx.float32)
            xht_b = [(xt_rot * head.col_gammas[bi]).astype(mx.float16) for bi in range(3)]
        else:
            xht_b = None

        raw_s_ch = xs_f @ head.chat_bf16.T
        z_s_ch = cap_f * mx.tanh(raw_s_ch * inv_cap) if inv_cap > 0.0 else raw_s_ch
        lse_ce = mx.logsumexp(z_s_ch, axis=-1) if ce_weight > 0.0 else None

        row_idx = mx.arange(rows, dtype=mx.int32)
        tgt_z = mx.zeros((rows,), dtype=mx.float32)
        if tgt_pos is not None:
            in_ch = (tgt_pos >= CHAT_START) & (tgt_pos < VOCAB_ACTIVE)
            ch_i = mx.where(in_ch, tgt_pos - CHAT_START, 0)
            tgt_z = mx.where(in_ch, z_s_ch[row_idx, ch_i], tgt_z)

        if want_kl:
            raw_t_ch = xt_f @ head.chat_bf16.T
            z_t_ch = cap_f * mx.tanh(raw_t_ch * inv_cap) if inv_cap > 0.0 else raw_t_ch
            us_ch = z_s_ch * inv_temp
            ut_ch = z_t_ch * inv_temp
            lse_s = mx.logsumexp(us_ch, axis=-1)
            m_t = mx.max(ut_ch, axis=-1)
            e_t = mx.exp(ut_ch - m_t[:, None])
            sum_et = mx.sum(e_t, axis=-1)
            sum_ed = mx.sum(e_t * (ut_ch - us_ch), axis=-1)
        else:
            z_t_ch = lse_s = m_t = sum_et = sum_ed = None

        for bi, r0, r1, dq_fn in _head_band_chunks(head, chunk_size):
            wc = dq_fn()
            if want_kl and xht_b is not None:
                raw_both = (mx.concatenate([xhs_b[bi], xht_b[bi]], axis=0) @ wc.T).astype(mx.float32)
                z_s = cap_f * mx.tanh(raw_both[:rows] * inv_cap) if inv_cap > 0.0 else raw_both[:rows]
                z_t = cap_f * mx.tanh(raw_both[rows:] * inv_cap) if inv_cap > 0.0 else raw_both[rows:]
                us = z_s * inv_temp
                ut = z_t * inv_temp
                lse_s = mx.logaddexp(lse_s, mx.logsumexp(us, axis=-1))
                mc = mx.max(ut, axis=-1)
                m_new = mx.maximum(m_t, mc)
                sc_old = mx.exp(m_t - m_new)
                ec = mx.exp(ut - m_new[:, None])
                sum_et = sum_et * sc_old + mx.sum(ec, axis=-1)
                sum_ed = sum_ed * sc_old + mx.sum(ec * (ut - us), axis=-1)
                m_t = m_new
            else:
                raw_s = (xhs_b[bi] @ wc.T).astype(mx.float32)
                z_s = cap_f * mx.tanh(raw_s * inv_cap) if inv_cap > 0.0 else raw_s
            if lse_ce is not None:
                lse_ce = mx.logaddexp(lse_ce, mx.logsumexp(z_s, axis=-1))
            if tgt_pos is not None:
                in_c = (tgt_pos >= r0) & (tgt_pos < r1)
                ci = mx.where(in_c, tgt_pos - r0, 0)
                tgt_z = mx.where(in_c, z_s[row_idx, ci], tgt_z)

        lse_t = (m_t + mx.log(mx.maximum(sum_et, 1e-30))) if want_kl else mx.zeros((1,), dtype=mx.float32)
        total = mx.zeros((rows,), dtype=mx.float32)
        if lse_ce is not None:
            total = total + float(ce_weight) * (lse_ce - tgt_z)
        if kl_weight > 0.0:
            kl_row = mx.maximum((sum_ed / mx.maximum(sum_et, 1e-30)) + lse_s - lse_t, 0.0)
            total = total + float(kl_weight) * (float(temperature) ** 2) * kl_row

        jsd_s_exp = mx.zeros((1,), dtype=mx.float32)
        if want_jsd and xht_b is not None and z_t_ch is not None:
            log2 = math.log(2.0)
            def _jsd_chunk(zc_s, zc_t):
                lps = zc_s * inv_temp - lse_s[:, None]
                lpt = zc_t * inv_temp - lse_t[:, None]
                lpm = mx.logaddexp(lps, lpt) - log2
                ps = mx.exp(lps)
                pt = mx.exp(lpt)
                ls = lps - lpm
                lt = lpt - lpm
                return 0.5 * mx.sum(pt * lt + ps * ls, axis=-1), mx.sum(ps * ls, axis=-1)

            jsd_row, jsd_s_exp = _jsd_chunk(z_s_ch, z_t_ch)
            for bi, r0, r1, dq_fn in _head_band_chunks(head, chunk_size):
                wc = dq_fn()
                raw_both = (mx.concatenate([xhs_b[bi], xht_b[bi]], axis=0) @ wc.T).astype(mx.float32)
                zs = cap_f * mx.tanh(raw_both[:rows] * inv_cap) if inv_cap > 0.0 else raw_both[:rows]
                zt = cap_f * mx.tanh(raw_both[rows:] * inv_cap) if inv_cap > 0.0 else raw_both[rows:]
                jr, jse = _jsd_chunk(zs, zt)
                jsd_row = jsd_row + jr
                jsd_s_exp = jsd_s_exp + jse
            total = total + float(jsd_weight) * (float(temperature) ** 2) * mx.maximum(jsd_row, 0.0)

        lse_ce_o = lse_ce if lse_ce is not None else mx.zeros((1,), dtype=mx.float32)
        lse_s_o = lse_s if lse_s is not None else mx.zeros((1,), dtype=mx.float32)
        return mx.sum(row_w * total), lse_ce_o, lse_s_o, lse_t, jsd_s_exp

    @_distill_fn.vjp
    def _distill_bwd(primals, cotangents, outputs):
        xs_in = primals[0] if isinstance(primals, (list, tuple)) else primals
        g_out = cotangents[0] if isinstance(cotangents, (list, tuple)) else cotangents
        g_row = row_w * g_out.astype(mx.float32)
        lse_ce = outputs[1] if ce_weight > 0.0 else None
        lse_s = outputs[2] if want_kl else None
        lse_t = outputs[3] if want_kl else None
        jsd_s_exp = outputs[4] if want_jsd else None

        xs_f = xs_in.astype(mx.float32)
        xt_f = ht2.astype(mx.float32)
        xs_rot = fwht_block(xs_f, 256, pre_scale=head.signs, out_dtype=mx.float32)
        xhs_b = [(xs_rot * head.col_gammas[bi]).astype(mx.float16) for bi in range(3)]
        if want_kl:
            xt_rot = fwht_block(xt_f, 256, pre_scale=head.signs, out_dtype=mx.float32)
            xht_b = [(xt_rot * head.col_gammas[bi]).astype(mx.float16) for bi in range(3)]
        else:
            xht_b = None

        row_idx = mx.arange(rows, dtype=mx.int32)
        kl_scale = float(kl_weight) * float(temperature)
        jsd_scale = 0.5 * float(jsd_weight) * float(temperature)
        log2 = math.log(2.0)

        def _grad_chunk(zs, th_s, zt, r0, r1):
            dz = mx.zeros_like(zs)
            if lse_ce is not None and tgt_pos is not None:
                p_ce = mx.exp(zs - lse_ce[:, None])
                in_c = (tgt_pos >= r0) & (tgt_pos < r1)
                ci = mx.where(in_c, tgt_pos - r0, 0)
                oh = mx.where(in_c, 1.0, 0.0)
                p_ce = p_ce.at[row_idx, ci].add(-oh)
                dz = dz + (float(ce_weight) * g_row[:, None]) * p_ce
            if want_kl and zt is not None:
                lps = zs * inv_temp - lse_s[:, None]
                lpt = zt * inv_temp - lse_t[:, None]
                ps = mx.exp(lps)
                if kl_weight > 0.0:
                    pt = mx.exp(lpt)
                    dz = dz + (kl_scale * g_row[:, None]) * (ps - pt)
                if want_jsd and jsd_s_exp is not None:
                    lpm = mx.logaddexp(lps, lpt) - log2
                    dz = dz + (jsd_scale * g_row[:, None]) * (ps * ((lps - lpm) - jsd_s_exp[:, None]))
            if th_s is not None:
                dz = dz * (1.0 - th_s * th_s)
            return dz

        raw_s_ch = xs_f @ head.chat_bf16.T
        th_s_ch = mx.tanh(raw_s_ch * inv_cap) if inv_cap > 0.0 else None
        zs_ch = cap_f * th_s_ch if th_s_ch is not None else raw_s_ch
        zt_ch = None
        if want_kl:
            raw_t_ch = xt_f @ head.chat_bf16.T
            zt_ch = cap_f * mx.tanh(raw_t_ch * inv_cap) if inv_cap > 0.0 else raw_t_ch
        dz_ch = _grad_chunk(zs_ch, th_s_ch, zt_ch, CHAT_START, VOCAB_ACTIVE)
        dx = dz_ch @ head.chat_bf16

        dx_b = [mx.zeros((rows, HIDDEN), dtype=mx.float32) for _ in range(3)]
        for bi, r0, r1, dq_fn in _head_band_chunks(head, chunk_size):
            wc = dq_fn()
            if want_kl and xht_b is not None:
                raw_both = (mx.concatenate([xhs_b[bi], xht_b[bi]], axis=0) @ wc.T).astype(mx.float32)
                raw_s = raw_both[:rows]
                raw_t = raw_both[rows:]
                th_s = mx.tanh(raw_s * inv_cap) if inv_cap > 0.0 else None
                zs = cap_f * th_s if th_s is not None else raw_s
                zt = cap_f * mx.tanh(raw_t * inv_cap) if inv_cap > 0.0 else raw_t
            else:
                raw_s = (xhs_b[bi] @ wc.T).astype(mx.float32)
                th_s = mx.tanh(raw_s * inv_cap) if inv_cap > 0.0 else None
                zs = cap_f * th_s if th_s is not None else raw_s
                zt = None
            dz_c = _grad_chunk(zs, th_s, zt, r0, r1)
            dx_b[bi] = dx_b[bi] + (dz_c.astype(mx.float16) @ wc).astype(mx.float32)

        dx_rot = (
            dx_b[0] * head.col_gammas[0]
            + dx_b[1] * head.col_gammas[1]
            + dx_b[2] * head.col_gammas[2]
        )
        dx = dx + fwht_block(dx_rot, 256, post_scale=head.signs, out_dtype=mx.float32)
        return (dx.astype(h_dtype),)

    return out_loss + _distill_fn(hs2)[0]


def eval_exact_metrics(
    h_student: mx.array,
    head: Any,
    *,
    targets: mx.array | None = None,
    h_teacher: mx.array | None = None,
    softcap: float = 30.0,
    chunk_size: int = 8192,
) -> dict[str, float]:
    """Stream exact full-200,058-vocab CE, exact KL(p_T || p_S), and exact top-1 agreement."""
    rows = h_student.size // HIDDEN
    xs_f = h_student.reshape(rows, HIDDEN).astype(mx.float32)
    xs_rot = fwht_block(xs_f, 256, pre_scale=head.signs, out_dtype=mx.float32)
    xhs_b = [(xs_rot * head.col_gammas[bi]).astype(mx.float16) for bi in range(3)]
    has_t = h_teacher is not None
    if has_t:
        xt_f = h_teacher.reshape(rows, HIDDEN).astype(mx.float32)
        xt_rot = fwht_block(xt_f, 256, pre_scale=head.signs, out_dtype=mx.float32)
        xht_b = [(xt_rot * head.col_gammas[bi]).astype(mx.float16) for bi in range(3)]
    else:
        xt_f = xht_b = None

    inv_cap = (1.0 / float(softcap)) if softcap and softcap > 0.0 else 0.0
    cap_f = float(softcap) if inv_cap > 0.0 else 0.0
    row_idx = mx.arange(rows, dtype=mx.int32)

    tgt_pos = None
    if targets is not None:
        inv_vids = _ensure_head_inv_vids(head)
        vi = targets.reshape(rows).astype(mx.int32)
        in_tr = (vi >= 0) & (vi < CHAT_START)
        safe = mx.where(in_tr, vi, 0)
        tgt_pos = mx.where(in_tr, mx.take(inv_vids, safe, axis=0), vi)
        valid_mask = (vi >= 0).astype(mx.float32)
    else:
        valid_mask = mx.ones((rows,), dtype=mx.float32)
    n_valid = float(mx.sum(valid_mask).item())

    raw_s_ch = xs_f @ head.chat_bf16.T
    zs_ch = cap_f * mx.tanh(raw_s_ch * inv_cap) if inv_cap > 0.0 else raw_s_ch
    lse_s = mx.logsumexp(zs_ch, axis=-1)
    best_sv = mx.max(zs_ch, axis=-1)
    best_si = CHAT_START + mx.argmax(zs_ch, axis=-1).astype(mx.int32)

    tgt_z = mx.zeros((rows,), dtype=mx.float32)
    if tgt_pos is not None:
        in_ch = (tgt_pos >= CHAT_START) & (tgt_pos < VOCAB_ACTIVE)
        ch_i = mx.where(in_ch, tgt_pos - CHAT_START, 0)
        tgt_z = mx.where(in_ch, zs_ch[row_idx, ch_i], tgt_z)

    if has_t and xt_f is not None:
        raw_t_ch = xt_f @ head.chat_bf16.T
        zt_ch = cap_f * mx.tanh(raw_t_ch * inv_cap) if inv_cap > 0.0 else raw_t_ch
        m_t = mx.max(zt_ch, axis=-1)
        e_t = mx.exp(zt_ch - m_t[:, None])
        sum_et = mx.sum(e_t, axis=-1)
        sum_ed = mx.sum(e_t * (zt_ch - zs_ch), axis=-1)
        best_tv = mx.max(zt_ch, axis=-1)
        best_ti = CHAT_START + mx.argmax(zt_ch, axis=-1).astype(mx.int32)
    else:
        m_t = sum_et = sum_ed = best_tv = best_ti = None

    for bi, r0, r1, dq_fn in _head_band_chunks(head, chunk_size):
        wc = dq_fn()
        if has_t and xht_b is not None:
            raw_both = (mx.concatenate([xhs_b[bi], xht_b[bi]], axis=0) @ wc.T).astype(mx.float32)
            zs = cap_f * mx.tanh(raw_both[:rows] * inv_cap) if inv_cap > 0.0 else raw_both[:rows]
            zt = cap_f * mx.tanh(raw_both[rows:] * inv_cap) if inv_cap > 0.0 else raw_both[rows:]
            mc = mx.max(zt, axis=-1)
            m_new = mx.maximum(m_t, mc)
            sc = mx.exp(m_t - m_new)
            ec = mx.exp(zt - m_new[:, None])
            sum_et = sum_et * sc + mx.sum(ec, axis=-1)
            sum_ed = sum_ed * sc + mx.sum(ec * (zt - zs), axis=-1)
            m_t = m_new
            ti = r0 + mx.argmax(zt, axis=-1).astype(mx.int32)
            bt = mc > best_tv
            best_tv = mx.where(bt, mc, best_tv)
            best_ti = mx.where(bt, ti, best_ti)
        else:
            raw_s = (xhs_b[bi] @ wc.T).astype(mx.float32)
            zs = cap_f * mx.tanh(raw_s * inv_cap) if inv_cap > 0.0 else raw_s
        lse_s = mx.logaddexp(lse_s, mx.logsumexp(zs, axis=-1))
        sv = mx.max(zs, axis=-1)
        si = r0 + mx.argmax(zs, axis=-1).astype(mx.int32)
        bs = sv > best_sv
        best_sv = mx.where(bs, sv, best_sv)
        best_si = mx.where(bs, si, best_si)
        if tgt_pos is not None:
            in_c = (tgt_pos >= r0) & (tgt_pos < r1)
            ci = mx.where(in_c, tgt_pos - r0, 0)
            tgt_z = mx.where(in_c, zs[row_idx, ci], tgt_z)

    out: dict[str, float] = {"tokens": n_valid}
    to_ev = []
    ce_sum_arr = kl_sum_arr = agree_sum_arr = cos_sum_arr = None
    if tgt_pos is not None:
        ce_sum_arr = mx.sum(valid_mask * (lse_s - tgt_z))
        to_ev.append(ce_sum_arr)
    if has_t and xt_f is not None:
        lse_t = m_t + mx.log(mx.maximum(sum_et, 1e-30))
        kl_row = mx.maximum((sum_ed / mx.maximum(sum_et, 1e-30)) + lse_s - lse_t, 0.0)
        kl_sum_arr = mx.sum(valid_mask * kl_row)
        agree_sum_arr = mx.sum(valid_mask * (best_si == best_ti).astype(mx.float32))
        xs_n = xs_f * mx.rsqrt(mx.maximum(mx.sum(xs_f * xs_f, axis=-1, keepdims=True), 1e-12))
        xt_n = xt_f * mx.rsqrt(mx.maximum(mx.sum(xt_f * xt_f, axis=-1, keepdims=True), 1e-12))
        cos_sum_arr = mx.sum(valid_mask * mx.sum(xs_n * xt_n, axis=-1))
        to_ev.extend([kl_sum_arr, agree_sum_arr, cos_sum_arr])
    mx.eval(*to_ev)
    if ce_sum_arr is not None:
        out["ce_sum"] = float(ce_sum_arr.item())
    if kl_sum_arr is not None:
        out["kl_sum"] = float(kl_sum_arr.item())
        out["agree_sum"] = float(agree_sum_arr.item())
        out["h_cos_sum"] = float(cos_sum_arr.item())
    return out


def extract_teacher_topk(
    h: mx.array,
    head: Any,
    *,
    k_top: int = 64,
    temperature: float = 1.0,
    softcap: float = 30.0,
    chunk_size: int = 8192,
) -> tuple[mx.array, mx.array]:
    """Stream ``MajoranaHead`` to extract normalized top-K teacher ``(ids[N, K], probs[N, K])``.

    Never materializes ``[N, 200058]`` logits, using only ~36 MiB scratch.
    """
    rows = h.size // HIDDEN
    x_f = h.reshape(rows, HIDDEN).astype(mx.float32)
    x_rot = fwht_block(x_f, 256, pre_scale=head.signs, out_dtype=mx.float32)
    xh_b = [(x_rot * head.col_gammas[bi]).astype(mx.float16) for bi in range(3)]
    inv_cap = (1.0 / float(softcap)) if softcap and softcap > 0.0 else 0.0
    cap_f = float(softcap) if inv_cap > 0.0 else 0.0
    inv_t = 1.0 / float(temperature)
    vids = head.vids

    raw_chat = x_f @ head.chat_bf16.T
    z_chat = cap_f * mx.tanh(raw_chat * inv_cap) if inv_cap > 0.0 else raw_chat
    k_init = min(k_top, 58)
    best_v = z_chat
    best_i = mx.broadcast_to(mx.arange(CHAT_START, VOCAB_ACTIVE, dtype=mx.int32)[None, :], (rows, 58))
    if 58 > k_init:
        ord_i = mx.argpartition(-best_v, kth=k_init - 1, axis=-1)[:, :k_init]
        best_v = mx.take_along_axis(best_v, ord_i, axis=-1)
        best_i = mx.take_along_axis(best_i, ord_i, axis=-1)

    for bi, r0, r1, dq_fn in _head_band_chunks(head, chunk_size):
        wc = dq_fn()
        raw_c = (xh_b[bi] @ wc.T).astype(mx.float32)
        z_c = cap_f * mx.tanh(raw_c * inv_cap) if inv_cap > 0.0 else raw_c
        kc = min(k_top, r1 - r0)
        loc_o = mx.argpartition(-z_c, kth=kc - 1, axis=-1)[:, :kc]
        cv = mx.take_along_axis(z_c, loc_o, axis=-1)
        ci = mx.take(vids, loc_o + r0, axis=0)
        cat_v = mx.concatenate([best_v, cv], axis=-1)
        cat_i = mx.concatenate([best_i, ci], axis=-1)
        km = min(k_top, int(cat_v.shape[-1]))
        ord_m = mx.argpartition(-cat_v, kth=km - 1, axis=-1)[:, :km]
        best_v = mx.take_along_axis(cat_v, ord_m, axis=-1)
        best_i = mx.take_along_axis(cat_i, ord_m, axis=-1)
        mx.eval(best_v, best_i)

    probs = mx.softmax(best_v * inv_t, axis=-1)
    mx.eval(best_i, probs)
    return best_i, probs


# ---------------------------------------------------------------------------
# 6. Differentiable module wrappers & 48-visit gradient-checkpointed forward
# ---------------------------------------------------------------------------

def _diff_attn_slot_call(self, x: mx.array) -> mx.array:
    orig = x.shape
    out_dtype = x.dtype
    rows = x.size // HIDDEN
    bundle = self._bundle
    xh = fwht_block_diff(x.reshape(rows, HIDDEN), 768, pre_scale=bundle.in_scales[self.pid], out_dtype=mx.float16)
    wg = bundle.wg_all[self.w0 : self.w1]
    if bundle.is_e2m5:
        y_rot = rot_dense_e2m5_diff(xh, bundle.w_all[self.r0 : self.r1], wg)
    else:
        t0 = (self.r0 // 16) * (HIDDEN // 16)
        t1 = (self.r1 // 16) * (HIDDEN // 16)
        y_rot = rot_dense_v1_4_diff(xh, bundle.w_all[t0:t1], bundle.t_tab_h, wg, self.m)
    hook = self.__dict__.get("_talc_hook")
    if hook is not None:
        y_rot = y_rot + hook(xh)
    y = fwht_block_diff(y_rot, self.m, post_scale=bundle.out_scales[self.r0 : self.r1], out_dtype=out_dtype)
    return y.reshape(*orig[:-1], self.m)


def _diff_attn_linear_call(self, x: mx.array) -> mx.array:
    orig = x.shape
    out_dtype = x.dtype
    rows = x.size // self.n
    xh = fwht_block_diff(x.reshape(rows, self.n), self.rot_in, pre_scale=self.in_scale, out_dtype=mx.float16)
    if self.is_e2m5:
        y_rot = rot_dense_e2m5_diff(xh, self.weight_e2m5, self.wave_gamma)
    else:
        y_rot = rot_dense_v1_4_diff(xh, self.trellis, self._t_tab, self.wave_gamma, self.m)
    hook = self.__dict__.get("_talc_hook")
    if hook is not None:
        y_rot = y_rot + hook(xh)
    y = fwht_block_diff(y_rot, self.rot_out, post_scale=self.out_scale, out_dtype=out_dtype)
    return y.reshape(*orig[:-1], self.m)


def _diff_route(logits: mx.array, bias: mx.array, top_k: int, route_scale: float):
    """Differentiable top-k sigmoid routing (matches Inkling2 ``_route`` exact weights)."""
    n = int(logits.shape[0])
    sig = mx.sigmoid(logits)
    biased = sig + bias
    # Hard index selection (stop-grad on indices; gradients flow through sigmoid weights!)
    top_idx = mx.stop_gradient(mx.argpartition(-biased, kth=top_k - 1, axis=-1)[:, :top_k]).astype(mx.int32)
    raw_w = mx.take_along_axis(sig, top_idx, axis=-1)
    weights = (raw_w / mx.maximum(mx.sum(raw_w, axis=-1, keepdims=True), 1e-20)) * float(route_scale)

    flat_e = top_idx.reshape(-1)
    order = mx.stop_gradient(mx.argsort(flat_e)).astype(mx.int32)
    ids = mx.stop_gradient(mx.take(flat_e, order, axis=0)).astype(mx.int32)
    src = mx.stop_gradient(order // top_k).astype(mx.int32)
    return ids, src, order, weights


def _diff_moe_call(self, x: mx.array, speculative_verify: bool = False) -> mx.array:
    b, t, h = x.shape
    n = b * t
    x2 = x.reshape(n, h)
    x_f = x2.astype(mx.float32)
    logits = x_f @ self.gate_weight.T  # [N, 128] differentiable w.r.t. x & gate_weight
    rb_hook = self.__dict__.get("_talc_router_hook")
    if rb_hook is not None:
        logits = logits + rb_hook(x_f)
    ids, src, order, weights = _diff_route(logits, self.e_score_correction_bias, self.top_k, self.route_scale)

    # Shared rotated input (ONCE per token — zero extra FWHT for rotated-domain MoE adapters!)
    x_rot = fwht_block_diff(x2, 768, pre_scale=self.su_gu, out_dtype=mx.float16)

    g_rot = routed_expert_bank_diff(
        x_rot, ids, src, order, bank=self._gate, n_tokens=n, use_src=True, use_dst=False,
    )
    u_rot = routed_expert_bank_diff(
        x_rot, ids, src, order, bank=self._up, n_tokens=n, use_src=True, use_dst=False,
    )
    gu_hook = self.__dict__.get("_talc_gu_hook")
    if gu_hook is not None:
        dg, du = gu_hook(x_rot, ids, src)
        g_rot = g_rot + dg
        u_rot = u_rot + du

    a_rot = fused_moe_mid_diff(
        g_rot, u_rot, ids,
        self.sv_g_bits, self._gate.ws,
        self.sv_u_bits, self._up.ws,
        self.su_d_bits, self._down.rate_ids,
        out_dtype=mx.float16,
    )
    y_rot = routed_expert_bank_diff(
        a_rot, ids, src, order, bank=self._down, n_tokens=n, use_src=False, use_dst=True, apply_ws=True,
    )
    if self._down.has_fp4:
        e_orig = mx.stop_gradient(mx.put_along_axis(mx.zeros_like(ids), order, ids, axis=0))
    else:
        e_orig = ids
    out = fused_moe_combine_diff(
        y_rot, e_orig, weights, self.sv_d, self._down.rate_ids,
        has_fp4=self._down.has_fp4, top_k=self.top_k, out_dtype=x.dtype,
    )
    out_hook = self.__dict__.get("_talc_out_hook")
    if out_hook is not None:
        # Optional shared rotated-domain residual adapter reusing x_rot (zero extra FWHT!)
        out = out + out_hook(x_rot, x2).astype(x.dtype)
    return out.reshape(b, t, h)


def _diff_embed_call(self, inputs: mx.array) -> mx.array:
    # Base embedding is frozen packed trellis; stop-gradient cleanly prevents
    # MLX from attempting to differentiate through embed_lookup metal_kernel.
    from .majorana_kernels import embed_lookup
    return mx.stop_gradient(
        embed_lookup(inputs, self.row_format, self.row_word_off, self.pk_words, self.signs, self.scales, self._ne_tabs)
    )


def _diff_banded_additive_mask(
    rel, proj, q_offset, S, sliding, rel_extent, left_padding=None, shape_ref=None
):
    """Exact pure-MLX differentiable counterpart to Inkling2's ``banded_additive_mask``."""
    b, lq, h, _ = rel.shape
    dtype = rel.dtype
    q_offset = int(q_offset)
    S = int(S)
    sliding = int(sliding)
    rel_extent = int(rel_extent)
    max_d = min(rel_extent, max(1, q_offset + lq))
    rl = (rel.astype(mx.float32) @ proj[:, :max_d].astype(mx.float32)).transpose(0, 2, 1, 3)
    qp = mx.arange(lq, dtype=mx.int32) + q_offset
    kp = mx.arange(S, dtype=mx.int32)
    dist = qp[:, None] - kp[None, :]
    gidx = mx.broadcast_to(mx.clip(dist, 0, max_d - 1)[None, None], (b, h, lq, S))
    pb = mx.take_along_axis(rl, gidx, axis=-1)
    pb = mx.where((dist >= rel_extent)[None, None], mx.array(0.0, dtype=mx.float32), pb)
    masked = dist < 0
    if sliding > 0:
        masked = masked | (dist >= sliding)
    neg_inf = mx.array(-1e9, dtype=mx.float32)
    mask = mx.where(masked[None, None], neg_inf, pb)
    if left_padding is not None:
        valid = mx.arange(S, dtype=mx.int32)[None, :] >= left_padding[:, None]
        mask = mx.where(valid[:, None, None, :], mask, neg_inf)
    return mask.astype(dtype)


@contextmanager
def majorana_diff_mode(language_model):
    """Context manager enabling exact custom-VJP forward/backward on a Majorana ``language_model``.

    Note: temporarily replaces module classes on ``embed_tokens``, attention slots,
    ``o_proj``, and ``mlp`` with VJP-enabled subclasses, and sets ``training=True``
    (disabling inference-only ``_QKVGRBundle`` 3-launch caching). Restores exact
    original classes and eval mode on exit.
    """
    saved: list[tuple[Any, type]] = []
    was_training = language_model.training

    def _swap(mod, call_fn, suffix):
        orig = mod.__class__
        saved.append((mod, orig))
        mod.__class__ = type(f"{orig.__name__}_{suffix}", (orig,), {"__call__": call_fn})

    tm = language_model.model
    if hasattr(tm.embed_tokens, "pk_words"):
        _swap(tm.embed_tokens, _diff_embed_call, "Diff")
    for layer in tm.layers:
        sa = layer.self_attn
        for attr in ("q_proj", "gate_proj", "k_proj", "v_proj", "r_proj"):
            sub = getattr(sa, attr, None)
            if sub is not None and "_bundle" in sub.__dict__:
                _swap(sub, _diff_attn_slot_call, "Diff")
        op = getattr(sa, "o_proj", None)
        if op is not None and hasattr(op, "wave_gamma"):
            _swap(op, _diff_attn_linear_call, "Diff")
        mlp = layer.mlp
        if hasattr(mlp, "su_gu") and "_gate" in mlp.__dict__:
            _swap(mlp, _diff_moe_call, "Diff")

    # Temporarily route mlx_vlm's inference-only CustomKernels (short_convolution,
    # prepare_attention_heads, banded_additive_mask) to exact pure-MLX differentiable paths.
    saved_ik = None
    saved_lang = None
    try:
        import mlx_vlm.models.inkling2.kernels as _ik
        saved_ik = (_ik, _ik.short_convolution, _ik.prepare_attention_heads)
        _none = lambda *a, **kw: None
        _ik.short_convolution = _none
        _ik.prepare_attention_heads = _none
    except Exception:
        saved_ik = None
    try:
        import mlx_vlm.models.inkling2.language as _il
        saved_lang = (_il, _il.banded_additive_mask)
        _il.banded_additive_mask = _diff_banded_additive_mask
    except Exception:
        saved_lang = None

    language_model.train()
    try:
        yield language_model
    finally:
        if saved_lang is not None:
            _il, _orig_bam = saved_lang
            _il.banded_additive_mask = _orig_bam
        if saved_ik is not None:
            _ik, _orig_sc, _orig_pah = saved_ik
            _ik.short_convolution = _orig_sc
            _ik.prepare_attention_heads = _orig_pah
        for mod, orig in reversed(saved):
            mod.__class__ = orig
        if not was_training:
            language_model.eval()


def module_checkpoint(module: nn.Module, fn):
    """Wrap ``fn(*args)`` in ``mx.checkpoint`` while preserving exact gradients to ``module``."""
    def _wrapped(*args):
        state = module.trainable_parameters()
        flat = tree_flatten(state)
        keys = [k for k, _ in flat]
        vals = [v for _, v in flat]
        n_p = len(vals)

        def _inner(*all_args):
            p_vals = all_args[:n_p]
            x_args = all_args[n_p:]
            saved = module.trainable_parameters()
            module.update(tree_unflatten(list(zip(keys, p_vals))))
            try:
                return fn(*x_args)
            finally:
                module.update(saved)

        return mx.checkpoint(_inner)(*vals, *args)

    return _wrapped


def majorana_hidden_forward(
    language_model,
    inputs: mx.array,
    *,
    num_passes: int | None = None,
    checkpoint: bool = True,
    talc: Any = None,
    return_pass_states: bool = False,
    capture_visit_ids: tuple[int, ...] | list[int] | None = None,
) -> mx.array | tuple[mx.array, list[mx.array]]:
    """Differentiable, optionally gradient-checkpointed looped ``TextModel`` forward.

    Returns normalized final hidden states ``[B, T, 2304]`` ready for
    ``majorana_head_loss``. Supports variable core loop counts ``num_passes``
    (``1, 2, 3, 4, ...``) and optional ``talc`` adapter controller (see
    ``metallic.talc``).
    """
    tm = language_model.model
    loop = tm.loop
    k_passes = loop.num_passes if (num_passes is None and loop is not None) else int(num_passes or 1)
    if loop is not None:
        layer_indices = (
            list(range(0, loop.core_start))
            + list(range(loop.core_start, loop.core_end)) * k_passes
            + list(range(loop.core_end, len(tm.layers)))
        )
    else:
        layer_indices = list(tm.layer_indices)

    x = tm.embed(inputs)
    blocks: list[mx.array] = []
    bank: mx.array | None = None
    prelude: mx.array | None = None
    prelude_blocks: list[mx.array] = []
    rec_mem: mx.array | None = talc.init_memory(x) if (talc is not None and hasattr(talc, "init_memory")) else None
    pass_states: list[mx.array] = []
    captures: dict[int, mx.array] = {}
    req_visits = set(int(v) for v in (capture_visit_ids or ()))
    core_span = (loop.core_end - loop.core_start) if loop is not None else 0
    freeze_prelude = bool(
        loop is not None
        and talc is not None
        and hasattr(talc, "config")
        and len(talc.config.adapted_layers) > 0
        and min(talc.config.adapted_layers) >= loop.core_start
    )
    wants_prev_pass = bool(talc is not None and getattr(getattr(talc, "config", None), "pass_feedback", False))
    prev_pass_state: mx.array | None = None

    for visit, index in enumerate(layer_indices):
        if loop is not None and index < loop.core_start:
            pass_id = -1
        elif loop is not None and index < loop.core_end:
            pass_id = (visit - loop.core_start) // core_span
        else:
            pass_id = k_passes

        if loop is not None and index == loop.core_start:
            if visit == index:
                if freeze_prelude:
                    x = mx.stop_gradient(x)
                    blocks = [mx.stop_gradient(b) for b in blocks]
                prelude, prelude_blocks = x, blocks.copy()
                prev_pass_state = None
            else:
                states = mx.stack([*blocks[len(prelude_blocks) + 1 :], x], axis=-2)
                bank = mx.fast.rms_norm(states.astype(mx.float32), None, 1e-6)
                if wants_prev_pass:
                    prev_pass_state = bank[..., -1, :]
                if return_pass_states:
                    pass_states.append(x)
                if talc is not None and hasattr(talc, "update_memory"):
                    rec_mem, x_in = talc.update_memory(rec_mem, prelude, x, pass_id=pass_id)
                else:
                    x_in = prelude
                x, blocks = x_in, prelude_blocks.copy()

        messages = None
        if bank is not None and loop is not None and index < loop.core_end:
            query = tm.message_queries[index - loop.core_start]
            if talc is not None and hasattr(talc, "refine_messages"):
                messages = talc.refine_messages(query, bank, x, rec_mem, layer_idx=index, pass_id=pass_id)
            else:
                scores = (query @ bank.swapaxes(-1, -2)) * (x.shape[-1] ** -0.5)
                messages = mx.softmax(scores, axis=-1) @ bank

        if visit in req_visits:
            captures[visit] = x
        layer = tm.layers[index]
        blocks_in = blocks.copy()
        in_frozen_prelude = freeze_prelude and (loop is not None and index < loop.core_start)
        pp_arg = prev_pass_state if (wants_prev_pass and prev_pass_state is not None and loop is not None and loop.core_start <= index < loop.core_end) else None

        def _run_layer(x_arg, msg_arg, mem_arg, prev_arg, *blk_args, _layer=layer, _talc=talc, _li=index, _pi=pass_id):
            bl_list = list(blk_args)
            if _talc is not None:
                b_kw = {}
                if prev_arg is not None:
                    b_kw["prev_pass"] = prev_arg
                if getattr(getattr(_talc, "config", None), "budget_cond", False):
                    b_kw["budget_k"] = k_passes
                _talc.bind_visit(_layer, layer_idx=_li, pass_id=_pi, state_hint=x_arg, memory=mem_arg, **b_kw)
            try:
                out = _layer(x_arg, bl_list, None, msg_arg, speculative_verify=False)
            finally:
                if _talc is not None:
                    _talc.unbind_visit(_layer)
            return out

        if checkpoint and not in_frozen_prelude:
            def _wrap(fn):
                return module_checkpoint(talc, fn) if (talc is not None and isinstance(talc, nn.Module)) else mx.checkpoint(fn)

            dyn_args = []
            has_msg = messages is not None
            has_mem = rec_mem is not None
            has_pp = pp_arg is not None
            if has_msg:
                dyn_args.append(messages)
            if has_mem:
                dyn_args.append(rec_mem)
            if has_pp:
                dyn_args.append(pp_arg)
            n_dyn = len(dyn_args)

            def _ckpt_call(xa, *rest, _f=_run_layer, _hm=has_msg, _hr=has_mem, _hp=has_pp, _nd=n_dyn):
                k_i = 0
                ma = rest[k_i] if _hm else None
                if _hm:
                    k_i += 1
                rm = rest[k_i] if _hr else None
                if _hr:
                    k_i += 1
                pa = rest[k_i] if _hp else None
                return _f(xa, ma, rm, pa, *rest[_nd:])

            x_new = _wrap(_ckpt_call)(x, *dyn_args, *blocks_in)
        else:
            x_new = _run_layer(x, messages, rec_mem, pp_arg, *blocks_in)

        # Mirror DecoderLayer's exact block-list mutation (inkling2/language.py:686-687)
        if layer.is_block_boundary:
            blocks.append(x)
        x = x_new

    if return_pass_states and loop is not None:
        pass_states.append(x)

    h = tm.final_input(blocks, x)[..., 0, :]
    normalized = tm.norm(h).astype(x.dtype)
    visits_total = len(layer_indices)
    if visits_total in req_visits:
        captures[visits_total] = normalized
    if capture_visit_ids is not None:
        cap_list = [captures[int(v)] for v in capture_visit_ids]
        if return_pass_states:
            return normalized, pass_states, cap_list
        return normalized, cap_list
    if return_pass_states:
        return normalized, pass_states
    return normalized
