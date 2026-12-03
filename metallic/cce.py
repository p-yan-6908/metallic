"""Fused linear projection + cross-entropy (Cut Cross-Entropy) for Metal/MLX.

Avoids materializing [T, V] logits and [T, V] dlogits buffers by tiling H @ W^T
in threadgroup memory with streaming online log-sum-exp in the forward pass and
atomic-free recomputation in the first-order VJP.

When W is frozen (e.g. LoRA), MLX's lazy graph skips the dW kernel completely.
Masked rows (targets outside [0, V)) produce zero loss and zero gradient, and
all-masked row tiles exit before matrix multiplication.
"""
from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Callable, Optional

import mlx.core as mx
import mlx.nn as nn

from .loss import reference as _ce_reference

_Q_SUPPORTED_BITS = frozenset({2, 4, 8})
_Q_SUPPORTED_GROUP_SIZES = frozenset({32, 64, 128})

_HDR = r'''
template <bool SOFT> inline float cap_value(float x, float c) {
    if constexpr (SOFT) return metal::precise::tanh(x / c) * c;
    else return x;
}
template <typename P> inline uint4 load_u4(const device P* p) { return *reinterpret_cast<const device uint4*>(p); }
template <typename P> inline uint4 load_u4(const constant P* p) { return *reinterpret_cast<const constant uint4*>(p); }
template <typename P> inline uint2 load_u2(const device P* p) { return *reinterpret_cast<const device uint2*>(p); }
template <typename P> inline uint2 load_u2(const constant P* p) { return *reinterpret_cast<const constant uint2*>(p); }
'''

# 16-bit (BF16 / FP16) forward blocks: BM=64, BN=64, BK=16, 4 SIMD groups (2x2), 4 N-tiles/TG.
# Register-direct online LSE eliminates sh.Cs and 31/32 barriers; As[64][16]+Bs[64][16] = 4.0 KiB.
def _dense_fwd_16_source(dtype_str: str) -> str:
    return f'''
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint M = h_shape[0], V = w_shape[0], D = h_shape[1];
    const uint m0 = threadgroup_position_in_grid.y * 64u;
    const uint v_chunk = threadgroup_position_in_grid.x;
    const uint nchunks = (V + 255u) / 256u;

    threadgroup uint any_valid;
    if (tid == 0) any_valid = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u && m0 + tid < M && uint(ids[m0 + tid]) < V) any_valid = 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!any_valid) {{
        if (tid < 64u && m0 + tid < M) {{
            size_t off = (size_t(m0 + tid) * nchunks + v_chunk) * 2u;
            pairs[off] = -INFINITY;
            pairs[off + 1u] = 0.0f;
        }}
        return;
    }}

    const uint sg_m_idx = sg >> 1;
    const uint sg_n_idx = sg & 1u;
    const uint sg_m = sg_m_idx * 32u;
    const uint sg_n = sg_n_idx * 32u;
    const uint mat_row = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    const uint col = ((lane & 1u) << 1) | ((lane & 8u) >> 1);

    union Shared {{
        struct {{
            {dtype_str} As[64][16];
            {dtype_str} Bs[64][16];
        }} mm;
        struct {{
            float m[2][64];
            float z[2][64];
        }} red;
    }};
    threadgroup Shared sh;

    float row_m[4] = {{-INFINITY, -INFINITY, -INFINITY, -INFINITY}};
    float row_z[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};

    const bool full_m = (m0 + 64u <= M);
    const bool aligned_d = ((D & 7u) == 0u);
    const bool aligned_d16 = ((D & 15u) == 0u);
    const uint lr = tid >> 1, lc = (tid & 1u) * 8u;
    auto hp_base = h + size_t(m0 + lr) * D + lc;
    threadgroup uint4* adst = reinterpret_cast<threadgroup uint4*>(&sh.mm.As[lr][lc]);
    threadgroup uint4* bdst = reinterpret_cast<threadgroup uint4*>(&sh.mm.Bs[lr][lc]);

    for (uint nl = 0; nl < 4u; ++nl) {{
        const uint n0 = (v_chunk * 4u + nl) * 64u;
        if (n0 >= V) break;
        const bool full_n = (n0 + 64u <= V);

        simdgroup_matrix<float, 8, 8> acc[4][4];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j)
                acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

        if (full_m && full_n && aligned_d16) {{
            auto wp_base = w + size_t(n0 + lr) * D + lc;
            for (uint d0 = 0; d0 < D; d0 += 16u) {{
                *adst = load_u4(hp_base + d0);
                *bdst = load_u4(wp_base + d0);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 16u; kk += 8u) {{
                    simdgroup_matrix<{dtype_str}, 8, 8> ma[4], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        simdgroup_load(ma[i], &sh.mm.As[sg_m + i * 8u][kk], 16u);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.mm.Bs[sg_n + j * 8u][kk], 16u, 0, true);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }} else {{
            for (uint d0 = 0; d0 < D; d0 += 16u) {{
                if (full_m && aligned_d && d0 + 16u <= D) {{
                    *adst = load_u4(hp_base + d0);
                }} else {{
                    for (uint e = tid; e < 1024u; e += 128u) {{
                        uint r = e >> 4, c = e & 15u;
                        sh.mm.As[r][c] = (m0 + r < M && d0 + c < D) ? {dtype_str}(h[size_t(m0 + r) * D + d0 + c]) : {dtype_str}(0);
                    }}
                }}
                if (full_n && aligned_d && d0 + 16u <= D) {{
                    *bdst = load_u4(w + size_t(n0 + lr) * D + d0 + lc);
                }} else {{
                    for (uint e = tid; e < 1024u; e += 128u) {{
                        uint r = e >> 4, c = e & 15u;
                        sh.mm.Bs[r][c] = (n0 + r < V && d0 + c < D) ? {dtype_str}(w[size_t(n0 + r) * D + d0 + c]) : {dtype_str}(0);
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 16u; kk += 8u) {{
                    simdgroup_matrix<{dtype_str}, 8, 8> ma[4], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        simdgroup_load(ma[i], &sh.mm.As[sg_m + i * 8u][kk], 16u);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.mm.Bs[sg_n + j * 8u][kk], 16u, 0, true);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}
        }}

        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {{
            float vals[8];
            float lm = -INFINITY;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {{
                const uint c0 = n0 + sg_n + j * 8u + col;
                float v0 = (full_n || c0 < V) ? cap_value<SOFT>(acc[i][j].thread_elements()[0], cap) : -INFINITY;
                float v1 = (full_n || c0 + 1u < V) ? cap_value<SOFT>(acc[i][j].thread_elements()[1], cap) : -INFINITY;
                vals[2 * j] = v0;
                vals[2 * j + 1] = v1;
                lm = max(lm, max(v0, v1));
            }}
            lm = max(lm, simd_shuffle_xor(lm, 1));
            lm = max(lm, simd_shuffle_xor(lm, 8));
            if (lm > -INFINITY) {{
                float new_m = max(row_m[i], lm);
                float lz = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0; k < 8; ++k) {{
                    float v = vals[k];
                    lz += (v > -INFINITY) ? metal::precise::exp(v - new_m) : 0.0f;
                }}
                lz += simd_shuffle_xor(lz, 1);
                lz += simd_shuffle_xor(lz, 8);
                row_z[i] = (row_m[i] == -INFINITY ? 0.0f : row_z[i] * metal::precise::exp(row_m[i] - new_m)) + lz;
                row_m[i] = new_m;
            }}
        }}
    }}

    if (col == 0u) {{
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {{
            uint r_tile = sg_m + i * 8u + mat_row;
            sh.red.m[sg_n_idx][r_tile] = row_m[i];
            sh.red.z[sg_n_idx][r_tile] = row_z[i];
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u && m0 + tid < M) {{
        float m0_v = sh.red.m[0][tid], z0_v = sh.red.z[0][tid];
        float m1_v = sh.red.m[1][tid], z1_v = sh.red.z[1][tid];
        float nm = max(m0_v, m1_v);
        float nz = 0.0f;
        if (nm > -INFINITY) {{
            if (m0_v > -INFINITY) nz += z0_v * metal::precise::exp(m0_v - nm);
            if (m1_v > -INFINITY) nz += z1_v * metal::precise::exp(m1_v - nm);
        }}
        size_t off = (size_t(m0 + tid) * nchunks + v_chunk) * 2u;
        pairs[off] = nm;
        pairs[off + 1u] = nz;
    }}
'''


_FWD_BLOCKS_BF16 = _dense_fwd_16_source('bfloat')
_FWD_BLOCKS_F16 = _dense_fwd_16_source('half')

# Generic FP32-MMA forward blocks for FP16/FP32 inputs: BM=32, BN=64, BK=16, 4 SIMD groups (2x2).
# Shared memory: As[32][20] + Bs[64][20] = 7.7 KiB (float), unioned with Cs[16][64] = 4.1 KiB.
_FWD_BLOCKS_F32 = r'''
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint M = h_shape[0], V = w_shape[0], D = h_shape[1];
    const uint m0 = threadgroup_position_in_grid.y * 32;
    const uint v_chunk = threadgroup_position_in_grid.x;
    const uint nchunks = (V + 255) / 256;

    threadgroup uint any_valid;
    threadgroup float tg_m[32];
    threadgroup float tg_z[32];
    if (tid == 0) any_valid = 0;
    if (tid < 32) {
        tg_m[tid] = -INFINITY;
        tg_z[tid] = 0.0f;
        if (m0 + tid < M && uint(ids[m0 + tid]) < V) any_valid = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!any_valid) {
        if (tid < 32 && m0 + tid < M) {
            size_t off = (size_t(m0 + tid) * nchunks + v_chunk) * 2;
            pairs[off] = -INFINITY;
            pairs[off + 1] = 0.0f;
        }
        return;
    }

    const uint sg_m_idx = sg >> 1;
    const uint sg_n_idx = sg & 1;
    const uint sg_m = sg_m_idx * 16;
    const uint sg_n = sg_n_idx * 32;

    union Shared {
        struct {
            float As[32][20];
            float Bs[64][20];
        } mm;
        float Cs[16][64];
    };
    threadgroup Shared sh;

    for (uint nl = 0; nl < 4; ++nl) {
        const uint n0 = (v_chunk * 4 + nl) * 64;
        if (n0 >= V) break;

        simdgroup_matrix<float, 8, 8> acc[2][4];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j)
                acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint d0 = 0; d0 < D; d0 += 16) {
            for (uint e = tid; e < 512; e += 128) {
                uint r = e >> 4, c = e & 15;
                sh.mm.As[r][c] = (m0 + r < M && d0 + c < D) ? float(h[size_t(m0 + r) * D + d0 + c]) : 0.0f;
            }
            for (uint e = tid; e < 1024; e += 128) {
                uint r = e >> 4, c = e & 15;
                sh.mm.Bs[r][c] = (n0 + r < V && d0 + c < D) ? float(w[size_t(n0 + r) * D + d0 + c]) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 16; kk += 8) {
                simdgroup_matrix<float, 8, 8> ma[2], mb[4];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2; ++i)
                    simdgroup_load(ma[i], &sh.mm.As[sg_m + i * 8][kk], 20);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_load(mb[j], &sh.mm.Bs[sg_n + j * 8][kk], 20, 0, true);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0; i < 2; ++i) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j)
                simdgroup_store(acc[i][j], &sh.Cs[sg_m_idx * 8][sg_n + j * 8], 64);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint r_start = sg_n_idx * 4;
            #pragma clang loop unroll(full)
            for (uint rr = 0; rr < 4; ++rr) {
                const uint r_local = r_start + rr;
                const uint r_tile = sg_m + i * 8 + r_local;
                if (m0 + r_tile < M) {
                    float v0 = (n0 + lane < V) ? cap_value<SOFT>(sh.Cs[sg_m_idx * 8 + r_local][lane], cap) : -INFINITY;
                    float v1 = (n0 + lane + 32 < V) ? cap_value<SOFT>(sh.Cs[sg_m_idx * 8 + r_local][lane + 32], cap) : -INFINITY;
                    float lm = simd_max(max(v0, v1));
                    float prev_m = tg_m[r_tile];
                    float new_m = max(prev_m, lm);
                    float lz = simd_sum(metal::precise::exp(v0 - new_m) + metal::precise::exp(v1 - new_m));
                    if (lane == 0) {
                        float prev_z = tg_z[r_tile];
                        tg_z[r_tile] = (prev_m == -INFINITY ? 0.0f : prev_z * metal::precise::exp(prev_m - new_m)) + lz;
                        tg_m[r_tile] = new_m;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < 32 && m0 + tid < M) {
        size_t off = (size_t(m0 + tid) * nchunks + v_chunk) * 2;
        pairs[off] = tg_m[tid];
        pairs[off + 1] = tg_z[tid];
    }
'''

# Stage 2 forward: collapse chunk (m, z) pairs and compute exact FP32 target dot product H[row] . W[y].
_FWD_ROWS = r'''
    const uint row = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint n = pairs_shape[1], V = w_shape[0], D = h_shape[1];
    const int y = ids[row];
    if (uint(y) >= V) {
        if (t == 0) { loss[row] = 0.0f; lse[row] = 0.0f; }
        return;
    }
    const auto p = pairs + size_t(row) * n * 2;
    threadgroup float scratch[8];

    float m = -INFINITY;
    for (uint j = t; j < n; j += 256) m = max(m, p[2 * j]);
    m = simd_max(m);
    if (lane == 0) scratch[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = simd_max(lane < 8 ? scratch[lane] : -INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float z = 0.0f;
    for (uint j = t; j < n; j += 256) z += p[2 * j + 1] * metal::precise::exp(p[2 * j] - m);
    z = simd_sum(z);
    if (lane == 0) scratch[sg] = z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_z = 0.0f;
    if (sg == 0) total_z = simd_sum(lane < 8 ? scratch[lane] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto hr = h + size_t(row) * D;
    auto wy = w + size_t(uint(y)) * D;
    float dot = 0.0f;
    for (uint d = t; d < D; d += 256) dot += float(hr[d]) * float(wy[d]);
    dot = simd_sum(dot);
    if (lane == 0) scratch[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        dot = simd_sum(lane < 8 ? scratch[lane] : 0.0f);
        if (lane == 0) {
            const float row_lse = m + metal::precise::log(total_z);
            loss[row] = row_lse - cap_value<SOFT>(dot, cap);
            lse[row] = row_lse;
        }
    }
'''

# BF16 backward dH (atomic-free Split-V): BM=64, BN=64, BK=16, 13.8 KiB shared memory (2 TG/core on M1 Max).
# Hoisted Phase-1 pointers, register-direct DP (1 barrier vs 8), lazy dh_out zeroing, low-register Phase 2.
_BWD_DH_BF16 = r'''
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint m0 = threadgroup_position_in_grid.y * 64u;
    const uint sv = threadgroup_position_in_grid.x;
    const uint SV = threadgroups_per_grid.x;
    const uint M = h_shape[0], V = w_shape[0], D = h_shape[1];

    threadgroup uint any_valid;
    threadgroup int tg_ids[64];
    threadgroup float tg_lse[64];
    threadgroup float tg_dl[64];
    if (tid == 0) any_valid = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        if (m0 + tid < M) {
            int y = ids[m0 + tid];
            tg_ids[tid] = y;
            tg_lse[tid] = lse[m0 + tid];
            tg_dl[tid] = dloss[m0 + tid];
            if (uint(y) < V) any_valid = 1;
        } else {
            tg_ids[tid] = -1;
            tg_lse[tid] = 0.0f;
            tg_dl[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dh_out = dh_part + (size_t(sv) * M + m0) * D;
    const uint m_rows = min(64u, M - m0);
    if (!any_valid) {
        for (uint e = tid; e < m_rows * D; e += 128u) dh_out[e] = 0.0f;
        return;
    }

    const uint sg_m = (sg >> 1) * 32u;
    const uint sg_n = (sg & 1u) * 32u;
    const uint mat_row = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    const uint col = ((lane & 1u) << 1) | ((lane & 8u) >> 1);

    const uint nblocks = (V + 63u) / 64u;
    const uint per = (nblocks + SV - 1u) / SV;
    const uint b_start = sv * per;
    const uint b_end = min(nblocks, b_start + per);

    union Shared {
        struct {
            bfloat As[64][16];
            bfloat Bs[64][16];
        } mm;
        struct {
            bfloat DP[64][72];
            bfloat Ws[32][72];
        } bwd;
    };
    threadgroup Shared sh;
    threadgroup uint tile_active;

    const bool full_m = (m0 + 64u <= M);
    const bool aligned_d = ((D & 7u) == 0u);
    const bool aligned_d16 = ((D & 15u) == 0u);
    bool first_write = true;

    const uint lr16 = tid >> 1, lc16 = (tid & 1u) * 8u;
    auto hp_base = h + size_t(m0 + lr16) * D + lc16;
    threadgroup uint4* adst = reinterpret_cast<threadgroup uint4*>(&sh.mm.As[lr16][lc16]);
    threadgroup uint4* bdst = reinterpret_cast<threadgroup uint4*>(&sh.mm.Bs[lr16][lc16]);
    const uint wr0 = tid >> 3, wc0 = (tid & 7u) * 8u;
    threadgroup uint4* wd0 = reinterpret_cast<threadgroup uint4*>(&sh.bwd.Ws[wr0][wc0]);
    threadgroup uint4* wd1 = reinterpret_cast<threadgroup uint4*>(&sh.bwd.Ws[wr0 + 16u][wc0]);

    for (uint b = b_start; b < b_end; ++b) {
        const uint n0 = b * 64u;
        const bool full_n = (n0 + 64u <= V);
        if constexpr (FILTER) {
            if (tid == 0) tile_active = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        {
            simdgroup_matrix<float, 8, 8> acc[4][4];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

            if (full_m && full_n && aligned_d16) {
                auto wp_base = w + size_t(n0 + lr16) * D + lc16;
                for (uint d0 = 0; d0 < D; d0 += 16u) {
                    *adst = load_u4(hp_base + d0);
                    *bdst = load_u4(wp_base + d0);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    #pragma clang loop unroll(full)
                    for (uint kk = 0; kk < 16u; kk += 8u) {
                        simdgroup_matrix<bfloat, 8, 8> ma[4], mb[4];
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4; ++i)
                            simdgroup_load(ma[i], &sh.mm.As[sg_m + i * 8u][kk], 16u);
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_load(mb[j], &sh.mm.Bs[sg_n + j * 8u][kk], 16u, 0, true);
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4; ++i)
                            #pragma clang loop unroll(full)
                            for (uint j = 0; j < 4; ++j)
                                simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            } else {
                for (uint d0 = 0; d0 < D; d0 += 16u) {
                    if (full_m && aligned_d && d0 + 16u <= D) {
                        *adst = load_u4(hp_base + d0);
                    } else {
                        for (uint e = tid; e < 1024u; e += 128u) {
                            uint r = e >> 4, c = e & 15u;
                            sh.mm.As[r][c] = (m0 + r < M && d0 + c < D) ? bfloat(h[size_t(m0 + r) * D + d0 + c]) : bfloat(0);
                        }
                    }
                    if (full_n && aligned_d && d0 + 16u <= D) {
                        *bdst = load_u4(w + size_t(n0 + lr16) * D + d0 + lc16);
                    } else {
                        for (uint e = tid; e < 1024u; e += 128u) {
                            uint r = e >> 4, c = e & 15u;
                            sh.mm.Bs[r][c] = (n0 + r < V && d0 + c < D) ? bfloat(w[size_t(n0 + r) * D + d0 + c]) : bfloat(0);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    #pragma clang loop unroll(full)
                    for (uint kk = 0; kk < 16u; kk += 8u) {
                        simdgroup_matrix<bfloat, 8, 8> ma[4], mb[4];
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4; ++i)
                            simdgroup_load(ma[i], &sh.mm.As[sg_m + i * 8u][kk], 16u);
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_load(mb[j], &sh.mm.Bs[sg_n + j * 8u][kk], 16u, 0, true);
                        #pragma clang loop unroll(full)
                        for (uint i = 0; i < 4; ++i)
                            #pragma clang loop unroll(full)
                            for (uint j = 0; j < 4; ++j)
                                simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            bool local_active = false;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                const uint r = sg_m + i * 8u + mat_row;
                const int y = tg_ids[r];
                const bool row_valid = (uint(y) < V);
                const float row_lse = tg_lse[r];
                const float row_dl = tg_dl[r];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    const uint cl = sg_n + j * 8u + col;
                    const uint c0 = n0 + cl;
                    float v0 = 0.0f, v1 = 0.0f;
                    if (row_valid) {
                        if (full_n || c0 < V) {
                            float raw = acc[i][j].thread_elements()[0];
                            float score = raw, deriv = 1.0f;
                            if constexpr (SOFT) {
                                float th = metal::precise::tanh(raw / cap);
                                score = th * cap; deriv = 1.0f - th * th;
                            }
                            float dp_raw = metal::precise::exp(score - row_lse) - float(uint(y) == c0);
                            if constexpr (FILTER) {
                                if (abs(dp_raw) >= filter_eps) local_active = true;
                            }
                            v0 = dp_raw * deriv * row_dl;
                        }
                        if (full_n || c0 + 1u < V) {
                            float raw = acc[i][j].thread_elements()[1];
                            float score = raw, deriv = 1.0f;
                            if constexpr (SOFT) {
                                float th = metal::precise::tanh(raw / cap);
                                score = th * cap; deriv = 1.0f - th * th;
                            }
                            float dp_raw = metal::precise::exp(score - row_lse) - float(uint(y) == (c0 + 1u));
                            if constexpr (FILTER) {
                                if (abs(dp_raw) >= filter_eps) local_active = true;
                            }
                            v1 = dp_raw * deriv * row_dl;
                        }
                    }
                    *reinterpret_cast<threadgroup bfloat2*>(&sh.bwd.DP[r][cl]) = bfloat2(bfloat(v0), bfloat(v1));
                }
            }
            if constexpr (FILTER) {
                if (simd_any(local_active)) tile_active = 1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if constexpr (FILTER) {
            if (!tile_active) continue;
        }
        for (uint d0 = 0; d0 < D; d0 += 64u) {
            const bool full_d = (d0 + 64u <= D);
            simdgroup_matrix<float, 8, 8> dh_acc[4][4];
            if (!first_write && full_m && full_d) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(dh_acc[i][j], dh_out + size_t(sg_m + i * 8u) * D + d0 + sg_n + j * 8u, D);
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        dh_acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
            }

            for (uint nn = 0; nn < 64u; nn += 32u) {
                if (full_n && full_d && aligned_d) {
                    *wd0 = load_u4(w + size_t(n0 + nn + wr0) * D + d0 + wc0);
                    *wd1 = load_u4(w + size_t(n0 + nn + wr0 + 16u) * D + d0 + wc0);
                } else {
                    for (uint e = tid; e < 2048u; e += 128u) {
                        uint r = e >> 6, c = e & 63u;
                        sh.bwd.Ws[r][c] = (n0 + nn + r < V && d0 + c < D) ? bfloat(w[size_t(n0 + nn + r) * D + d0 + c]) : bfloat(0);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 32u; kk += 8u) {
                    simdgroup_matrix<bfloat, 8, 8> ma[4], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        simdgroup_load(ma[i], &sh.bwd.DP[sg_m + i * 8u][nn + kk], 72u);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.bwd.Ws[kk][sg_n + j * 8u], 72u);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(dh_acc[i][j], ma[i], mb[j], dh_acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (full_m && full_d) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_store(dh_acc[i][j], dh_out + size_t(sg_m + i * 8u) * D + d0 + sg_n + j * 8u, D);
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) {
                    uint r = sg_m + i * 8u + mat_row;
                    if (m0 + r < M) {
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j) {
                            uint c = d0 + sg_n + j * 8u + col;
                            if (c < D) {
                                size_t idx = size_t(r) * D + c;
                                dh_out[idx] = first_write ? dh_acc[i][j].thread_elements()[0]
                                                          : (dh_out[idx] + dh_acc[i][j].thread_elements()[0]);
                            }
                            if (c + 1u < D) {
                                size_t idx = size_t(r) * D + c + 1u;
                                dh_out[idx] = first_write ? dh_acc[i][j].thread_elements()[1]
                                                          : (dh_out[idx] + dh_acc[i][j].thread_elements()[1]);
                            }
                        }
                    }
                }
            }
        }
        first_write = false;
    }

    if (first_write) {
        for (uint e = tid; e < m_rows * D; e += 128u) dh_out[e] = 0.0f;
    }
'''

# FP16 backward dH (atomic-free Split-V) using row-scaled half MMA:
# Scales each row of DP so max |dp| -> 512.0 in half (full 11-bit mantissa, zero underflow down to 1e-30),
# then unscales dh_tile by inv_sc before FP32 accumulation into dh_out.
_BWD_DH_F16 = r'''
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint m0 = threadgroup_position_in_grid.y * 64u;
    const uint sv = threadgroup_position_in_grid.x;
    const uint SV = threadgroups_per_grid.x;
    const uint M = h_shape[0], V = w_shape[0], D = h_shape[1];

    threadgroup uint any_valid;
    threadgroup int tg_ids[64];
    threadgroup float tg_lse[64];
    threadgroup float tg_dl[64];
    if (tid == 0) any_valid = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        if (m0 + tid < M) {
            int y = ids[m0 + tid];
            tg_ids[tid] = y;
            tg_lse[tid] = lse[m0 + tid];
            tg_dl[tid] = dloss[m0 + tid];
            if (uint(y) < V) any_valid = 1;
        } else {
            tg_ids[tid] = -1;
            tg_lse[tid] = 0.0f;
            tg_dl[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dh_out = dh_part + (size_t(sv) * M + m0) * D;
    const uint m_rows = min(64u, M - m0);
    if (!any_valid) {
        for (uint e = tid; e < m_rows * D; e += 128u) dh_out[e] = 0.0f;
        return;
    }

    const uint sg_m_idx = sg >> 1;
    const uint sg_n_idx = sg & 1u;
    const uint sg_m = sg_m_idx * 32u;
    const uint sg_n = sg_n_idx * 32u;
    const uint mat_row = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    const uint col = ((lane & 1u) << 1) | ((lane & 8u) >> 1);

    const uint nblocks = (V + 63u) / 64u;
    const uint per = (nblocks + SV - 1u) / SV;
    const uint b_start = sv * per;
    const uint b_end = min(nblocks, b_start + per);

    union Shared {
        struct {
            half As[64][16];
            half Bs[64][16];
        } mm;
        struct {
            half DP[64][72];
            half Ws[32][72];
        } bwd;
    };
    threadgroup Shared sh;
    threadgroup float tg_rmax[2][64];
    threadgroup uint tile_active;

    const bool full_m = (m0 + 64u <= M);
    const bool aligned_d = ((D & 7u) == 0u);
    const bool aligned_d16 = ((D & 15u) == 0u);
    const bool even_d = ((D & 1u) == 0u);
    bool first_write = true;

    const uint lr16 = tid >> 1, lc16 = (tid & 1u) * 8u;
    auto hp_base = h + size_t(m0 + lr16) * D + lc16;
    threadgroup uint4* adst = reinterpret_cast<threadgroup uint4*>(&sh.mm.As[lr16][lc16]);
    threadgroup uint4* bdst = reinterpret_cast<threadgroup uint4*>(&sh.mm.Bs[lr16][lc16]);
    const uint wr0 = tid >> 3, wc0 = (tid & 7u) * 8u;
    threadgroup uint4* wd0 = reinterpret_cast<threadgroup uint4*>(&sh.bwd.Ws[wr0][wc0]);
    threadgroup uint4* wd1 = reinterpret_cast<threadgroup uint4*>(&sh.bwd.Ws[wr0 + 16u][wc0]);

    for (uint b = b_start; b < b_end; ++b) {
        const uint n0 = b * 64u;
        const bool full_n = (n0 + 64u <= V);
        if constexpr (FILTER) {
            if (tid == 0) tile_active = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_matrix<float, 8, 8> acc[4][4];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j)
                acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

        if (full_m && full_n && aligned_d16) {
            auto wp_base = w + size_t(n0 + lr16) * D + lc16;
            for (uint d0 = 0; d0 < D; d0 += 16u) {
                *adst = load_u4(hp_base + d0);
                *bdst = load_u4(wp_base + d0);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 16u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> ma[4], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        simdgroup_load(ma[i], &sh.mm.As[sg_m + i * 8u][kk], 16u);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.mm.Bs[sg_n + j * 8u][kk], 16u, 0, true);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (uint d0 = 0; d0 < D; d0 += 16u) {
                if (full_m && aligned_d && d0 + 16u <= D) {
                    *adst = load_u4(hp_base + d0);
                } else {
                    for (uint e = tid; e < 1024u; e += 128u) {
                        uint r = e >> 4, c = e & 15u;
                        sh.mm.As[r][c] = (m0 + r < M && d0 + c < D) ? half(h[size_t(m0 + r) * D + d0 + c]) : half(0);
                    }
                }
                if (full_n && aligned_d && d0 + 16u <= D) {
                    *bdst = load_u4(w + size_t(n0 + lr16) * D + d0 + lc16);
                } else {
                    for (uint e = tid; e < 1024u; e += 128u) {
                        uint r = e >> 4, c = e & 15u;
                        sh.mm.Bs[r][c] = (n0 + r < V && d0 + c < D) ? half(w[size_t(n0 + r) * D + d0 + c]) : half(0);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 16u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> ma[4], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        simdgroup_load(ma[i], &sh.mm.As[sg_m + i * 8u][kk], 16u);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.mm.Bs[sg_n + j * 8u][kk], 16u, 0, true);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        bool local_active = false;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const uint r = sg_m + i * 8u + mat_row;
            const int y = tg_ids[r];
            const bool row_valid = (uint(y) < V);
            const float row_lse = tg_lse[r];
            const float row_dl = tg_dl[r];
            float rmax = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                const uint c0 = n0 + sg_n + j * 8u + col;
                float v0 = 0.0f, v1 = 0.0f;
                if (row_valid) {
                    if (full_n || c0 < V) {
                        float raw = acc[i][j].thread_elements()[0];
                        float score = raw, deriv = 1.0f;
                        if constexpr (SOFT) {
                            float th = metal::precise::tanh(raw / cap);
                            score = th * cap; deriv = 1.0f - th * th;
                        }
                        float dp_raw = metal::precise::exp(score - row_lse) - float(uint(y) == c0);
                        if constexpr (FILTER) {
                            if (abs(dp_raw) >= filter_eps) local_active = true;
                        }
                        v0 = dp_raw * deriv * row_dl;
                    }
                    if (full_n || c0 + 1u < V) {
                        float raw = acc[i][j].thread_elements()[1];
                        float score = raw, deriv = 1.0f;
                        if constexpr (SOFT) {
                            float th = metal::precise::tanh(raw / cap);
                            score = th * cap; deriv = 1.0f - th * th;
                        }
                        float dp_raw = metal::precise::exp(score - row_lse) - float(uint(y) == (c0 + 1u));
                        if constexpr (FILTER) {
                            if (abs(dp_raw) >= filter_eps) local_active = true;
                        }
                        v1 = dp_raw * deriv * row_dl;
                    }
                }
                acc[i][j].thread_elements()[0] = v0;
                acc[i][j].thread_elements()[1] = v1;
                rmax = max(rmax, max(abs(v0), abs(v1)));
            }
            rmax = max(rmax, simd_shuffle_xor(rmax, 1));
            rmax = max(rmax, simd_shuffle_xor(rmax, 8));
            if (col == 0u) tg_rmax[sg_n_idx][r] = rmax;
        }
        if constexpr (FILTER) {
            if (simd_any(local_active)) tile_active = 1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (FILTER) {
            if (!tile_active) continue;
        }

        float inv_sc[4];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const uint r = sg_m + i * 8u + mat_row;
            float rmax = max(tg_rmax[0][r], tg_rmax[1][r]);
            bool ok = (rmax > 1e-30f && isfinite(rmax));
            float sc = ok ? (512.0f / rmax) : 0.0f;
            inv_sc[i] = ok ? (rmax * (1.0f / 512.0f)) : 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                uint cl = sg_n + j * 8u + col;
                *reinterpret_cast<threadgroup half2*>(&sh.bwd.DP[r][cl]) =
                    half2(half(acc[i][j].thread_elements()[0] * sc), half(acc[i][j].thread_elements()[1] * sc));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint d0 = 0; d0 < D; d0 += 64u) {
            const bool full_d = (d0 + 64u <= D);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint nn = 0; nn < 64u; nn += 32u) {
                if (full_n && full_d && aligned_d) {
                    *wd0 = load_u4(w + size_t(n0 + nn + wr0) * D + d0 + wc0);
                    *wd1 = load_u4(w + size_t(n0 + nn + wr0 + 16u) * D + d0 + wc0);
                } else {
                    for (uint e = tid; e < 2048u; e += 128u) {
                        uint r = e >> 6, c = e & 63u;
                        sh.bwd.Ws[r][c] = (n0 + nn + r < V && d0 + c < D) ? half(w[size_t(n0 + nn + r) * D + d0 + c]) : half(0);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 32u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> ma[4], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        simdgroup_load(ma[i], &sh.bwd.DP[sg_m + i * 8u][nn + kk], 72u);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.bwd.Ws[kk][sg_n + j * 8u], 72u);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (full_m && full_d && even_d) {
                if (first_write) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        const float isc = inv_sc[i];
                        device float* rp = dh_out + size_t(sg_m + i * 8u + mat_row) * D + d0 + sg_n + col;
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            *reinterpret_cast<device float2*>(rp + j * 8u) =
                                float2(acc[i][j].thread_elements()[0] * isc, acc[i][j].thread_elements()[1] * isc);
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        const float isc = inv_sc[i];
                        device float* rp = dh_out + size_t(sg_m + i * 8u + mat_row) * D + d0 + sg_n + col;
                        float2 c0 = *reinterpret_cast<const device float2*>(rp + 0u);
                        float2 c1 = *reinterpret_cast<const device float2*>(rp + 8u);
                        float2 c2 = *reinterpret_cast<const device float2*>(rp + 16u);
                        float2 c3 = *reinterpret_cast<const device float2*>(rp + 24u);
                        *reinterpret_cast<device float2*>(rp + 0u)  = fma(float2(acc[i][0].thread_elements()[0], acc[i][0].thread_elements()[1]), isc, c0);
                        *reinterpret_cast<device float2*>(rp + 8u)  = fma(float2(acc[i][1].thread_elements()[0], acc[i][1].thread_elements()[1]), isc, c1);
                        *reinterpret_cast<device float2*>(rp + 16u) = fma(float2(acc[i][2].thread_elements()[0], acc[i][2].thread_elements()[1]), isc, c2);
                        *reinterpret_cast<device float2*>(rp + 24u) = fma(float2(acc[i][3].thread_elements()[0], acc[i][3].thread_elements()[1]), isc, c3);
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) {
                    uint r = sg_m + i * 8u + mat_row;
                    if (m0 + r < M) {
                        const float isc = inv_sc[i];
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j) {
                            uint c = d0 + sg_n + j * 8u + col;
                            if (c < D) {
                                size_t idx = size_t(r) * D + c;
                                float v = acc[i][j].thread_elements()[0] * isc;
                                dh_out[idx] = first_write ? v : (dh_out[idx] + v);
                            }
                            if (c + 1u < D) {
                                size_t idx = size_t(r) * D + c + 1u;
                                float v = acc[i][j].thread_elements()[1] * isc;
                                dh_out[idx] = first_write ? v : (dh_out[idx] + v);
                            }
                        }
                    }
                }
            }
        }
        first_write = false;
    }

    if (first_write) {
        for (uint e = tid; e < m_rows * D; e += 128u) dh_out[e] = 0.0f;
    }
'''

# Generic FP32-MMA backward dH for FP16/FP32 inputs (never underflows small p in FP16!):
# BM=32, BN=64, BK=16; DP[32][68] (8.7 KiB) + Ws[16][68] / Cs[16][64] (4.35 KiB) = 13.05 KiB!
_BWD_DH_F32 = r'''
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint m0 = threadgroup_position_in_grid.y * 32;
    const uint sv = threadgroup_position_in_grid.x;
    const uint SV = threadgroups_per_grid.x;
    const uint M = h_shape[0], V = w_shape[0], D = h_shape[1];

    threadgroup uint any_valid;
    threadgroup int tg_ids[32];
    threadgroup float tg_lse[32];
    threadgroup float tg_dl[32];
    if (tid == 0) any_valid = 0;
    if (tid < 32) {
        if (m0 + tid < M) {
            int y = ids[m0 + tid];
            tg_ids[tid] = y;
            tg_lse[tid] = lse[m0 + tid];
            tg_dl[tid] = dloss[m0 + tid];
            if (uint(y) < V) any_valid = 1;
        } else {
            tg_ids[tid] = -1;
            tg_lse[tid] = 0.0f;
            tg_dl[tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dh_out = dh_part + (size_t(sv) * M + m0) * D;
    const uint m_rows = min(32u, M - m0);
    for (uint e = tid; e < m_rows * D; e += 128) dh_out[e] = 0.0f;
    if (!any_valid) return;

    const uint sg_m_idx = sg >> 1;
    const uint sg_n_idx = sg & 1;
    const uint sg_m = sg_m_idx * 16;
    const uint sg_n = sg_n_idx * 32;

    const uint nblocks = (V + 63) / 64;
    const uint per = (nblocks + SV - 1) / SV;
    const uint b_start = sv * per;
    const uint b_end = min(nblocks, b_start + per);

    union Shared {
        struct {
            float As[32][20];
            float Bs[64][20];
        } mm;
        struct {
            float DP[32][68];
            union {
                float Cs[16][64];
                float Ws[16][68];
            } scratch;
        } bwd;
    };
    threadgroup Shared sh;
    threadgroup uint tile_active;

    const bool full_m = (m0 + 32 <= M);

    for (uint b = b_start; b < b_end; ++b) {
        const uint n0 = b * 64;
        if constexpr (FILTER) {
            if (tid == 0) tile_active = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        {
            simdgroup_matrix<float, 8, 8> acc[2][4];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint d0 = 0; d0 < D; d0 += 16) {
                for (uint e = tid; e < 512; e += 128) {
                    uint r = e >> 4, c = e & 15;
                    sh.mm.As[r][c] = (m0 + r < M && d0 + c < D) ? float(h[size_t(m0 + r) * D + d0 + c]) : 0.0f;
                }
                for (uint e = tid; e < 1024; e += 128) {
                    uint r = e >> 4, c = e & 15;
                    sh.mm.Bs[r][c] = (n0 + r < V && d0 + c < D) ? float(w[size_t(n0 + r) * D + d0 + c]) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 16; kk += 8) {
                    simdgroup_matrix<float, 8, 8> ma[2], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 2; ++i)
                        simdgroup_load(ma[i], &sh.mm.As[sg_m + i * 8][kk], 20);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.mm.Bs[sg_n + j * 8][kk], 20, 0, true);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 2; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint i = 0; i < 2; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_store(acc[i][j], &sh.bwd.scratch.Cs[sg_m_idx * 8][sg_n + j * 8], 64);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint e = tid; e < 1024; e += 128) {
                    uint lr = e >> 6, c = e & 63;
                    uint r = (lr >> 3) * 16 + i * 8 + (lr & 7);
                    int y = tg_ids[r];
                    float val = 0.0f;
                    if (uint(y) < V && n0 + c < V) {
                        float raw = sh.bwd.scratch.Cs[lr][c];
                        float score = raw, deriv = 1.0f;
                        if constexpr (SOFT) {
                            float th = metal::precise::tanh(raw / cap);
                            score = th * cap; deriv = 1.0f - th * th;
                        }
                        float p = metal::precise::exp(score - tg_lse[r]);
                        float dp_raw = p - float(uint(y) == n0 + c);
                        if constexpr (FILTER) {
                            if (abs(dp_raw) >= filter_eps) tile_active = 1;
                        }
                        val = dp_raw * deriv * tg_dl[r];
                    }
                    sh.bwd.DP[r][c] = val;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if constexpr (FILTER) {
            if (!tile_active) continue;
        }
        for (uint d0 = 0; d0 < D; d0 += 64) {
            const bool full_d = (d0 + 64 <= D);
            simdgroup_matrix<float, 8, 8> dh_acc[2][4];
            if (full_m && full_d) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(dh_acc[i][j], dh_out + size_t(sg_m + i * 8) * D + d0 + sg_n + j * 8, D);
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        dh_acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
            }

            for (uint nn = 0; nn < 64; nn += 16) {
                for (uint e = tid; e < 1024; e += 128) {
                    uint r = e >> 6, c = e & 63;
                    sh.bwd.scratch.Ws[r][c] = (n0 + nn + r < V && d0 + c < D) ? float(w[size_t(n0 + nn + r) * D + d0 + c]) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 16; kk += 8) {
                    simdgroup_matrix<float, 8, 8> ma[2], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 2; ++i)
                        simdgroup_load(ma[i], &sh.bwd.DP[sg_m + i * 8][nn + kk], 68);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.bwd.scratch.Ws[kk][sg_n + j * 8], 68);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 2; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(dh_acc[i][j], ma[i], mb[j], dh_acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (full_m && full_d) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_store(dh_acc[i][j], dh_out + size_t(sg_m + i * 8) * D + d0 + sg_n + j * 8, D);
            } else {
                for (uint i = 0; i < 2; ++i) {
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_store(dh_acc[i][j], &sh.bwd.scratch.Cs[sg_m_idx * 8][sg_n + j * 8], 64);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = tid; e < 1024; e += 128) {
                        uint lr = e >> 6, c = e & 63;
                        uint r = (lr >> 3) * 16 + i * 8 + (lr & 7);
                        if (m0 + r < M && d0 + c < D) dh_out[size_t(r) * D + d0 + c] += sh.bwd.scratch.Cs[lr][c];
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }
'''

# BF16 backward dW (atomic-free): grid = ceil(V/64), loops over M in 64-row tiles.
# Register-direct DPT write + batched bfloat2 RMW eliminates sh.Cs and all 8 epilogue barriers/tile.
_BWD_DW_BF16 = r'''
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint n0 = threadgroup_position_in_grid.x * 64u;
    const uint M = h_shape[0], V = w_shape[0], D = h_shape[1];
    const uint n_rows = min(64u, V - n0);

    device bfloat* dw_out = dw + size_t(n0) * D;

    const uint sg_m = (sg >> 1) * 32u;
    const uint sg_n = (sg & 1u) * 32u;
    const uint mat_row = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    const uint col = ((lane & 1u) << 1) | ((lane & 8u) >> 1);

    union Shared {
        struct {
            bfloat As[64][16];
            bfloat Bs[64][16];
        } mm;
        struct {
            bfloat DPT[64][72];
            bfloat Hs[32][72];
        } bwd;
    };
    threadgroup Shared sh;

    threadgroup int tg_ids[64];
    threadgroup float tg_lse[64];
    threadgroup float tg_dl[64];
    threadgroup uint any_valid;
    threadgroup uint tile_active;

    const bool full_n = (n0 + 64u <= V);
    const bool aligned_d = ((D & 7u) == 0u);
    const bool aligned_d16 = ((D & 15u) == 0u);
    const bool even_d = ((D & 1u) == 0u);
    bool first_write = true;

    const uint lr16 = tid >> 1, lc16 = (tid & 1u) * 8u;
    auto wp_base = w + size_t(n0 + lr16) * D + lc16;
    threadgroup uint4* adst = reinterpret_cast<threadgroup uint4*>(&sh.mm.As[lr16][lc16]);
    threadgroup uint4* bdst = reinterpret_cast<threadgroup uint4*>(&sh.mm.Bs[lr16][lc16]);
    const uint hr0 = tid >> 3, hc0 = (tid & 7u) * 8u;
    threadgroup uint4* hd0 = reinterpret_cast<threadgroup uint4*>(&sh.bwd.Hs[hr0][hc0]);
    threadgroup uint4* hd1 = reinterpret_cast<threadgroup uint4*>(&sh.bwd.Hs[hr0 + 16u][hc0]);

    for (uint m0 = 0; m0 < M; m0 += 64u) {
        if (tid == 0) {
            any_valid = 0;
            if constexpr (FILTER) tile_active = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            if (m0 + tid < M) {
                int y = ids[m0 + tid];
                tg_ids[tid] = y;
                tg_lse[tid] = lse[m0 + tid];
                tg_dl[tid] = dloss[m0 + tid];
                if (uint(y) < V) any_valid = 1;
            } else {
                tg_ids[tid] = -1;
                tg_lse[tid] = 0.0f;
                tg_dl[tid] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!any_valid) continue;

        const bool full_m = (m0 + 64u <= M);

        simdgroup_matrix<float, 8, 8> acc[4][4];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j)
                acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

        if (full_m && full_n && aligned_d16) {
            auto hp_base = h + size_t(m0 + lr16) * D + lc16;
            for (uint d0 = 0; d0 < D; d0 += 16u) {
                *adst = load_u4(hp_base + d0);
                *bdst = load_u4(wp_base + d0);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 16u; kk += 8u) {
                    simdgroup_matrix<bfloat, 8, 8> ma[4], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        simdgroup_load(ma[i], &sh.mm.As[sg_m + i * 8u][kk], 16u);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.mm.Bs[sg_n + j * 8u][kk], 16u, 0, true);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (uint d0 = 0; d0 < D; d0 += 16u) {
                if (full_m && aligned_d && d0 + 16u <= D) {
                    *adst = load_u4(h + size_t(m0 + lr16) * D + d0 + lc16);
                } else {
                    for (uint e = tid; e < 1024u; e += 128u) {
                        uint r = e >> 4, c = e & 15u;
                        sh.mm.As[r][c] = (m0 + r < M && d0 + c < D) ? bfloat(h[size_t(m0 + r) * D + d0 + c]) : bfloat(0);
                    }
                }
                if (full_n && aligned_d && d0 + 16u <= D) {
                    *bdst = load_u4(wp_base + d0);
                } else {
                    for (uint e = tid; e < 1024u; e += 128u) {
                        uint r = e >> 4, c = e & 15u;
                        sh.mm.Bs[r][c] = (n0 + r < V && d0 + c < D) ? bfloat(w[size_t(n0 + r) * D + d0 + c]) : bfloat(0);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 16u; kk += 8u) {
                    simdgroup_matrix<bfloat, 8, 8> ma[4], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        simdgroup_load(ma[i], &sh.mm.As[sg_m + i * 8u][kk], 16u);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.mm.Bs[sg_n + j * 8u][kk], 16u, 0, true);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        bool local_active = false;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const uint r = sg_m + i * 8u + mat_row;
            const int y = tg_ids[r];
            const bool row_valid = (uint(y) < V);
            const float row_lse = tg_lse[r];
            const float row_dl = tg_dl[r];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                const uint cl = sg_n + j * 8u + col;
                const uint c0 = n0 + cl;
                float v0 = 0.0f, v1 = 0.0f;
                if (row_valid) {
                    if (full_n || c0 < V) {
                        float raw = acc[i][j].thread_elements()[0];
                        float score = raw, deriv = 1.0f;
                        if constexpr (SOFT) {
                            float th = metal::precise::tanh(raw / cap);
                            score = th * cap; deriv = 1.0f - th * th;
                        }
                        float dp_raw = metal::precise::exp(score - row_lse) - float(uint(y) == c0);
                        if constexpr (FILTER) {
                            if (abs(dp_raw) >= filter_eps) local_active = true;
                        }
                        v0 = dp_raw * deriv * row_dl;
                    }
                    if (full_n || c0 + 1u < V) {
                        float raw = acc[i][j].thread_elements()[1];
                        float score = raw, deriv = 1.0f;
                        if constexpr (SOFT) {
                            float th = metal::precise::tanh(raw / cap);
                            score = th * cap; deriv = 1.0f - th * th;
                        }
                        float dp_raw = metal::precise::exp(score - row_lse) - float(uint(y) == (c0 + 1u));
                        if constexpr (FILTER) {
                            if (abs(dp_raw) >= filter_eps) local_active = true;
                        }
                        v1 = dp_raw * deriv * row_dl;
                    }
                }
                sh.bwd.DPT[cl][r] = bfloat(v0);
                sh.bwd.DPT[cl + 1u][r] = bfloat(v1);
            }
        }
        if constexpr (FILTER) {
            if (simd_any(local_active)) tile_active = 1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (FILTER) {
            if (!tile_active) continue;
        }

        for (uint d0 = 0; d0 < D; d0 += 64u) {
            const bool full_d = (d0 + 64u <= D);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint mm = 0; mm < 64u; mm += 32u) {
                if (full_m && full_d && aligned_d) {
                    *hd0 = load_u4(h + size_t(m0 + mm + hr0) * D + d0 + hc0);
                    *hd1 = load_u4(h + size_t(m0 + mm + hr0 + 16u) * D + d0 + hc0);
                } else {
                    for (uint e = tid; e < 2048u; e += 128u) {
                        uint r = e >> 6, c = e & 63u;
                        sh.bwd.Hs[r][c] = (m0 + mm + r < M && d0 + c < D) ? bfloat(h[size_t(m0 + mm + r) * D + d0 + c]) : bfloat(0);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 32u; kk += 8u) {
                    simdgroup_matrix<bfloat, 8, 8> ma[4], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        simdgroup_load(ma[i], &sh.bwd.DPT[sg_m + i * 8u][mm + kk], 72u);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.bwd.Hs[kk][sg_n + j * 8u], 72u);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (full_n && full_d && even_d) {
                if (first_write) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        device bfloat* rp = dw_out + size_t(sg_m + i * 8u + mat_row) * D + d0 + sg_n + col;
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            *reinterpret_cast<device bfloat2*>(rp + j * 8u) =
                                bfloat2(bfloat(acc[i][j].thread_elements()[0]), bfloat(acc[i][j].thread_elements()[1]));
                    }
                } else {
                    bfloat2 c_buf[4][4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        device bfloat* rp = dw_out + size_t(sg_m + i * 8u + mat_row) * D + d0 + sg_n + col;
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            c_buf[i][j] = *reinterpret_cast<const device bfloat2*>(rp + j * 8u);
                    }
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        device bfloat* rp = dw_out + size_t(sg_m + i * 8u + mat_row) * D + d0 + sg_n + col;
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j) {
                            bfloat2 cur = c_buf[i][j];
                            *reinterpret_cast<device bfloat2*>(rp + j * 8u) = bfloat2(
                                bfloat(float(cur.x) + acc[i][j].thread_elements()[0]),
                                bfloat(float(cur.y) + acc[i][j].thread_elements()[1]));
                        }
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) {
                    uint r = sg_m + i * 8u + mat_row;
                    if (n0 + r < V) {
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j) {
                            uint c = d0 + sg_n + j * 8u + col;
                            if (c < D) {
                                size_t idx = size_t(r) * D + c;
                                dw_out[idx] = first_write ? bfloat(acc[i][j].thread_elements()[0])
                                                          : bfloat(float(dw_out[idx]) + acc[i][j].thread_elements()[0]);
                            }
                            if (c + 1u < D) {
                                size_t idx = size_t(r) * D + c + 1u;
                                dw_out[idx] = first_write ? bfloat(acc[i][j].thread_elements()[1])
                                                          : bfloat(float(dw_out[idx]) + acc[i][j].thread_elements()[1]);
                            }
                        }
                    }
                }
            }
        }
        first_write = false;
    }

    if (first_write) {
        for (uint e = tid; e < n_rows * D; e += 128u) dw_out[e] = bfloat(0);
    }
    if (tid == ~0u && float(dep[0]) == 1.0f) dw_out[0] = bfloat(0);
'''

# FP16 backward dW (atomic-free) using column-scaled half MMA on pre-transposed DPT:
# Scales each vocab row n of DPT so max_m |dp[m, n]| -> 512.0 in half, then unscales output row n by inv_sc.
_BWD_DW_F16 = r'''
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint n0 = threadgroup_position_in_grid.x * 64u;
    const uint M = h_shape[0], V = w_shape[0], D = h_shape[1];
    const uint n_rows = min(64u, V - n0);

    device half* dw_out = dw + size_t(n0) * D;

    const uint sg_m_idx = sg >> 1;
    const uint sg_n_idx = sg & 1u;
    const uint sg_m = sg_m_idx * 32u;
    const uint sg_n = sg_n_idx * 32u;
    const uint mat_row = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    const uint col = ((lane & 1u) << 1) | ((lane & 8u) >> 1);

    union Shared {
        struct {
            half As[64][16];
            half Bs[64][16];
        } mm;
        struct {
            half DPT[64][72];
            half Hs[32][72];
        } bwd;
    };
    threadgroup Shared sh;
    threadgroup float tg_cmax[2][64];
    threadgroup float tg_inv_sc[64];
    threadgroup int tg_ids[64];
    threadgroup float tg_lse[64];
    threadgroup float tg_dl[64];
    threadgroup uint any_valid;
    threadgroup uint tile_active;

    const bool full_n = (n0 + 64u <= V);
    const bool aligned_d = ((D & 7u) == 0u);
    const bool aligned_d16 = ((D & 15u) == 0u);
    const bool even_d = ((D & 1u) == 0u);
    bool first_write = true;

    const uint lr16 = tid >> 1, lc16 = (tid & 1u) * 8u;
    auto wp_base = w + size_t(n0 + lr16) * D + lc16;
    threadgroup uint4* adst = reinterpret_cast<threadgroup uint4*>(&sh.mm.As[lr16][lc16]);
    threadgroup uint4* bdst = reinterpret_cast<threadgroup uint4*>(&sh.mm.Bs[lr16][lc16]);
    const uint hr0 = tid >> 3, hc0 = (tid & 7u) * 8u;
    threadgroup uint4* hd0 = reinterpret_cast<threadgroup uint4*>(&sh.bwd.Hs[hr0][hc0]);
    threadgroup uint4* hd1 = reinterpret_cast<threadgroup uint4*>(&sh.bwd.Hs[hr0 + 16u][hc0]);

    for (uint m0 = 0; m0 < M; m0 += 64u) {
        if (tid == 0) {
            any_valid = 0;
            if constexpr (FILTER) tile_active = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            if (m0 + tid < M) {
                int y = ids[m0 + tid];
                tg_ids[tid] = y;
                tg_lse[tid] = lse[m0 + tid];
                tg_dl[tid] = dloss[m0 + tid];
                if (uint(y) < V) any_valid = 1;
            } else {
                tg_ids[tid] = -1;
                tg_lse[tid] = 0.0f;
                tg_dl[tid] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!any_valid) continue;

        const bool full_m = (m0 + 64u <= M);
        simdgroup_matrix<float, 8, 8> acc[4][4];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j)
                acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

        if (full_m && full_n && aligned_d16) {
            auto hp_base = h + size_t(m0 + lr16) * D + lc16;
            for (uint d0 = 0; d0 < D; d0 += 16u) {
                *adst = load_u4(hp_base + d0);
                *bdst = load_u4(wp_base + d0);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 16u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> ma[4], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        simdgroup_load(ma[i], &sh.mm.As[sg_m + i * 8u][kk], 16u);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.mm.Bs[sg_n + j * 8u][kk], 16u, 0, true);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (uint d0 = 0; d0 < D; d0 += 16u) {
                if (full_m && aligned_d && d0 + 16u <= D) {
                    *adst = load_u4(h + size_t(m0 + lr16) * D + d0 + lc16);
                } else {
                    for (uint e = tid; e < 1024u; e += 128u) {
                        uint r = e >> 4, c = e & 15u;
                        sh.mm.As[r][c] = (m0 + r < M && d0 + c < D) ? half(h[size_t(m0 + r) * D + d0 + c]) : half(0);
                    }
                }
                if (full_n && aligned_d && d0 + 16u <= D) {
                    *bdst = load_u4(wp_base + d0);
                } else {
                    for (uint e = tid; e < 1024u; e += 128u) {
                        uint r = e >> 4, c = e & 15u;
                        sh.mm.Bs[r][c] = (n0 + r < V && d0 + c < D) ? half(w[size_t(n0 + r) * D + d0 + c]) : half(0);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 16u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> ma[4], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        simdgroup_load(ma[i], &sh.mm.As[sg_m + i * 8u][kk], 16u);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.mm.Bs[sg_n + j * 8u][kk], 16u, 0, true);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        float cmax0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float cmax1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        bool local_active = false;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const uint r = sg_m + i * 8u + mat_row;
            const int y = tg_ids[r];
            const bool row_valid = (uint(y) < V);
            const float row_lse = tg_lse[r];
            const float row_dl = tg_dl[r];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                const uint c0 = n0 + sg_n + j * 8u + col;
                float v0 = 0.0f, v1 = 0.0f;
                if (row_valid) {
                    if (full_n || c0 < V) {
                        float raw = acc[i][j].thread_elements()[0];
                        float score = raw, deriv = 1.0f;
                        if constexpr (SOFT) {
                            float th = metal::precise::tanh(raw / cap);
                            score = th * cap; deriv = 1.0f - th * th;
                        }
                        float dp_raw = metal::precise::exp(score - row_lse) - float(uint(y) == c0);
                        if constexpr (FILTER) {
                            if (abs(dp_raw) >= filter_eps) local_active = true;
                        }
                        v0 = dp_raw * deriv * row_dl;
                    }
                    if (full_n || c0 + 1u < V) {
                        float raw = acc[i][j].thread_elements()[1];
                        float score = raw, deriv = 1.0f;
                        if constexpr (SOFT) {
                            float th = metal::precise::tanh(raw / cap);
                            score = th * cap; deriv = 1.0f - th * th;
                        }
                        float dp_raw = metal::precise::exp(score - row_lse) - float(uint(y) == (c0 + 1u));
                        if constexpr (FILTER) {
                            if (abs(dp_raw) >= filter_eps) local_active = true;
                        }
                        v1 = dp_raw * deriv * row_dl;
                    }
                }
                acc[i][j].thread_elements()[0] = v0;
                acc[i][j].thread_elements()[1] = v1;
                cmax0[j] = max(cmax0[j], abs(v0));
                cmax1[j] = max(cmax1[j], abs(v1));
            }
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            float m0v = cmax0[j], m1v = cmax1[j];
            m0v = max(m0v, simd_shuffle_xor(m0v, 2));
            m0v = max(m0v, simd_shuffle_xor(m0v, 4));
            m0v = max(m0v, simd_shuffle_xor(m0v, 16));
            m1v = max(m1v, simd_shuffle_xor(m1v, 2));
            m1v = max(m1v, simd_shuffle_xor(m1v, 4));
            m1v = max(m1v, simd_shuffle_xor(m1v, 16));
            if (mat_row == 0u) {
                uint cl = sg_n + j * 8u + col;
                tg_cmax[sg_m_idx][cl] = m0v;
                tg_cmax[sg_m_idx][cl + 1u] = m1v;
            }
        }
        if constexpr (FILTER) {
            if (simd_any(local_active)) tile_active = 1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (FILTER) {
            if (!tile_active) continue;
        }

        float sc0[4], sc1[4];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            uint cl = sg_n + j * 8u + col;
            float cm0 = max(tg_cmax[0][cl], tg_cmax[1][cl]);
            float cm1 = max(tg_cmax[0][cl + 1u], tg_cmax[1][cl + 1u]);
            bool ok0 = (cm0 > 1e-30f && isfinite(cm0));
            bool ok1 = (cm1 > 1e-30f && isfinite(cm1));
            sc0[j] = ok0 ? (512.0f / cm0) : 0.0f;
            sc1[j] = ok1 ? (512.0f / cm1) : 0.0f;
            if (sg_m_idx == 0u && mat_row == 0u) {
                tg_inv_sc[cl] = ok0 ? (cm0 * (1.0f / 512.0f)) : 0.0f;
                tg_inv_sc[cl + 1u] = ok1 ? (cm1 * (1.0f / 512.0f)) : 0.0f;
            }
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const uint r = sg_m + i * 8u + mat_row;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                uint cl = sg_n + j * 8u + col;
                sh.bwd.DPT[cl][r] = half(acc[i][j].thread_elements()[0] * sc0[j]);
                sh.bwd.DPT[cl + 1u][r] = half(acc[i][j].thread_elements()[1] * sc1[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float row_inv_sc[4];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) row_inv_sc[i] = tg_inv_sc[sg_m + i * 8u + mat_row];

        for (uint d0 = 0; d0 < D; d0 += 64u) {
            const bool full_d = (d0 + 64u <= D);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint mm = 0; mm < 64u; mm += 32u) {
                if (full_m && full_d && aligned_d) {
                    *hd0 = load_u4(h + size_t(m0 + mm + hr0) * D + d0 + hc0);
                    *hd1 = load_u4(h + size_t(m0 + mm + hr0 + 16u) * D + d0 + hc0);
                } else {
                    for (uint e = tid; e < 2048u; e += 128u) {
                        uint r = e >> 6, c = e & 63u;
                        sh.bwd.Hs[r][c] = (m0 + mm + r < M && d0 + c < D) ? half(h[size_t(m0 + mm + r) * D + d0 + c]) : half(0);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 32u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> ma[4], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        simdgroup_load(ma[i], &sh.bwd.DPT[sg_m + i * 8u][mm + kk], 72u);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.bwd.Hs[kk][sg_n + j * 8u], 72u);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (full_n && full_d && even_d) {
                if (first_write) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        const float isc = row_inv_sc[i];
                        device half* rp = dw_out + size_t(sg_m + i * 8u + mat_row) * D + d0 + sg_n + col;
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            *reinterpret_cast<device half2*>(rp + j * 8u) =
                                half2(half(acc[i][j].thread_elements()[0] * isc), half(acc[i][j].thread_elements()[1] * isc));
                    }
                } else {
                    half2 c_buf[4][4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        device half* rp = dw_out + size_t(sg_m + i * 8u + mat_row) * D + d0 + sg_n + col;
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            c_buf[i][j] = *reinterpret_cast<const device half2*>(rp + j * 8u);
                    }
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        const float isc = row_inv_sc[i];
                        device half* rp = dw_out + size_t(sg_m + i * 8u + mat_row) * D + d0 + sg_n + col;
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j) {
                            half2 cur = c_buf[i][j];
                            *reinterpret_cast<device half2*>(rp + j * 8u) = half2(
                                half(fma(acc[i][j].thread_elements()[0], isc, float(cur.x))),
                                half(fma(acc[i][j].thread_elements()[1], isc, float(cur.y))));
                        }
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) {
                    uint r = sg_m + i * 8u + mat_row;
                    if (n0 + r < V) {
                        const float isc = row_inv_sc[i];
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j) {
                            uint c = d0 + sg_n + j * 8u + col;
                            if (c < D) {
                                size_t idx = size_t(r) * D + c;
                                float v = acc[i][j].thread_elements()[0] * isc;
                                dw_out[idx] = first_write ? half(v) : half(float(dw_out[idx]) + v);
                            }
                            if (c + 1u < D) {
                                size_t idx = size_t(r) * D + c + 1u;
                                float v = acc[i][j].thread_elements()[1] * isc;
                                dw_out[idx] = first_write ? half(v) : half(float(dw_out[idx]) + v);
                            }
                        }
                    }
                }
            }
        }
        first_write = false;
    }

    if (first_write) {
        for (uint e = tid; e < n_rows * D; e += 128u) dw_out[e] = half(0);
    }
    if (tid == ~0u && float(dep[0]) == 1.0f) dw_out[0] = half(0);
'''

# Generic FP32-MMA backward dW for FP16/FP32 inputs: BM=32, BN=64, BK=16, full FP32 DP_T!
# Shared memory: DPT[64][36] (9.2 KiB) + Hs[16][68] / Cs[16][64] (4.35 KiB) = 13.56 KiB!
_BWD_DW_F32 = r'''
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint n0 = threadgroup_position_in_grid.x * 64;
    const uint M = h_shape[0], V = w_shape[0], D = h_shape[1];
    const uint n_rows = min(64u, V - n0);

    device T* dw_out = dw + size_t(n0) * D;
    for (uint e = tid; e < n_rows * D; e += 128) dw_out[e] = T(0);

    const uint sg_m_idx = sg >> 1;
    const uint sg_n_idx = sg & 1;

    union Shared {
        struct {
            float As[32][20];
            float Bs[64][20];
        } mm;
        struct {
            float DPT[64][36];
            union {
                float Cs[16][64];
                float Hs[16][68];
            } scratch;
        } bwd;
    };
    threadgroup Shared sh;

    threadgroup int tg_ids[32];
    threadgroup float tg_lse[32];
    threadgroup float tg_dl[32];
    threadgroup uint any_valid;
    threadgroup uint tile_active;
    bool first_write = true;

    for (uint m0 = 0; m0 < M; m0 += 32) {
        if (tid == 0) {
            any_valid = 0;
            if constexpr (FILTER) tile_active = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32) {
            if (m0 + tid < M) {
                int y = ids[m0 + tid];
                tg_ids[tid] = y;
                tg_lse[tid] = lse[m0 + tid];
                tg_dl[tid] = dloss[m0 + tid];
                if (uint(y) < V) any_valid = 1;
            } else {
                tg_ids[tid] = -1;
                tg_lse[tid] = 0.0f;
                tg_dl[tid] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!any_valid) continue;

        {
            const uint sg_m = sg_m_idx * 16;
            const uint sg_n = sg_n_idx * 32;
            simdgroup_matrix<float, 8, 8> acc[2][4];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint d0 = 0; d0 < D; d0 += 16) {
                for (uint e = tid; e < 512; e += 128) {
                    uint r = e >> 4, c = e & 15;
                    sh.mm.As[r][c] = (m0 + r < M && d0 + c < D) ? float(h[size_t(m0 + r) * D + d0 + c]) : 0.0f;
                }
                for (uint e = tid; e < 1024; e += 128) {
                    uint r = e >> 4, c = e & 15;
                    sh.mm.Bs[r][c] = (n0 + r < V && d0 + c < D) ? float(w[size_t(n0 + r) * D + d0 + c]) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 16; kk += 8) {
                    simdgroup_matrix<float, 8, 8> ma[2], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 2; ++i)
                        simdgroup_load(ma[i], &sh.mm.As[sg_m + i * 8][kk], 20);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.mm.Bs[sg_n + j * 8][kk], 20, 0, true);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 2; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint i = 0; i < 2; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_store(acc[i][j], &sh.bwd.scratch.Cs[sg_m_idx * 8][sg_n + j * 8], 64);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint e = tid; e < 1024; e += 128) {
                    uint lr = e >> 6, c = e & 63;
                    uint r = (lr >> 3) * 16 + i * 8 + (lr & 7);
                    int y = tg_ids[r];
                    float val = 0.0f;
                    if (uint(y) < V && n0 + c < V) {
                        float raw = sh.bwd.scratch.Cs[lr][c];
                        float score = raw, deriv = 1.0f;
                        if constexpr (SOFT) {
                            float th = metal::precise::tanh(raw / cap);
                            score = th * cap; deriv = 1.0f - th * th;
                        }
                        float p = metal::precise::exp(score - tg_lse[r]);
                        float dp_raw = p - float(uint(y) == n0 + c);
                        if constexpr (FILTER) {
                            if (abs(dp_raw) >= filter_eps) tile_active = 1;
                        }
                        val = dp_raw * deriv * tg_dl[r];
                    }
                    sh.bwd.DPT[c][r] = val;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if constexpr (FILTER) {
            if (!tile_active) continue;
        }
        const uint sg_n_out = sg_m_idx * 32;
        const uint sg_d_out = sg_n_idx * 32;
        for (uint d0 = 0; d0 < D; d0 += 64) {
            simdgroup_matrix<float, 8, 8> dw_acc[4][4];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    dw_acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint mm = 0; mm < 32; mm += 16) {
                for (uint e = tid; e < 1024; e += 128) {
                    uint r = e >> 6, c = e & 63;
                    sh.bwd.scratch.Hs[r][c] = (m0 + mm + r < M && d0 + c < D) ? float(h[size_t(m0 + mm + r) * D + d0 + c]) : 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 16; kk += 8) {
                    simdgroup_matrix<float, 8, 8> ma[4], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        simdgroup_load(ma[i], &sh.bwd.DPT[sg_n_out + i * 8][mm + kk], 36);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.bwd.scratch.Hs[kk][sg_d_out + j * 8], 68);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(dw_acc[i][j], ma[i], mb[j], dw_acc[i][j]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint i = 0; i < 4; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_store(dw_acc[i][j], &sh.bwd.scratch.Cs[sg_m_idx * 8][sg_d_out + j * 8], 64);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = tid; e < 1024; e += 128) {
                    uint lr = e >> 6, c = e & 63;
                    uint r = (lr >> 3) * 32 + i * 8 + (lr & 7);
                    if (n0 + r < V && d0 + c < D) {
                        size_t idx = size_t(r) * D + d0 + c;
                        dw_out[idx] = first_write ? T(sh.bwd.scratch.Cs[lr][c])
                                                  : T(float(dw_out[idx]) + sh.bwd.scratch.Cs[lr][c]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        first_write = false;
    }
    if (tid == ~0u && float(dep[0]) == 1.0f) dw_out[0] = T(0);
'''


@lru_cache(maxsize=1)
def _kernels():
    def mk(name, ins, outs, src):
        return mx.fast.metal_kernel(
            name='metallic_cce_' + name, input_names=ins, output_names=outs,
            source=src, header=_HDR, compile_options={'math_mode': 'safe'},
        )
    return (
        mk('fwd_blocks_bf16', ['h', 'w', 'ids', 'cap'], ['pairs'], _FWD_BLOCKS_BF16),
        mk('fwd_blocks_f16', ['h', 'w', 'ids', 'cap'], ['pairs'], _FWD_BLOCKS_F16),
        mk('fwd_blocks_f32', ['h', 'w', 'ids', 'cap'], ['pairs'], _FWD_BLOCKS_F32),
        mk('fwd_rows', ['h', 'w', 'ids', 'pairs', 'cap'], ['loss', 'lse'], _FWD_ROWS),
        mk('bwd_dh_bf16', ['h', 'w', 'ids', 'lse', 'dloss', 'cap', 'filter_eps'], ['dh_part'], _BWD_DH_BF16),
        mk('bwd_dh_f16', ['h', 'w', 'ids', 'lse', 'dloss', 'cap', 'filter_eps'], ['dh_part'], _BWD_DH_F16),
        mk('bwd_dh_f32', ['h', 'w', 'ids', 'lse', 'dloss', 'cap', 'filter_eps'], ['dh_part'], _BWD_DH_F32),
        mk('bwd_dw_bf16', ['h', 'w', 'ids', 'lse', 'dloss', 'cap', 'filter_eps', 'dep'], ['dw'], _BWD_DW_BF16),
        mk('bwd_dw_f16', ['h', 'w', 'ids', 'lse', 'dloss', 'cap', 'filter_eps', 'dep'], ['dw'], _BWD_DW_F16),
        mk('bwd_dw_f32', ['h', 'w', 'ids', 'lse', 'dloss', 'cap', 'filter_eps', 'dep'], ['dw'], _BWD_DW_F32),
    )


def _choose_sv(rows, dim, nblocks, bm):
    mblocks = (rows + bm - 1) // bm
    sv = max(1, min(32, nblocks, (128 + mblocks - 1) // max(1, mblocks)))
    max_sv = max(1, (64 * 2**20) // max(1, rows * dim * 4))
    return min(sv, max_sv)


@lru_cache(maxsize=32)
def _op(softcap, filter_eps):
    fb_bf, fb_f16, fb_f32, fr, dh_bf, dh_f16, dh_f32, dw_bf, dw_f16, dw_f32 = _kernels()
    cap = mx.array(softcap, mx.float32)
    feps = mx.array(filter_eps, mx.float32)
    spec = [('SOFT', bool(softcap))]
    bwd_spec = [('SOFT', bool(softcap)), ('FILTER', filter_eps > 0.0)]

    @mx.custom_function
    def calculate(h, w, ids):
        rows, _ = h.shape
        vocab = w.shape[0]
        nchunks = (vocab + 255) // 256
        if h.dtype == mx.bfloat16 or h.dtype == mx.float16:
            mblocks = (rows + 63) // 64
            fb = fb_bf if h.dtype == mx.bfloat16 else fb_f16
            pairs = fb(
                inputs=[h, w, ids, cap], template=spec,
                grid=(nchunks * 128, mblocks, 1), threadgroup=(128, 1, 1),
                output_shapes=[(rows, nchunks, 2)], output_dtypes=[mx.float32],
            )[0]
        else:
            mblocks = (rows + 31) // 32
            pairs = fb_f32(
                inputs=[h, w, ids, cap], template=spec,
                grid=(nchunks * 128, mblocks, 1), threadgroup=(128, 1, 1),
                output_shapes=[(rows, nchunks, 2)], output_dtypes=[mx.float32],
            )[0]
        loss, lse = fr(
            inputs=[h, w, ids, pairs, cap], template=spec + [('T', h.dtype)],
            grid=(256, rows, 1), threadgroup=(256, 1, 1),
            output_shapes=[(rows,), (rows,)], output_dtypes=[mx.float32, mx.float32],
        )
        return loss, lse

    @calculate.vjp
    def backward(primals, cotangents, outputs):
        h, w, ids = primals
        lse = outputs[1]
        dloss = cotangents[0]
        rows, dim = h.shape
        vocab = w.shape[0]
        nblocks = (vocab + 63) // 64
        if h.dtype == mx.bfloat16 or h.dtype == mx.float16:
            bm = 64
            mblocks = (rows + bm - 1) // bm
            sv = _choose_sv(rows, dim, nblocks, bm)
            dh_k = dh_bf if h.dtype == mx.bfloat16 else dh_f16
            dw_k = dw_bf if h.dtype == mx.bfloat16 else dw_f16
            dh_part = dh_k(
                inputs=[h, w, ids, lse, dloss, cap, feps], template=bwd_spec,
                grid=(sv * 128, mblocks, 1), threadgroup=(128, 1, 1),
                output_shapes=[(sv, rows, dim)], output_dtypes=[mx.float32],
            )[0]
            dh = (dh_part[0] if sv == 1 else dh_part.sum(axis=0)).astype(h.dtype)
            # Order dW strictly after dH so dh_part frees first and bwd_dh/bwd_dw never contend on SLC/cores.
            # When W is frozen (LoRA), MLX's lazy graph still prunes dw completely.
            dw = dw_k(
                inputs=[h, w, ids, lse, dloss, cap, feps, dh.reshape(-1)[:1]], template=bwd_spec,
                grid=(nblocks * 128, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(vocab, dim)], output_dtypes=[w.dtype],
            )[0]
        else:
            bm = 32
            mblocks = (rows + bm - 1) // bm
            sv = _choose_sv(rows, dim, nblocks, bm)
            dh_part = dh_f32(
                inputs=[h, w, ids, lse, dloss, cap, feps], template=bwd_spec,
                grid=(sv * 128, mblocks, 1), threadgroup=(128, 1, 1),
                output_shapes=[(sv, rows, dim)], output_dtypes=[mx.float32],
            )[0]
            dh = (dh_part[0] if sv == 1 else dh_part.sum(axis=0)).astype(h.dtype)
            dw = dw_f32(
                inputs=[h, w, ids, lse, dloss, cap, feps, dh.reshape(-1)[:1]], template=bwd_spec + [('T', w.dtype)],
                grid=(nblocks * 128, 1, 1), threadgroup=(128, 1, 1),
                output_shapes=[(vocab, dim)], output_dtypes=[w.dtype],
            )[0]
        return dh, dw, mx.zeros_like(ids)

    return calculate


def reference(hidden, weight, targets, softcap=0.0):
    """Differentiable FP32-projected MLX reference with the same masking contract."""
    logits = hidden.astype(mx.float32) @ weight.astype(mx.float32).T
    return _ce_reference(logits, targets, softcap)


def linear_cross_entropy(hidden, weight, targets, softcap=0.0, *, filter_eps=0.0):
    """Per-token FP32 cross-entropy of (hidden @ weight.T) without materializing [..., V] logits.

    Inputs:
      hidden: [..., D] in BF16, FP16, or FP32
      weight: [V, D] matching hidden.dtype
      targets: [...] int32 class IDs; values outside [0, V) are masked to zero loss/gradient
      softcap: finite >= 0 (0 disables logit softcapping)
      filter_eps: optional backward gradient-filtering threshold (default 0.0 = exact;
          when > 0, skips backward tiles where max |p - one_hot| < filter_eps, per
          Wijmans et al., arXiv:2411.09009 §3.2)

    Uses fused Metal tiled kernels on an active Metal GPU; falls back to the FP32
    reference on CPU or empty inputs. First-order reverse-mode only.
    """
    if hidden.ndim < 1 or weight.ndim != 2 or weight.shape[0] == 0 or hidden.shape[-1] == 0:
        raise ValueError('expected hidden [..., D>0] and weight [V>0, D]')
    if hidden.shape[-1] != weight.shape[1] or hidden.shape[:-1] != targets.shape:
        raise ValueError('hidden, weight and target dimensions do not match')
    if targets.dtype != mx.int32 or hidden.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise TypeError('expected int32 targets and FP16, BF16 or FP32 hidden/weight')
    if weight.dtype != hidden.dtype:
        raise TypeError('hidden and weight dtypes must match')
    softcap = float(softcap)
    if not math.isfinite(softcap) or softcap < 0:
        raise ValueError('softcap must be finite and >= 0 (0 disables)')
    filter_eps = float(filter_eps)
    if not math.isfinite(filter_eps) or filter_eps < 0:
        raise ValueError('filter_eps must be finite and >= 0 (0 disables)')
    if not targets.size or mx.default_device() != mx.Device(mx.gpu) or not mx.metal.is_available():
        return reference(hidden, weight, targets, softcap)
    dim = hidden.shape[-1]
    losses, _ = _op(softcap, filter_eps)(hidden.reshape(-1, dim), weight, targets.reshape(-1))
    return losses.reshape(targets.shape)


# ---------------------------------------------------------------------------
# Fused Quantized-Head Cut Cross-Entropy (QLoRA CCE, 2/4/8-bit affine heads)
# ---------------------------------------------------------------------------

def _q_unpack_store(bits: int, dst_type: str, dst_expr: str) -> str:
    """Emit Metal code unpacking one uint32 ``word`` with float ``sc``, ``bi`` into ``dst_expr``."""
    if bits == 4:
        return f"""
            const uchar4 b4 = as_type<uchar4>(word);
            const float4 lo = fma(float4(b4 & uchar4(0x0Fu)), sc, bi);
            const float4 hi = fma(float4(b4 >> 4), sc, bi);
            {dst_expr}[0] = {dst_type}(lo.x); {dst_expr}[1] = {dst_type}(hi.x);
            {dst_expr}[2] = {dst_type}(lo.y); {dst_expr}[3] = {dst_type}(hi.y);
            {dst_expr}[4] = {dst_type}(lo.z); {dst_expr}[5] = {dst_type}(hi.z);
            {dst_expr}[6] = {dst_type}(lo.w); {dst_expr}[7] = {dst_type}(hi.w);"""
    if bits == 8:
        return f"""
            const uchar4 b4 = as_type<uchar4>(word);
            const float4 v = fma(float4(b4), sc, bi);
            {dst_expr}[0] = {dst_type}(v.x); {dst_expr}[1] = {dst_type}(v.y);
            {dst_expr}[2] = {dst_type}(v.z); {dst_expr}[3] = {dst_type}(v.w);"""
    if bits == 2:
        return f"""
            const uchar4 b4 = as_type<uchar4>(word);
            const float4 v0 = fma(float4(b4 & uchar4(0x03u)), sc, bi);
            const float4 v1 = fma(float4((b4 >> 2) & uchar4(0x03u)), sc, bi);
            const float4 v2 = fma(float4((b4 >> 4) & uchar4(0x03u)), sc, bi);
            const float4 v3 = fma(float4(b4 >> 6), sc, bi);
            {dst_expr}[0]  = {dst_type}(v0.x); {dst_expr}[1]  = {dst_type}(v1.x);
            {dst_expr}[2]  = {dst_type}(v2.x); {dst_expr}[3]  = {dst_type}(v3.x);
            {dst_expr}[4]  = {dst_type}(v0.y); {dst_expr}[5]  = {dst_type}(v1.y);
            {dst_expr}[6]  = {dst_type}(v2.y); {dst_expr}[7]  = {dst_type}(v3.y);
            {dst_expr}[8]  = {dst_type}(v0.z); {dst_expr}[9]  = {dst_type}(v1.z);
            {dst_expr}[10] = {dst_type}(v2.z); {dst_expr}[11] = {dst_type}(v3.z);
            {dst_expr}[12] = {dst_type}(v0.w); {dst_expr}[13] = {dst_type}(v1.w);
            {dst_expr}[14] = {dst_type}(v2.w); {dst_expr}[15] = {dst_type}(v3.w);"""
    raise ValueError(f'unsupported bits: {bits}')


def _q_zero_store(vals_per_word: int, dst_type: str, dst_expr: str) -> str:
    return ' '.join(f'{dst_expr}[{i}] = {dst_type}(0);' for i in range(vals_per_word))


def _q_load_bs_snippet(bits: int, gs: int, dst_type: str) -> str:
    """De-quantize a [64, 16] slice of W into sh.mm.Bs[64][24 or 20] (128 threads)."""
    vals_per_word = 32 // bits
    words_per_bk = 16 // vals_per_word
    total_words = 64 * words_per_bk
    unpack = _q_unpack_store(bits, dst_type, 'dst')
    zero = _q_zero_store(vals_per_word, dst_type, 'dst')
    return f"""
            {{
                const uint WPR = w_shape[1], NG = scales_shape[1];
                const uint g = d0 / {gs}u;
                const uint w_d0 = d0 / {vals_per_word}u;
                #pragma clang loop unroll(full)
                for (uint e = tid; e < {total_words}u; e += 128u) {{
                    const uint r = e / {words_per_bk}u;
                    const uint wl = e - r * {words_per_bk}u;
                    const uint c = wl * {vals_per_word}u;
                    threadgroup {dst_type}* dst = &sh.mm.Bs[r][c];
                    if (n0 + r < V) {{
                        const size_t row_idx = size_t(n0 + r);
                        const uint32_t word = w[row_idx * WPR + w_d0 + wl];
                        const float sc = float(scales[row_idx * NG + g]);
                        const float bi = float(biases[row_idx * NG + g]);
                        {unpack}
                    }} else {{
                        {zero}
                    }}
                }}
            }}"""


def _q_load_ws_snippet(bits: int, gs: int, rows: int, dst_type: str) -> str:
    """De-quantize a [rows, 64] slice of W into sh.bwd.scratch.Ws[rows][72 or 68] (128 threads)."""
    vals_per_word = 32 // bits
    words_per_64 = 64 // vals_per_word
    total_words = rows * words_per_64
    unpack = _q_unpack_store(bits, dst_type, 'dst')
    zero = _q_zero_store(vals_per_word, dst_type, 'dst')
    return f"""
                {{
                    const uint WPR = w_shape[1], NG = scales_shape[1];
                    const uint w_d0 = d0 / {vals_per_word}u;
                    #pragma clang loop unroll(full)
                    for (uint e = tid; e < {total_words}u; e += 128u) {{
                        const uint r = e / {words_per_64}u;
                        const uint wl = e - r * {words_per_64}u;
                        const uint c = wl * {vals_per_word}u;
                        threadgroup {dst_type}* dst = &sh.bwd.scratch.Ws[r][c];
                        if (n0 + nn + r < V && d0 + c < D) {{
                            const size_t row_idx = size_t(n0 + nn + r);
                            const uint g = (d0 + c) / {gs}u;
                            const uint32_t word = w[row_idx * WPR + w_d0 + wl];
                            const float sc = float(scales[row_idx * NG + g]);
                            const float bi = float(biases[row_idx * NG + g]);
                            {unpack}
                        }} else {{
                            {zero}
                        }}
                    }}
                }}"""


def _q_fwd_rows_source(bits: int, gs: int) -> str:
    """Build Stage-2 forward source collapsing chunk (m, z) + FP32 target dot H[row] . dequant(W[y])."""
    vals_per_word = 32 // bits
    if bits == 4:
        dot_step = """
            const uchar4 b4 = as_type<uchar4>(word);
            const float4 lo = fma(float4(b4 & uchar4(0x0Fu)), sc, bi);
            const float4 hi = fma(float4(b4 >> 4), sc, bi);
            dot += float(hr[d_base + 0]) * lo.x + float(hr[d_base + 1]) * hi.x
                 + float(hr[d_base + 2]) * lo.y + float(hr[d_base + 3]) * hi.y
                 + float(hr[d_base + 4]) * lo.z + float(hr[d_base + 5]) * hi.z
                 + float(hr[d_base + 6]) * lo.w + float(hr[d_base + 7]) * hi.w;"""
    elif bits == 8:
        dot_step = """
            const uchar4 b4 = as_type<uchar4>(word);
            const float4 v = fma(float4(b4), sc, bi);
            dot += float(hr[d_base + 0]) * v.x + float(hr[d_base + 1]) * v.y
                 + float(hr[d_base + 2]) * v.z + float(hr[d_base + 3]) * v.w;"""
    else:  # bits == 2
        dot_step = """
            const uchar4 b4 = as_type<uchar4>(word);
            const float4 v0 = fma(float4(b4 & uchar4(0x03u)), sc, bi);
            const float4 v1 = fma(float4((b4 >> 2) & uchar4(0x03u)), sc, bi);
            const float4 v2 = fma(float4((b4 >> 4) & uchar4(0x03u)), sc, bi);
            const float4 v3 = fma(float4(b4 >> 6), sc, bi);
            dot += float(hr[d_base + 0])  * v0.x + float(hr[d_base + 1])  * v1.x
                 + float(hr[d_base + 2])  * v2.x + float(hr[d_base + 3])  * v3.x
                 + float(hr[d_base + 4])  * v0.y + float(hr[d_base + 5])  * v1.y
                 + float(hr[d_base + 6])  * v2.y + float(hr[d_base + 7])  * v3.y
                 + float(hr[d_base + 8])  * v0.z + float(hr[d_base + 9])  * v1.z
                 + float(hr[d_base + 10]) * v2.z + float(hr[d_base + 11]) * v3.z
                 + float(hr[d_base + 12]) * v0.w + float(hr[d_base + 13]) * v1.w
                 + float(hr[d_base + 14]) * v2.w + float(hr[d_base + 15]) * v3.w;"""

    return f"""
    const uint row = threadgroup_position_in_grid.y;
    const uint t = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint n = pairs_shape[1], V = w_shape[0], D = h_shape[1], WPR = w_shape[1], NG = scales_shape[1];
    const int y = ids[row];
    if (uint(y) >= V) {{
        if (t == 0) {{ loss[row] = 0.0f; lse[row] = 0.0f; }}
        return;
    }}
    const auto p = pairs + size_t(row) * n * 2;
    threadgroup float scratch[8];

    float m = -INFINITY;
    for (uint j = t; j < n; j += 256) m = max(m, p[2 * j]);
    m = simd_max(m);
    if (lane == 0) scratch[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = simd_max(lane < 8 ? scratch[lane] : -INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float z = 0.0f;
    for (uint j = t; j < n; j += 256) z += p[2 * j + 1] * metal::precise::exp(p[2 * j] - m);
    z = simd_sum(z);
    if (lane == 0) scratch[sg] = z;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_z = 0.0f;
    if (sg == 0) total_z = simd_sum(lane < 8 ? scratch[lane] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto hr = h + size_t(row) * D;
    auto wy = w + size_t(uint(y)) * WPR;
    auto sy = scales + size_t(uint(y)) * NG;
    auto by = biases + size_t(uint(y)) * NG;
    float dot = 0.0f;
    for (uint wi = t; wi < WPR; wi += 256u) {{
        const uint d_base = wi * {vals_per_word}u;
        const uint g = d_base / {gs}u;
        const float sc = float(sy[g]);
        const float bi = float(by[g]);
        const uint32_t word = wy[wi];
        {dot_step}
    }}
    dot = simd_sum(dot);
    if (lane == 0) scratch[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {{
        dot = simd_sum(lane < 8 ? scratch[lane] : 0.0f);
        if (lane == 0) {{
            const float row_lse = m + metal::precise::log(total_z);
            loss[row] = row_lse - cap_value<SOFT>(dot, cap);
            lse[row] = row_lse;
        }}
    }}
    """


def _q_unpack16_snippet(bits: int, dtype_str: str, w_ptr_expr: str) -> str:
    """Emit Metal code loading 16 packed weights from ``w_ptr_expr`` and storing 4x {dtype_str}4 into ``dst``."""
    is_half = (dtype_str == 'half')
    sc_t = 'half' if is_half else 'float'
    v4_t = 'half4' if is_half else 'float4'

    def store4(offset: int, a: str, b: str, c: str, d: str) -> str:
        if is_half:
            return f"*reinterpret_cast<threadgroup half4*>(dst + {offset}) = half4({a}, {b}, {c}, {d});"
        return (
            f"*reinterpret_cast<threadgroup bfloat4*>(dst + {offset}) = "
            f"bfloat4(bfloat({a}), bfloat({b}), bfloat({c}), bfloat({d}));"
        )

    head = (
        f"const {sc_t} sc = {sc_t}(scales[row_idx * NG + g]);\n"
        f"const {sc_t} bi = {sc_t}(biases[row_idx * NG + g]);\n"
    )
    if bits == 4:
        return head + f"""
                const uint2 w2 = load_u2({w_ptr_expr});
                const uchar4 b0 = as_type<uchar4>(w2.x);
                const {v4_t} lo0 = fma({v4_t}(b0 & uchar4(0x0Fu)), sc, bi);
                const {v4_t} hi0 = fma({v4_t}(b0 >> 4), sc, bi);
                {store4(0, 'lo0.x', 'hi0.x', 'lo0.y', 'hi0.y')}
                {store4(4, 'lo0.z', 'hi0.z', 'lo0.w', 'hi0.w')}
                const uchar4 b1 = as_type<uchar4>(w2.y);
                const {v4_t} lo1 = fma({v4_t}(b1 & uchar4(0x0Fu)), sc, bi);
                const {v4_t} hi1 = fma({v4_t}(b1 >> 4), sc, bi);
                {store4(8, 'lo1.x', 'hi1.x', 'lo1.y', 'hi1.y')}
                {store4(12, 'lo1.z', 'hi1.z', 'lo1.w', 'hi1.w')}"""
    if bits == 8:
        return head + f"""
                const uint4 w4 = load_u4({w_ptr_expr});
                const {v4_t} v0 = fma({v4_t}(as_type<uchar4>(w4.x)), sc, bi);
                const {v4_t} v1 = fma({v4_t}(as_type<uchar4>(w4.y)), sc, bi);
                const {v4_t} v2 = fma({v4_t}(as_type<uchar4>(w4.z)), sc, bi);
                const {v4_t} v3 = fma({v4_t}(as_type<uchar4>(w4.w)), sc, bi);
                {store4(0, 'v0.x', 'v0.y', 'v0.z', 'v0.w')}
                {store4(4, 'v1.x', 'v1.y', 'v1.z', 'v1.w')}
                {store4(8, 'v2.x', 'v2.y', 'v2.z', 'v2.w')}
                {store4(12, 'v3.x', 'v3.y', 'v3.z', 'v3.w')}"""
    if bits == 2:
        return head + f"""
                const uint32_t w0 = *({w_ptr_expr});
                const uchar4 b0 = as_type<uchar4>(w0);
                const {v4_t} v0 = fma({v4_t}(b0 & uchar4(0x03u)), sc, bi);
                const {v4_t} v1 = fma({v4_t}((b0 >> 2) & uchar4(0x03u)), sc, bi);
                const {v4_t} v2 = fma({v4_t}((b0 >> 4) & uchar4(0x03u)), sc, bi);
                const {v4_t} v3 = fma({v4_t}(b0 >> 6), sc, bi);
                {store4(0, 'v0.x', 'v1.x', 'v2.x', 'v3.x')}
                {store4(4, 'v0.y', 'v1.y', 'v2.y', 'v3.y')}
                {store4(8, 'v0.z', 'v1.z', 'v2.z', 'v3.z')}
                {store4(12, 'v0.w', 'v1.w', 'v2.w', 'v3.w')}"""
    raise ValueError(f'unsupported bits: {bits}')


def _q_zero16_snippet(dtype_str: str) -> str:
    vec_t = f"{dtype_str}4"
    return (
        f"*reinterpret_cast<threadgroup {vec_t}*>(dst + 0) = {vec_t}(0);\n"
        f"                *reinterpret_cast<threadgroup {vec_t}*>(dst + 4) = {vec_t}(0);\n"
        f"                *reinterpret_cast<threadgroup {vec_t}*>(dst + 8) = {vec_t}(0);\n"
        f"                *reinterpret_cast<threadgroup {vec_t}*>(dst + 12) = {vec_t}(0);"
    )


def _q_fwd_16_source(bits: int, gs: int, dtype_str: str) -> str:
    """Vectorized BK=32 16-bit (bfloat/half) quantized forward blocks with register-direct online LSE."""
    stride = 40 if dtype_str == 'bfloat' else 32
    d_shift = {2: 4, 4: 3, 8: 2}[bits]
    w_step = 16 * bits // 32  # uint32 words per 16 weights (1, 2, or 4)
    unpack_bs = _q_unpack16_snippet(bits, dtype_str, f"w + row_idx * WPR + (d0 >> {d_shift}) + b_hc * {w_step}u")
    zero16 = _q_zero16_snippet(dtype_str)
    return f'''
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint M = h_shape[0], V = w_shape[0], D = h_shape[1], WPR = w_shape[1], NG = scales_shape[1];
    const uint m0 = threadgroup_position_in_grid.y * 64u;
    const uint v_chunk = threadgroup_position_in_grid.x;
    const uint nchunks = (V + 255u) / 256u;

    threadgroup uint any_valid;
    if (tid == 0) any_valid = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u && m0 + tid < M && uint(ids[m0 + tid]) < V) any_valid = 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!any_valid) {{
        if (tid < 64u && m0 + tid < M) {{
            size_t off = (size_t(m0 + tid) * nchunks + v_chunk) * 2u;
            pairs[off] = -INFINITY;
            pairs[off + 1u] = 0.0f;
        }}
        return;
    }}

    const uint sg_m_idx = sg >> 1;
    const uint sg_n_idx = sg & 1u;
    const uint sg_m = sg_m_idx * 32u;
    const uint sg_n = sg_n_idx * 32u;
    const uint mat_row = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    const uint col = ((lane & 1u) << 1) | ((lane & 8u) >> 1);

    union Shared {{
        struct {{
            {dtype_str} As[64][{stride}];
            {dtype_str} Bs[64][{stride}];
        }} mm;
        struct {{
            float m[2][64];
            float z[2][64];
        }} red;
    }};
    threadgroup Shared sh;

    float row_m[4] = {{-INFINITY, -INFINITY, -INFINITY, -INFINITY}};
    float row_z[4] = {{0.0f, 0.0f, 0.0f, 0.0f}};

    const bool full_m = (m0 + 64u <= M);
    const uint ar0 = tid >> 2, ac0 = (tid & 3u) * 8u;
    auto hp0 = h + size_t(m0 + ar0) * D + ac0;
    auto hp1 = h + size_t(m0 + ar0 + 32u) * D + ac0;
    threadgroup uint4* ad0 = reinterpret_cast<threadgroup uint4*>(&sh.mm.As[ar0][ac0]);
    threadgroup uint4* ad1 = reinterpret_cast<threadgroup uint4*>(&sh.mm.As[ar0 + 32u][ac0]);
    const uint br = tid >> 1, b_hc = tid & 1u;
    threadgroup {dtype_str}* b_dst = &sh.mm.Bs[br][b_hc * 16u];

    for (uint nl = 0; nl < 4u; ++nl) {{
        const uint n0 = (v_chunk * 4u + nl) * 64u;
        if (n0 >= V) break;
        const bool full_n = (n0 + 64u <= V);

        simdgroup_matrix<float, 8, 8> acc[4][4];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j)
                acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint d0 = 0; d0 < D; d0 += 32u) {{
            if (full_m) {{
                *ad0 = load_u4(hp0 + d0);
                *ad1 = load_u4(hp1 + d0);
            }} else {{
                for (uint e = tid; e < 2048u; e += 128u) {{
                    uint r = e >> 5, c = e & 31u;
                    sh.mm.As[r][c] = (m0 + r < M) ? {dtype_str}(h[size_t(m0 + r) * D + d0 + c]) : {dtype_str}(0);
                }}
            }}
            {{
                const uint g = d0 / {gs}u;
                threadgroup {dtype_str}* dst = b_dst;
                if (full_n || n0 + br < V) {{
                    const size_t row_idx = size_t(n0 + br);
                    {unpack_bs}
                }} else {{
                    {zero16}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32u; kk += 8u) {{
                simdgroup_matrix<{dtype_str}, 8, 8> ma[4], mb[4];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    simdgroup_load(ma[i], &sh.mm.As[sg_m + i * 8u][kk], {stride}u);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_load(mb[j], &sh.mm.Bs[sg_n + j * 8u][kk], {stride}u, 0, true);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {{
            float vals[8];
            float lm = -INFINITY;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {{
                const uint c0 = n0 + sg_n + j * 8u + col;
                float v0 = (full_n || c0 < V) ? cap_value<SOFT>(acc[i][j].thread_elements()[0], cap) : -INFINITY;
                float v1 = (full_n || c0 + 1u < V) ? cap_value<SOFT>(acc[i][j].thread_elements()[1], cap) : -INFINITY;
                vals[2 * j] = v0;
                vals[2 * j + 1] = v1;
                lm = max(lm, max(v0, v1));
            }}
            lm = max(lm, simd_shuffle_xor(lm, 1));
            lm = max(lm, simd_shuffle_xor(lm, 8));
            if (lm > -INFINITY) {{
                float new_m = max(row_m[i], lm);
                float lz = 0.0f;
                #pragma clang loop unroll(full)
                for (uint k = 0; k < 8; ++k) {{
                    float v = vals[k];
                    lz += (v > -INFINITY) ? metal::precise::exp(v - new_m) : 0.0f;
                }}
                lz += simd_shuffle_xor(lz, 1);
                lz += simd_shuffle_xor(lz, 8);
                row_z[i] = (row_m[i] == -INFINITY ? 0.0f : row_z[i] * metal::precise::exp(row_m[i] - new_m)) + lz;
                row_m[i] = new_m;
            }}
        }}
    }}

    if (col == 0u) {{
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {{
            uint r_tile = sg_m + i * 8u + mat_row;
            sh.red.m[sg_n_idx][r_tile] = row_m[i];
            sh.red.z[sg_n_idx][r_tile] = row_z[i];
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 64u && m0 + tid < M) {{
        float m0_v = sh.red.m[0][tid], z0_v = sh.red.z[0][tid];
        float m1_v = sh.red.m[1][tid], z1_v = sh.red.z[1][tid];
        float nm = max(m0_v, m1_v);
        float nz = 0.0f;
        if (nm > -INFINITY) {{
            if (m0_v > -INFINITY) nz += z0_v * metal::precise::exp(m0_v - nm);
            if (m1_v > -INFINITY) nz += z1_v * metal::precise::exp(m1_v - nm);
        }}
        size_t off = (size_t(m0 + tid) * nchunks + v_chunk) * 2u;
        pairs[off] = nm;
        pairs[off + 1u] = nz;
    }}
'''


def _q_bwd_dh_16_source(bits: int, gs: int, dtype_str: str) -> str:
    """Vectorized BK=32 16-bit (bfloat/half) quantized backward dH (row-scaled half MMA for FP16)."""
    stride = 40 if dtype_str == 'bfloat' else 32
    d_shift = {2: 4, 4: 3, 8: 2}[bits]
    w_step = 16 * bits // 32
    unpack_bs = _q_unpack16_snippet(bits, dtype_str, f"w + row_idx * WPR + (d0 >> {d_shift}) + b_hc * {w_step}u")
    unpack_ws = _q_unpack16_snippet(bits, dtype_str, f"w + row_idx * WPR + (d0 >> {d_shift}) + w_qc * {w_step}u")
    zero16 = _q_zero16_snippet(dtype_str)
    is_half = (dtype_str == 'half')

    if is_half:
        rmax_decl = "threadgroup float tg_rmax[2][64];"
        dp_stage = '''
        bool local_active = false;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const uint r = sg_m + i * 8u + mat_row;
            const int y = tg_ids[r];
            const bool row_valid = (uint(y) < V);
            const float row_lse = tg_lse[r];
            const float row_dl = tg_dl[r];
            float rmax = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                const uint c0 = n0 + sg_n + j * 8u + col;
                float v0 = 0.0f, v1 = 0.0f;
                if (row_valid) {
                    if (full_n || c0 < V) {
                        float raw = acc[i][j].thread_elements()[0];
                        float score = raw, deriv = 1.0f;
                        if constexpr (SOFT) {
                            float th = metal::precise::tanh(raw / cap);
                            score = th * cap; deriv = 1.0f - th * th;
                        }
                        float dp_raw = metal::precise::exp(score - row_lse) - float(uint(y) == c0);
                        if constexpr (FILTER) {
                            if (abs(dp_raw) >= filter_eps) local_active = true;
                        }
                        v0 = dp_raw * deriv * row_dl;
                    }
                    if (full_n || c0 + 1u < V) {
                        float raw = acc[i][j].thread_elements()[1];
                        float score = raw, deriv = 1.0f;
                        if constexpr (SOFT) {
                            float th = metal::precise::tanh(raw / cap);
                            score = th * cap; deriv = 1.0f - th * th;
                        }
                        float dp_raw = metal::precise::exp(score - row_lse) - float(uint(y) == (c0 + 1u));
                        if constexpr (FILTER) {
                            if (abs(dp_raw) >= filter_eps) local_active = true;
                        }
                        v1 = dp_raw * deriv * row_dl;
                    }
                }
                acc[i][j].thread_elements()[0] = v0;
                acc[i][j].thread_elements()[1] = v1;
                rmax = max(rmax, max(abs(v0), abs(v1)));
            }
            rmax = max(rmax, simd_shuffle_xor(rmax, 1));
            rmax = max(rmax, simd_shuffle_xor(rmax, 8));
            if (col == 0u) tg_rmax[sg_n_idx][r] = rmax;
        }
        if constexpr (FILTER) {
            if (simd_any(local_active)) tile_active = 1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (FILTER) {
            if (!tile_active) continue;
        }

        float inv_sc[4];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const uint r = sg_m + i * 8u + mat_row;
            float rmax = max(tg_rmax[0][r], tg_rmax[1][r]);
            bool ok = (rmax > 1e-30f && isfinite(rmax));
            float sc = ok ? (512.0f / rmax) : 0.0f;
            inv_sc[i] = ok ? (rmax * (1.0f / 512.0f)) : 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                uint cl = sg_n + j * 8u + col;
                *reinterpret_cast<threadgroup half2*>(&sh.bwd.DP[r][cl]) =
                    half2(half(acc[i][j].thread_elements()[0] * sc), half(acc[i][j].thread_elements()[1] * sc));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);'''
        p2_init = '''
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i)
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);'''
        p2_store = '''
            if (full_m && full_d) {
                if (first_write) {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        const float isc = inv_sc[i];
                        device float* rp = dh_out + size_t(sg_m + i * 8u + mat_row) * D + d0 + sg_n + col;
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            *reinterpret_cast<device float2*>(rp + j * 8u) =
                                float2(acc[i][j].thread_elements()[0] * isc, acc[i][j].thread_elements()[1] * isc);
                    }
                } else {
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i) {
                        const float isc = inv_sc[i];
                        device float* rp = dh_out + size_t(sg_m + i * 8u + mat_row) * D + d0 + sg_n + col;
                        float2 c0 = *reinterpret_cast<const device float2*>(rp + 0u);
                        float2 c1 = *reinterpret_cast<const device float2*>(rp + 8u);
                        float2 c2 = *reinterpret_cast<const device float2*>(rp + 16u);
                        float2 c3 = *reinterpret_cast<const device float2*>(rp + 24u);
                        *reinterpret_cast<device float2*>(rp + 0u)  = fma(float2(acc[i][0].thread_elements()[0], acc[i][0].thread_elements()[1]), isc, c0);
                        *reinterpret_cast<device float2*>(rp + 8u)  = fma(float2(acc[i][1].thread_elements()[0], acc[i][1].thread_elements()[1]), isc, c1);
                        *reinterpret_cast<device float2*>(rp + 16u) = fma(float2(acc[i][2].thread_elements()[0], acc[i][2].thread_elements()[1]), isc, c2);
                        *reinterpret_cast<device float2*>(rp + 24u) = fma(float2(acc[i][3].thread_elements()[0], acc[i][3].thread_elements()[1]), isc, c3);
                    }
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) {
                    uint r = sg_m + i * 8u + mat_row;
                    if (m0 + r < M) {
                        const float isc = inv_sc[i];
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j) {
                            uint c = d0 + sg_n + j * 8u + col;
                            if (c < D) {
                                size_t idx = size_t(r) * D + c;
                                float v = acc[i][j].thread_elements()[0] * isc;
                                dh_out[idx] = first_write ? v : (dh_out[idx] + v);
                            }
                            if (c + 1u < D) {
                                size_t idx = size_t(r) * D + c + 1u;
                                float v = acc[i][j].thread_elements()[1] * isc;
                                dh_out[idx] = first_write ? v : (dh_out[idx] + v);
                            }
                        }
                    }
                }
            }'''
    else:
        rmax_decl = ""
        dp_stage = '''
        bool local_active = false;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            const uint r = sg_m + i * 8u + mat_row;
            const int y = tg_ids[r];
            const bool row_valid = (uint(y) < V);
            const float row_lse = tg_lse[r];
            const float row_dl = tg_dl[r];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                const uint cl = sg_n + j * 8u + col;
                const uint c0 = n0 + cl;
                float v0 = 0.0f, v1 = 0.0f;
                if (row_valid) {
                    if (full_n || c0 < V) {
                        float raw = acc[i][j].thread_elements()[0];
                        float score = raw, deriv = 1.0f;
                        if constexpr (SOFT) {
                            float th = metal::precise::tanh(raw / cap);
                            score = th * cap; deriv = 1.0f - th * th;
                        }
                        float dp_raw = metal::precise::exp(score - row_lse) - float(uint(y) == c0);
                        if constexpr (FILTER) {
                            if (abs(dp_raw) >= filter_eps) local_active = true;
                        }
                        v0 = dp_raw * deriv * row_dl;
                    }
                    if (full_n || c0 + 1u < V) {
                        float raw = acc[i][j].thread_elements()[1];
                        float score = raw, deriv = 1.0f;
                        if constexpr (SOFT) {
                            float th = metal::precise::tanh(raw / cap);
                            score = th * cap; deriv = 1.0f - th * th;
                        }
                        float dp_raw = metal::precise::exp(score - row_lse) - float(uint(y) == (c0 + 1u));
                        if constexpr (FILTER) {
                            if (abs(dp_raw) >= filter_eps) local_active = true;
                        }
                        v1 = dp_raw * deriv * row_dl;
                    }
                }
                *reinterpret_cast<threadgroup bfloat2*>(&sh.bwd.DP[r][cl]) = bfloat2(bfloat(v0), bfloat(v1));
            }
        }
        if constexpr (FILTER) {
            if (simd_any(local_active)) tile_active = 1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (FILTER) {
            if (!tile_active) continue;
        }'''
        p2_init = '''
            if (!first_write && full_m && full_d) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(acc[i][j], dh_out + size_t(sg_m + i * 8u) * D + d0 + sg_n + j * 8u, D);
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);
            }'''
        p2_store = '''
            if (full_m && full_d) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_store(acc[i][j], dh_out + size_t(sg_m + i * 8u) * D + d0 + sg_n + j * 8u, D);
            } else {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i) {
                    uint r = sg_m + i * 8u + mat_row;
                    if (m0 + r < M) {
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j) {
                            uint c = d0 + sg_n + j * 8u + col;
                            if (c < D) {
                                size_t idx = size_t(r) * D + c;
                                dh_out[idx] = first_write ? acc[i][j].thread_elements()[0]
                                                          : (dh_out[idx] + acc[i][j].thread_elements()[0]);
                            }
                            if (c + 1u < D) {
                                size_t idx = size_t(r) * D + c + 1u;
                                dh_out[idx] = first_write ? acc[i][j].thread_elements()[1]
                                                          : (dh_out[idx] + acc[i][j].thread_elements()[1]);
                            }
                        }
                    }
                }
            }'''

    return f'''
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint m0 = threadgroup_position_in_grid.y * 64u;
    const uint sv = threadgroup_position_in_grid.x;
    const uint SV = threadgroups_per_grid.x;
    const uint M = h_shape[0], V = w_shape[0], D = h_shape[1], WPR = w_shape[1], NG = scales_shape[1];

    threadgroup uint any_valid;
    threadgroup int tg_ids[64];
    threadgroup float tg_lse[64];
    threadgroup float tg_dl[64];
    if (tid == 0) any_valid = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {{
        if (m0 + tid < M) {{
            int y = ids[m0 + tid];
            tg_ids[tid] = y;
            tg_lse[tid] = lse[m0 + tid];
            tg_dl[tid] = dloss[m0 + tid];
            if (uint(y) < V) any_valid = 1;
        }} else {{
            tg_ids[tid] = -1;
            tg_lse[tid] = 0.0f;
            tg_dl[tid] = 0.0f;
        }}
    }}
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* dh_out = dh_part + (size_t(sv) * M + m0) * D;
    const uint m_rows = min(64u, M - m0);
    if (!any_valid) {{
        for (uint e = tid; e < m_rows * D; e += 128u) dh_out[e] = 0.0f;
        return;
    }}

    const uint sg_m_idx = sg >> 1;
    const uint sg_n_idx = sg & 1u;
    const uint sg_m = sg_m_idx * 32u;
    const uint sg_n = sg_n_idx * 32u;
    const uint mat_row = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    const uint col = ((lane & 1u) << 1) | ((lane & 8u) >> 1);

    const uint nblocks = (V + 63u) / 64u;
    const uint per = (nblocks + SV - 1u) / SV;
    const uint b_start = sv * per;
    const uint b_end = min(nblocks, b_start + per);

    union Shared {{
        struct {{
            {dtype_str} As[64][{stride}];
            {dtype_str} Bs[64][{stride}];
        }} mm;
        struct {{
            {dtype_str} DP[64][72];
            {dtype_str} Ws[32][72];
        }} bwd;
    }};
    threadgroup Shared sh;
    {rmax_decl}
    threadgroup uint tile_active;

    const bool full_m = (m0 + 64u <= M);
    bool first_write = true;

    const uint ar0 = tid >> 2, ac0 = (tid & 3u) * 8u;
    auto hp0 = h + size_t(m0 + ar0) * D + ac0;
    auto hp1 = h + size_t(m0 + ar0 + 32u) * D + ac0;
    threadgroup uint4* ad0 = reinterpret_cast<threadgroup uint4*>(&sh.mm.As[ar0][ac0]);
    threadgroup uint4* ad1 = reinterpret_cast<threadgroup uint4*>(&sh.mm.As[ar0 + 32u][ac0]);
    const uint br = tid >> 1, b_hc = tid & 1u;
    threadgroup {dtype_str}* b_dst = &sh.mm.Bs[br][b_hc * 16u];
    const uint wr = tid >> 2, w_qc = tid & 3u;
    const uint wc = w_qc * 16u;
    threadgroup {dtype_str}* w_dst = &sh.bwd.Ws[wr][wc];

    for (uint b = b_start; b < b_end; ++b) {{
        const uint n0 = b * 64u;
        const bool full_n = (n0 + 64u <= V);
        if constexpr (FILTER) {{
            if (tid == 0) tile_active = 0;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        simdgroup_matrix<float, 8, 8> acc[4][4];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i)
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j)
                acc[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint d0 = 0; d0 < D; d0 += 32u) {{
            if (full_m) {{
                *ad0 = load_u4(hp0 + d0);
                *ad1 = load_u4(hp1 + d0);
            }} else {{
                for (uint e = tid; e < 2048u; e += 128u) {{
                    uint r = e >> 5, c = e & 31u;
                    sh.mm.As[r][c] = (m0 + r < M) ? {dtype_str}(h[size_t(m0 + r) * D + d0 + c]) : {dtype_str}(0);
                }}
            }}
            {{
                const uint g = d0 / {gs}u;
                threadgroup {dtype_str}* dst = b_dst;
                if (full_n || n0 + br < V) {{
                    const size_t row_idx = size_t(n0 + br);
                    {unpack_bs}
                }} else {{
                    {zero16}
                }}
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32u; kk += 8u) {{
                simdgroup_matrix<{dtype_str}, 8, 8> ma[4], mb[4];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    simdgroup_load(ma[i], &sh.mm.As[sg_m + i * 8u][kk], {stride}u);
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j)
                    simdgroup_load(mb[j], &sh.mm.Bs[sg_n + j * 8u][kk], {stride}u, 0, true);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 4; ++i)
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }}
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }}

        {dp_stage}

        for (uint d0 = 0; d0 < D; d0 += 64u) {{
            const bool full_d = (d0 + 64u <= D);
            {p2_init}

            for (uint nn = 0; nn < 64u; nn += 32u) {{
                {{
                    threadgroup {dtype_str}* dst = w_dst;
                    if (n0 + nn + wr < V && d0 + wc < D) {{
                        const size_t row_idx = size_t(n0 + nn + wr);
                        const uint g = (d0 + wc) / {gs}u;
                        {unpack_ws}
                    }} else {{
                        {zero16}
                    }}
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma clang loop unroll(full)
                for (uint kk = 0; kk < 32u; kk += 8u) {{
                    simdgroup_matrix<{dtype_str}, 8, 8> ma[4], mb[4];
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        simdgroup_load(ma[i], &sh.bwd.DP[sg_m + i * 8u][nn + kk], 72u);
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 4; ++j)
                        simdgroup_load(mb[j], &sh.bwd.Ws[kk][sg_n + j * 8u], 72u);
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 4; ++i)
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < 4; ++j)
                            simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }}

            {p2_store}
        }}
        first_write = false;
    }}

    if (first_write) {{
        for (uint e = tid; e < m_rows * D; e += 128u) dh_out[e] = 0.0f;
    }}
'''


@lru_cache(maxsize=None)
def _q_kernels(bits: int, gs: int):
    # Dedicated vectorized BK=32 16-bit kernels for BF16/FP16; template-substituted F32 kernels for FP32.
    bs_f32_target = """            for (uint e = tid; e < 1024; e += 128) {
                uint r = e >> 4, c = e & 15;
                sh.mm.Bs[r][c] = (n0 + r < V && d0 + c < D) ? float(w[size_t(n0 + r) * D + d0 + c]) : 0.0f;
            }"""
    bs_f32_bwd_target = """                for (uint e = tid; e < 1024; e += 128) {
                    uint r = e >> 4, c = e & 15;
                    sh.mm.Bs[r][c] = (n0 + r < V && d0 + c < D) ? float(w[size_t(n0 + r) * D + d0 + c]) : 0.0f;
                }"""
    ws_f32_target = """                for (uint e = tid; e < 1024; e += 128) {
                    uint r = e >> 6, c = e & 63;
                    sh.bwd.scratch.Ws[r][c] = (n0 + nn + r < V && d0 + c < D) ? float(w[size_t(n0 + nn + r) * D + d0 + c]) : 0.0f;
                }"""

    assert bs_f32_target in _FWD_BLOCKS_F32
    assert bs_f32_bwd_target in _BWD_DH_F32 and ws_f32_target in _BWD_DH_F32

    q_fwd_bf = _q_fwd_16_source(bits, gs, 'bfloat')
    q_fwd_f16 = _q_fwd_16_source(bits, gs, 'half')
    q_fwd_f32 = _FWD_BLOCKS_F32.replace(bs_f32_target, _q_load_bs_snippet(bits, gs, 'float'))
    q_fwd_rows = _q_fwd_rows_source(bits, gs)
    q_dh_bf = _q_bwd_dh_16_source(bits, gs, 'bfloat')
    q_dh_f16 = _q_bwd_dh_16_source(bits, gs, 'half')
    q_dh_f32 = (_BWD_DH_F32
                .replace(bs_f32_bwd_target, _q_load_bs_snippet(bits, gs, 'float'))
                .replace(ws_f32_target, _q_load_ws_snippet(bits, gs, 16, 'float')))

    def mk(name, ins, outs, src):
        return mx.fast.metal_kernel(
            name=f'metallic_qcce_{name}_b{bits}_g{gs}', input_names=ins, output_names=outs,
            source=src, header=_HDR, compile_options={'math_mode': 'safe'},
        )

    return (
        mk('fwd_blocks_bf16', ['h', 'w', 'scales', 'biases', 'ids', 'cap'], ['pairs'], q_fwd_bf),
        mk('fwd_blocks_f16', ['h', 'w', 'scales', 'biases', 'ids', 'cap'], ['pairs'], q_fwd_f16),
        mk('fwd_blocks_f32', ['h', 'w', 'scales', 'biases', 'ids', 'cap'], ['pairs'], q_fwd_f32),
        mk('fwd_rows', ['h', 'w', 'scales', 'biases', 'ids', 'pairs', 'cap'], ['loss', 'lse'], q_fwd_rows),
        mk('bwd_dh_bf16', ['h', 'w', 'scales', 'biases', 'ids', 'lse', 'dloss', 'cap', 'filter_eps'], ['dh_part'], q_dh_bf),
        mk('bwd_dh_f16', ['h', 'w', 'scales', 'biases', 'ids', 'lse', 'dloss', 'cap', 'filter_eps'], ['dh_part'], q_dh_f16),
        mk('bwd_dh_f32', ['h', 'w', 'scales', 'biases', 'ids', 'lse', 'dloss', 'cap', 'filter_eps'], ['dh_part'], q_dh_f32),
    )


@lru_cache(maxsize=64)
def _q_op(bits: int, gs: int, softcap: float, filter_eps: float):
    fb_bf, fb_f16, fb_f32, fr, dh_bf, dh_f16, dh_f32 = _q_kernels(bits, gs)
    cap = mx.array(softcap, mx.float32)
    feps = mx.array(filter_eps, mx.float32)
    spec = [('SOFT', bool(softcap))]
    bwd_spec = [('SOFT', bool(softcap)), ('FILTER', filter_eps > 0.0)]

    @mx.custom_function
    def calculate(h, w, scales, biases, ids):
        rows, _ = h.shape
        vocab = w.shape[0]
        nchunks = (vocab + 255) // 256
        if h.dtype == mx.bfloat16 or h.dtype == mx.float16:
            mblocks = (rows + 63) // 64
            fb = fb_bf if h.dtype == mx.bfloat16 else fb_f16
            pairs = fb(
                inputs=[h, w, scales, biases, ids, cap], template=spec,
                grid=(nchunks * 128, mblocks, 1), threadgroup=(128, 1, 1),
                output_shapes=[(rows, nchunks, 2)], output_dtypes=[mx.float32],
            )[0]
        else:
            mblocks = (rows + 31) // 32
            pairs = fb_f32(
                inputs=[h, w, scales, biases, ids, cap], template=spec,
                grid=(nchunks * 128, mblocks, 1), threadgroup=(128, 1, 1),
                output_shapes=[(rows, nchunks, 2)], output_dtypes=[mx.float32],
            )[0]
        loss, lse = fr(
            inputs=[h, w, scales, biases, ids, pairs, cap], template=spec + [('T', h.dtype)],
            grid=(256, rows, 1), threadgroup=(256, 1, 1),
            output_shapes=[(rows,), (rows,)], output_dtypes=[mx.float32, mx.float32],
        )
        return loss, lse

    @calculate.vjp
    def backward(primals, cotangents, outputs):
        h, w, scales, biases, ids = primals
        lse = outputs[1]
        dloss = cotangents[0]
        rows, dim = h.shape
        vocab = w.shape[0]
        nblocks = (vocab + 63) // 64
        if h.dtype == mx.bfloat16 or h.dtype == mx.float16:
            bm = 64
            mblocks = (rows + bm - 1) // bm
            sv = _choose_sv(rows, dim, nblocks, bm)
            dh_k = dh_bf if h.dtype == mx.bfloat16 else dh_f16
            dh_part = dh_k(
                inputs=[h, w, scales, biases, ids, lse, dloss, cap, feps], template=bwd_spec,
                grid=(sv * 128, mblocks, 1), threadgroup=(128, 1, 1),
                output_shapes=[(sv, rows, dim)], output_dtypes=[mx.float32],
            )[0]
        else:
            bm = 32
            mblocks = (rows + bm - 1) // bm
            sv = _choose_sv(rows, dim, nblocks, bm)
            dh_part = dh_f32(
                inputs=[h, w, scales, biases, ids, lse, dloss, cap, feps], template=bwd_spec,
                grid=(sv * 128, mblocks, 1), threadgroup=(128, 1, 1),
                output_shapes=[(sv, rows, dim)], output_dtypes=[mx.float32],
            )[0]
        dh = (dh_part[0] if sv == 1 else dh_part.sum(axis=0)).astype(h.dtype)
        return dh, mx.zeros_like(w), mx.zeros_like(scales), mx.zeros_like(biases), mx.zeros_like(ids)

    return calculate


def quantized_reference(hidden, weight, scales, biases, targets, *, group_size=64, bits=4, softcap=0.0):
    """Differentiable FP32-projected reference for an affine-quantized LM head."""
    w_f32 = mx.dequantize(
        weight, scales.astype(mx.float32), biases.astype(mx.float32), group_size=group_size, bits=bits,
    )
    logits = hidden.astype(mx.float32) @ w_f32.T
    return _ce_reference(logits, targets, softcap)


def quantized_linear_cross_entropy(
    hidden, weight, scales, biases, targets, *, group_size=64, bits=4, softcap=0.0, filter_eps=0.0,
):
    """Fused affine-quantized projection + cross-entropy for QLoRA without [..., V] logits.

    Inputs:
      hidden: [..., D] in BF16, FP16, or FP32 (D must be a positive multiple of group_size)
      weight: [V, D * bits // 32] uint32 packed affine-quantized weights (frozen)
      scales, biases: [V, D // group_size] matching hidden.dtype
      targets: [...] int32 class IDs; values outside [0, V) are masked to zero loss/gradient
      group_size: 32, 64, or 128
      bits: 2, 4, or 8
      softcap: finite >= 0 (0 disables logit softcapping)
      filter_eps: optional backward gradient-filtering threshold (default 0.0 = exact)

    First-order reverse-mode w.r.t. ``hidden`` (quantized head parameters are treated as frozen).
    """
    if bits not in _Q_SUPPORTED_BITS:
        raise ValueError('bits must be one of 2, 4, 8')
    if group_size not in _Q_SUPPORTED_GROUP_SIZES:
        raise ValueError('group_size must be one of 32, 64, 128')
    if hidden.ndim < 1 or weight.ndim != 2 or weight.shape[0] == 0 or hidden.shape[-1] == 0:
        raise ValueError('expected hidden [..., D>0] and weight [V>0, D*bits//32]')
    dim = hidden.shape[-1]
    vocab = weight.shape[0]
    if dim % group_size != 0 or weight.shape[1] != (dim * bits) // 32:
        raise ValueError('hidden and quantized weight shapes do not match group_size/bits')
    expected_g = (vocab, dim // group_size)
    if scales.shape != expected_g or biases.shape != expected_g or hidden.shape[:-1] != targets.shape:
        raise ValueError('scales, biases or target shapes do not match')
    if targets.dtype != mx.int32 or weight.dtype != mx.uint32:
        raise TypeError('expected int32 targets and uint32 quantized weights')
    if hidden.dtype not in (mx.float16, mx.bfloat16, mx.float32):
        raise TypeError('expected FP16, BF16 or FP32 hidden/scales/biases')
    if scales.dtype != hidden.dtype or biases.dtype != hidden.dtype:
        raise TypeError('hidden, scales and biases dtypes must match')
    softcap = float(softcap)
    if not math.isfinite(softcap) or softcap < 0:
        raise ValueError('softcap must be finite and >= 0 (0 disables)')
    filter_eps = float(filter_eps)
    if not math.isfinite(filter_eps) or filter_eps < 0:
        raise ValueError('filter_eps must be finite and >= 0 (0 disables)')
    if not targets.size or mx.default_device() != mx.Device(mx.gpu) or not mx.metal.is_available():
        return quantized_reference(
            hidden, weight, scales, biases, targets, group_size=group_size, bits=bits, softcap=softcap,
        )
    losses, _ = _q_op(bits, group_size, softcap, filter_eps)(
        hidden.reshape(-1, dim), weight, scales, biases, targets.reshape(-1),
    )
    return losses.reshape(targets.shape)


# Verified mlx_lm model modules whose Model.__call__(inputs) is strictly:
#   h = self.model(inputs)
#   logits = embed_tokens.as_linear(h) if tied else lm_head(h)
#   (plus optional final_logit_softcapping on gemma2)
_VERIFIED_LM_MODULES = frozenset({
    f'mlx_lm.models.{name}{suffix}'
    for name in ('llama', 'qwen2', 'qwen3', 'gemma2', 'gemma3_text', 'phi3')
    for suffix in ('', '.model')
})


@dataclass(frozen=True)
class CCEHead:
    """Verified dense or affine-quantized MLX-LM output head compatible with CCE."""
    backbone: Callable
    vocab_size: int
    softcap: float
    quantized: bool
    loss_fn: Callable


def extract_cce_head(model) -> Optional[CCEHead]:
    """Return a CCEHead for a verified dense or affine-quantized MLX-LM output head, else None.

    Supports dense ``nn.Embedding`` / bias-free ``nn.Linear`` and affine-quantized
    ``nn.QuantizedEmbedding`` / bias-free ``nn.QuantizedLinear`` (2/4/8-bit, group
    size 32/64/128). Returns None for biased, LoRA-wrapped, non-affine, or
    unverified model architectures.
    """
    if type(model).__module__ not in _VERIFIED_LM_MODULES:
        return None
    backbone = getattr(model, 'model', None)
    if backbone is None or not callable(backbone):
        return None
    args = getattr(model, 'args', None)
    tied = getattr(args, 'tie_word_embeddings', getattr(model, 'tie_word_embeddings', None))
    if tied is None and type(model).__module__ in ('mlx_lm.models.gemma2', 'mlx_lm.models.gemma2.model'):
        tied = True
    softcap = float(getattr(model, 'final_logit_softcapping', None) or 0.0)
    if not math.isfinite(softcap) or softcap < 0:
        return None

    layer = getattr(backbone, 'embed_tokens', None) if tied else getattr(model, 'lm_head', None)
    if tied and type(layer) is nn.Embedding:
        w = layer.weight
        if w.ndim != 2 or w.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            return None
        return CCEHead(
            backbone=backbone, vocab_size=w.shape[0], softcap=softcap, quantized=False,
            loss_fn=lambda h, y, filter_eps=0.0: linear_cross_entropy(
                h, layer.weight, y, softcap=softcap, filter_eps=filter_eps,
            ),
        )
    if not tied and type(layer) is nn.Linear and getattr(layer, 'bias', None) is None:
        w = layer.weight
        if w.ndim != 2 or w.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            return None
        return CCEHead(
            backbone=backbone, vocab_size=w.shape[0], softcap=softcap, quantized=False,
            loss_fn=lambda h, y, filter_eps=0.0: linear_cross_entropy(
                h, layer.weight, y, softcap=softcap, filter_eps=filter_eps,
            ),
        )
    is_q_embed = tied and type(layer) is nn.QuantizedEmbedding
    is_q_lin = (not tied) and type(layer) is nn.QuantizedLinear and getattr(layer, 'bias', None) is None
    if is_q_embed or is_q_lin:
        if getattr(layer, 'mode', 'affine') != 'affine':
            return None
        bits = int(getattr(layer, 'bits', 0))
        gs = int(getattr(layer, 'group_size', 0))
        if bits not in _Q_SUPPORTED_BITS or gs not in _Q_SUPPORTED_GROUP_SIZES:
            return None
        w, sc, bi = layer.weight, getattr(layer, 'scales', None), getattr(layer, 'biases', None)
        if sc is None or bi is None or w.ndim != 2 or w.dtype != mx.uint32:
            return None
        if sc.dtype not in (mx.float16, mx.bfloat16, mx.float32) or bi.dtype != sc.dtype:
            return None
        return CCEHead(
            backbone=backbone, vocab_size=w.shape[0], softcap=softcap, quantized=True,
            loss_fn=lambda h, y, filter_eps=0.0: quantized_linear_cross_entropy(
                h, layer.weight, layer.scales, layer.biases, y,
                group_size=gs, bits=bits, softcap=softcap, filter_eps=filter_eps,
            ),
        )
    return None


def extract_lm_head(model):
    """Return (backbone_fn, weight_getter, softcap) if model matches a verified dense LM head.

    Returns None for quantized heads, biased heads, LoRA-wrapped heads, or unverified
    model architectures so callers can safely fall back to full-logit loss.
    """
    head = extract_cce_head(model)
    if head is None or head.quantized:
        return None
    args = getattr(model, 'args', None)
    tied = getattr(args, 'tie_word_embeddings', getattr(model, 'tie_word_embeddings', None))
    if tied is None and type(model).__module__ in ('mlx_lm.models.gemma2', 'mlx_lm.models.gemma2.model'):
        tied = True
    layer = model.model.embed_tokens if tied else model.lm_head
    return head.backbone, (lambda: layer.weight), head.softcap
