"""Metal compute kernels for SyzygyResearch/Majorana-1 (inkling_packed_v1).

Executes trellis-coded quantization (V1 S1 algebraic hash and V4 65536x4
vector codebooks) directly in the Hadamard-rotated domain on Apple Metal GPUs,
plus optional GPU load-time expansion to bit-exact E2M5 bytes (for V1) and
single-scale rotated INT8 (for V4, rel_L2 <= 0.0091 vs 0.0265 for decode.py's
own MXFP8 export). All accumulators are FP32.
"""
from __future__ import annotations

from functools import lru_cache
import math

import mlx.core as mx
import numpy as np

TILE = 16
E2M5_SCALE = 2.0
FP4_DEN = 2688.0

S1_COEFFS = {
    1: (0x9097, 0x97AE),
    2: (0x7AE6, 0xC8B3),
    3: (0x7474, 0xAB1D),
    4: (0x6A78, 0x85CF),
}

# Stable rate IDs inside heterogeneous packed expert arenas.
# 0..7: V4 rates (lut index == rate_id); 8..10: V1 K=2,3,4; 11: NVFP4.
V4_CODES = (
    "v4_050", "v4_075", "v4_100", "v4_125",
    "v4_150", "v4_175", "v4_225", "v4_250",
)
V4_TBITS = (2, 3, 4, 5, 6, 7, 9, 10)
V1_CODES = ("v1_200", "v1_300", "v1_400")
V1_KBITS = (2, 3, 4)

RATE_ID = {
    **{c: i for i, c in enumerate(V4_CODES)},
    **{c: 8 + i for i, c in enumerate(V1_CODES)},
    "fp4": 11,
}
# Unpacked rotated byte representations inside hybrid/fast arenas:
# 12 = single-scale rotated INT8 (V4 expanded), 13 = bit-exact E2M5 (V1 expanded).
RATE_INT8 = 12
RATE_E2M5 = 13

# Q, Gate, K, V, R concatenated layout (8576 rows = 3072 + 3072 + 1024 + 1024 + 384).
QKVGR_SIZES = (3072, 3072, 1024, 1024, 384)
QKVGR_OFFSETS = (0, 3072, 6144, 7168, 8192, 8576)
QKVGR_TOTAL = 8576


def _paley_hadamard_12() -> np.ndarray:
    chi = {0: 0, 1: 1, 2: -1, 3: -1, 4: 1}
    q = np.array([[chi[(i - j) % 5] for j in range(5)] for i in range(5)], dtype=np.float64)
    c = np.zeros((6, 6), dtype=np.float64)
    c[0, 1:] = 1.0
    c[1:, 0] = 1.0
    c[1:, 1:] = q
    a = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.float64)
    b = np.array([[1.0, -1.0], [-1.0, -1.0]], dtype=np.float64)
    h12 = np.kron(c, a) + np.kron(np.eye(6, dtype=np.float64), b)
    return (h12 / math.sqrt(12.0)).astype(np.float32)


def _paley_hadamard_12_unscaled() -> np.ndarray:
    return np.rint(_paley_hadamard_12() * math.sqrt(12.0)).astype(np.float32)


def _dct9_matrix() -> np.ndarray:
    n = 9
    k = np.arange(n, dtype=np.float64)[:, None]
    j = np.arange(n, dtype=np.float64)[None, :]
    d = np.cos(math.pi * k * (j + 0.5) / n)
    d[0] *= math.sqrt(1.0 / n)
    d[1:] *= math.sqrt(2.0 / n)
    return d.astype(np.float32)


def decode_e2m5_np(codes: np.ndarray, scale: float = E2M5_SCALE) -> np.ndarray:
    u = codes.astype(np.int32)
    neg = (u & 0x80) != 0
    mag = u & 0x7F
    e = mag >> 5
    m = mag & 31
    vals = np.where(e == 0, m / 32.0, (1.0 + m / 32.0) * (2.0 ** (e - 1)))
    vals = np.where(neg, -vals, vals) / float(scale)
    return vals.astype(np.float32)


def encode_e2m5_lut_np(
    lut_f16: np.ndarray,
    *,
    alpha: float = 0.95,
    antipodal: bool = False,
    scale: float = E2M5_SCALE,
) -> tuple[np.ndarray, float]:
    """Quantize a [65536, 4] V4 F16 codebook to packed uint8 E2M5 + scalar scale.

    When ``antipodal=True``, folds Majorana-1's bit-0 symmetry ``lut[s^1] ≈ -lut[s]``
    using the midpoint ``0.5 * (lut[2k] - lut[2k+1])``, halving rows to ``[32768, 4]``
    (128 KiB/table, 1 MiB across all 8 V4 tables — 4x smaller than 4 MiB F16).
    """
    arr = np.asarray(lut_f16, dtype=np.float32)
    if antipodal:
        arr = 0.5 * (arr[0::2] - arr[1::2])
    pos_grid = decode_e2m5_np(np.arange(128, dtype=np.uint8), scale=scale)
    amax = float(np.max(np.abs(arr)))
    if amax <= 0.0:
        return np.zeros(arr.shape, dtype=np.uint8), 1.0
    eff_scale = (amax * float(alpha)) / float(pos_grid[-1])
    x = np.abs(arr) / eff_scale
    hi = np.clip(np.searchsorted(pos_grid, x, side="left"), 1, 127)
    lo = hi - 1
    mag_code = np.where((x - pos_grid[lo]) <= (pos_grid[hi] - x), lo, hi).astype(np.uint8)
    sign_bit = np.where(arr < 0.0, np.uint8(0x80), np.uint8(0))
    return (mag_code | sign_bit).astype(np.uint8), float(eff_scale)


def build_v1_table_e2m5_bytes(tlo_u8: np.ndarray) -> np.ndarray:
    """Return 128-byte E2M5 symmetric lookup table [t_lo, -flip(t_lo[:-1]), 0]."""
    tlo = np.asarray(tlo_u8, dtype=np.uint8).reshape(64)
    out = np.zeros(128, dtype=np.uint8)
    out[:64] = tlo
    out[64:127] = tlo[:-1][::-1] ^ np.uint8(0x80)
    return out


def build_v1_table_half(tlo_u8: np.ndarray) -> mx.array:
    """Return 128-entry float16 exact lookup table for V1 S1 symmetric decode."""
    t_lo = decode_e2m5_np(np.asarray(tlo_u8, dtype=np.uint8).reshape(64))
    out = np.zeros(128, dtype=np.float32)
    out[:64] = t_lo
    out[64:127] = -t_lo[:-1][::-1]
    return mx.array(out.astype(np.float16))


def unpack_signs_np(bits: np.ndarray, dim: int) -> np.ndarray:
    arr = np.unpackbits(np.asarray(bits, dtype=np.uint8), axis=-1)[..., :dim]
    return np.where(arr > 0, 1.0, -1.0).astype(np.float32)


def wave_map_np(rb: int, cb: int) -> np.ndarray:
    """Exact anti-diagonal wave index map matching decode.py:_wave_map."""
    r = np.arange(rb, dtype=np.int32)[:, None]
    c = np.arange(cb, dtype=np.int32)[None, :]
    k = (rb + cb - 2) - (r + c)
    return np.where(k >= rb - 1, k + 1, k)


def _h12_metal_constant() -> str:
    h = _paley_hadamard_12_unscaled()
    rows = []
    for r in range(12):
        vals = ",".join("1.f" if h[r, c] > 0 else "-1.f" for c in range(12))
        rows.append(f"{{{vals}}}")
    return "constant constexpr float H12_MAT[12][12] = {" + ",".join(rows) + "};\n"


def _dct9_metal_constant() -> str:
    d = _dct9_matrix()
    rows = []
    for r in range(9):
        vals = ",".join(f"{float(d[r, c]):.9g}f" for c in range(9))
        rows.append(f"{{{vals}}}")
    return "constant constexpr float DCT9_MAT[9][9] = {" + ",".join(rows) + "};\n"


_COMMON_HDR = _h12_metal_constant() + r'''
inline uint wave_idx(uint tr, uint tc, uint rb, uint cb) {
    uint k = (rb + cb - 2u) - (tr + tc);
    return (k >= rb - 1u) ? (k + 1u) : k;
}

inline float sign_bit(const device uchar* bits, uint i) {
    return ((bits[i >> 3] >> (7u - (i & 7u))) & 1u) ? 1.0f : -1.0f;
}

// Exact IEEE half4 decode for 4 packed E2M5 bytes (scale = 2.0).
// Requires math_mode='safe' so FP16 subnormals (e=0) are never flushed.
inline half4 e2m5x4_h(uint u) {
    ushort4 b = ushort4(u & 0xFFu, (u >> 8) & 0xFFu, (u >> 16) & 0xFFu, u >> 24);
    ushort4 h = ((b & ushort4(127u)) << 5) | ((b & ushort4(128u)) << 8);
    return as_type<half4>(h) * half(8192.0h);
}

// Antipodal bit-0 sign-flipped E2M5x4 decode (branchless XOR of all 4 sign bits).
inline half4 e2m5x4_ap_h(const device uint* lut32k, uint q) {
    uint u = lut32k[q >> 1] ^ ((0u - (q & 1u)) & 0x80808080u);
    return e2m5x4_h(u);
}

// Compute sorted-route chunk start & run length (<= 8).
// For SMALL_T (decode / speculative verify, n_tokens <= 8), every expert run has
// length <= 8, so starting strictly at run boundaries avoids splitting across r % 8.
// For large-batch prefill (SMALL_T == false), partition runs at 8-aligned route indices
// in O(1) to avoid O(run_len) backward scans across millions of threadgroups.
template <bool SMALL_T, typename IdPtr>
inline uint expert_run_len(IdPtr ids, uint r, uint R, int e_i) {
    if constexpr (SMALL_T) {
        if (r > 0u && ids[r - 1u] == e_i) return 0u;
        uint m_run = 1u;
        const uint cap_m = min(8u, R - r);
        while (m_run < cap_m && ids[r + m_run] == e_i) ++m_run;
        return m_run;
    } else {
        if ((r & 7u) != 0u && ids[r - 1u] == e_i) return 0u;
        uint m_run = 1u;
        const uint cap_m = min(8u - (r & 7u), R - r);
        while (m_run < cap_m && ids[r + m_run] == e_i) ++m_run;
        return m_run;
    }
}

// Fast exact FP4 E2M1 decode for 1 nibble (0..15).
inline float fp4_nib(uint nib) {
    half c = as_type<half>(ushort((nib & 7u) << 9)) * half(16384.0h);
    return (nib & 8u) ? -float(c) : float(c);
}

// Exact FP8 E4M3FN decode for 1 uint8 byte (matching IEEE E4M3FN / mlx_dspark).
inline float fp8_e4m3(uint bits) {
    ushort v = bits & 127u;
    ushort sb = ushort((bits >> 7) & 1u) << 15;
    ushort u = (v << 7) | (((v + 1u) >> 7) << 14) | sb;
    return float(as_type<half>(u) * half(256.0h));
}

// Sum across 4 / 8 / 16 consecutive lanes in a 32-lane simdgroup.
inline float simd_sum4(float v) {
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}
inline float simd_sum8(float v) {
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}
inline float simd_sum16(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

// In-place radix-2 FWHT on 32 floats across 32 threads of one simdgroup (unscaled).
inline float fwht32_simd(float v, uint lane) {
    #pragma clang loop unroll(full)
    for (uint h = 1; h < 32; h <<= 1) {
        float other = simd_shuffle_xor(v, h);
        v = (lane & h) ? (other - v) : (v + other);
    }
    return v;
}

// Normalized FWHT on N = 384 (12 x 32) using 128 threads; input buf[0..383], output buf[384..767].
inline void fwht384_tg(threadgroup float* buf, uint tid) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 3; ++k) {
        uint r = sg * 3u + k;
        buf[r * 32u + lane] = fwht32_simd(buf[r * 32u + lane], lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_s = 0.05103103630798288f;
    for (uint idx = tid; idx < 384u; idx += 128u) {
        uint a = idx >> 5, b = idx & 31u;
        float s = 0.0f;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 12; ++c) s = fma(H12_MAT[a][c], buf[c * 32u + b], s);
        buf[384u + idx] = s * inv_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Normalized FWHT on N = 768 (12 x 64) using 128 threads; input buf[0..767], output buf[768..1535].
inline void fwht768_tg(threadgroup float* buf, uint tid) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 3; ++k) {
        uint r = sg * 3u + k;
        float lo = fwht32_simd(buf[r * 64u + lane], lane);
        float hi = fwht32_simd(buf[r * 64u + 32u + lane], lane);
        buf[r * 64u + lane] = lo + hi;
        buf[r * 64u + 32u + lane] = lo - hi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_s = 0.03608439182435161f;
    for (uint idx = tid; idx < 768u; idx += 128u) {
        uint a = idx >> 6, b = idx & 63u;
        float s = 0.0f;
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 12; ++c) s = fma(H12_MAT[a][c], buf[c * 64u + b], s);
        buf[768u + idx] = s * inv_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Unpack 4 consecutive V4 trellis states starting at step0 (in 0..60) for a 16x16 tile.
template <uint TBITS>
inline uint4 unpack_v4_row(const device ushort* tw, uint step0) {
    constexpr uint NWORDS = 4u * TBITS;
    if constexpr (TBITS == 4u) {
        uint wi = step0 >> 2;
        uint w0 = tw[wi], w1 = (wi + 1u < NWORDS) ? tw[wi + 1u] : tw[0];
        uint b = (w0 << 16) | w1;
        return uint4((b >> 16) & 0xFFFFu, (b >> 12) & 0xFFFFu, (b >> 8) & 0xFFFFu, (b >> 4) & 0xFFFFu);
    } else if constexpr (TBITS == 2u) {
        uint bp = step0 * 2u;
        uint wi = bp >> 4, sh = bp & 15u;
        uint w0 = tw[wi], w1 = (wi + 1u < NWORDS) ? tw[wi + 1u] : tw[0];
        uint b = (w0 << 16) | w1;
        return uint4((b >> (16u - sh)) & 0xFFFFu, (b >> (14u - sh)) & 0xFFFFu,
                     (b >> (12u - sh)) & 0xFFFFu, (b >> (10u - sh)) & 0xFFFFu);
    } else {
        uint qs[4];
        #pragma clang loop unroll(full)
        for (uint s = 0; s < 4; ++s) {
            uint bp = (step0 + s) * TBITS;
            uint wi = bp >> 4, sh = bp & 15u;
            uint w0 = tw[wi], w1 = (wi + 1u < NWORDS) ? tw[wi + 1u] : tw[0];
            qs[s] = (((w0 << 16) | w1) >> (16u - sh)) & 0xFFFFu;
        }
        return uint4(qs[0], qs[1], qs[2], qs[3]);
    }
}

inline uint s1_idx(ushort q, ushort a0, ushort a1) {
    return (uint(ushort(q * a0)) >> 10) + (uint(ushort(q * a1)) >> 10);
}
'''

_SAFE = {"math_mode": "safe"}


# ---------------------------------------------------------------------------
# 1. Fused block FWHT kernels (256, 384, 768, 1024, 3072) + batched QKVGR FWHT
# ---------------------------------------------------------------------------

_FWHT_BLOCK_SRC = r'''
    const uint tid = thread_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y;
    const uint blk = threadgroup_position_in_grid.x;
    const uint base = blk * BLK;
    const device XT* xp = x + size_t(row) * DIM + base;
    device OT* op = out + size_t(row) * DIM + base;

    if constexpr (BLK == 256u) {
        threadgroup float buf[256];
        uint lane = tid & 31u;
        float v = float(xp[tid]);
        if constexpr (PRE_SCALE) v *= float(sc[base + tid]);
        buf[tid] = fwht32_simd(v, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 32; h < 256; h <<= 1) {
            uint p = tid ^ h;
            float a = buf[tid], b = buf[p];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf[tid] = (tid & h) ? (b - a) : (a + b);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float y = buf[tid] * 0.0625f;
        if constexpr (POST_SCALE) y *= float(sc[base + tid]);
        op[tid] = OT(y);
    } else if constexpr (BLK == 384u) {
        threadgroup float buf[768];
        for (uint i = tid; i < 384u; i += 128u) {
            float v = float(xp[i]);
            if constexpr (PRE_SCALE) v *= float(sc[base + i]);
            buf[i] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        fwht384_tg(buf, tid);
        for (uint i = tid; i < 384u; i += 128u) {
            float y = buf[384u + i];
            if constexpr (POST_SCALE) y *= float(sc[base + i]);
            op[i] = OT(y);
        }
    } else if constexpr (BLK == 768u) {
        threadgroup float buf[1536];
        for (uint i = tid; i < 768u; i += 128u) {
            float v = float(xp[i]);
            if constexpr (PRE_SCALE) v *= float(sc[base + i]);
            buf[i] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        fwht768_tg(buf, tid);
        for (uint i = tid; i < 768u; i += 128u) {
            float y = buf[768u + i];
            if constexpr (POST_SCALE) y *= float(sc[base + i]);
            op[i] = OT(y);
        }
    } else if constexpr (BLK == 1024u) {
        threadgroup float buf[1024];
        uint lane = tid & 31u;
        for (uint i = tid; i < 1024u; i += 256u) {
            float v = float(xp[i]);
            if constexpr (PRE_SCALE) v *= float(sc[base + i]);
            buf[i] = fwht32_simd(v, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 32; h < 1024; h <<= 1) {
            float tmp[4];
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 4; ++k) {
                uint i = tid + k * 256u;
                float a = buf[i], b = buf[i ^ h];
                tmp[k] = (i & h) ? (b - a) : (a + b);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 4; ++k) buf[tid + k * 256u] = tmp[k];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = tid; i < 1024u; i += 256u) {
            float y = buf[i] * 0.03125f;
            if constexpr (POST_SCALE) y *= float(sc[base + i]);
            op[i] = OT(y);
        }
    } else if constexpr (BLK == 3072u) {
        threadgroup float buf[3072];
        uint lane = tid & 31u;
        for (uint r = 0; r < 12; ++r) {
            uint idx = r * 256u + tid;
            float v = float(xp[idx]);
            if constexpr (PRE_SCALE) v *= float(sc[base + idx]);
            buf[idx] = fwht32_simd(v, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 32; h < 256; h <<= 1) {
            uint p = tid ^ h;
            bool hi = (tid & h) != 0u;
            float tmp[12];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 12; ++r) {
                float a = buf[r * 256u + tid], b = buf[r * 256u + p];
                tmp[r] = hi ? (b - a) : (a + b);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 12; ++r) buf[r * 256u + tid] = tmp[r];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float inv_s = 0.018042195912175806f;
        float col[12];
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 12; ++c) col[c] = buf[c * 256u + tid];
        #pragma clang loop unroll(full)
        for (uint a = 0; a < 12; ++a) {
            float s = 0.0f;
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 12; ++c) s = fma(H12_MAT[a][c], col[c], s);
            float y = s * inv_s;
            uint idx = a * 256u + tid;
            if constexpr (POST_SCALE) y *= float(sc[base + idx]);
            op[idx] = OT(y);
        }
    }
'''

# Batched 5-way input FWHT-768 for attention (Q=0, Gate=1, K=2, V=3, R=4).
# Output: [5, T, 2304] float16 in ONE launch (replaces 5 separate launches!).
_FWHT_IN_QKVGR_SRC = r'''
    const uint tid = thread_index_in_threadgroup; // 128 threads
    const uint blk = threadgroup_position_in_grid.x; // 0..2 (2304 / 768)
    const uint t = threadgroup_position_in_grid.y;   // 0..T-1
    const uint pid = threadgroup_position_in_grid.z; // 0=q, 1=gate, 2=k, 3=v, 4=r
    const uint base = blk * 768u;
    const device XT* xp = ((pid == 2u) ? xk : ((pid == 3u) ? xv : xq)) + size_t(t) * 2304u + base;
    const device float* scp = in_scales + size_t(pid) * 2304u + base;
    threadgroup float buf[1536];
    for (uint i = tid; i < 768u; i += 128u) buf[i] = float(xp[i]) * scp[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fwht768_tg(buf, tid);
    device half* op = out + (size_t(pid) * T + size_t(t)) * 2304u + base;
    for (uint i = tid; i < 768u; i += 128u) op[i] = half(buf[768u + i]);
'''

# Batched 5-way output FWHT for attention: Q(3072), Gate(3072), K(1024), V(1024), R(384).
# Input: [T, 8576] float32, out_scales: [8576] float32 -> Output: [T, 8576] bfloat16 in ONE launch!
_FWHT_OUT_QKVGR_SRC = r'''
    const uint tid = thread_index_in_threadgroup; // 256 threads
    const uint pid = threadgroup_position_in_grid.x; // 0=q, 1=gate, 2=k, 3=v, 4=r
    const uint t = threadgroup_position_in_grid.y;   // 0..T-1
    const uint lane = tid & 31u;
    threadgroup float buf[3072];

    if (pid <= 1u) {
        // 3072 = 12 * 256
        const uint off = pid * 3072u;
        const device float* xp = x + size_t(t) * 8576u + off;
        const device float* scp = out_scales + off;
        device OT* op = out + size_t(t) * 8576u + off;
        for (uint r = 0; r < 12; ++r) {
            uint idx = r * 256u + tid;
            buf[idx] = fwht32_simd(xp[idx], lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 32; h < 256; h <<= 1) {
            uint p = tid ^ h;
            bool hi = (tid & h) != 0u;
            float tmp[12];
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 12; ++r) {
                float a = buf[r * 256u + tid], b = buf[r * 256u + p];
                tmp[r] = hi ? (b - a) : (a + b);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint r = 0; r < 12; ++r) buf[r * 256u + tid] = tmp[r];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float inv_s = 0.018042195912175806f;
        float col[12];
        #pragma clang loop unroll(full)
        for (uint c = 0; c < 12; ++c) col[c] = buf[c * 256u + tid];
        #pragma clang loop unroll(full)
        for (uint a = 0; a < 12; ++a) {
            float s = 0.0f;
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 12; ++c) s = fma(H12_MAT[a][c], col[c], s);
            uint idx = a * 256u + tid;
            op[idx] = OT(s * inv_s * scp[idx]);
        }
    } else if (pid <= 3u) {
        // 1024 = 2^10
        const uint off = (pid == 2u) ? 6144u : 7168u;
        const device float* xp = x + size_t(t) * 8576u + off;
        const device float* scp = out_scales + off;
        device OT* op = out + size_t(t) * 8576u + off;
        for (uint i = tid; i < 1024u; i += 256u) buf[i] = fwht32_simd(xp[i], lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 32; h < 1024; h <<= 1) {
            float tmp[4];
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 4; ++k) {
                uint i = tid + k * 256u;
                float a = buf[i], b = buf[i ^ h];
                tmp[k] = (i & h) ? (b - a) : (a + b);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 4; ++k) buf[tid + k * 256u] = tmp[k];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = tid; i < 1024u; i += 256u) op[i] = OT(buf[i] * 0.03125f * scp[i]);
    } else {
        // R: 384 = 12 * 32 (first 128 threads do FWHT-384; barrier executes for all 256!)
        const uint off = 8192u;
        const device float* xp = x + size_t(t) * 8576u + off;
        const device float* scp = out_scales + off;
        device OT* op = out + size_t(t) * 8576u + off;
        for (uint i = tid; i < 384u; i += 256u) buf[i] = xp[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 128u) {
            uint sg = tid >> 5;
            #pragma clang loop unroll(full)
            for (uint k = 0; k < 3; ++k) {
                uint r = sg * 3u + k;
                buf[r * 32u + lane] = fwht32_simd(buf[r * 32u + lane], lane);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_s = 0.05103103630798288f;
        for (uint idx = tid; idx < 384u; idx += 256u) {
            uint a = idx >> 5, b = idx & 31u;
            float s = 0.0f;
            #pragma clang loop unroll(full)
            for (uint c = 0; c < 12; ++c) s = fma(H12_MAT[a][c], buf[c * 32u + b], s);
            op[idx] = OT(s * inv_s * scp[idx]);
        }
    }
'''


@lru_cache(maxsize=1)
def _fwht_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_fwht_block",
        input_names=["x", "sc"],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_FWHT_BLOCK_SRC,
        compile_options=_SAFE,
    )


@lru_cache(maxsize=1)
def _fwht_in_qkvgr_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_fwht_in_qkvgr",
        input_names=["xq", "xk", "xv", "in_scales"],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_FWHT_IN_QKVGR_SRC,
        compile_options=_SAFE,
    )


@lru_cache(maxsize=1)
def _fwht_out_qkvgr_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_fwht_out_qkvgr",
        input_names=["x", "out_scales"],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_FWHT_OUT_QKVGR_SRC,
        compile_options=_SAFE,
    )


def fwht_block(
    x: mx.array,
    block: int,
    *,
    pre_scale: mx.array | None = None,
    post_scale: mx.array | None = None,
    out_dtype: mx.Dtype = mx.float32,
) -> mx.array:
    """Apply block-wise normalized FWHT along last dim with optional pre/post scale."""
    orig = x.shape
    dim = orig[-1]
    blk = dim if (block <= 0 or block == dim) else block
    if blk not in (256, 384, 768, 1024, 3072) or dim % blk != 0:
        raise ValueError(f"unsupported FWHT block={blk} for dim={dim}")
    if pre_scale is not None and post_scale is not None:
        raise ValueError("specify at most one of pre_scale or post_scale")
    rows = x.size // dim
    if rows == 0:
        return mx.zeros(orig, dtype=out_dtype)
    x2 = x.reshape(rows, dim)
    sc = pre_scale if pre_scale is not None else (post_scale if post_scale is not None else mx.ones((1,), mx.float32))
    if sc.dtype != mx.float32:
        sc = sc.astype(mx.float32)
    tg = 128 if blk in (384, 768) else 256
    nblk = dim // blk
    out = _fwht_kernel()(
        inputs=[x2, sc],
        template=[
            ("BLK", blk), ("DIM", dim),
            ("PRE_SCALE", pre_scale is not None),
            ("POST_SCALE", post_scale is not None),
            ("XT", x2.dtype), ("OT", out_dtype),
        ],
        grid=(nblk * tg, rows, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(rows, dim)],
        output_dtypes=[out_dtype],
    )[0]
    return out.reshape(orig)


# Fused MoE mid-stage: H_384(gate_rot) * sv_g * ws_g, H_384(up_rot) * sv_u * ws_u,
# SoftcappedSwiGLU(gate, up), then (if not fp4) H_384(su_d * a).
_MOE_MID_SRC = r'''
    const uint tid = thread_index_in_threadgroup; // 128 threads
    const uint blk = threadgroup_position_in_grid.x; // 0..2 (1152 / 384)
    const uint r = threadgroup_position_in_grid.y;   // 0..R-1
    const uint e = uint(ids[r]);
    const uint base = blk * 384u;

    threadgroup float buf[768];
    const device float* gp = g_rot + size_t(r) * 1152u + base;
    for (uint i = tid; i < 384u; i += 128u) buf[i] = gp[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fwht384_tg(buf, tid);
    const device uchar* svg = sv_g + size_t(e) * 144u;
    const float wsg = ws_g[e];
    float gv[3];
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 3; ++k) {
        uint i = tid + k * 128u;
        gv[k] = buf[384u + i] * sign_bit(svg, base + i) * wsg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* up = u_rot + size_t(r) * 1152u + base;
    for (uint i = tid; i < 384u; i += 128u) buf[i] = up[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fwht384_tg(buf, tid);
    const device uchar* svu = sv_u + size_t(e) * 144u;
    const float wsu = ws_u[e];
    const bool is_fp4 = (down_rate[e] == 11u);
    const device uchar* sud = su_d + size_t(e) * 144u;
    float av[3];
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 3; ++k) {
        uint i = tid + k * 128u;
        float g = gv[k];
        float u = buf[384u + i] * sign_bit(svu, base + i) * wsu;
        av[k] = (4.0f * metal::precise::tanh(g * 0.25f) / (1.0f + metal::precise::exp(-g)))
              * (25.0f * metal::precise::tanh(u * 0.04f));
    }
    device OT* op = out + size_t(r) * 1152u + base;
    if (is_fp4) {
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 3; ++k) op[tid + k * 128u] = OT(av[k]);
        return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 3; ++k) {
        uint i = tid + k * 128u;
        buf[i] = av[k] * sign_bit(sud, base + i);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    fwht384_tg(buf, tid);
    #pragma clang loop unroll(full)
    for (uint k = 0; k < 3; ++k) {
        uint i = tid + k * 128u;
        op[i] = OT(buf[384u + i]);
    }
'''


@lru_cache(maxsize=1)
def _moe_mid_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_moe_mid",
        input_names=["g_rot", "u_rot", "ids", "sv_g", "ws_g", "sv_u", "ws_u", "su_d", "down_rate"],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_MOE_MID_SRC,
        compile_options=_SAFE,
    )


def fused_moe_mid(
    g_rot: mx.array,
    u_rot: mx.array,
    ids: mx.array,
    sv_g: mx.array,
    ws_g: mx.array,
    sv_u: mx.array,
    ws_u: mx.array,
    su_d: mx.array,
    down_rate: mx.array,
    *,
    out_dtype: mx.Dtype = mx.float16,
) -> mx.array:
    r = ids.size
    if r == 0:
        return mx.zeros((0, 1152), dtype=out_dtype)
    return _moe_mid_kernel()(
        inputs=[g_rot, u_rot, ids, sv_g, ws_g, sv_u, ws_u, su_d, down_rate],
        template=[("OT", out_dtype)],
        grid=(3 * 128, r, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(r, 1152)],
        output_dtypes=[out_dtype],
    )[0]


# Fused MoE combine + shared down H_768 + shared sv_d.
# Fast path (HAS_FP4=False, 19/24 layers): ws_d is already multiplied inside down_proj,
# eliminating e_orig scatter launches completely!
_MOE_COMBINE_SRC = r'''
    const uint tid = thread_index_in_threadgroup; // 128 threads
    const uint blk = threadgroup_position_in_grid.x; // 0..2 (2304 / 768)
    const uint t = threadgroup_position_in_grid.y;   // 0..T-1
    const uint base = blk * 768u;

    threadgroup float buf[1536];
    float w_tok[TOPK];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < TOPK; ++j) w_tok[j] = float(weights[t * TOPK + j]);

    if constexpr (!HAS_FP4) {
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 6; ++k) {
            uint i = tid + k * 128u;
            float s = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < TOPK; ++j) {
                s = fma(y_rot[size_t(t * TOPK + j) * 2304u + base + i], w_tok[j], s);
            }
            buf[i] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        fwht768_tg(buf, tid);
        device OT* op = out + size_t(t) * 2304u + base;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 6; ++k) {
            uint i = tid + k * 128u;
            op[i] = OT(buf[768u + i] * sv_d[base + i]);
        }
    } else {
        float fp4_sum[6];
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 6; ++k) fp4_sum[k] = 0.0f;
        bool is_fp4[TOPK];
        bool any_fp4 = false;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < TOPK; ++j) {
            uint e = uint(e_orig[t * TOPK + j]);
            bool f = (down_rate[e] == 11u);
            is_fp4[j] = f;
            any_fp4 = any_fp4 || f;
        }
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 6; ++k) {
            uint i = tid + k * 128u;
            float s_rot = 0.0f, s_fp4 = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < TOPK; ++j) {
                float yv = y_rot[size_t(t * TOPK + j) * 2304u + base + i];
                if (is_fp4[j]) s_fp4 = fma(yv, w_tok[j], s_fp4);
                else s_rot = fma(yv, w_tok[j], s_rot);
            }
            buf[i] = s_rot;
            if (any_fp4) fp4_sum[k] = s_fp4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        fwht768_tg(buf, tid);
        device OT* op = out + size_t(t) * 2304u + base;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 6; ++k) {
            uint i = tid + k * 128u;
            float v = buf[768u + i] * sv_d[base + i];
            if (any_fp4) v += fp4_sum[k];
            op[i] = OT(v);
        }
    }
'''


@lru_cache(maxsize=1)
def _moe_combine_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_moe_combine_v2",
        input_names=["y_rot", "e_orig", "weights", "sv_d", "down_rate"],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_MOE_COMBINE_SRC,
        compile_options=_SAFE,
    )


def fused_moe_combine(
    y_rot: mx.array,
    e_orig: mx.array,
    weights: mx.array,
    sv_d: mx.array,
    down_rate: mx.array,
    *,
    has_fp4: bool,
    top_k: int = 8,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    n_tok = weights.size // top_k
    if n_tok == 0:
        return mx.zeros((0, 2304), dtype=out_dtype)
    return _moe_combine_kernel()(
        inputs=[y_rot, e_orig, weights.reshape(-1), sv_d, down_rate],
        template=[("TOPK", top_k), ("HAS_FP4", has_fp4), ("OT", out_dtype)],
        grid=(3 * 128, n_tok, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tok, 2304)],
        output_dtypes=[out_dtype],
    )[0]


# ---------------------------------------------------------------------------
# 2. On-demand packed embedding lookup (115.9 MB resident instead of 926 MB!)
# ---------------------------------------------------------------------------

_EMBED_HDR = _COMMON_HDR + _dct9_metal_constant()

_EMBED_SRC = r'''
    const uint tid = thread_index_in_threadgroup; // 0..255
    const uint lane = tid & 31u;
    const uint pos = threadgroup_position_in_grid.x;
    const uint vid = uint(token_ids[pos]);
    const uint k = uint(row_fmt[vid]); // 1..4
    const uint word_off = row_word_off[vid];
    const float rsc = float(row_scale[vid]);

    const ushort a0_arr[4] = {0x9097u, 0x7AE6u, 0x7474u, 0x6A78u};
    const ushort a1_arr[4] = {0x97AEu, 0xC8B3u, 0xAB1Du, 0x85CFu};
    const ushort a0 = a0_arr[k - 1u];
    const ushort a1 = a1_arr[k - 1u];
    const device half* t_tab = ne_tabs + (k - 1u) * 128u;
    const uint nwords = 16u * k;

    float r_hat[9];
    const uint bp = tid * k;
    const uint wi = bp >> 4, sh = bp & 15u;
    const uint wi1 = (wi + 1u < nwords) ? (wi + 1u) : 0u;
    const device ushort* base_pk = arena + size_t(word_off);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 9; ++i) {
        const device ushort* tw = base_pk + i * nwords;
        ushort q = ushort(((uint(tw[wi]) << 16) | uint(tw[wi1])) >> (16u - sh));
        r_hat[i] = float(t_tab[s1_idx(q, a0, a1)]) * rsc;
    }

    threadgroup float buf[256];
    device OT* op = out + size_t(pos) * 2304u;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 9; ++j) {
        float y = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 9; ++i) y = fma(DCT9_MAT[i][j], r_hat[i], y);
        buf[tid] = fwht32_simd(y, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h = 32; h < 256; h <<= 1) {
            uint p = tid ^ h;
            float a = buf[tid], b = buf[p];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf[tid] = (tid & h) ? (b - a) : (a + b);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint col = j * 256u + tid;
        op[col] = OT(buf[tid] * 0.0625f * signs[col]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
'''


@lru_cache(maxsize=1)
def _embed_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_embed_lookup",
        input_names=["token_ids", "arena", "row_fmt", "row_word_off", "row_scale", "ne_tabs", "signs"],
        output_names=["out"],
        header=_EMBED_HDR,
        source=_EMBED_SRC,
        compile_options=_SAFE,
    )


def embed_lookup(
    token_ids: mx.array,
    arena: mx.array,
    row_fmt: mx.array,
    row_word_off: mx.array,
    row_scale: mx.array,
    ne_tabs: mx.array,
    signs: mx.array,
    *,
    out_dtype: mx.Dtype = mx.bfloat16,
) -> mx.array:
    orig = token_ids.shape
    n = token_ids.size
    if n == 0:
        return mx.zeros((*orig, 2304), dtype=out_dtype)
    flat = token_ids.reshape(n).astype(mx.int32)
    out = _embed_kernel()(
        inputs=[flat, arena, row_fmt, row_word_off, row_scale, ne_tabs, signs],
        template=[("OT", out_dtype)],
        grid=(n * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n, 2304)],
        output_dtypes=[out_dtype],
    )[0]
    return out.reshape(*orig, 2304)


# ---------------------------------------------------------------------------
# 3. GPU load-time unpackers: V4 -> rotated INT8, V1 -> bit-exact E2M5 bytes
# ---------------------------------------------------------------------------

_UNPACK_V4_I8_SRC = r'''
    const uint idx = thread_position_in_grid.x;
    const uint total_steps = E * RB * CB * 64u;
    if (idx >= total_steps) return;
    const uint s = idx & 63u;
    const uint tile_flat = idx >> 6;
    const uint tc = tile_flat % CB;
    const uint tmp = tile_flat / CB;
    const uint tr = tmp % RB;
    const uint e = tmp / RB;

    constexpr uint NWORDS = 4u * TBITS;
    const device ushort* tw = trellis + size_t(tile_flat) * NWORDS;
    uint bp = s * TBITS;
    uint wi = bp >> 4, sh = bp & 15u;
    uint w0 = tw[wi], w1 = (wi + 1u < NWORDS) ? tw[wi + 1u] : tw[0];
    uint q = (((w0 << 16) | w1) >> (16u - sh)) & 0xFFFFu;

    const device half4* lut4 = (const device half4*)lut;
    float4 v = float4(lut4[q]) * inv_step[0];
    char4 c = char4(clamp(rint(v), -127.0f, 127.0f));

    uint row = tr * 16u + (s >> 2);
    uint col4 = tc * 4u + (s & 3u);
    ((device uint*)out)[size_t(e) * (M * (K >> 2)) + size_t(row) * (K >> 2) + col4] = as_type<uint>(c);
'''


@lru_cache(maxsize=1)
def _unpack_v4_i8_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_unpack_v4_i8",
        input_names=["trellis", "lut", "inv_step"],
        output_names=["out"],
        source=_UNPACK_V4_I8_SRC,
        compile_options=_SAFE,
    )


def unpack_v4_to_int8(
    trellis: mx.array,
    lut_f16: mx.array,
    inv_step: float,
    shape_mk: tuple[int, int],
    tbits: int,
) -> mx.array:
    """Expand [E, RB*CB, 4*tbits] uint16 V4 trellis -> [E, M, K] uint8 (signed char4 bits)."""
    e = trellis.shape[0]
    m, k = shape_mk
    rb, cb = m // 16, k // 16
    total = e * rb * cb * 64
    sc = mx.array([inv_step], dtype=mx.float32)
    return _unpack_v4_i8_kernel()(
        inputs=[trellis.view(mx.uint16), lut_f16, sc],
        template=[("E", e), ("RB", rb), ("CB", cb), ("M", m), ("K", k), ("TBITS", tbits)],
        grid=(((total + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(e, m, k)],
        output_dtypes=[mx.uint8],
    )[0]


_UNPACK_V1_E2M5_SRC = r'''
    const uint idx = thread_position_in_grid.x;
    const uint total_q4 = E * RB * CB * 64u;
    if (idx >= total_q4) return;
    const uint s4 = idx & 63u;
    const uint tile_flat = idx >> 6;
    const uint tc = tile_flat % CB;
    const uint tmp = tile_flat / CB;
    const uint tr = tmp % RB;
    const uint e = tmp / RB;

    constexpr uint NWORDS = 16u * KBITS;
    const device ushort* tw = trellis + size_t(tile_flat) * NWORDS;
    uchar4 res;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        uint bp = (s4 * 4u + j) * KBITS;
        uint wi = bp >> 4, sh = bp & 15u;
        uint w0 = tw[wi], w1 = (wi + 1u < NWORDS) ? tw[wi + 1u] : tw[0];
        ushort q = ushort(((w0 << 16) | w1) >> (16u - sh));
        uint li = (uint(ushort(q * ushort(A0))) >> 10) + (uint(ushort(q * ushort(A1))) >> 10);
        res[j] = t_e2m5[li];
    }
    uint row = tr * 16u + (s4 >> 2);
    uint col4 = tc * 4u + (s4 & 3u);
    ((device uint*)out)[size_t(e) * (M * (K >> 2)) + size_t(row) * (K >> 2) + col4] = as_type<uint>(res);
'''


@lru_cache(maxsize=1)
def _unpack_v1_e2m5_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_unpack_v1_e2m5",
        input_names=["trellis", "t_e2m5"],
        output_names=["out"],
        source=_UNPACK_V1_E2M5_SRC,
        compile_options=_SAFE,
    )


def unpack_v1_to_e2m5(
    trellis: mx.array,
    t_e2m5_u8: mx.array,
    shape_mk: tuple[int, int],
    kbits: int,
) -> mx.array:
    """Losslessly expand [E, RB*CB, 16*kbits] uint16 V1 trellis -> [E, M, K] uint8 E2M5."""
    e = trellis.shape[0]
    m, k = shape_mk
    rb, cb = m // 16, k // 16
    a0, a1 = S1_COEFFS[kbits]
    total = e * rb * cb * 64
    return _unpack_v1_e2m5_kernel()(
        inputs=[trellis.view(mx.uint16), t_e2m5_u8],
        template=[
            ("E", e), ("RB", rb), ("CB", cb), ("M", m), ("K", k),
            ("KBITS", kbits), ("A0", a0), ("A1", a1),
        ],
        grid=(((total + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(e, m, k)],
        output_dtypes=[mx.uint8],
    )[0]


_UNPACK_V4_E2M5_SRC = r'''
    const uint idx = thread_position_in_grid.x;
    const uint total_steps = E * RB * CB * 64u;
    if (idx >= total_steps) return;
    const uint s = idx & 63u;
    const uint tile_flat = idx >> 6;
    const uint tc = tile_flat % CB;
    const uint tmp = tile_flat / CB;
    const uint tr = tmp % RB;
    const uint e = tmp / RB;

    constexpr uint NWORDS = 4u * TBITS;
    const device ushort* tw = trellis + size_t(tile_flat) * NWORDS;
    uint bp = s * TBITS;
    uint wi = bp >> 4, sh = bp & 15u;
    uint w0 = tw[wi], w1 = (wi + 1u < NWORDS) ? tw[wi + 1u] : tw[0];
    uint q = (((w0 << 16) | w1) >> (16u - sh)) & 0xFFFFu;

    const device uint* lut4 = (const device uint*)lut_u8;
    uint row = tr * 16u + (s >> 2);
    uint col4 = tc * 4u + (s & 3u);
    ((device uint*)out)[size_t(e) * (M * (K >> 2)) + size_t(row) * (K >> 2) + col4] = lut4[q];
'''


@lru_cache(maxsize=1)
def _unpack_v4_e2m5_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_unpack_v4_e2m5",
        input_names=["trellis", "lut_u8"],
        output_names=["out"],
        source=_UNPACK_V4_E2M5_SRC,
        compile_options=_SAFE,
    )


def unpack_v4_to_e2m5(
    trellis: mx.array,
    lut_e2m5_u8: mx.array,
    shape_mk: tuple[int, int],
    tbits: int,
) -> mx.array:
    """Expand [E, RB*CB, 4*tbits] uint16 V4 trellis -> [E, M, K] uint8 E2M5 bytes (1 load/4 weights)."""
    e = trellis.shape[0]
    m, k = shape_mk
    rb, cb = m // 16, k // 16
    total = e * rb * cb * 64
    return _unpack_v4_e2m5_kernel()(
        inputs=[trellis.view(mx.uint16), lut_e2m5_u8],
        template=[("E", e), ("RB", rb), ("CB", cb), ("M", m), ("K", k), ("TBITS", tbits)],
        grid=(((total + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(e, m, k)],
        output_dtypes=[mx.uint8],
    )[0]


_UNPACK_ARENA_E2M5_SRC = r'''
    const uint idx = thread_position_in_grid.x;
    const uint per_e = RB * CB * 64u;
    const uint u_i = threadgroup_position_in_grid.y;
    if (idx >= per_e) return;
    const uint e = uint(eids[u_i]);
    const uint rate = uint(rate_ids[e]);
    const device uchar* ep = arena + size_t(offsets16[e]) * 16ul;

    const uint s = idx & 63u;
    const uint tile_flat = idx >> 6;
    const uint tc = tile_flat % CB;
    const uint tr = tile_flat / CB;
    const uint row = tr * 16u + (s >> 2);
    const uint col4 = tc * 4u + (s & 3u);
    device uint* out4 = ((device uint*)out) + size_t(u_i) * (size_t(M) * (K >> 2));

    if (rate == 13u) {
        out4[size_t(row) * (K >> 2) + col4] = ((const device uint*)ep)[size_t(row) * (K >> 2) + col4];
        return;
    }
    const device ushort* tw_all = (const device ushort*)ep;
    if (rate < 8u) {
        const uint tbits_tab[8] = {2u, 3u, 4u, 5u, 6u, 7u, 9u, 10u};
        uint tbits = tbits_tab[rate];
        uint nwords = 4u * tbits;
        const device ushort* tw = tw_all + size_t(tile_flat) * nwords;
        uint bp = s * tbits;
        uint wi = bp >> 4, sh = bp & 15u;
        uint w0 = tw[wi], w1 = (wi + 1u < nwords) ? tw[wi + 1u] : tw[0];
        uint q = (((w0 << 16) | w1) >> (16u - sh)) & 0xFFFFu;
        const device uint* lut4 = (const device uint*)v4_luts_e2m5 + size_t(rate) * 65536ul;
        out4[size_t(row) * (K >> 2) + col4] = lut4[q];
        return;
    }
    if (rate <= 10u) {
        const uint kbits = rate - 6u;
        const ushort a0_tab[3] = {0x7AE6u, 0x7474u, 0x6A78u};
        const ushort a1_tab[3] = {0xC8B3u, 0xAB1Du, 0x85CFu};
        ushort a0 = a0_tab[rate - 8u], a1 = a1_tab[rate - 8u];
        const device uchar* tab = v1_tabs_e2m5 + size_t(rate - 8u) * 128u;
        uint nwords = 16u * kbits;
        const device ushort* tw = tw_all + size_t(tile_flat) * nwords;
        uchar4 res;
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            uint bp = (s * 4u + j) * kbits;
            uint wi = bp >> 4, sh = bp & 15u;
            uint w0 = tw[wi], w1 = (wi + 1u < nwords) ? tw[wi + 1u] : tw[0];
            ushort q = ushort(((w0 << 16) | w1) >> (16u - sh));
            uint li = (uint(ushort(q * a0)) >> 10) + (uint(ushort(q * a1)) >> 10);
            res[j] = tab[li];
        }
        out4[size_t(row) * (K >> 2) + col4] = as_type<uint>(res);
    }
'''


@lru_cache(maxsize=1)
def _unpack_arena_e2m5_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_unpack_arena_e2m5",
        input_names=["arena", "offsets16", "rate_ids", "v4_luts_e2m5", "v1_tabs_e2m5", "eids"],
        output_names=["out"],
        source=_UNPACK_ARENA_E2M5_SRC,
        compile_options=_SAFE,
    )


def unpack_arena_experts_to_e2m5(
    arena: mx.array,
    offsets16: mx.array,
    rate_ids: mx.array,
    v4_luts_e2m5: mx.array,
    v1_tabs_e2m5: mx.array,
    eids: mx.array,
    m: int,
    k: int,
) -> mx.array:
    """Unpack selected V4/V1 experts ``eids[U]`` directly from a packed arena -> ``[U, M*K]`` uint8 E2M5."""
    u = int(eids.size)
    if u == 0:
        return mx.zeros((0, m * k), dtype=mx.uint8)
    rb, cb = m // 16, k // 16
    per_e = rb * cb * 64
    return _unpack_arena_e2m5_kernel()(
        inputs=[arena, offsets16, rate_ids, v4_luts_e2m5, v1_tabs_e2m5, eids.astype(mx.int32)],
        template=[("RB", rb), ("CB", cb), ("M", m), ("K", k)],
        grid=(((per_e + 255) // 256) * 256, u, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(u, m * k)],
        output_dtypes=[mx.uint8],
    )[0]


_DEQUANT_ARENA_F16_SRC = r'''
    const uint idx = thread_position_in_grid.x;
    const uint per_e = RB * CB * 64u;
    const uint u_i = threadgroup_position_in_grid.y;
    if (idx >= per_e) return;
    const uint e = uint(eids[u_i]);
    uint rate = uint(rate_ids[e]);
    const device uchar* ep = arena + size_t(offsets16[e]) * 16ul;
    if constexpr (USE_FAST_POOL) {
        int sl = fast_slots[e];
        if (sl >= 0) {
            ep = fast_pool + size_t(sl) * (size_t(M) * K);
            rate = 13u;
        }
    }
    const uint s = idx & 63u;
    const uint tile_flat = idx >> 6;
    const uint tc = tile_flat % CB;
    const uint tr = tile_flat / CB;
    const uint row = tr * 16u + (s >> 2);
    const uint col4 = tc * 4u + (s & 3u);
    device half4* out4 = ((device half4*)out) + size_t(u_i) * (size_t(M) * (K >> 2));
    const float wsc = APPLY_WS ? ws[e] : 1.0f;

    if (rate == 11u) {
        const device uchar* cp = ep + size_t(row) * (K >> 1) + col4 * 2u;
        const device uchar* sp = ep + size_t(M) * (K >> 1) + size_t(row) * (K >> 4);
        float sc = fp8_e4m3(sp[tc]) * ws[e];
        uint b0 = cp[0], b1 = cp[1];
        float4 v = float4(fp4_nib(b0 & 0x0Fu), fp4_nib(b0 >> 4), fp4_nib(b1 & 0x0Fu), fp4_nib(b1 >> 4)) * sc;
        out4[size_t(row) * (K >> 2) + col4] = half4(v);
        return;
    }

    const device half* wg = wave_gamma + size_t(e) * (RB + CB);
    const float g = float(wg[wave_idx(tr, tc, RB, CB)]) * wsc;

    if (rate == 12u) {
        uint pk = ((const device uint*)ep)[size_t(row) * (K >> 2) + col4];
        out4[size_t(row) * (K >> 2) + col4] = half4(float4(half4(as_type<char4>(pk))) * g);
        return;
    }
    if (rate == 13u) {
        uint pk = ((const device uint*)ep)[size_t(row) * (K >> 2) + col4];
        out4[size_t(row) * (K >> 2) + col4] = half4(float4(e2m5x4_h(pk)) * g);
        return;
    }
    const device ushort* tw_all = (const device ushort*)ep;
    if (rate < 8u) {
        const uint tbits_tab[8] = {2u, 3u, 4u, 5u, 6u, 7u, 9u, 10u};
        uint tbits = tbits_tab[rate];
        uint nwords = 4u * tbits;
        const device ushort* tw = tw_all + size_t(tile_flat) * nwords;
        uint bp = s * tbits;
        uint wi = bp >> 4, sh = bp & 15u;
        uint w0 = tw[wi], w1 = (wi + 1u < nwords) ? tw[wi + 1u] : tw[0];
        uint q = (((w0 << 16) | w1) >> (16u - sh)) & 0xFFFFu;
        half4 cv;
        if constexpr (USE_AP_LUT) {
            const device uint* lut32 = (const device uint*)v4_luts + size_t(rate) * 32768ul;
            cv = e2m5x4_ap_h(lut32, q);
        } else {
            const device half4* lut4 = (const device half4*)v4_luts + size_t(rate) * 65536ul;
            cv = lut4[q];
        }
        out4[size_t(row) * (K >> 2) + col4] = half4(float4(cv) * g);
        return;
    }
    const uint kbits = rate - 6u;
    const ushort a0_tab[3] = {0x7AE6u, 0x7474u, 0x6A78u};
    const ushort a1_tab[3] = {0xC8B3u, 0xAB1Du, 0x85CFu};
    ushort a0 = a0_tab[rate - 8u], a1 = a1_tab[rate - 8u];
    const device half* tab = v1_tabs + size_t(rate - 8u) * 128u;
    uint nwords = 16u * kbits;
    const device ushort* tw = tw_all + size_t(tile_flat) * nwords;
    half4 cv;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        uint bp = (s * 4u + j) * kbits;
        uint wi = bp >> 4, sh = bp & 15u;
        uint w0 = tw[wi], w1 = (wi + 1u < nwords) ? tw[wi + 1u] : tw[0];
        ushort q = ushort(((w0 << 16) | w1) >> (16u - sh));
        uint li = (uint(ushort(q * a0)) >> 10) + (uint(ushort(q * a1)) >> 10);
        cv[j] = tab[li];
    }
    out4[size_t(row) * (K >> 2) + col4] = half4(float4(cv) * g);
'''


@lru_cache(maxsize=1)
def _dequant_arena_f16_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_dequant_arena_f16",
        input_names=[
            "arena", "offsets16", "rate_ids", "wave_gamma", "ws",
            "v4_luts", "v1_tabs", "fast_pool", "fast_slots", "eids",
        ],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_DEQUANT_ARENA_F16_SRC,
        compile_options=_SAFE,
    )


_DUMMY_U8 = None
_DUMMY_I32 = None
_DUMMY_F16 = None


def _dummy_bufs():
    global _DUMMY_U8, _DUMMY_I32, _DUMMY_F16
    if _DUMMY_U8 is None:
        _DUMMY_U8 = mx.zeros((4,), dtype=mx.uint8)
        _DUMMY_I32 = mx.full((128,), -1, dtype=mx.int32)
        _DUMMY_F16 = mx.zeros((4,), dtype=mx.float16)
    return _DUMMY_U8, _DUMMY_I32, _DUMMY_F16


def dequant_arena_experts_f16(
    arena: mx.array,
    offsets16: mx.array,
    rate_ids: mx.array,
    wave_gamma: mx.array,
    ws: mx.array,
    eids: mx.array,
    *,
    m: int,
    k: int,
    v4_luts: mx.array | None = None,
    v1_tabs: mx.array | None = None,
    use_ap_lut: bool = False,
    fast_pool: mx.array | None = None,
    fast_slots: mx.array | None = None,
    apply_ws: bool = False,
) -> mx.array:
    """Dequantize selected experts ``eids[U]`` (any rate 0..13, incl. FP4/cached) -> ``[U, M, K]`` float16."""
    u = int(eids.size)
    if u == 0:
        return mx.zeros((0, m, k), dtype=mx.float16)
    du8, di32, df16 = _dummy_bufs()
    rb, cb = m // 16, k // 16
    per_e = rb * cb * 64
    use_fp = fast_pool is not None and fast_slots is not None
    return _dequant_arena_f16_kernel()(
        inputs=[
            arena, offsets16, rate_ids, wave_gamma, ws,
            v4_luts if v4_luts is not None else (arena if use_ap_lut else wave_gamma),
            v1_tabs if v1_tabs is not None else wave_gamma,
            fast_pool if use_fp else arena,
            fast_slots if use_fp else di32,
            eids.astype(mx.int32),
        ],
        template=[
            ("RB", rb), ("CB", cb), ("M", m), ("K", k),
            ("USE_AP_LUT", use_ap_lut), ("USE_FAST_POOL", use_fp), ("APPLY_WS", apply_ws),
        ],
        grid=(((per_e + 255) // 256) * 256, u, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(u, m, k)],
        output_dtypes=[mx.float16],
    )[0]


# ---------------------------------------------------------------------------
# 4. Dequant helpers for large-T prefill (hits Apple FP16 matrix units via mx.matmul)
# ---------------------------------------------------------------------------

_DEQUANT_BYTE_SRC = r'''
    const uint idx = thread_position_in_grid.x;
    const uint total = M * CB;
    if (idx >= total) return;
    const uint tc = idx % CB;
    const uint row = idx / CB;
    const uint tr = row >> 4;
    const uint4 pk = ((const device uint4*)w)[idx];
    const half g = wg[wave_idx(tr, tc, RB, CB)];
    device half4* op = ((device half4*)out) + idx * 4u;
    if constexpr (IS_E2M5) {
        op[0] = e2m5x4_h(pk.x) * g;
        op[1] = e2m5x4_h(pk.y) * g;
        op[2] = e2m5x4_h(pk.z) * g;
        op[3] = e2m5x4_h(pk.w) * g;
    } else {
        op[0] = half4(as_type<char4>(pk.x)) * g;
        op[1] = half4(as_type<char4>(pk.y)) * g;
        op[2] = half4(as_type<char4>(pk.z)) * g;
        op[3] = half4(as_type<char4>(pk.w)) * g;
    }
'''


@lru_cache(maxsize=1)
def _dequant_byte_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_dequant_byte",
        input_names=["w", "wg"],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_DEQUANT_BYTE_SRC,
        compile_options=_SAFE,
    )


def dequant_rot_byte_f16(w_u8: mx.array, wg_f16: mx.array, *, is_e2m5: bool) -> mx.array:
    m, k = w_u8.shape
    rb, cb = m // 16, k // 16
    total = m * cb
    return _dequant_byte_kernel()(
        inputs=[w_u8, wg_f16],
        template=[("M", m), ("RB", rb), ("CB", cb), ("IS_E2M5", is_e2m5)],
        grid=(((total + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, k)],
        output_dtypes=[mx.float16],
    )[0]


_DEQUANT_V1_SRC = r'''
    const uint idx = thread_position_in_grid.x;
    const uint total = RB * CB * 64u;
    if (idx >= total) return;
    const uint s4 = idx & 63u;
    const uint tile_flat = idx >> 6;
    const uint tc = tile_flat % CB;
    const uint tr = tile_flat / CB;
    constexpr uint NWORDS = 16u * KBITS;
    const device ushort* tw = trellis + size_t(tile_flat) * NWORDS;
    const half g = wg[wave_idx(tr, tc, RB, CB)];
    half4 v;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        uint bp = (s4 * 4u + j) * KBITS;
        uint wi = bp >> 4, sh = bp & 15u;
        uint w0 = tw[wi], w1 = (wi + 1u < NWORDS) ? tw[wi + 1u] : tw[0];
        ushort q = ushort(((w0 << 16) | w1) >> (16u - sh));
        v[j] = t_tab[s1_idx(q, ushort(A0), ushort(A1))] * g;
    }
    uint row = tr * 16u + (s4 >> 2);
    uint col4 = tc * 4u + (s4 & 3u);
    ((device half4*)out)[size_t(row) * (K >> 2) + col4] = v;
'''


@lru_cache(maxsize=1)
def _dequant_v1_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_dequant_v1",
        input_names=["trellis", "t_tab", "wg"],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_DEQUANT_V1_SRC,
        compile_options=_SAFE,
    )


def dequant_v1_f16(trellis: mx.array, t_tab_h: mx.array, wg_f16: mx.array, m: int, k: int, kbits: int) -> mx.array:
    rb, cb = m // 16, k // 16
    a0, a1 = S1_COEFFS[kbits]
    total = rb * cb * 64
    return _dequant_v1_kernel()(
        inputs=[trellis.view(mx.uint16), t_tab_h, wg_f16],
        template=[("RB", rb), ("CB", cb), ("K", k), ("KBITS", kbits), ("A0", a0), ("A1", a1)],
        grid=(((total + 255) // 256) * 256, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(m, k)],
        output_dtypes=[mx.float16],
    )[0]


# ---------------------------------------------------------------------------
# 5. Dense rotated matmul kernels (standalone + 5-way fused Q/Gate/K/V/R!)
# ---------------------------------------------------------------------------

# 16 lanes/row (8 rows per 128-thread TG): higher TG parallelism on o_proj (M=2304 -> 288 TGs).
_DENSE_E2M5_GEMV_SRC = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint r_in_sg = lane >> 4;  // 0..1
    const uint c_lane = lane & 15u;  // 0..15 (exact divisor of CB=144 and CB=192!)
    const uint row = (threadgroup_position_in_grid.x * 4u + sg) * 2u + r_in_sg;
    if (row >= M) return;
    const uint tr = row >> 4;
    const device uint4* wp = (const device uint4*)(w + size_t(row) * K);
    const device half4* xp = (const device half4*)xh;
    float acc = 0.0f;
    for (uint tc = c_lane; tc < CB; tc += 16u) {
        uint4 pk = wp[tc];
        half d = dot(e2m5x4_h(pk.x), xp[tc * 4u + 0u])
               + dot(e2m5x4_h(pk.y), xp[tc * 4u + 1u])
               + dot(e2m5x4_h(pk.z), xp[tc * 4u + 2u])
               + dot(e2m5x4_h(pk.w), xp[tc * 4u + 3u]);
        acc = fma(float(d), float(wg[wave_idx(tr, tc, RB, CB)]), acc);
    }
    acc = simd_sum16(acc);
    if (c_lane == 0u) out[row] = acc;
'''

# Split-K 8x8 MMA with single 16-byte uint4 weight loads!
_DENSE_E2M5_MMA_SRC = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint vr = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    const uint tc_l = ((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u;
    const uint row = threadgroup_position_in_grid.x * 8u + vr;
    const uint tr = row >> 4;
    const device uint4* wp = (const device uint4*)(w + size_t(row) * K);
    const uint v0 = min(tc_l, uint(NV - 1u)), v1 = min(tc_l + 1u, uint(NV - 1u));
    const device half4* xa = (const device half4*)(xh + size_t(v0) * K);
    const device half4* xb = (const device half4*)(xh + size_t(v1) * K);

    simdgroup_matrix<float, 8, 8> acc(0.0f);
    for (uint block = sg * 64u; block < K; block += SPLIT * 64u) {
        uint col = block + tc_l * 8u;
        uint4 pk = wp[col >> 4];
        half g = wg[wave_idx(tr, col >> 4, RB, CB)];
        half4 w0 = e2m5x4_h(pk.x) * g;
        half4 w1 = e2m5x4_h(pk.y) * g;
        half4 w2 = e2m5x4_h(pk.z) * g;
        half4 w3 = e2m5x4_h(pk.w) * g;
        uint jx = (block + vr * 8u) >> 2;
        half4 a0 = xa[jx], a1 = xa[jx + 1u];
        half4 b0 = xb[jx], b1 = xb[jx + 1u];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            simdgroup_matrix<half, 8, 8> wm, xm;
            wm.thread_elements()[0] = w0[j]; wm.thread_elements()[1] = w2[j];
            xm.thread_elements()[0] = a0[j]; xm.thread_elements()[1] = b0[j];
            simdgroup_multiply_accumulate(acc, wm, xm, acc);
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            simdgroup_matrix<half, 8, 8> wm, xm;
            wm.thread_elements()[0] = w1[j]; wm.thread_elements()[1] = w3[j];
            xm.thread_elements()[0] = a1[j]; xm.thread_elements()[1] = b1[j];
            simdgroup_multiply_accumulate(acc, wm, xm, acc);
        }
    }
    threadgroup float2 partial[SPLIT * 32];
    partial[sg * 32u + lane] = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float2 sum = float2(0.0f);
        for (uint p = 0; p < SPLIT; ++p) sum += partial[p * 32u + lane];
        if (tc_l < NV) out[size_t(tc_l) * M + row] = sum.x;
        if (tc_l + 1u < NV) out[size_t(tc_l + 1u) * M + row] = sum.y;
    }
'''

# 5-way fused Q/Gate/K/V/R E2M5 GEMV (T=1): ALL 8,576 rows in ONE launch!
# Offsets: Q=0(3072), Gate=3072(3072), K=6144(1024), V=7168(1024), R=8192(384).
# wg_all layout: Q(336), Gate(336), K(208), V(208), R(168) -> offsets 0, 336, 672, 880, 1088.
_QKVGR_HDR = _COMMON_HDR + r'''
inline void qkvgr_meta(uint row, thread uint& pid, thread uint& local_r, thread uint& rb, thread uint& wg_off) {
    if (row < 3072u)      { pid = 0u; local_r = row;         rb = 192u; wg_off = 0u; }
    else if (row < 6144u) { pid = 1u; local_r = row - 3072u; rb = 192u; wg_off = 336u; }
    else if (row < 7168u) { pid = 2u; local_r = row - 6144u; rb = 64u;  wg_off = 672u; }
    else if (row < 8192u) { pid = 3u; local_r = row - 7168u; rb = 64u;  wg_off = 880u; }
    else                  { pid = 4u; local_r = row - 8192u; rb = 24u;  wg_off = 1088u; }
}
'''

_QKVGR_E2M5_GEMV_SRC = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint r_in_sg = lane >> 3;
    const uint c_lane = lane & 7u;
    const uint row = (threadgroup_position_in_grid.x * 4u + sg) * 4u + r_in_sg;
    if (row >= 8576u) return;
    uint pid, local_r, rb, wg_off;
    qkvgr_meta(row, pid, local_r, rb, wg_off);
    const uint tr = local_r >> 4;
    const device uint4* wp = (const device uint4*)(w_all + size_t(row) * 2304u);
    const device half4* xp = (const device half4*)(xh_all + size_t(pid) * 2304u);
    const device half* wg = wg_all + wg_off;
    float acc = 0.0f;
    for (uint tc = c_lane; tc < 144u; tc += 8u) {
        uint4 pk = wp[tc];
        half d = dot(e2m5x4_h(pk.x), xp[tc * 4u + 0u])
               + dot(e2m5x4_h(pk.y), xp[tc * 4u + 1u])
               + dot(e2m5x4_h(pk.z), xp[tc * 4u + 2u])
               + dot(e2m5x4_h(pk.w), xp[tc * 4u + 3u]);
        acc = fma(float(d), float(wg[wave_idx(tr, tc, rb, 144u)]), acc);
    }
    acc = simd_sum8(acc);
    if (c_lane == 0u) out[row] = acc;
'''

# 5-way fused Q/Gate/K/V/R E2M5 MMA (T=2..8): ALL 8,576 rows in ONE launch (4 SGs = 32 rows/TG, uint4 loads)!
_QKVGR_E2M5_MMA_SRC = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint vr = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    const uint tc_l = ((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u;
    const uint row = (threadgroup_position_in_grid.x * 4u + sg) * 8u + vr;
    if (row >= 8576u) return;
    // All 5 segment boundaries are multiples of 128, so every 8-row simdgroup stays in 1 projection!
    uint pid, local_r, rb, wg_off;
    qkvgr_meta(row, pid, local_r, rb, wg_off);
    const uint tr = local_r >> 4;
    const device uint4* wp = (const device uint4*)(w_all + size_t(row) * 2304u);
    const device half* wg = wg_all + wg_off;
    const device half* xbase = xh_all + size_t(pid) * (size_t(NV) * 2304u);
    const uint v0 = min(tc_l, uint(NV - 1u)), v1 = min(tc_l + 1u, uint(NV - 1u));
    const device half4* xa = (const device half4*)(xbase + size_t(v0) * 2304u);
    const device half4* xb = (const device half4*)(xbase + size_t(v1) * 2304u);

    simdgroup_matrix<float, 8, 8> acc(0.0f);
    for (uint block = 0u; block < 2304u; block += 64u) {
        uint col = block + tc_l * 8u;
        uint4 pk = wp[col >> 4];
        half g = wg[wave_idx(tr, col >> 4, rb, 144u)];
        half4 w0 = e2m5x4_h(pk.x) * g;
        half4 w1 = e2m5x4_h(pk.y) * g;
        half4 w2 = e2m5x4_h(pk.z) * g;
        half4 w3 = e2m5x4_h(pk.w) * g;
        uint jx = (block + vr * 8u) >> 2;
        half4 a0 = xa[jx], a1 = xa[jx + 1u];
        half4 b0 = xb[jx], b1 = xb[jx + 1u];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            simdgroup_matrix<half, 8, 8> wm, xm;
            wm.thread_elements()[0] = w0[j]; wm.thread_elements()[1] = w2[j];
            xm.thread_elements()[0] = a0[j]; xm.thread_elements()[1] = b0[j];
            simdgroup_multiply_accumulate(acc, wm, xm, acc);
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j) {
            simdgroup_matrix<half, 8, 8> wm, xm;
            wm.thread_elements()[0] = w1[j]; wm.thread_elements()[1] = w3[j];
            xm.thread_elements()[0] = a1[j]; xm.thread_elements()[1] = b1[j];
            simdgroup_multiply_accumulate(acc, wm, xm, acc);
        }
    }
    if (tc_l < NV) out[size_t(tc_l) * 8576u + row] = acc.thread_elements()[0];
    if (tc_l + 1u < NV) out[size_t(tc_l + 1u) * 8576u + row] = acc.thread_elements()[1];
'''

# 5-way fused Q/Gate/K/V/R packed V1_400 kernel (for compact mode, 1 launch instead of 5!).
_QKVGR_V1_4_SRC = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint tr_glob = threadgroup_position_in_grid.x; // 0..535 (8576 / 16)
    const uint row_in_tile = lane & 15u;
    const uint sub = lane >> 4;

    threadgroup half t_full[128];
    for (uint i = tid; i < 127u; i += 32u * SPLIT) t_full[i] = t_tab_h[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pid, local_r, rb, wg_off;
    qkvgr_meta(tr_glob * 16u, pid, local_r, rb, wg_off);
    const uint tr = local_r >> 4;
    const device ushort* base_w = tr_all + size_t(tr_glob * 144u) * 64u;
    const device half* wg = wg_all + wg_off;
    const device half* xbase = xh_all + size_t(pid) * (size_t(NV) * 2304u);

    float acc[NV];
    #pragma clang loop unroll(full)
    for (uint v = 0; v < NV; ++v) acc[v] = 0.0f;

    const uint stride = SPLIT * 2u;
    const uint start = sg * 2u + sub;
    for (uint tc = start; tc < 144u; tc += stride) {
        const device ushort* tw = base_w + size_t(tc) * 64u;
        const device ushort* rw = tw + row_in_tile * 4u;
        uint w0 = rw[0], w1 = rw[1], w2 = rw[2], w3 = rw[3];
        uint w4 = (row_in_tile < 15u) ? rw[4] : tw[0];
        uint b0 = (w0 << 16) | w1, b1 = (w1 << 16) | w2;
        uint b2 = (w2 << 16) | w3, b3 = (w3 << 16) | w4;
        half4 c0, c1, c2, c3;
        #pragma clang loop unroll(full)
        for (uint s = 0; s < 4; ++s) {
            uint sh = 16u - s * 4u;
            c0[s] = t_full[s1_idx(ushort(b0 >> sh), 0x6A78u, 0x85CFu)];
            c1[s] = t_full[s1_idx(ushort(b1 >> sh), 0x6A78u, 0x85CFu)];
            c2[s] = t_full[s1_idx(ushort(b2 >> sh), 0x6A78u, 0x85CFu)];
            c3[s] = t_full[s1_idx(ushort(b3 >> sh), 0x6A78u, 0x85CFu)];
        }
        float g = float(wg[wave_idx(tr, tc, rb, 144u)]);
        #pragma clang loop unroll(full)
        for (uint v = 0; v < NV; ++v) {
            const device half4* x4 = (const device half4*)(xbase + size_t(v) * 2304u) + tc * 4u;
            half d = dot(c0, x4[0]) + dot(c1, x4[1]) + dot(c2, x4[2]) + dot(c3, x4[3]);
            acc[v] = fma(float(d), g, acc[v]);
        }
    }
    threadgroup float sh_acc[SPLIT * 16 * NV];
    #pragma clang loop unroll(full)
    for (uint v = 0; v < NV; ++v) {
        acc[v] += simd_shuffle_xor(acc[v], 16);
        if (sub == 0u) sh_acc[(sg * 16u + row_in_tile) * NV + v] = acc[v];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && sub == 0u) {
        #pragma clang loop unroll(full)
        for (uint v = 0; v < NV; ++v) {
            float sum = 0.0f;
            for (uint p = 0; p < SPLIT; ++p) sum += sh_acc[(p * 16u + row_in_tile) * NV + v];
            out[size_t(v) * 8576u + tr_glob * 16u + row_in_tile] = sum;
        }
    }
'''

# Standalone packed V1_400 dense rotated matmul (for o_proj in compact mode & unit tests).
_DENSE_V1_4_SRC = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint tr = threadgroup_position_in_grid.x;
    const uint row_in_tile = lane & 15u;
    const uint sub = lane >> 4;

    threadgroup half t_full[128];
    for (uint i = tid; i < 127u; i += 32u * SPLIT) t_full[i] = t_tab_h[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint NWORDS = 64u;
    const device ushort* base_w = trellis + size_t(tr * CB) * NWORDS;
    float acc[NV];
    #pragma clang loop unroll(full)
    for (uint v = 0; v < NV; ++v) acc[v] = 0.0f;

    const uint stride = SPLIT * 2u;
    const uint start = sg * 2u + sub;
    for (uint tc = start; tc < CB; tc += stride) {
        const device ushort* tw = base_w + size_t(tc) * NWORDS;
        const device ushort* rw = tw + row_in_tile * 4u;
        uint w0 = rw[0], w1 = rw[1], w2 = rw[2], w3 = rw[3];
        uint w4 = (row_in_tile < 15u) ? rw[4] : tw[0];
        uint b0 = (w0 << 16) | w1, b1 = (w1 << 16) | w2;
        uint b2 = (w2 << 16) | w3, b3 = (w3 << 16) | w4;
        half4 c0, c1, c2, c3;
        #pragma clang loop unroll(full)
        for (uint s = 0; s < 4; ++s) {
            uint sh = 16u - s * 4u;
            c0[s] = t_full[s1_idx(ushort(b0 >> sh), 0x6A78u, 0x85CFu)];
            c1[s] = t_full[s1_idx(ushort(b1 >> sh), 0x6A78u, 0x85CFu)];
            c2[s] = t_full[s1_idx(ushort(b2 >> sh), 0x6A78u, 0x85CFu)];
            c3[s] = t_full[s1_idx(ushort(b3 >> sh), 0x6A78u, 0x85CFu)];
        }
        float g = float(wg[wave_idx(tr, tc, RB, CB)]);
        #pragma clang loop unroll(full)
        for (uint v = 0; v < NV; ++v) {
            const device half4* x4 = (const device half4*)(xh + size_t(v) * K) + tc * 4u;
            half d = dot(c0, x4[0]) + dot(c1, x4[1]) + dot(c2, x4[2]) + dot(c3, x4[3]);
            acc[v] = fma(float(d), g, acc[v]);
        }
    }
    threadgroup float sh_acc[SPLIT * 16 * NV];
    #pragma clang loop unroll(full)
    for (uint v = 0; v < NV; ++v) {
        acc[v] += simd_shuffle_xor(acc[v], 16);
        if (sub == 0u) sh_acc[(sg * 16u + row_in_tile) * NV + v] = acc[v];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && sub == 0u) {
        #pragma clang loop unroll(full)
        for (uint v = 0; v < NV; ++v) {
            float sum = 0.0f;
            for (uint p = 0; p < SPLIT; ++p) sum += sh_acc[(p * 16u + row_in_tile) * NV + v];
            out[size_t(v) * M + tr * 16u + row_in_tile] = sum;
        }
    }
'''


@lru_cache(maxsize=1)
def _dense_e2m5_gemv():
    return mx.fast.metal_kernel(
        name="metallic_maj_dense_e2m5_gemv_v2",
        input_names=["xh", "w", "wg"],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_DENSE_E2M5_GEMV_SRC,
        compile_options=_SAFE,
    )


@lru_cache(maxsize=1)
def _dense_e2m5_mma():
    return mx.fast.metal_kernel(
        name="metallic_maj_dense_e2m5_mma_v2",
        input_names=["xh", "w", "wg"],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_DENSE_E2M5_MMA_SRC,
        compile_options=_SAFE,
    )


@lru_cache(maxsize=1)
def _qkvgr_e2m5_gemv():
    return mx.fast.metal_kernel(
        name="metallic_maj_qkvgr_e2m5_gemv",
        input_names=["xh_all", "w_all", "wg_all"],
        output_names=["out"],
        header=_QKVGR_HDR,
        source=_QKVGR_E2M5_GEMV_SRC,
        compile_options=_SAFE,
    )


@lru_cache(maxsize=1)
def _qkvgr_e2m5_mma():
    return mx.fast.metal_kernel(
        name="metallic_maj_qkvgr_e2m5_mma",
        input_names=["xh_all", "w_all", "wg_all"],
        output_names=["out"],
        header=_QKVGR_HDR,
        source=_QKVGR_E2M5_MMA_SRC,
        compile_options=_SAFE,
    )


@lru_cache(maxsize=1)
def _qkvgr_v1_4_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_qkvgr_v1_4",
        input_names=["xh_all", "tr_all", "t_tab_h", "wg_all"],
        output_names=["out"],
        header=_QKVGR_HDR,
        source=_QKVGR_V1_4_SRC,
        compile_options=_SAFE,
    )


@lru_cache(maxsize=1)
def _dense_v1_4_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_dense_v1_4",
        input_names=["xh", "trellis", "t_tab_h", "wg"],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_DENSE_V1_4_SRC,
        compile_options=_SAFE,
    )


def qkvgr_fused_forward(
    xq: mx.array,
    xk: mx.array,
    xv: mx.array,
    in_scales: mx.array,
    out_scales: mx.array,
    wg_all: mx.array,
    w_all: mx.array,
    *,
    is_e2m5: bool,
    t_tab_h: mx.array | None = None,
) -> mx.array:
    """Fused 3-launch Q/Gate/K/V/R forward for 1 <= T <= 8 -> [T, 8576] xq.dtype."""
    t = xq.shape[0]
    xh_all = _fwht_in_qkvgr_kernel()(
        inputs=[xq, xk, xv, in_scales],
        template=[("T", t), ("XT", xq.dtype)],
        grid=(3 * 128, t, 5),
        threadgroup=(128, 1, 1),
        output_shapes=[(5, t, 2304)],
        output_dtypes=[mx.float16],
    )[0]
    if is_e2m5:
        if t == 1:
            y_rot = _qkvgr_e2m5_gemv()(
                inputs=[xh_all, w_all, wg_all],
                grid=(((QKVGR_TOTAL + 15) // 16) * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(1, QKVGR_TOTAL)],
                output_dtypes=[mx.float32],
            )[0]
        else:
            y_rot = _qkvgr_e2m5_mma()(
                inputs=[xh_all, w_all, wg_all],
                template=[("NV", t)],
                grid=(((QKVGR_TOTAL + 31) // 32) * 128, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(t, QKVGR_TOTAL)],
                output_dtypes=[mx.float32],
            )[0]
    else:
        split = 2
        y_rot = _qkvgr_v1_4_kernel()(
            inputs=[xh_all, w_all.view(mx.uint16), t_tab_h, wg_all],
            template=[("NV", t), ("SPLIT", split)],
            grid=((QKVGR_TOTAL // 16) * 32 * split, 1, 1),
            threadgroup=(32 * split, 1, 1),
            output_shapes=[(t, QKVGR_TOTAL)],
            output_dtypes=[mx.float32],
        )[0]
    return _fwht_out_qkvgr_kernel()(
        inputs=[y_rot, out_scales],
        template=[("OT", xq.dtype)],
        grid=(5 * 256, t, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(t, QKVGR_TOTAL)],
        output_dtypes=[xq.dtype],
    )[0]


def dense_e2m5_project(xh: mx.array, w_u8: mx.array, wg_f16: mx.array) -> mx.array:
    """Compute xh[T, K] @ (E2M5(w) * gfull)^T -> [T, M] float32."""
    t, k = xh.shape
    m = w_u8.shape[0]
    rb, cb = m // 16, k // 16
    if t == 1:
        return _dense_e2m5_gemv()(
            inputs=[xh[0], w_u8, wg_f16],
            template=[("M", m), ("K", k), ("RB", rb), ("CB", cb)],
            grid=(((m + 7) // 8) * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, m)],
            output_dtypes=[mx.float32],
        )[0]
    if 2 <= t <= 8 and m % 8 == 0 and k % 64 == 0:
        split = 2 if m >= 2048 else 4
        return _dense_e2m5_mma()(
            inputs=[xh, w_u8, wg_f16],
            template=[("M", m), ("K", k), ("RB", rb), ("CB", cb), ("NV", t), ("SPLIT", split)],
            grid=((m // 8) * 32 * split, 1, 1),
            threadgroup=(32 * split, 1, 1),
            output_shapes=[(t, m)],
            output_dtypes=[mx.float32],
        )[0]
    wf = dequant_rot_byte_f16(w_u8, wg_f16, is_e2m5=True)
    return (xh @ wf.T).astype(mx.float32)


def dense_v1_4_project(xh: mx.array, trellis: mx.array, t_tab_h: mx.array, wg_f16: mx.array, m: int) -> mx.array:
    """Compute xh[T, K] @ (V1_4(trellis) * gfull)^T -> [T, M] float32."""
    t, k = xh.shape
    rb, cb = m // 16, k // 16
    if 1 <= t <= 8:
        split = 4 if m >= 1024 else 8
        return _dense_v1_4_kernel()(
            inputs=[xh, trellis.view(mx.uint16), t_tab_h, wg_f16],
            template=[("RB", rb), ("CB", cb), ("M", m), ("K", k), ("NV", t), ("SPLIT", split)],
            grid=(rb * 32 * split, 1, 1),
            threadgroup=(32 * split, 1, 1),
            output_shapes=[(t, m)],
            output_dtypes=[mx.float32],
        )[0]
    wf = dequant_v1_f16(trellis, t_tab_h, wg_f16, m, k, 4)
    return (xh @ wf.T).astype(mx.float32)


# ---------------------------------------------------------------------------
# 6. Heterogeneous routed expert kernels (with 2-tile V4 prefetch unroll,
#    LANES=8 GEMV, uint4 MMA, fused gate+up, and in-place down ws scaling!)
# ---------------------------------------------------------------------------

_EXPERT_HDR = _COMMON_HDR + r'''
template <uint TBITS, uint NV_MAX>
inline void eval_v4_run(
    const device ushort* base_w,
    const device half4* lut,
    const device half* wg,
    const device half* xh,
    const thread uint* x_rows,
    uint m_run,
    uint tr,
    uint rb,
    uint cb,
    uint K,
    uint row_in_tile,
    uint start,
    uint stride,
    thread float* acc
) {
    constexpr uint NWORDS = 4u * TBITS;
    const uint step0 = row_in_tile * 4u;
    if (m_run == 1u) {
        const device half4* xr = (const device half4*)(xh + size_t(x_rows[0]) * K);
        float a0 = 0.0f;
        for (uint tc = start; tc < cb; tc += stride * 2u) {
            uint tc1 = tc + stride;
            uint4 qa = unpack_v4_row<TBITS>(base_w + size_t(tc) * NWORDS, step0);
            half4 ca0 = lut[qa.x], ca1 = lut[qa.y], ca2 = lut[qa.z], ca3 = lut[qa.w];
            half4 cb0, cb1, cb2, cb3;
            if (tc1 < cb) {
                uint4 qb = unpack_v4_row<TBITS>(base_w + size_t(tc1) * NWORDS, step0);
                cb0 = lut[qb.x]; cb1 = lut[qb.y]; cb2 = lut[qb.z]; cb3 = lut[qb.w];
            }
            const device half4* xa = xr + tc * 4u;
            half da = dot(ca0, xa[0]) + dot(ca1, xa[1]) + dot(ca2, xa[2]) + dot(ca3, xa[3]);
            a0 = fma(float(da), float(wg[wave_idx(tr, tc, rb, cb)]), a0);
            if (tc1 < cb) {
                const device half4* xb = xr + tc1 * 4u;
                half db = dot(cb0, xb[0]) + dot(cb1, xb[1]) + dot(cb2, xb[2]) + dot(cb3, xb[3]);
                a0 = fma(float(db), float(wg[wave_idx(tr, tc1, rb, cb)]), a0);
            }
        }
        acc[0] = a0;
        return;
    }
    for (uint tc = start; tc < cb; tc += stride) {
        uint4 qa = unpack_v4_row<TBITS>(base_w + size_t(tc) * NWORDS, step0);
        half4 c0 = lut[qa.x], c1 = lut[qa.y], c2 = lut[qa.z], c3 = lut[qa.w];
        float g = float(wg[wave_idx(tr, tc, rb, cb)]);
        for (uint v = 0; v < m_run; ++v) {
            const device half4* x4 = (const device half4*)(xh + size_t(x_rows[v]) * K) + tc * 4u;
            half d = dot(c0, x4[0]) + dot(c1, x4[1]) + dot(c2, x4[2]) + dot(c3, x4[3]);
            acc[v] = fma(float(d), g, acc[v]);
        }
    }
}

template <uint TBITS, uint NV_MAX>
inline void eval_v4_run_ap(
    const device ushort* base_w,
    const device uint* lut32k,
    const device half* wg,
    const device half* xh,
    const thread uint* x_rows,
    uint m_run,
    uint tr,
    uint rb,
    uint cb,
    uint K,
    uint row_in_tile,
    uint start,
    uint stride,
    thread float* acc
) {
    constexpr uint NWORDS = 4u * TBITS;
    const uint step0 = row_in_tile * 4u;
    if (m_run == 1u) {
        const device half4* xr = (const device half4*)(xh + size_t(x_rows[0]) * K);
        float a0 = 0.0f;
        for (uint tc = start; tc < cb; tc += stride * 2u) {
            uint tc1 = tc + stride;
            uint4 qa = unpack_v4_row<TBITS>(base_w + size_t(tc) * NWORDS, step0);
            uint ua0 = lut32k[qa.x >> 1], ua1 = lut32k[qa.y >> 1], ua2 = lut32k[qa.z >> 1], ua3 = lut32k[qa.w >> 1];
            uint4 qb = 0u;
            uint ub0 = 0u, ub1 = 0u, ub2 = 0u, ub3 = 0u;
            if (tc1 < cb) {
                qb = unpack_v4_row<TBITS>(base_w + size_t(tc1) * NWORDS, step0);
                ub0 = lut32k[qb.x >> 1]; ub1 = lut32k[qb.y >> 1]; ub2 = lut32k[qb.z >> 1]; ub3 = lut32k[qb.w >> 1];
            }
            half4 ca0 = e2m5x4_h(ua0 ^ ((0u - (qa.x & 1u)) & 0x80808080u));
            half4 ca1 = e2m5x4_h(ua1 ^ ((0u - (qa.y & 1u)) & 0x80808080u));
            half4 ca2 = e2m5x4_h(ua2 ^ ((0u - (qa.z & 1u)) & 0x80808080u));
            half4 ca3 = e2m5x4_h(ua3 ^ ((0u - (qa.w & 1u)) & 0x80808080u));
            const device half4* xa = xr + tc * 4u;
            half da = dot(ca0, xa[0]) + dot(ca1, xa[1]) + dot(ca2, xa[2]) + dot(ca3, xa[3]);
            a0 = fma(float(da), float(wg[wave_idx(tr, tc, rb, cb)]), a0);
            if (tc1 < cb) {
                half4 cb0 = e2m5x4_h(ub0 ^ ((0u - (qb.x & 1u)) & 0x80808080u));
                half4 cb1 = e2m5x4_h(ub1 ^ ((0u - (qb.y & 1u)) & 0x80808080u));
                half4 cb2 = e2m5x4_h(ub2 ^ ((0u - (qb.z & 1u)) & 0x80808080u));
                half4 cb3 = e2m5x4_h(ub3 ^ ((0u - (qb.w & 1u)) & 0x80808080u));
                const device half4* xb = xr + tc1 * 4u;
                half db = dot(cb0, xb[0]) + dot(cb1, xb[1]) + dot(cb2, xb[2]) + dot(cb3, xb[3]);
                a0 = fma(float(db), float(wg[wave_idx(tr, tc1, rb, cb)]), a0);
            }
        }
        acc[0] = a0;
        return;
    }
    for (uint tc = start; tc < cb; tc += stride) {
        uint4 qa = unpack_v4_row<TBITS>(base_w + size_t(tc) * NWORDS, step0);
        half4 c0 = e2m5x4_ap_h(lut32k, qa.x);
        half4 c1 = e2m5x4_ap_h(lut32k, qa.y);
        half4 c2 = e2m5x4_ap_h(lut32k, qa.z);
        half4 c3 = e2m5x4_ap_h(lut32k, qa.w);
        float g = float(wg[wave_idx(tr, tc, rb, cb)]);
        for (uint v = 0; v < m_run; ++v) {
            const device half4* x4 = (const device half4*)(xh + size_t(x_rows[v]) * K) + tc * 4u;
            half d = dot(c0, x4[0]) + dot(c1, x4[1]) + dot(c2, x4[2]) + dot(c3, x4[3]);
            acc[v] = fma(float(d), g, acc[v]);
        }
    }
}

template <uint KBITS, ushort A0, ushort A1, uint NV_MAX>
inline void eval_v1_run(
    const device ushort* base_w,
    const threadgroup half* t_full,
    const device half* wg,
    const device half* xh,
    const thread uint* x_rows,
    uint m_run,
    uint tr,
    uint rb,
    uint cb,
    uint K,
    uint row_in_tile,
    uint start,
    uint stride,
    thread float* acc
) {
    constexpr uint NWORDS = 16u * KBITS;
    for (uint tc = start; tc < cb; tc += stride) {
        const device ushort* tw = base_w + size_t(tc) * NWORDS;
        half4 c0, c1, c2, c3;
        if constexpr (KBITS == 2u) {
            const device ushort* rw = tw + row_in_tile * 2u;
            uint w0 = rw[0], w1 = rw[1];
            uint w2 = (row_in_tile < 15u) ? rw[2] : tw[0];
            uint b0 = (w0 << 16) | w1, b1 = (w1 << 16) | w2;
            #pragma clang loop unroll(full)
            for (uint s = 0; s < 4; ++s) {
                c0[s] = t_full[s1_idx(ushort(b0 >> (16u - s * 2u)), A0, A1)];
                c1[s] = t_full[s1_idx(ushort(b0 >> (8u - s * 2u)), A0, A1)];
                c2[s] = t_full[s1_idx(ushort(b1 >> (16u - s * 2u)), A0, A1)];
                c3[s] = t_full[s1_idx(ushort(b1 >> (8u - s * 2u)), A0, A1)];
            }
        } else if constexpr (KBITS == 3u) {
            const device ushort* rw = tw + row_in_tile * 3u;
            uint w0 = rw[0], w1 = rw[1], w2 = rw[2];
            uint w3 = (row_in_tile < 15u) ? rw[3] : tw[0];
            uint b0 = (w0 << 16) | w1, b1 = (w1 << 16) | w2, b2 = (w2 << 16) | w3;
            #pragma clang loop unroll(full)
            for (uint s = 0; s < 16; ++s) {
                uint bp = s * 3u;
                uint wi = bp >> 4, sh = bp & 15u;
                uint bv = (wi == 0u) ? b0 : ((wi == 1u) ? b1 : b2);
                half val = t_full[s1_idx(ushort(bv >> (16u - sh)), A0, A1)];
                if (s < 4u) c0[s] = val;
                else if (s < 8u) c1[s - 4u] = val;
                else if (s < 12u) c2[s - 8u] = val;
                else c3[s - 12u] = val;
            }
        } else {
            const device ushort* rw = tw + row_in_tile * 4u;
            uint w0 = rw[0], w1 = rw[1], w2 = rw[2], w3 = rw[3];
            uint w4 = (row_in_tile < 15u) ? rw[4] : tw[0];
            uint b0 = (w0 << 16) | w1, b1 = (w1 << 16) | w2;
            uint b2 = (w2 << 16) | w3, b3 = (w3 << 16) | w4;
            #pragma clang loop unroll(full)
            for (uint s = 0; s < 4; ++s) {
                uint sh = 16u - s * 4u;
                c0[s] = t_full[s1_idx(ushort(b0 >> sh), A0, A1)];
                c1[s] = t_full[s1_idx(ushort(b1 >> sh), A0, A1)];
                c2[s] = t_full[s1_idx(ushort(b2 >> sh), A0, A1)];
                c3[s] = t_full[s1_idx(ushort(b3 >> sh), A0, A1)];
            }
        }
        float g = float(wg[wave_idx(tr, tc, rb, cb)]);
        for (uint v = 0; v < m_run; ++v) {
            const device half4* x4 = (const device half4*)(xh + size_t(x_rows[v]) * K) + tc * 4u;
            half d = dot(c0, x4[0]) + dot(c1, x4[1]) + dot(c2, x4[2]) + dot(c3, x4[3]);
            acc[v] = fma(float(d), g, acc[v]);
        }
    }
}
'''

_EXPERT_MIXED_SRC = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint tr = threadgroup_position_in_grid.x;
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
    const device half* wg = wave_gamma + size_t(e) * (RB + CB);
    const float post_ws = APPLY_WS ? ws[e] : 1.0f;

    if (rate == 12u || rate == 13u) {
        if (m_run >= 2u && SPLIT == 2u) {
            const uint vr = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
            const uint tc_l = ((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u;
            const uint row = tr * 16u + sg * 8u + vr;
            const device uint4* wp = (const device uint4*)(ep + size_t(row) * K);
            const uint r0 = r + min(tc_l, m_run - 1u);
            const uint r1 = r + min(tc_l + 1u, m_run - 1u);
            const device half4* xa = (const device half4*)(xh + size_t(USE_SRC ? uint(src[r0]) : r0) * K);
            const device half4* xb = (const device half4*)(xh + size_t(USE_SRC ? uint(src[r1]) : r1) * K);
            const half g_mul = (rate == 12u) ? half(1.0f / 127.0f) : half(1.0f);
            simdgroup_matrix<float, 8, 8> acc(0.0f);
            for (uint block = 0u; block < K; block += 64u) {
                uint col = block + tc_l * 8u;
                uint4 pk = wp[col >> 4];
                half g = wg[wave_idx(tr, col >> 4, RB, CB)] * g_mul;
                half4 w0, w1, w2, w3;
                if (rate == 12u) {
                    w0 = half4(as_type<char4>(pk.x)) * g;
                    w1 = half4(as_type<char4>(pk.y)) * g;
                    w2 = half4(as_type<char4>(pk.z)) * g;
                    w3 = half4(as_type<char4>(pk.w)) * g;
                } else {
                    w0 = e2m5x4_h(pk.x) * g;
                    w1 = e2m5x4_h(pk.y) * g;
                    w2 = e2m5x4_h(pk.z) * g;
                    w3 = e2m5x4_h(pk.w) * g;
                }
                uint jx = (block + vr * 8u) >> 2;
                half4 a0 = xa[jx], a1 = xa[jx + 1u];
                half4 b0 = xb[jx], b1 = xb[jx + 1u];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_matrix<half, 8, 8> wm, xm;
                    wm.thread_elements()[0] = w0[j]; wm.thread_elements()[1] = w2[j];
                    xm.thread_elements()[0] = a0[j]; xm.thread_elements()[1] = b0[j];
                    simdgroup_multiply_accumulate(acc, wm, xm, acc);
                }
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_matrix<half, 8, 8> wm, xm;
                    wm.thread_elements()[0] = w1[j]; wm.thread_elements()[1] = w3[j];
                    xm.thread_elements()[0] = a1[j]; xm.thread_elements()[1] = b1[j];
                    simdgroup_multiply_accumulate(acc, wm, xm, acc);
                }
            }
            const float unscale = ((rate == 12u) ? 127.0f : 1.0f) * post_ws;
            if (tc_l < m_run) out[size_t(USE_DST ? uint(dst[r0]) : r0) * M + row] = acc.thread_elements()[0] * unscale;
            if (tc_l + 1u < m_run) out[size_t(USE_DST ? uint(dst[r1]) : r1) * M + row] = acc.thread_elements()[1] * unscale;
            return;
        }
        // Coalesced 8-lane/row GEMV (4 rows per simdgroup, exact divisor of CB=72 and CB=144!).
        const uint r_in_sg = lane >> 3;
        const uint c_lane = lane & 7u;
        uint x_rows[8];
        for (uint v = 0; v < m_run; ++v) x_rows[v] = USE_SRC ? uint(src[r + v]) : (r + v);
        for (uint base_ri = sg * 4u; base_ri < 16u; base_ri += SPLIT * 4u) {
            uint row = tr * 16u + base_ri + r_in_sg;
            const device uint4* wp = (const device uint4*)(ep + size_t(row) * K);
            float acc[8];
            for (uint v = 0; v < m_run; ++v) acc[v] = 0.0f;
            for (uint tc = c_lane; tc < CB; tc += 8u) {
                uint4 pk = wp[tc];
                float g = float(wg[wave_idx(tr, tc, RB, CB)]);
                if (rate == 12u) {
                    float4 w0 = float4(half4(as_type<char4>(pk.x)));
                    float4 w1 = float4(half4(as_type<char4>(pk.y)));
                    float4 w2 = float4(half4(as_type<char4>(pk.z)));
                    float4 w3 = float4(half4(as_type<char4>(pk.w)));
                    for (uint v = 0; v < m_run; ++v) {
                        const device half4* xp = (const device half4*)(xh + size_t(x_rows[v]) * K) + tc * 4u;
                        float d = dot(w0, float4(xp[0])) + dot(w1, float4(xp[1]))
                                + dot(w2, float4(xp[2])) + dot(w3, float4(xp[3]));
                        acc[v] = fma(d, g, acc[v]);
                    }
                } else {
                    half4 w0 = e2m5x4_h(pk.x), w1 = e2m5x4_h(pk.y), w2 = e2m5x4_h(pk.z), w3 = e2m5x4_h(pk.w);
                    for (uint v = 0; v < m_run; ++v) {
                        const device half4* xp = (const device half4*)(xh + size_t(x_rows[v]) * K) + tc * 4u;
                        half d = dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3]);
                        acc[v] = fma(float(d), g, acc[v]);
                    }
                }
            }
            for (uint v = 0; v < m_run; ++v) {
                float s = simd_sum8(acc[v]) * post_ws;
                if (c_lane == 0u) out[size_t(USE_DST ? uint(dst[r + v]) : (r + v)) * M + row] = s;
            }
        }
        return;
    }

    if (rate == 11u) {
        uint x_rows[8];
        for (uint v = 0; v < m_run; ++v) x_rows[v] = USE_SRC ? uint(src[r + v]) : (r + v);
        const device uchar* codes = ep;
        const device uchar* scales = ep + size_t(M) * (K >> 1);
        const float outer = ws[e];
        for (uint ri = sg; ri < 16u; ri += SPLIT) {
            uint row = tr * 16u + ri;
            const device uchar* cp = codes + size_t(row) * (K >> 1);
            const device uchar* sp = scales + size_t(row) * (K >> 4);
            float acc[8];
            for (uint v = 0; v < m_run; ++v) acc[v] = 0.0f;
            for (uint tc = lane; tc < CB; tc += 32u) {
                float sc = fp8_e4m3(sp[tc]) * outer;
                float wv[16];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j) {
                    uint byte = cp[tc * 8u + j];
                    wv[j * 2u] = fp4_nib(byte & 0x0Fu);
                    wv[j * 2u + 1u] = fp4_nib(byte >> 4);
                }
                for (uint v = 0; v < m_run; ++v) {
                    const device half* xp = xh + size_t(x_rows[v]) * K + tc * 16u;
                    float d = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 16; ++j) d = fma(wv[j], float(xp[j]), d);
                    acc[v] = fma(d, sc, acc[v]);
                }
            }
            for (uint v = 0; v < m_run; ++v) {
                float s = simd_sum(acc[v]);
                if (lane == 0u) out[size_t(USE_DST ? uint(dst[r + v]) : (r + v)) * M + row] = s;
            }
        }
        return;
    }

    const uint row_in_tile = lane & 15u;
    const uint sub = lane >> 4;
    const uint start = sg * 2u + sub;
    const uint stride = SPLIT * 2u;
    uint x_rows[8];
    for (uint v = 0; v < m_run; ++v) x_rows[v] = USE_SRC ? uint(src[r + v]) : (r + v);
    float acc[8];
    for (uint v = 0; v < m_run; ++v) acc[v] = 0.0f;

    threadgroup half t_full[128];
    if (rate >= 8u) {
        const device half* src_tab = v1_tabs + (rate - 8u) * 128u;
        for (uint i = tid; i < 127u; i += 32u * SPLIT) t_full[i] = src_tab[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device ushort* tw_all = (const device ushort*)ep;
    if constexpr (USE_AP_LUT) {
        const device uint* v4_ap = (const device uint*)v4_luts;
        switch (rate) {
            case 0u: eval_v4_run_ap<2u, 8u>(tw_all + size_t(tr * CB) * 8u, v4_ap + 0ul * 32768ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 1u: eval_v4_run_ap<3u, 8u>(tw_all + size_t(tr * CB) * 12u, v4_ap + 1ul * 32768ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 2u: eval_v4_run_ap<4u, 8u>(tw_all + size_t(tr * CB) * 16u, v4_ap + 2ul * 32768ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 3u: eval_v4_run_ap<5u, 8u>(tw_all + size_t(tr * CB) * 20u, v4_ap + 3ul * 32768ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 4u: eval_v4_run_ap<6u, 8u>(tw_all + size_t(tr * CB) * 24u, v4_ap + 4ul * 32768ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 5u: eval_v4_run_ap<7u, 8u>(tw_all + size_t(tr * CB) * 28u, v4_ap + 5ul * 32768ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 6u: eval_v4_run_ap<9u, 8u>(tw_all + size_t(tr * CB) * 36u, v4_ap + 6ul * 32768ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 7u: eval_v4_run_ap<10u, 8u>(tw_all + size_t(tr * CB) * 40u, v4_ap + 7ul * 32768ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 8u: eval_v1_run<2u, 0x7AE6u, 0xC8B3u, 8u>(tw_all + size_t(tr * CB) * 32u, t_full, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 9u: eval_v1_run<3u, 0x7474u, 0xAB1Du, 8u>(tw_all + size_t(tr * CB) * 48u, t_full, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 10u: eval_v1_run<4u, 0x6A78u, 0x85CFu, 8u>(tw_all + size_t(tr * CB) * 64u, t_full, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
        }
    } else {
        const device half4* v4_luts4 = (const device half4*)v4_luts;
        switch (rate) {
            case 0u: eval_v4_run<2u, 8u>(tw_all + size_t(tr * CB) * 8u, v4_luts4 + 0ul * 65536ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 1u: eval_v4_run<3u, 8u>(tw_all + size_t(tr * CB) * 12u, v4_luts4 + 1ul * 65536ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 2u: eval_v4_run<4u, 8u>(tw_all + size_t(tr * CB) * 16u, v4_luts4 + 2ul * 65536ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 3u: eval_v4_run<5u, 8u>(tw_all + size_t(tr * CB) * 20u, v4_luts4 + 3ul * 65536ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 4u: eval_v4_run<6u, 8u>(tw_all + size_t(tr * CB) * 24u, v4_luts4 + 4ul * 65536ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 5u: eval_v4_run<7u, 8u>(tw_all + size_t(tr * CB) * 28u, v4_luts4 + 5ul * 65536ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 6u: eval_v4_run<9u, 8u>(tw_all + size_t(tr * CB) * 36u, v4_luts4 + 6ul * 65536ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 7u: eval_v4_run<10u, 8u>(tw_all + size_t(tr * CB) * 40u, v4_luts4 + 7ul * 65536ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 8u: eval_v1_run<2u, 0x7AE6u, 0xC8B3u, 8u>(tw_all + size_t(tr * CB) * 32u, t_full, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 9u: eval_v1_run<3u, 0x7474u, 0xAB1Du, 8u>(tw_all + size_t(tr * CB) * 48u, t_full, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 10u: eval_v1_run<4u, 0x6A78u, 0x85CFu, 8u>(tw_all + size_t(tr * CB) * 64u, t_full, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
        }
    }

    threadgroup float sh_acc[SPLIT * 16 * 8];
    for (uint v = 0; v < m_run; ++v) {
        acc[v] += simd_shuffle_xor(acc[v], 16);
        if (sub == 0u) sh_acc[(sg * 16u + row_in_tile) * 8u + v] = acc[v];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && sub == 0u) {
        for (uint v = 0; v < m_run; ++v) {
            float sum = 0.0f;
            for (uint p = 0; p < SPLIT; ++p) sum += sh_acc[(p * 16u + row_in_tile) * 8u + v];
            out[size_t(USE_DST ? uint(dst[r + v]) : (r + v)) * M + tr * 16u + row_in_tile] = sum * post_ws;
        }
    }
'''

# Dedicated uniform byte-expanded routed expert GEMV (T=1): 8 lanes/row = 16 rows/TG!
# Exact divisor of BOTH CB=72 (down: 9 iters) AND CB=144 (gate/up: 18 iters) -> ZERO idle lanes!
_EXPERT_FAST_GEMV_SRC = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint r_in_sg = lane >> 3;
    const uint c_lane = lane & 7u;
    const uint row = (threadgroup_position_in_grid.x * 4u + sg) * 4u + r_in_sg;
    if (row >= M) return;
    const uint r = threadgroup_position_in_grid.y;
    const uint e = uint(ids[r]);
    const uint rate = uint(rate_ids[e]);
    const device uchar* ep = arena + size_t(offsets16[e]) * 16ul;
    const uint xr_idx = USE_SRC ? uint(src[r]) : r;
    const device half* xrow = xh + size_t(xr_idx) * K;
    const uint out_r = USE_DST ? uint(dst[r]) : r;

    if (rate == 11u) {
        const device uchar* cp = ep + size_t(row) * (K >> 1);
        const device uchar* sp = ep + size_t(M) * (K >> 1) + size_t(row) * (K >> 4);
        const float outer = ws[e];
        float acc = 0.0f;
        for (uint tc = c_lane; tc < CB; tc += 8u) {
            float sc = fp8_e4m3(sp[tc]) * outer;
            float d = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 8; ++j) {
                uint byte = cp[tc * 8u + j];
                d = fma(fp4_nib(byte & 0x0Fu), float(xrow[tc * 16u + j * 2u]), d);
                d = fma(fp4_nib(byte >> 4), float(xrow[tc * 16u + j * 2u + 1u]), d);
            }
            acc = fma(d, sc, acc);
        }
        acc = simd_sum8(acc);
        if (c_lane == 0u) out[size_t(out_r) * M + row] = acc;
        return;
    }

    const uint tr = row >> 4;
    const device uint4* wp = (const device uint4*)(ep + size_t(row) * K);
    const device half4* xp = (const device half4*)xrow;
    const device half* wg = wave_gamma + size_t(e) * (RB + CB);
    const float post_ws = APPLY_WS ? ws[e] : 1.0f;
    float acc = 0.0f;
    if (rate == 12u) {
        for (uint tc = c_lane; tc < CB; tc += 8u) {
            uint4 pk = wp[tc];
            float d = dot(float4(half4(as_type<char4>(pk.x))), float4(xp[tc * 4u + 0u]))
                    + dot(float4(half4(as_type<char4>(pk.y))), float4(xp[tc * 4u + 1u]))
                    + dot(float4(half4(as_type<char4>(pk.z))), float4(xp[tc * 4u + 2u]))
                    + dot(float4(half4(as_type<char4>(pk.w))), float4(xp[tc * 4u + 3u]));
            acc = fma(d, float(wg[wave_idx(tr, tc, RB, CB)]), acc);
        }
    } else {
        for (uint tc = c_lane; tc < CB; tc += 8u) {
            uint4 pk = wp[tc];
            half d = dot(e2m5x4_h(pk.x), xp[tc * 4u + 0u])
                   + dot(e2m5x4_h(pk.y), xp[tc * 4u + 1u])
                   + dot(e2m5x4_h(pk.z), xp[tc * 4u + 2u])
                   + dot(e2m5x4_h(pk.w), xp[tc * 4u + 3u]);
            acc = fma(float(d), float(wg[wave_idx(tr, tc, RB, CB)]), acc);
        }
    }
    acc = simd_sum8(acc) * post_ws;
    if (c_lane == 0u) out[size_t(out_r) * M + row] = acc;
'''

# Dedicated uniform byte-expanded routed expert MMA (T >= 2):
# - m_run == 1 routes take 8-lane coalesced uint4 GEMV (zero wasted MMA columns!).
# - m_run >= 2 routes take 8x8 half->float MMA with single 16-byte uint4 weight loads!
_EXPERT_FAST_MMA_SRC = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint r = threadgroup_position_in_grid.y;
    const int e_i = ids[r];
    const uint m_run = expert_run_len<SMALL_T>(ids, r, uint(R), e_i);
    if (m_run == 0u) return;

    const uint e = uint(e_i);
    const uint rate = uint(rate_ids[e]);
    const device uchar* ep = arena + size_t(offsets16[e]) * 16ul;
    const float post_ws = APPLY_WS ? ws[e] : 1.0f;
    const uint row_base = threadgroup_position_in_grid.x * 32u;

    if (rate == 11u) {
        const device uchar* codes = ep;
        const device uchar* scales = ep + size_t(M) * (K >> 1);
        const float outer = ws[e];
        uint x_rows[8];
        for (uint v = 0; v < m_run; ++v) x_rows[v] = USE_SRC ? uint(src[r + v]) : (r + v);
        for (uint ri = sg; ri < 32u; ri += 4u) {
            uint row = row_base + ri;
            if (row >= M) continue;
            const device uchar* cp = codes + size_t(row) * (K >> 1);
            const device uchar* sp = scales + size_t(row) * (K >> 4);
            float acc[8];
            for (uint v = 0; v < m_run; ++v) acc[v] = 0.0f;
            for (uint tc = lane; tc < CB; tc += 32u) {
                float sc = fp8_e4m3(sp[tc]) * outer;
                float wv[16];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 8; ++j) {
                    uint byte = cp[tc * 8u + j];
                    wv[j * 2u] = fp4_nib(byte & 0x0Fu);
                    wv[j * 2u + 1u] = fp4_nib(byte >> 4);
                }
                for (uint v = 0; v < m_run; ++v) {
                    const device half* xp = xh + size_t(x_rows[v]) * K + tc * 16u;
                    float d = 0.0f;
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < 16; ++j) d = fma(wv[j], float(xp[j]), d);
                    acc[v] = fma(d, sc, acc[v]);
                }
            }
            for (uint v = 0; v < m_run; ++v) {
                float s = simd_sum(acc[v]);
                if (lane == 0u) out[size_t(USE_DST ? uint(dst[r + v]) : (r + v)) * M + row] = s;
            }
        }
        return;
    }

    const device half* wg = wave_gamma + size_t(e) * (RB + CB);
    if (m_run == 1u) {
        const uint r_in_sg = lane >> 3;
        const uint c_lane = lane & 7u;
        const device half4* xp = (const device half4*)(xh + size_t(USE_SRC ? uint(src[r]) : r) * K);
        const uint out_r = USE_DST ? uint(dst[r]) : r;
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint row = row_base + (pass * 16u) + sg * 4u + r_in_sg;
            if (row >= M) continue;
            uint tr = row >> 4;
            const device uint4* wp = (const device uint4*)(ep + size_t(row) * K);
            float acc = 0.0f;
            if (rate == 12u) {
                for (uint tc = c_lane; tc < CB; tc += 8u) {
                    uint4 pk = wp[tc];
                    float d = dot(float4(half4(as_type<char4>(pk.x))), float4(xp[tc * 4u + 0u]))
                            + dot(float4(half4(as_type<char4>(pk.y))), float4(xp[tc * 4u + 1u]))
                            + dot(float4(half4(as_type<char4>(pk.z))), float4(xp[tc * 4u + 2u]))
                            + dot(float4(half4(as_type<char4>(pk.w))), float4(xp[tc * 4u + 3u]));
                    acc = fma(d, float(wg[wave_idx(tr, tc, RB, CB)]), acc);
                }
            } else {
                for (uint tc = c_lane; tc < CB; tc += 8u) {
                    uint4 pk = wp[tc];
                    half d = dot(e2m5x4_h(pk.x), xp[tc * 4u + 0u])
                           + dot(e2m5x4_h(pk.y), xp[tc * 4u + 1u])
                           + dot(e2m5x4_h(pk.z), xp[tc * 4u + 2u])
                           + dot(e2m5x4_h(pk.w), xp[tc * 4u + 3u]);
                    acc = fma(float(d), float(wg[wave_idx(tr, tc, RB, CB)]), acc);
                }
            }
            acc = simd_sum8(acc) * post_ws;
            if (c_lane == 0u) out[size_t(out_r) * M + row] = acc;
        }
        return;
    }

    const uint vr = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    const uint tc_l = ((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u;
    const uint row = row_base + sg * 8u + vr;
    if (row >= M) return;
    const uint tr = row >> 4;
    const device uint4* wp = (const device uint4*)(ep + size_t(row) * K);
    const uint r0 = r + min(tc_l, m_run - 1u);
    const uint r1 = r + min(tc_l + 1u, m_run - 1u);
    const device half4* xa = (const device half4*)(xh + size_t(USE_SRC ? uint(src[r0]) : r0) * K);
    const device half4* xb = (const device half4*)(xh + size_t(USE_SRC ? uint(src[r1]) : r1) * K);

    simdgroup_matrix<float, 8, 8> acc(0.0f);
    if (rate == 12u) {
        const half inv127 = half(1.0f / 127.0f);
        for (uint block = 0u; block < K; block += 64u) {
            uint col = block + tc_l * 8u;
            uint4 pk = wp[col >> 4];
            half g = wg[wave_idx(tr, col >> 4, RB, CB)] * inv127;
            half4 w0 = half4(as_type<char4>(pk.x)) * g;
            half4 w1 = half4(as_type<char4>(pk.y)) * g;
            half4 w2 = half4(as_type<char4>(pk.z)) * g;
            half4 w3 = half4(as_type<char4>(pk.w)) * g;
            uint jx = (block + vr * 8u) >> 2;
            half4 a0 = xa[jx], a1 = xa[jx + 1u];
            half4 b0 = xb[jx], b1 = xb[jx + 1u];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> wm, xm;
                wm.thread_elements()[0] = w0[j]; wm.thread_elements()[1] = w2[j];
                xm.thread_elements()[0] = a0[j]; xm.thread_elements()[1] = b0[j];
                simdgroup_multiply_accumulate(acc, wm, xm, acc);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> wm, xm;
                wm.thread_elements()[0] = w1[j]; wm.thread_elements()[1] = w3[j];
                xm.thread_elements()[0] = a1[j]; xm.thread_elements()[1] = b1[j];
                simdgroup_multiply_accumulate(acc, wm, xm, acc);
            }
        }
        const float unscale = 127.0f * post_ws;
        if (tc_l < m_run) out[size_t(USE_DST ? uint(dst[r0]) : r0) * M + row] = acc.thread_elements()[0] * unscale;
        if (tc_l + 1u < m_run) out[size_t(USE_DST ? uint(dst[r1]) : r1) * M + row] = acc.thread_elements()[1] * unscale;
    } else {
        for (uint block = 0u; block < K; block += 64u) {
            uint col = block + tc_l * 8u;
            uint4 pk = wp[col >> 4];
            half g = wg[wave_idx(tr, col >> 4, RB, CB)];
            half4 w0 = e2m5x4_h(pk.x) * g;
            half4 w1 = e2m5x4_h(pk.y) * g;
            half4 w2 = e2m5x4_h(pk.z) * g;
            half4 w3 = e2m5x4_h(pk.w) * g;
            uint jx = (block + vr * 8u) >> 2;
            half4 a0 = xa[jx], a1 = xa[jx + 1u];
            half4 b0 = xb[jx], b1 = xb[jx + 1u];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> wm, xm;
                wm.thread_elements()[0] = w0[j]; wm.thread_elements()[1] = w2[j];
                xm.thread_elements()[0] = a0[j]; xm.thread_elements()[1] = b0[j];
                simdgroup_multiply_accumulate(acc, wm, xm, acc);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> wm, xm;
                wm.thread_elements()[0] = w1[j]; wm.thread_elements()[1] = w3[j];
                xm.thread_elements()[0] = a1[j]; xm.thread_elements()[1] = b1[j];
                simdgroup_multiply_accumulate(acc, wm, xm, acc);
            }
        }
        if (tc_l < m_run) out[size_t(USE_DST ? uint(dst[r0]) : r0) * M + row] = acc.thread_elements()[0] * post_ws;
        if (tc_l + 1u < m_run) out[size_t(USE_DST ? uint(dst[r1]) : r1) * M + row] = acc.thread_elements()[1] * post_ws;
    }
'''

# Fused single-launch Gate + Up GEMV (T=1): 4 lanes/row (32 rows/TG), best measured BW for both INT8 & E2M5!
_EXPERT_FAST_GU_GEMV_SRC = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint r_in_sg = lane >> 2;
    const uint c_lane = lane & 3u;
    const uint row = (threadgroup_position_in_grid.x * 4u + sg) * 8u + r_in_sg;
    if (row >= M) return;
    const uint r = threadgroup_position_in_grid.y;
    const uint is_up = threadgroup_position_in_grid.z;
    const uint e = uint(ids[r]);
    const uint rate = uint((is_up ? up_rate : gate_rate)[e]);
    const device uchar* ep = (is_up ? up_arena : gate_arena) + size_t((is_up ? up_off : gate_off)[e]) * 16ul;
    const device half* wg = (is_up ? up_wg : gate_wg) + size_t(e) * (RB + CB);
    const device half4* xp = (const device half4*)(xh + size_t(src[r]) * K);
    const uint tr = row >> 4;
    const device uint4* wp = (const device uint4*)(ep + size_t(row) * K);
    float acc = 0.0f;
    if (rate == 12u) {
        for (uint tc = c_lane; tc < CB; tc += 4u) {
            uint4 pk = wp[tc];
            float d = dot(float4(half4(as_type<char4>(pk.x))), float4(xp[tc * 4u + 0u]))
                    + dot(float4(half4(as_type<char4>(pk.y))), float4(xp[tc * 4u + 1u]))
                    + dot(float4(half4(as_type<char4>(pk.z))), float4(xp[tc * 4u + 2u]))
                    + dot(float4(half4(as_type<char4>(pk.w))), float4(xp[tc * 4u + 3u]));
            acc = fma(d, float(wg[wave_idx(tr, tc, RB, CB)]), acc);
        }
    } else {
        for (uint tc = c_lane; tc < CB; tc += 4u) {
            uint4 pk = wp[tc];
            half d = dot(e2m5x4_h(pk.x), xp[tc * 4u + 0u])
                   + dot(e2m5x4_h(pk.y), xp[tc * 4u + 1u])
                   + dot(e2m5x4_h(pk.z), xp[tc * 4u + 2u])
                   + dot(e2m5x4_h(pk.w), xp[tc * 4u + 3u]);
            acc = fma(float(d), float(wg[wave_idx(tr, tc, RB, CB)]), acc);
        }
    }
    acc = simd_sum4(acc);
    if (c_lane == 0u) (is_up ? out_u : out_g)[size_t(r) * M + row] = acc;
'''

_EXPERT_FAST_GU_MMA_SRC = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint r = threadgroup_position_in_grid.y;
    const int e_i = ids[r];
    const uint m_run = expert_run_len<SMALL_T>(ids, r, uint(R), e_i);
    if (m_run == 0u) return;

    const uint is_up = threadgroup_position_in_grid.z;
    const uint e = uint(e_i);
    const uint rate = uint((is_up ? up_rate : gate_rate)[e]);
    const device uchar* ep = (is_up ? up_arena : gate_arena) + size_t((is_up ? up_off : gate_off)[e]) * 16ul;
    const device half* wg = (is_up ? up_wg : gate_wg) + size_t(e) * (RB + CB);
    device float* dst_buf = is_up ? out_u : out_g;
    const uint row_base = threadgroup_position_in_grid.x * 32u;

    if (m_run == 1u) {
        const uint r_in_sg = lane >> 3;
        const uint c_lane = lane & 7u;
        const device half4* xp = (const device half4*)(xh + size_t(src[r]) * K);
        #pragma clang loop unroll(full)
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint row = row_base + pass * 16u + sg * 4u + r_in_sg;
            if (row >= M) continue;
            uint tr = row >> 4;
            const device uint4* wp = (const device uint4*)(ep + size_t(row) * K);
            float acc = 0.0f;
            if (rate == 12u) {
                for (uint tc = c_lane; tc < CB; tc += 8u) {
                    uint4 pk = wp[tc];
                    float d = dot(float4(half4(as_type<char4>(pk.x))), float4(xp[tc * 4u + 0u]))
                            + dot(float4(half4(as_type<char4>(pk.y))), float4(xp[tc * 4u + 1u]))
                            + dot(float4(half4(as_type<char4>(pk.z))), float4(xp[tc * 4u + 2u]))
                            + dot(float4(half4(as_type<char4>(pk.w))), float4(xp[tc * 4u + 3u]));
                    acc = fma(d, float(wg[wave_idx(tr, tc, RB, CB)]), acc);
                }
            } else {
                for (uint tc = c_lane; tc < CB; tc += 8u) {
                    uint4 pk = wp[tc];
                    half d = dot(e2m5x4_h(pk.x), xp[tc * 4u + 0u])
                           + dot(e2m5x4_h(pk.y), xp[tc * 4u + 1u])
                           + dot(e2m5x4_h(pk.z), xp[tc * 4u + 2u])
                           + dot(e2m5x4_h(pk.w), xp[tc * 4u + 3u]);
                    acc = fma(float(d), float(wg[wave_idx(tr, tc, RB, CB)]), acc);
                }
            }
            acc = simd_sum8(acc);
            if (c_lane == 0u) dst_buf[size_t(r) * M + row] = acc;
        }
        return;
    }

    const uint vr = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    const uint tc_l = ((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u;
    const uint row = row_base + sg * 8u + vr;
    if (row >= M) return;
    const uint tr = row >> 4;
    const device uint4* wp = (const device uint4*)(ep + size_t(row) * K);
    const uint r0 = r + min(tc_l, m_run - 1u);
    const uint r1 = r + min(tc_l + 1u, m_run - 1u);
    const device half4* xa = (const device half4*)(xh + size_t(src[r0]) * K);
    const device half4* xb = (const device half4*)(xh + size_t(src[r1]) * K);

    simdgroup_matrix<float, 8, 8> acc(0.0f);
    if (rate == 12u) {
        const half inv127 = half(1.0f / 127.0f);
        for (uint block = 0u; block < K; block += 64u) {
            uint col = block + tc_l * 8u;
            uint4 pk = wp[col >> 4];
            half g = wg[wave_idx(tr, col >> 4, RB, CB)] * inv127;
            half4 w0 = half4(as_type<char4>(pk.x)) * g;
            half4 w1 = half4(as_type<char4>(pk.y)) * g;
            half4 w2 = half4(as_type<char4>(pk.z)) * g;
            half4 w3 = half4(as_type<char4>(pk.w)) * g;
            uint jx = (block + vr * 8u) >> 2;
            half4 a0 = xa[jx], a1 = xa[jx + 1u];
            half4 b0 = xb[jx], b1 = xb[jx + 1u];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> wm, xm;
                wm.thread_elements()[0] = w0[j]; wm.thread_elements()[1] = w2[j];
                xm.thread_elements()[0] = a0[j]; xm.thread_elements()[1] = b0[j];
                simdgroup_multiply_accumulate(acc, wm, xm, acc);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> wm, xm;
                wm.thread_elements()[0] = w1[j]; wm.thread_elements()[1] = w3[j];
                xm.thread_elements()[0] = a1[j]; xm.thread_elements()[1] = b1[j];
                simdgroup_multiply_accumulate(acc, wm, xm, acc);
            }
        }
        if (tc_l < m_run) dst_buf[size_t(r0) * M + row] = acc.thread_elements()[0] * 127.0f;
        if (tc_l + 1u < m_run) dst_buf[size_t(r1) * M + row] = acc.thread_elements()[1] * 127.0f;
    } else {
        for (uint block = 0u; block < K; block += 64u) {
            uint col = block + tc_l * 8u;
            uint4 pk = wp[col >> 4];
            half g = wg[wave_idx(tr, col >> 4, RB, CB)];
            half4 w0 = e2m5x4_h(pk.x) * g;
            half4 w1 = e2m5x4_h(pk.y) * g;
            half4 w2 = e2m5x4_h(pk.z) * g;
            half4 w3 = e2m5x4_h(pk.w) * g;
            uint jx = (block + vr * 8u) >> 2;
            half4 a0 = xa[jx], a1 = xa[jx + 1u];
            half4 b0 = xb[jx], b1 = xb[jx + 1u];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> wm, xm;
                wm.thread_elements()[0] = w0[j]; wm.thread_elements()[1] = w2[j];
                xm.thread_elements()[0] = a0[j]; xm.thread_elements()[1] = b0[j];
                simdgroup_multiply_accumulate(acc, wm, xm, acc);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> wm, xm;
                wm.thread_elements()[0] = w1[j]; wm.thread_elements()[1] = w3[j];
                xm.thread_elements()[0] = a1[j]; xm.thread_elements()[1] = b1[j];
                simdgroup_multiply_accumulate(acc, wm, xm, acc);
            }
        }
        if (tc_l < m_run) dst_buf[size_t(r0) * M + row] = acc.thread_elements()[0];
        if (tc_l + 1u < m_run) dst_buf[size_t(r1) * M + row] = acc.thread_elements()[1];
    }
'''


_EXPERT_MIXED_GU_SRC = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint tr = threadgroup_position_in_grid.x;
    const uint r = threadgroup_position_in_grid.y;
    const int e_i = ids[r];
    const uint m_run = expert_run_len<SMALL_T>(ids, r, uint(R), e_i);
    if (m_run == 0u) return;

    const uint is_up = threadgroup_position_in_grid.z;
    const uint e = uint(e_i);
    uint rate = uint((is_up ? up_rate : gate_rate)[e]);
    const device uchar* ep = (is_up ? up_arena : gate_arena) + size_t((is_up ? up_off : gate_off)[e]) * 16ul;
    if constexpr (USE_FAST_POOL) {
        int sl = (is_up ? up_slots : gate_slots)[e];
        if (sl >= 0) {
            ep = (is_up ? up_pool : gate_pool) + size_t(sl) * (size_t(M) * K);
            rate = 13u;
        }
    }
    const device half* wg = (is_up ? up_wg : gate_wg) + size_t(e) * (RB + CB);
    device float* dst_buf = is_up ? out_u : out_g;

    if (rate == 12u || rate == 13u) {
        if (m_run >= 2u && SPLIT == 2u) {
            const uint vr = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
            const uint tc_l = ((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u;
            const uint row = tr * 16u + sg * 8u + vr;
            const device uint4* wp = (const device uint4*)(ep + size_t(row) * K);
            const uint r0 = r + min(tc_l, m_run - 1u);
            const uint r1 = r + min(tc_l + 1u, m_run - 1u);
            const device half4* xa = (const device half4*)(xh + size_t(src[r0]) * K);
            const device half4* xb = (const device half4*)(xh + size_t(src[r1]) * K);
            const half g_mul = (rate == 12u) ? half(1.0f / 127.0f) : half(1.0f);
            simdgroup_matrix<float, 8, 8> acc(0.0f);
            for (uint block = 0u; block < K; block += 64u) {
                uint col = block + tc_l * 8u;
                uint4 pk = wp[col >> 4];
                half g = wg[wave_idx(tr, col >> 4, RB, CB)] * g_mul;
                half4 w0, w1, w2, w3;
                if (rate == 12u) {
                    w0 = half4(as_type<char4>(pk.x)) * g;
                    w1 = half4(as_type<char4>(pk.y)) * g;
                    w2 = half4(as_type<char4>(pk.z)) * g;
                    w3 = half4(as_type<char4>(pk.w)) * g;
                } else {
                    w0 = e2m5x4_h(pk.x) * g;
                    w1 = e2m5x4_h(pk.y) * g;
                    w2 = e2m5x4_h(pk.z) * g;
                    w3 = e2m5x4_h(pk.w) * g;
                }
                uint jx = (block + vr * 8u) >> 2;
                half4 a0 = xa[jx], a1 = xa[jx + 1u];
                half4 b0 = xb[jx], b1 = xb[jx + 1u];
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_matrix<half, 8, 8> wm, xm;
                    wm.thread_elements()[0] = w0[j]; wm.thread_elements()[1] = w2[j];
                    xm.thread_elements()[0] = a0[j]; xm.thread_elements()[1] = b0[j];
                    simdgroup_multiply_accumulate(acc, wm, xm, acc);
                }
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_matrix<half, 8, 8> wm, xm;
                    wm.thread_elements()[0] = w1[j]; wm.thread_elements()[1] = w3[j];
                    xm.thread_elements()[0] = a1[j]; xm.thread_elements()[1] = b1[j];
                    simdgroup_multiply_accumulate(acc, wm, xm, acc);
                }
            }
            const float unscale = (rate == 12u) ? 127.0f : 1.0f;
            if (tc_l < m_run) dst_buf[size_t(r0) * M + row] = acc.thread_elements()[0] * unscale;
            if (tc_l + 1u < m_run) dst_buf[size_t(r1) * M + row] = acc.thread_elements()[1] * unscale;
            return;
        }
        // Coalesced 4-lane/row GEMV (8 rows/SG = 16 rows/TG with SPLIT=2!).
        const uint r_in_sg = lane >> 2;
        const uint c_lane = lane & 3u;
        const uint row = tr * 16u + sg * 8u + r_in_sg;
        const device uint4* wp = (const device uint4*)(ep + size_t(row) * K);
        uint x_rows[8];
        for (uint v = 0; v < m_run; ++v) x_rows[v] = uint(src[r + v]);
        float acc[8];
        for (uint v = 0; v < m_run; ++v) acc[v] = 0.0f;
        for (uint tc = c_lane; tc < CB; tc += 4u) {
            uint4 pk = wp[tc];
            float g = float(wg[wave_idx(tr, tc, RB, CB)]);
            if (rate == 12u) {
                float4 w0 = float4(half4(as_type<char4>(pk.x)));
                float4 w1 = float4(half4(as_type<char4>(pk.y)));
                float4 w2 = float4(half4(as_type<char4>(pk.z)));
                float4 w3 = float4(half4(as_type<char4>(pk.w)));
                for (uint v = 0; v < m_run; ++v) {
                    const device half4* xp = (const device half4*)(xh + size_t(x_rows[v]) * K) + tc * 4u;
                    float d = dot(w0, float4(xp[0])) + dot(w1, float4(xp[1]))
                            + dot(w2, float4(xp[2])) + dot(w3, float4(xp[3]));
                    acc[v] = fma(d, g, acc[v]);
                }
            } else {
                half4 w0 = e2m5x4_h(pk.x), w1 = e2m5x4_h(pk.y), w2 = e2m5x4_h(pk.z), w3 = e2m5x4_h(pk.w);
                for (uint v = 0; v < m_run; ++v) {
                    const device half4* xp = (const device half4*)(xh + size_t(x_rows[v]) * K) + tc * 4u;
                    half d = dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3]);
                    acc[v] = fma(float(d), g, acc[v]);
                }
            }
        }
        for (uint v = 0; v < m_run; ++v) {
            float s = simd_sum4(acc[v]);
            if (c_lane == 0u) dst_buf[size_t(r + v) * M + row] = s;
        }
        return;
    }

    const uint row_in_tile = lane & 15u;
    const uint sub = lane >> 4;
    const uint start = sg * 2u + sub;
    const uint stride = SPLIT * 2u;
    uint x_rows[8];
    for (uint v = 0; v < m_run; ++v) x_rows[v] = uint(src[r + v]);
    float acc[8];
    for (uint v = 0; v < m_run; ++v) acc[v] = 0.0f;

    threadgroup half t_full[128];
    if (rate >= 8u) {
        const device half* src_tab = v1_tabs + (rate - 8u) * 128u;
        for (uint i = tid; i < 127u; i += 32u * SPLIT) t_full[i] = src_tab[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const device ushort* tw_all = (const device ushort*)ep;
    if constexpr (USE_AP_LUT) {
        const device uint* v4_ap = (const device uint*)v4_luts;
        switch (rate) {
            case 0u: eval_v4_run_ap<2u, 8u>(tw_all + size_t(tr * CB) * 8u, v4_ap + 0ul * 32768ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 1u: eval_v4_run_ap<3u, 8u>(tw_all + size_t(tr * CB) * 12u, v4_ap + 1ul * 32768ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 2u: eval_v4_run_ap<4u, 8u>(tw_all + size_t(tr * CB) * 16u, v4_ap + 2ul * 32768ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 3u: eval_v4_run_ap<5u, 8u>(tw_all + size_t(tr * CB) * 20u, v4_ap + 3ul * 32768ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 4u: eval_v4_run_ap<6u, 8u>(tw_all + size_t(tr * CB) * 24u, v4_ap + 4ul * 32768ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 5u: eval_v4_run_ap<7u, 8u>(tw_all + size_t(tr * CB) * 28u, v4_ap + 5ul * 32768ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 6u: eval_v4_run_ap<9u, 8u>(tw_all + size_t(tr * CB) * 36u, v4_ap + 6ul * 32768ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 7u: eval_v4_run_ap<10u, 8u>(tw_all + size_t(tr * CB) * 40u, v4_ap + 7ul * 32768ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 8u: eval_v1_run<2u, 0x7AE6u, 0xC8B3u, 8u>(tw_all + size_t(tr * CB) * 32u, t_full, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 9u: eval_v1_run<3u, 0x7474u, 0xAB1Du, 8u>(tw_all + size_t(tr * CB) * 48u, t_full, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 10u: eval_v1_run<4u, 0x6A78u, 0x85CFu, 8u>(tw_all + size_t(tr * CB) * 64u, t_full, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
        }
    } else {
        const device half4* v4_luts4 = (const device half4*)v4_luts;
        switch (rate) {
            case 0u: eval_v4_run<2u, 8u>(tw_all + size_t(tr * CB) * 8u, v4_luts4 + 0ul * 65536ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 1u: eval_v4_run<3u, 8u>(tw_all + size_t(tr * CB) * 12u, v4_luts4 + 1ul * 65536ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 2u: eval_v4_run<4u, 8u>(tw_all + size_t(tr * CB) * 16u, v4_luts4 + 2ul * 65536ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 3u: eval_v4_run<5u, 8u>(tw_all + size_t(tr * CB) * 20u, v4_luts4 + 3ul * 65536ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 4u: eval_v4_run<6u, 8u>(tw_all + size_t(tr * CB) * 24u, v4_luts4 + 4ul * 65536ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 5u: eval_v4_run<7u, 8u>(tw_all + size_t(tr * CB) * 28u, v4_luts4 + 5ul * 65536ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 6u: eval_v4_run<9u, 8u>(tw_all + size_t(tr * CB) * 36u, v4_luts4 + 6ul * 65536ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 7u: eval_v4_run<10u, 8u>(tw_all + size_t(tr * CB) * 40u, v4_luts4 + 7ul * 65536ul, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 8u: eval_v1_run<2u, 0x7AE6u, 0xC8B3u, 8u>(tw_all + size_t(tr * CB) * 32u, t_full, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 9u: eval_v1_run<3u, 0x7474u, 0xAB1Du, 8u>(tw_all + size_t(tr * CB) * 48u, t_full, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
            case 10u: eval_v1_run<4u, 0x6A78u, 0x85CFu, 8u>(tw_all + size_t(tr * CB) * 64u, t_full, wg, xh, x_rows, m_run, tr, RB, CB, K, row_in_tile, start, stride, acc); break;
        }
    }

    threadgroup float sh_acc[SPLIT * 16 * 8];
    for (uint v = 0; v < m_run; ++v) {
        acc[v] += simd_shuffle_xor(acc[v], 16);
        if (sub == 0u) sh_acc[(sg * 16u + row_in_tile) * 8u + v] = acc[v];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && sub == 0u) {
        for (uint v = 0; v < m_run; ++v) {
            float sum = 0.0f;
            for (uint p = 0; p < SPLIT; ++p) sum += sh_acc[(p * 16u + row_in_tile) * 8u + v];
            dst_buf[size_t(r + v) * M + tr * 16u + row_in_tile] = sum;
        }
    }
'''


@lru_cache(maxsize=1)
def _expert_mixed_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_expert_mixed_v3",
        input_names=[
            "xh", "arena", "offsets16", "rate_ids", "wave_gamma", "ws",
            "v4_luts", "v1_tabs", "fast_pool", "fast_slots", "ids", "src", "dst",
        ],
        output_names=["out"],
        header=_EXPERT_HDR,
        source=_EXPERT_MIXED_SRC,
        compile_options=_SAFE,
    )


@lru_cache(maxsize=1)
def _expert_mixed_gu_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_expert_mixed_gu_v1",
        input_names=[
            "xh",
            "gate_arena", "gate_off", "gate_rate", "gate_wg", "gate_pool", "gate_slots",
            "up_arena", "up_off", "up_rate", "up_wg", "up_pool", "up_slots",
            "v4_luts", "v1_tabs", "ids", "src",
        ],
        output_names=["out_g", "out_u"],
        header=_EXPERT_HDR,
        source=_EXPERT_MIXED_GU_SRC,
        compile_options=_SAFE,
    )


@lru_cache(maxsize=1)
def _expert_fast_gemv():
    return mx.fast.metal_kernel(
        name="metallic_maj_expert_fast_gemv_v2",
        input_names=["xh", "arena", "offsets16", "rate_ids", "wave_gamma", "ws", "ids", "src", "dst"],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_EXPERT_FAST_GEMV_SRC,
        compile_options=_SAFE,
    )


@lru_cache(maxsize=1)
def _expert_fast_mma():
    return mx.fast.metal_kernel(
        name="metallic_maj_expert_fast_mma_v2",
        input_names=["xh", "arena", "offsets16", "rate_ids", "wave_gamma", "ws", "ids", "src", "dst"],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_EXPERT_FAST_MMA_SRC,
        compile_options=_SAFE,
    )


@lru_cache(maxsize=1)
def _expert_fast_gu_gemv():
    return mx.fast.metal_kernel(
        name="metallic_maj_expert_fast_gu_gemv",
        input_names=[
            "xh", "gate_arena", "gate_off", "gate_rate", "gate_wg",
            "up_arena", "up_off", "up_rate", "up_wg", "ids", "src",
        ],
        output_names=["out_g", "out_u"],
        header=_COMMON_HDR,
        source=_EXPERT_FAST_GU_GEMV_SRC,
        compile_options=_SAFE,
    )


@lru_cache(maxsize=1)
def _expert_fast_gu_mma():
    return mx.fast.metal_kernel(
        name="metallic_maj_expert_fast_gu_mma",
        input_names=[
            "xh", "gate_arena", "gate_off", "gate_rate", "gate_wg",
            "up_arena", "up_off", "up_rate", "up_wg", "ids", "src",
        ],
        output_names=["out_g", "out_u"],
        header=_COMMON_HDR,
        source=_EXPERT_FAST_GU_MMA_SRC,
        compile_options=_SAFE,
    )


def routed_expert_project(
    xh: mx.array,
    arena: mx.array,
    offsets16: mx.array,
    rate_ids: mx.array,
    wave_gamma: mx.array,
    ws: mx.array,
    v4_luts: mx.array,
    v1_tabs: mx.array,
    ids: mx.array,
    src: mx.array,
    dst: mx.array,
    *,
    m: int,
    k: int,
    use_src: bool,
    use_dst: bool,
    apply_ws: bool = False,
    split: int = 2,
    use_ap_lut: bool = False,
    fast_pool: mx.array | None = None,
    fast_slots: mx.array | None = None,
    n_tokens: int | None = None,
) -> mx.array:
    r = ids.size
    if r == 0:
        return mx.zeros((0, m), dtype=mx.float32)
    du8, di32, _ = _dummy_bufs()
    use_fp = fast_pool is not None and fast_slots is not None
    small_t = (n_tokens <= 8) if n_tokens is not None else False
    rb, cb = m // 16, k // 16
    return _expert_mixed_kernel()(
        inputs=[
            xh, arena, offsets16, rate_ids, wave_gamma, ws,
            v4_luts, v1_tabs,
            fast_pool if use_fp else arena,
            fast_slots if use_fp else di32,
            ids, src, dst,
        ],
        template=[
            ("R", r), ("M", m), ("K", k), ("RB", rb), ("CB", cb),
            ("USE_SRC", use_src), ("USE_DST", use_dst), ("APPLY_WS", apply_ws),
            ("SPLIT", split), ("USE_AP_LUT", use_ap_lut), ("USE_FAST_POOL", use_fp),
            ("SMALL_T", small_t),
        ],
        grid=(rb * 32 * split, r, 1),
        threadgroup=(32 * split, 1, 1),
        output_shapes=[(r, m)],
        output_dtypes=[mx.float32],
    )[0]


def routed_expert_mixed_gate_up(
    xh: mx.array,
    gate_bank,
    up_bank,
    ids: mx.array,
    src: mx.array,
    *,
    n_tokens: int,
    split: int = 2,
) -> tuple[mx.array, mx.array]:
    """Single-launch mixed/adaptive Gate + Up projection (packed V4/V1, antipodal LUT, fast pool)."""
    r = ids.size
    m, k = gate_bank.m, gate_bank.k
    if r == 0:
        z = mx.zeros((0, m), dtype=mx.float32)
        return z, z
    du8, di32, _ = _dummy_bufs()
    use_fp = (gate_bank.fast_pool is not None) or (up_bank.fast_pool is not None)
    use_ap = bool(gate_bank.use_ap_lut)
    rb, cb = m // 16, k // 16
    g_out, u_out = _expert_mixed_gu_kernel()(
        inputs=[
            xh,
            gate_bank.arena, gate_bank.offsets16, gate_bank.rate_ids, gate_bank.wave_gamma,
            gate_bank.fast_pool if gate_bank.fast_pool is not None else gate_bank.arena,
            gate_bank.fast_slots if gate_bank.fast_slots is not None else di32,
            up_bank.arena, up_bank.offsets16, up_bank.rate_ids, up_bank.wave_gamma,
            up_bank.fast_pool if up_bank.fast_pool is not None else up_bank.arena,
            up_bank.fast_slots if up_bank.fast_slots is not None else di32,
            gate_bank.v4_luts, gate_bank.v1_tabs, ids, src,
        ],
        template=[
            ("R", r), ("M", m), ("K", k), ("RB", rb), ("CB", cb),
            ("SPLIT", split), ("USE_AP_LUT", use_ap), ("USE_FAST_POOL", use_fp),
            ("SMALL_T", n_tokens <= 8),
        ],
        grid=(rb * 32 * split, r, 2),
        threadgroup=(32 * split, 1, 1),
        output_shapes=[(r, m), (r, m)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return g_out, u_out


def routed_expert_fast_project(
    xh: mx.array,
    arena: mx.array,
    offsets16: mx.array,
    rate_ids: mx.array,
    wave_gamma: mx.array,
    ws: mx.array,
    ids: mx.array,
    src: mx.array,
    dst: mx.array,
    *,
    m: int,
    k: int,
    n_tokens: int,
    use_src: bool,
    use_dst: bool,
    apply_ws: bool = False,
) -> mx.array:
    """Fast path when every expert in the arena is INT8 (12), E2M5 (13), or FP4 (11)."""
    r = ids.size
    if r == 0:
        return mx.zeros((0, m), dtype=mx.float32)
    rb, cb = m // 16, k // 16
    if n_tokens == 1:
        return _expert_fast_gemv()(
            inputs=[xh, arena, offsets16, rate_ids, wave_gamma, ws, ids, src, dst],
            template=[
                ("M", m), ("K", k), ("RB", rb), ("CB", cb),
                ("USE_SRC", use_src), ("USE_DST", use_dst), ("APPLY_WS", apply_ws),
            ],
            grid=(((m + 15) // 16) * 128, r, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(r, m)],
            output_dtypes=[mx.float32],
        )[0]
    return _expert_fast_mma()(
        inputs=[xh, arena, offsets16, rate_ids, wave_gamma, ws, ids, src, dst],
        template=[
            ("R", r), ("M", m), ("K", k), ("RB", rb), ("CB", cb),
            ("USE_SRC", use_src), ("USE_DST", use_dst), ("APPLY_WS", apply_ws),
            ("SMALL_T", n_tokens <= 8),
        ],
        grid=(((m + 31) // 32) * 128, r, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(r, m)],
        output_dtypes=[mx.float32],
    )[0]


def routed_expert_fast_gate_up(
    xh: mx.array,
    gate_bank,
    up_bank,
    ids: mx.array,
    src: mx.array,
    *,
    n_tokens: int,
) -> tuple[mx.array, mx.array]:
    """Single-launch Gate + Up projection for uniform byte-expanded layers."""
    r = ids.size
    m, k = gate_bank.m, gate_bank.k
    if r == 0:
        z = mx.zeros((0, m), dtype=mx.float32)
        return z, z
    rb, cb = m // 16, k // 16
    ins = [
        xh,
        gate_bank.arena, gate_bank.offsets16, gate_bank.rate_ids, gate_bank.wave_gamma,
        up_bank.arena, up_bank.offsets16, up_bank.rate_ids, up_bank.wave_gamma,
        ids, src,
    ]
    if n_tokens == 1:
        g_out, u_out = _expert_fast_gu_gemv()(
            inputs=ins,
            template=[("M", m), ("K", k), ("RB", rb), ("CB", cb)],
            grid=(((m + 31) // 32) * 128, r, 2),
            threadgroup=(128, 1, 1),
            output_shapes=[(r, m), (r, m)],
            output_dtypes=[mx.float32, mx.float32],
        )
        return g_out, u_out
    g_out, u_out = _expert_fast_gu_mma()(
        inputs=ins,
        template=[("R", r), ("M", m), ("K", k), ("RB", rb), ("CB", cb), ("SMALL_T", n_tokens <= 8)],
        grid=(((m + 31) // 32) * 128, r, 2),
        threadgroup=(128, 1, 1),
        output_shapes=[(r, m), (r, m)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return g_out, u_out


# ---------------------------------------------------------------------------
# 7. Unembed (vocabulary head) kernels: exact hgs_group == rot_blk == 256!
# ---------------------------------------------------------------------------

_HEAD_V1_BAND_SRC = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint g = threadgroup_position_in_grid.x * 4u + sg;
    const uint row_in_tile = lane & 15u;
    const uint sub = lane >> 4;

    threadgroup half t_full[128];
    if (tid < 127u) t_full[tid] = t_tab_h[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (g >= NG) return;

    const uint local_row = g * 16u + row_in_tile;
    const device float* r_sc = eff_scales + size_t(local_row) * 9u;
    constexpr uint NWORDS = 16u * KBITS;
    const device ushort* base_pk = pk + size_t(g) * (144u * NWORDS);

    float total[NV];
    #pragma clang loop unroll(full)
    for (uint v = 0; v < NV; ++v) total[v] = 0.0f;

    for (uint blk = 0; blk < 9u; ++blk) {
        float bsum[NV];
        #pragma clang loop unroll(full)
        for (uint v = 0; v < NV; ++v) bsum[v] = 0.0f;
        for (uint t = sub; t < 16u; t += 2u) {
            uint tc = blk * 16u + t;
            const device ushort* tw = base_pk + size_t(tc) * NWORDS;
            half4 c0, c1, c2, c3;
            if constexpr (KBITS == 2u) {
                const device ushort* rw = tw + row_in_tile * 2u;
                uint w0 = rw[0], w1 = rw[1];
                uint w2 = (row_in_tile < 15u) ? rw[2] : tw[0];
                uint b0 = (w0 << 16) | w1, b1 = (w1 << 16) | w2;
                #pragma clang loop unroll(full)
                for (uint s = 0; s < 4; ++s) {
                    c0[s] = t_full[s1_idx(ushort(b0 >> (16u - s * 2u)), 0x7AE6u, 0xC8B3u)];
                    c1[s] = t_full[s1_idx(ushort(b0 >> (8u - s * 2u)), 0x7AE6u, 0xC8B3u)];
                    c2[s] = t_full[s1_idx(ushort(b1 >> (16u - s * 2u)), 0x7AE6u, 0xC8B3u)];
                    c3[s] = t_full[s1_idx(ushort(b1 >> (8u - s * 2u)), 0x7AE6u, 0xC8B3u)];
                }
            } else if constexpr (KBITS == 3u) {
                const device ushort* rw = tw + row_in_tile * 3u;
                uint w0 = rw[0], w1 = rw[1], w2 = rw[2];
                uint w3 = (row_in_tile < 15u) ? rw[3] : tw[0];
                uint b0 = (w0 << 16) | w1, b1 = (w1 << 16) | w2, b2 = (w2 << 16) | w3;
                #pragma clang loop unroll(full)
                for (uint s = 0; s < 16; ++s) {
                    uint bp = s * 3u;
                    uint wi = bp >> 4, sh = bp & 15u;
                    uint bv = (wi == 0u) ? b0 : ((wi == 1u) ? b1 : b2);
                    half val = t_full[s1_idx(ushort(bv >> (16u - sh)), 0x7474u, 0xAB1Du)];
                    if (s < 4u) c0[s] = val;
                    else if (s < 8u) c1[s - 4u] = val;
                    else if (s < 12u) c2[s - 8u] = val;
                    else c3[s - 12u] = val;
                }
            } else {
                const device ushort* rw = tw + row_in_tile * 4u;
                uint w0 = rw[0], w1 = rw[1], w2 = rw[2], w3 = rw[3];
                uint w4 = (row_in_tile < 15u) ? rw[4] : tw[0];
                uint b0 = (w0 << 16) | w1, b1 = (w1 << 16) | w2;
                uint b2 = (w2 << 16) | w3, b3 = (w3 << 16) | w4;
                #pragma clang loop unroll(full)
                for (uint s = 0; s < 4; ++s) {
                    uint sh = 16u - s * 4u;
                    c0[s] = t_full[s1_idx(ushort(b0 >> sh), 0x6A78u, 0x85CFu)];
                    c1[s] = t_full[s1_idx(ushort(b1 >> sh), 0x6A78u, 0x85CFu)];
                    c2[s] = t_full[s1_idx(ushort(b2 >> sh), 0x6A78u, 0x85CFu)];
                    c3[s] = t_full[s1_idx(ushort(b3 >> sh), 0x6A78u, 0x85CFu)];
                }
            }
            #pragma clang loop unroll(full)
            for (uint v = 0; v < NV; ++v) {
                const device float4* x4 = (const device float4*)(xr + size_t(v) * 2304u) + tc * 4u;
                bsum[v] += dot(float4(c0), x4[0]) + dot(float4(c1), x4[1])
                         + dot(float4(c2), x4[2]) + dot(float4(c3), x4[3]);
            }
        }
        float bsc = r_sc[blk];
        #pragma clang loop unroll(full)
        for (uint v = 0; v < NV; ++v) total[v] = fma(bsum[v], bsc, total[v]);
    }
    #pragma clang loop unroll(full)
    for (uint v = 0; v < NV; ++v) {
        total[v] += simd_shuffle_xor(total[v], 16);
        if (sub == 0u) out[size_t(v) * NROWS + local_row] = total[v];
    }
'''

_HEAD_SCATTER_SRC = r'''
    const uint idx = thread_position_in_grid.x;
    const uint v = threadgroup_position_in_grid.y;
    if (idx < 200000u) {
        out[size_t(v) * VOCAB + uint(vids[idx])] = vals[size_t(v) * 200000u + idx];
    } else if (idx < 200058u) {
        out[size_t(v) * VOCAB + idx] = chat_logits[size_t(v) * 58u + (idx - 200000u)];
    } else if (idx < VOCAB) {
        out[size_t(v) * VOCAB + idx] = 0.0f;
    }
'''

_HEAD_E2M5_UNIFIED_SRC = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint half_sg = lane >> 4;
    const uint col_t = lane & 15u;
    const uint row = (threadgroup_position_in_grid.x * 4u + sg) * 2u + half_sg;
    if (row >= 200000u) return;

    const uint band = (row < B2) ? 0u : ((row < B3) ? 1u : 2u);
    const device half* xb = xh_bands + size_t(band) * (size_t(NV) * 2304u);
    const device uint4* wp = (const device uint4*)(w + size_t(row) * 2304u);
    const device float* r_sc = eff_scales + size_t(row) * 9u;
    const uint vid = uint(vids[row]);

    float total[NV];
    #pragma clang loop unroll(full)
    for (uint v = 0; v < NV; ++v) total[v] = 0.0f;

    #pragma clang loop unroll(full)
    for (uint blk = 0; blk < 9u; ++blk) {
        uint tc = blk * 16u + col_t;
        uint4 pk = wp[tc];
        half4 w0 = e2m5x4_h(pk.x), w1 = e2m5x4_h(pk.y), w2 = e2m5x4_h(pk.z), w3 = e2m5x4_h(pk.w);
        float bsc = r_sc[blk];
        #pragma clang loop unroll(full)
        for (uint v = 0; v < NV; ++v) {
            const device half4* xp = (const device half4*)(xb + size_t(v) * 2304u) + tc * 4u;
            half d = dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3]);
            total[v] = fma(float(d), bsc, total[v]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint v = 0; v < NV; ++v) {
        float s = total[v];
        s += simd_shuffle_xor(s, 8);
        s += simd_shuffle_xor(s, 4);
        s += simd_shuffle_xor(s, 2);
        s += simd_shuffle_xor(s, 1);
        if (col_t == 0u) out[size_t(v) * 200000u + vid] = s;
    }
'''

# MMA version of E2M5 unified head with single 16-byte uint4 loads!
_HEAD_E2M5_MMA_SRC = r'''
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint vr = ((lane >> 4) << 2) | ((lane >> 1) & 3u);
    const uint tc_l = ((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u;
    const uint row = (threadgroup_position_in_grid.x * 4u + sg) * 8u + vr;
    if (row >= 200000u) return;

    const uint band = (row < B2) ? 0u : ((row < B3) ? 1u : 2u);
    const device half* xb = xh_bands + size_t(band) * (size_t(NV) * 2304u);
    const device uint4* wp = (const device uint4*)(w + size_t(row) * 2304u);
    const device float* r_sc = eff_scales + size_t(row) * 9u;
    const uint v0 = min(tc_l, uint(NV - 1u)), v1 = min(tc_l + 1u, uint(NV - 1u));
    const device half4* xa = (const device half4*)(xb + size_t(v0) * 2304u);
    const device half4* xbp = (const device half4*)(xb + size_t(v1) * 2304u);

    float2 total = float2(0.0f);
    for (uint blk = 0u; blk < 9u; ++blk) {
        simdgroup_matrix<float, 8, 8> bacc(0.0f);
        uint bbase = blk * 256u;
        #pragma clang loop unroll(full)
        for (uint sub = 0u; sub < 256u; sub += 64u) {
            uint col = bbase + sub + tc_l * 8u;
            uint4 pk = wp[col >> 4];
            half4 w0 = e2m5x4_h(pk.x), w1 = e2m5x4_h(pk.y);
            half4 w2 = e2m5x4_h(pk.z), w3 = e2m5x4_h(pk.w);
            uint jx = (bbase + sub + vr * 8u) >> 2;
            half4 a0 = xa[jx], a1 = xa[jx + 1u];
            half4 b0 = xbp[jx], b1 = xbp[jx + 1u];
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> wm, xm;
                wm.thread_elements()[0] = w0[j]; wm.thread_elements()[1] = w2[j];
                xm.thread_elements()[0] = a0[j]; xm.thread_elements()[1] = b0[j];
                simdgroup_multiply_accumulate(bacc, wm, xm, bacc);
            }
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> wm, xm;
                wm.thread_elements()[0] = w1[j]; wm.thread_elements()[1] = w3[j];
                xm.thread_elements()[0] = a1[j]; xm.thread_elements()[1] = b1[j];
                simdgroup_multiply_accumulate(bacc, wm, xm, bacc);
            }
        }
        float bsc = r_sc[blk];
        total.x = fma(bacc.thread_elements()[0], bsc, total.x);
        total.y = fma(bacc.thread_elements()[1], bsc, total.y);
    }
    const uint vid = uint(vids[row]);
    if (tc_l < NV) out[size_t(tc_l) * 200000u + vid] = total.x;
    if (tc_l + 1u < NV) out[size_t(tc_l + 1u) * 200000u + vid] = total.y;
'''


@lru_cache(maxsize=1)
def _head_v1_band_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_head_v1_band_v3",
        input_names=["xr", "pk", "t_tab_h", "eff_scales"],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_HEAD_V1_BAND_SRC,
        compile_options=_SAFE,
    )


@lru_cache(maxsize=1)
def _head_e2m5_unified_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_head_e2m5_unified",
        input_names=["xh_bands", "w", "eff_scales", "vids"],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_HEAD_E2M5_UNIFIED_SRC,
        compile_options=_SAFE,
    )


@lru_cache(maxsize=1)
def _head_e2m5_mma_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_head_e2m5_mma_v2",
        input_names=["xh_bands", "w", "eff_scales", "vids"],
        output_names=["out"],
        header=_COMMON_HDR,
        source=_HEAD_E2M5_MMA_SRC,
        compile_options=_SAFE,
    )


@lru_cache(maxsize=1)
def _head_scatter_kernel():
    return mx.fast.metal_kernel(
        name="metallic_maj_head_scatter",
        input_names=["vals", "vids", "chat_logits"],
        output_names=["out"],
        source=_HEAD_SCATTER_SRC,
        compile_options=_SAFE,
    )


def head_v1_project(
    xr_bands: list[mx.array],
    pks: list[mx.array],
    kbits_list: list[int],
    ne_tabs: mx.array,
    eff_scales_bands: list[mx.array],
    vids_all: mx.array,
    chat_logits: mx.array,
    vocab_size: int = 201024,
) -> mx.array:
    """Compute [T, vocab_size] float32 logits from packed V1 bands (145.5 MB)."""
    t = chat_logits.shape[0]
    if t > 8:
        chunks = [
            head_v1_project(
                [xb[i : i + 8] for xb in xr_bands],
                pks, kbits_list, ne_tabs, eff_scales_bands, vids_all,
                chat_logits[i : i + 8], vocab_size=vocab_size,
            )
            for i in range(0, t, 8)
        ]
        return mx.concatenate(chunks, axis=0)
    parts = []
    for xb, pk, kb, esc in zip(xr_bands, pks, kbits_list, eff_scales_bands):
        ng = pk.shape[0]
        nrows = ng * 16
        p = _head_v1_band_kernel()(
            inputs=[xb.astype(mx.float32), pk.view(mx.uint16), ne_tabs[kb - 1], esc],
            template=[("NG", ng), ("NROWS", nrows), ("KBITS", kb), ("NV", t)],
            grid=(((ng + 3) // 4) * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(t, nrows)],
            output_dtypes=[mx.float32],
        )[0]
        parts.append(p)
    vals = mx.concatenate(parts, axis=1)
    return _head_scatter_kernel()(
        inputs=[vals, vids_all, chat_logits.astype(mx.float32)],
        template=[("VOCAB", vocab_size)],
        grid=(((vocab_size + 255) // 256) * 256, t, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(t, vocab_size)],
        output_dtypes=[mx.float32],
    )[0]


def head_e2m5_project(
    xh_bands: mx.array,
    w_u8: mx.array,
    eff_scales: mx.array,
    vids_all: mx.array,
    b2: int,
    b3: int,
    chat_logits: mx.array,
    vocab_size: int = 201024,
) -> mx.array:
    """Compute [T, vocab_size] float32 logits from bit-exact E2M5 head (460.8 MB)."""
    t = chat_logits.shape[0]
    if t > 8:
        chunks = [
            head_e2m5_project(
                xh_bands[:, i : i + 8], w_u8, eff_scales, vids_all, b2, b3,
                chat_logits[i : i + 8], vocab_size=vocab_size,
            )
            for i in range(0, t, 8)
        ]
        return mx.concatenate(chunks, axis=0)
    if t == 1:
        main = _head_e2m5_unified_kernel()(
            inputs=[xh_bands, w_u8, eff_scales, vids_all],
            template=[("NV", 1), ("B2", b2), ("B3", b3)],
            grid=(((200000 + 7) // 8) * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(1, 200000)],
            output_dtypes=[mx.float32],
        )[0]
    else:
        main = _head_e2m5_mma_kernel()(
            inputs=[xh_bands, w_u8, eff_scales, vids_all],
            template=[("NV", t), ("B2", b2), ("B3", b3)],
            grid=(((200000 + 31) // 32) * 128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(t, 200000)],
            output_dtypes=[mx.float32],
        )[0]
    pad = vocab_size - 200058
    tail = [chat_logits.astype(mx.float32)]
    if pad > 0:
        tail.append(mx.zeros((t, pad), dtype=mx.float32))
    return mx.concatenate([main, *tail], axis=1)


# ---------------------------------------------------------------------------
# 8. Exact pure-MLX reference decoder helpers (matches decode.py without torch)
# ---------------------------------------------------------------------------

def _mxfp8_dequant_mlx(v_u8: mx.array, s_u8: mx.array) -> mx.array:
    shape = v_u8.shape
    return mx.dequantize(
        v_u8.reshape(-1, shape[-1]).view(mx.uint32),
        s_u8.reshape(-1, shape[-1] // 32),
        group_size=32,
        bits=8,
        mode="mxfp8",
    ).reshape(shape).astype(mx.bfloat16)


def _decode_fp4_mlx(codes: mx.array, scales: mx.array, amax: mx.array, mult: mx.array | None = None) -> mx.array:
    m, k2 = codes.shape
    k = k2 * 2
    s_u8 = scales.view(mx.uint8) if scales.dtype != mx.uint8 else scales
    lut = mx.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=mx.float32)
    c = codes.astype(mx.uint32)
    nib = mx.stack([c & 0x0F, (c >> 4) & 0x0F], axis=-1).reshape(m, k)
    mag = lut[nib & 0x07]
    val = mx.where((nib & 0x08) != 0, -mag, mag)
    pad = (-s_u8.size) % 32
    flat = mx.pad(s_u8.reshape(-1), ((0, pad),)) if pad else s_u8.reshape(-1)
    ones = mx.full((flat.size // 32, 1), 127, dtype=mx.uint8)
    s_f32 = mx.dequantize(
        flat.reshape(-1, 32).view(mx.uint32), ones, group_size=32, bits=8, mode="mxfp8"
    ).astype(mx.float32).reshape(-1)[: s_u8.size]
    sc = mx.repeat(s_f32.reshape(m, k // 16), 16, axis=1)
    out = (val * sc) * (amax.astype(mx.float32).reshape(-1, 1) / FP4_DEN)
    if mult is not None:
        out = out * mult.astype(mx.float32)
    return out
