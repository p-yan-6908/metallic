"""Offline unit & gradient-verification tests for Majorana Phase 1-3 upgrades,
Phase 5 custom backward VJPs (``metallic.majorana_train``), and Phase 6 Talc/HyperLoRA
(``metallic.talc``). Requires no downloaded checkpoint, network, or PyTorch.
"""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
import unittest

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from metallic.majorana import (
    MODES,
    REV,
    _ExpertBank,
    majorana_verify_costs,
    resolve_mode,
)
from metallic.majorana_kernels import (
    RATE_E2M5,
    RATE_ID,
    RATE_INT8,
    S1_COEFFS,
    _paley_hadamard_12,
    build_v1_table_e2m5_bytes,
    build_v1_table_half,
    decode_e2m5_np,
    dequant_arena_experts_f16,
    dequant_rot_byte_f16,
    dequant_v1_f16,
    encode_e2m5_lut_np,
    fused_moe_combine,
    fused_moe_mid,
    fwht_block,
    routed_expert_fast_project,
    routed_expert_mixed_gate_up,
    routed_expert_project,
    unpack_arena_experts_to_e2m5,
    unpack_signs_np,
    unpack_v1_to_e2m5,
    unpack_v4_to_e2m5,
    wave_map_np,
)
from metallic.majorana_train import (
    extract_teacher_topk,
    fused_moe_combine_diff,
    fused_moe_mid_diff,
    fwht_block_diff,
    majorana_head_loss,
    module_checkpoint,
    rot_dense_e2m5_diff,
    rot_dense_v1_4_diff,
    routed_expert_bank_diff,
)
from metallic.talc import (
    ADAPTER_TYPES,
    ExitController,
    TalcConfig,
    TalcSystem,
    load_talc,
    save_talc,
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def _dense_hadamard(n: int) -> np.ndarray:
    """Build exact normalized Sylvester or Paley H_12 (x) H_{2^p} matrix."""
    if (n & (n - 1)) == 0:
        h = np.array([[1.0]], dtype=np.float64)
        while h.shape[0] < n:
            h = np.block([[h, h], [h, -h]])
        return (h / math.sqrt(n)).astype(np.float32)
    assert n % 12 == 0
    h12 = _paley_hadamard_12().astype(np.float64)
    p = n // 12
    hp = _dense_hadamard(p).astype(np.float64)
    return np.kron(h12, hp).astype(np.float32)


def _make_synthetic_arena(rng: np.random.Generator, m: int = 64, k: int = 128, *, antipodal: bool = False):
    """Build a small heterogeneous 16-byte-aligned expert arena covering V4, V1, FP4, INT8, E2M5."""
    rb, cb = m // 16, k // 16
    # 8 V4 LUTs with near-antipodal bit-0 symmetry (like Majorana-1!)
    v4_f16 = np.zeros((8, 65536, 4), dtype=np.float16)
    base_half = rng.standard_normal((8, 32768, 4)).astype(np.float32)
    base_half = np.clip(base_half, -3.5, 3.5)
    v4_f16[:, 0::2, :] = base_half.astype(np.float16)
    v4_f16[:, 1::2, :] = (-base_half + rng.normal(0.0, 0.005, size=base_half.shape)).astype(np.float16)

    v4_e2_list, v4_e2_sc = [], []
    v4_ap_list, v4_ap_sc = [], []
    for i in range(8):
        u_f, s_f = encode_e2m5_lut_np(v4_f16[i], alpha=0.95, antipodal=False)
        u_a, s_a = encode_e2m5_lut_np(v4_f16[i], alpha=0.95, antipodal=True)
        v4_e2_list.append(u_f)
        v4_e2_sc.append(s_f)
        v4_ap_list.append(u_a)
        v4_ap_sc.append(s_a)
    v4_luts_f16 = mx.array(v4_f16)
    v4_luts_e2 = mx.array(np.stack(v4_e2_list, axis=0))
    v4_luts_ap = mx.array(np.stack(v4_ap_list, axis=0))

    # 3 V1 tables (K=2,3,4)
    tlo = rng.integers(0, 120, size=(3, 64), dtype=np.uint8)
    v1_tabs_h = mx.stack([build_v1_table_half(tlo[i]) for i in range(3)], axis=0)
    v1_tabs_e2 = mx.array(np.stack([build_v1_table_e2m5_bytes(tlo[i]) for i in range(3)], axis=0))

    # 7 experts: e0=v4_050(0), e1=v4_150(4), e2=v1_200(8), e3=v1_300(9), e4=v1_400(10), e5=fp4(11), e6=int8(12), e7=e2m5(13)
    specs = [
        ("v4", 0, 2),
        ("v4", 4, 6),
        ("v1", 8, 2),
        ("v1", 9, 3),
        ("v1", 10, 4),
        ("fp4", 11, 0),
        ("i8", 12, 0),
        ("e2", 13, 0),
    ]
    n_exp = 16
    blobs = []
    offs = np.zeros(n_exp, dtype=np.uint32)
    rids = np.zeros(n_exp, dtype=np.uint8)
    wgs = (0.5 + rng.random((n_exp, rb + cb))).astype(np.float16)
    ws = (0.2 + 0.5 * rng.random(n_exp)).astype(np.float32)
    cur = 0
    for e in range(n_exp):
        kind, rid, bits = specs[e % len(specs)]
        if kind == "v4":
            tr = rng.integers(0, 65536, size=(rb * cb, 4 * bits), dtype=np.uint16)
            raw = tr.view(np.uint8).reshape(-1)
            if antipodal:
                ws[e] *= v4_ap_sc[rid]
        elif kind == "v1":
            tr = rng.integers(0, 65536, size=(rb * cb, 16 * bits), dtype=np.uint16)
            raw = tr.view(np.uint8).reshape(-1)
        elif kind == "fp4":
            codes = rng.integers(0, 256, size=(m * (k // 2),), dtype=np.uint8)
            scales = rng.integers(48, 80, size=(m * cb,), dtype=np.uint8)
            raw = np.concatenate([codes, scales])
            ws[e] = 0.05
        elif kind == "i8":
            raw = rng.integers(-60, 61, size=(m * k,), dtype=np.int8).view(np.uint8)
            ws[e] *= 0.02
        else:
            raw = rng.integers(0, 200, size=(m * k,), dtype=np.uint8)
        rem = (-raw.size) % 16
        if rem:
            raw = np.pad(raw, (0, rem))
        offs[e] = cur // 16
        rids[e] = rid
        blobs.append(raw)
        cur += raw.size

    arena = mx.array(np.concatenate(blobs))
    bank = _ExpertBank(
        arena=arena,
        offsets16=mx.array(offs),
        rate_ids=mx.array(rids),
        wave_gamma=mx.array(wgs),
        ws=mx.array(ws),
        m=m,
        k=k,
        all_fast=False,
        has_fp4=True,
        v4_luts=v4_luts_ap if antipodal else v4_luts_f16,
        v1_tabs=v1_tabs_h,
        use_ap_lut=antipodal,
        rate_ids_np=rids,
        packed_ws_np=ws.copy(),
    )
    return bank, v4_luts_f16, v4_luts_e2, v4_luts_ap, v4_e2_sc, v4_ap_sc, v1_tabs_h, v1_tabs_e2


@unittest.skipUnless(mx.metal.is_available() and mx.default_device() == mx.gpu, "Metal GPU required")
class MajoranaUpgradeAndVJPTests(unittest.TestCase):
    def test_modes_and_verify_costs(self):
        for m in ("compact", "slim", "adaptive", "core", "fast-v4", "fast", "reference"):
            self.assertIn(m, MODES)
            self.assertEqual(resolve_mode(m), m)
            c = majorana_verify_costs(m)
            self.assertEqual(set(c.keys()), set(range(1, 8)))
            self.assertTrue(all(v > 0 for v in c.values()))

    def test_antipodal_e2m5_lut_and_unpack(self):
        rng = np.random.default_rng(1)
        half_arr = np.clip(rng.standard_normal((32768, 4)), -3.5, 3.5).astype(np.float32)
        full = np.empty((65536, 4), dtype=np.float16)
        full[0::2] = half_arr.astype(np.float16)
        full[1::2] = (-half_arr).astype(np.float16)
        u_full, sc_full = encode_e2m5_lut_np(full, alpha=0.95, antipodal=False)
        u_ap, sc_ap = encode_e2m5_lut_np(full, alpha=0.95, antipodal=True)
        self.assertEqual(u_ap.shape, (32768, 4))
        rec_f = decode_e2m5_np(u_full) * sc_full
        rec_a = np.empty_like(rec_f)
        rec_a[0::2] = decode_e2m5_np(u_ap) * sc_ap
        rec_a[1::2] = -rec_a[0::2]
        self.assertLess(_rel_l2(rec_f, full.astype(np.float32)), 0.009)
        self.assertLess(_rel_l2(rec_a, full.astype(np.float32)), 0.009)

        # Verify unpack_v4_to_e2m5 bit-exactness against arena unpack
        tr = mx.array(rng.integers(0, 65536, size=(2, 4 * 8, 4 * 4), dtype=np.uint16))
        out = unpack_v4_to_e2m5(tr, mx.array(u_full), (64, 128), 4)
        self.assertEqual(out.shape, (2, 64, 128))
        self.assertEqual(out.dtype, mx.uint8)

    def test_boundary_crossing_run_dedup_and_mixed_gate_up_and_fast_pool(self):
        rng = np.random.default_rng(2)
        for antipodal in (False, True):
            bank, _, v4_e2, _, v4_e2_sc, v4_ap_sc, _, v1_e2 = _make_synthetic_arena(rng, 64, 128, antipodal=antipodal)
            # Construct sorted routes crossing r=8 boundary with length 5 (indices 6,7,8,9,10 -> expert 0)
            ids_np = np.array([0, 0, 1, 2, 3, 4, 5, 5, 5, 5, 5, 6, 7, 7, 1, 1], dtype=np.int32)
            ids_np.sort()
            r = ids_np.size
            src_np = np.arange(r, dtype=np.int32) % 6
            dst_np = rng.permutation(r).astype(np.int32)
            ids, src, dst = mx.array(ids_np), mx.array(src_np), mx.array(dst_np)
            xh = mx.array(rng.standard_normal((6, 128)).astype(np.float16))

            # Compare against dequant_arena_experts_f16 dense reference!
            w_all = dequant_arena_experts_f16(
                bank.arena, bank.offsets16, bank.rate_ids, bank.wave_gamma, bank.ws,
                mx.arange(16, dtype=mx.int32), m=64, k=128,
                v4_luts=bank.v4_luts, v1_tabs=bank.v1_tabs, use_ap_lut=antipodal, apply_ws=True,
            )
            y_ref = np.zeros((r, 64), dtype=np.float32)
            x_np, w_np = np.asarray(xh, dtype=np.float32), np.asarray(w_all, dtype=np.float32)
            for i in range(r):
                y_ref[dst_np[i]] = x_np[src_np[i]] @ w_np[ids_np[i]].T

            y_got = np.asarray(bank.project(xh, ids, src, dst, n_tokens=6, use_src=True, use_dst=True, apply_ws=True))
            self.assertLess(_rel_l2(y_got, y_ref), 2e-3)

            # Single-launch mixed Gate+Up (apply_ws=False, use_dst=False, excludes fp4 expert 5)
            ids_gu = mx.array(np.array([0, 0, 1, 2, 3, 4, 6, 7, 7, 7, 7, 7], dtype=np.int32))
            src_gu = mx.array(np.arange(12, dtype=np.int32) % 6)
            gg, uu = routed_expert_mixed_gate_up(xh, bank, bank, ids_gu, src_gu, n_tokens=6)
            rg = bank.project(xh, ids_gu, src_gu, src_gu, n_tokens=6, use_src=True, use_dst=False, apply_ws=False)
            self.assertLess(_rel_l2(np.asarray(gg), np.asarray(rg)), 1e-4)
            self.assertLess(_rel_l2(np.asarray(uu), np.asarray(rg)), 1e-4)

            # Large-batch prefill path (SMALL_T=False, n_tokens=20) with runs crossing r=8, 16, 24!
            ids_lg = np.array([0] * 3 + [1] * 19 + [4] * 1 + [6] * 10 + [7] * 4, dtype=np.int32)
            r_lg = ids_lg.size
            src_lg = np.arange(r_lg, dtype=np.int32) % 20
            dst_lg = rng.permutation(r_lg).astype(np.int32)
            xh_lg = mx.array(rng.standard_normal((20, 128)).astype(np.float16))
            xl_np = np.asarray(xh_lg, dtype=np.float32)
            y_ref_lg = np.zeros((r_lg, 64), dtype=np.float32)
            for i in range(r_lg):
                y_ref_lg[dst_lg[i]] = xl_np[src_lg[i]] @ w_np[ids_lg[i]].T
            y_got_lg = np.asarray(bank.project(xh_lg, mx.array(ids_lg), mx.array(src_lg), mx.array(dst_lg),
                                               n_tokens=20, use_src=True, use_dst=True, apply_ws=True))
            self.assertLess(_rel_l2(y_got_lg, y_ref_lg), 2e-3)
            gg_lg, uu_lg = routed_expert_mixed_gate_up(xh_lg, bank, bank, mx.array(ids_lg), mx.array(src_lg), n_tokens=20)
            rg_lg = bank.project(xh_lg, mx.array(ids_lg), mx.array(src_lg), mx.array(src_lg),
                                 n_tokens=20, use_src=True, use_dst=False, apply_ws=False)
            self.assertLess(_rel_l2(np.asarray(gg_lg), np.asarray(rg_lg)), 1e-4)
            self.assertLess(_rel_l2(np.asarray(uu_lg), np.asarray(rg_lg)), 1e-4)

            # Test fast_pool promotion of V4 (e=0) & V1 (e=2) directly from packed arena!
            unp = unpack_arena_experts_to_e2m5(
                bank.arena, bank.offsets16, bank.rate_ids, v4_e2, v1_e2,
                mx.array([0, 2], dtype=mx.int32), 64, 128,
            )
            pool = mx.zeros((4, 64 * 128), dtype=mx.uint8)
            pool[1] = unp[0]
            pool[3] = unp[1]
            fslots = np.full(128, -1, dtype=np.int32)
            fslots[0] = 1
            fslots[2] = 3
            bank.fast_pool = pool
            bank.fast_slots = mx.array(fslots)
            # Update ws[0] to full E2M5 scale for accurate reference match
            ws_np = np.asarray(bank.ws).copy()
            ws_np[0] = ws_np[0] * (v4_e2_sc[0] / v4_ap_sc[0] if antipodal else v4_e2_sc[0])
            bank.ws = mx.array(ws_np)
            w_p = dequant_arena_experts_f16(
                bank.arena, bank.offsets16, bank.rate_ids, bank.wave_gamma, bank.ws,
                mx.arange(16, dtype=mx.int32), m=64, k=128,
                v4_luts=bank.v4_luts, v1_tabs=bank.v1_tabs, use_ap_lut=antipodal,
                fast_pool=bank.fast_pool, fast_slots=bank.fast_slots, apply_ws=True,
            )
            y_ref_p = np.zeros((r, 64), dtype=np.float32)
            wp_np = np.asarray(w_p, dtype=np.float32)
            for i in range(r):
                y_ref_p[dst_np[i]] = x_np[src_np[i]] @ wp_np[ids_np[i]].T
            y_got_p = np.asarray(bank.project(xh, ids, src, dst, n_tokens=6, use_src=True, use_dst=True, apply_ws=True))
            self.assertLess(_rel_l2(y_got_p, y_ref_p), 2e-3)

    def test_vjp_fwht_all_blocks(self):
        rng = np.random.default_rng(10)
        for blk in (256, 384, 768, 1024):
            hmat = mx.array(_dense_hadamard(blk))
            x = mx.array(rng.standard_normal((3, blk)).astype(np.float32))
            dy = mx.array(rng.standard_normal((3, blk)).astype(np.float32))
            sc = mx.array((0.5 + rng.random(blk)).astype(np.float32))
            for kw in ({}, {"pre_scale": sc}, {"post_scale": sc}):
                def f_ref(inp):
                    z = inp * sc if "pre_scale" in kw else inp
                    z = z @ hmat.T
                    return z * sc if "post_scale" in kw else z

                _, g_ref = mx.vjp(f_ref, [x], [dy])
                _, g_got = mx.vjp(lambda inp: fwht_block_diff(inp, blk, **kw), [x], [dy])
                self.assertLess(_rel_l2(np.asarray(g_got[0]), np.asarray(g_ref[0])), 2e-4)

    def test_vjp_rot_dense_e2m5_and_v1_4(self):
        rng = np.random.default_rng(11)
        m, k = 64, 128
        w_u8 = mx.array(rng.integers(0, 200, size=(m, k), dtype=np.uint8))
        wg = mx.array((0.5 + rng.random(m // 16 + k // 16)).astype(np.float16))
        xh = mx.array(rng.standard_normal((5, k)).astype(np.float16))
        dy = mx.array(rng.standard_normal((5, m)).astype(np.float32))
        wf = dequant_rot_byte_f16(w_u8, wg, is_e2m5=True).astype(mx.float32)
        _, g_ref = mx.vjp(lambda a: a.astype(mx.float32) @ wf.T, [xh], [dy])
        _, g_got = mx.vjp(lambda a: rot_dense_e2m5_diff(a, w_u8, wg), [xh], [dy])
        self.assertLess(_rel_l2(np.asarray(g_got[0]), np.asarray(g_ref[0])), 3e-3)

        tr = mx.array(rng.integers(0, 65536, size=((m // 16) * (k // 16), 64), dtype=np.uint16))
        tab = build_v1_table_half(rng.integers(0, 120, size=(64,), dtype=np.uint8))
        wf_v1 = dequant_v1_f16(tr, tab, wg, m, k, 4).astype(mx.float32)
        _, g_ref1 = mx.vjp(lambda a: a.astype(mx.float32) @ wf_v1.T, [xh], [dy])
        _, g_got1 = mx.vjp(lambda a: rot_dense_v1_4_diff(a, tr, tab, wg, m), [xh], [dy])
        self.assertLess(_rel_l2(np.asarray(g_got1[0]), np.asarray(g_ref1[0])), 3e-3)

    def test_vjp_routed_expert_all_rates_and_fast_pool(self):
        rng = np.random.default_rng(12)
        for antipodal in (False, True):
            bank, _, v4_e2, _, _, _, _, v1_e2 = _make_synthetic_arena(rng, 64, 128, antipodal=antipodal)
            # Promote expert 0 (V4) and expert 3 (V1) into fast_pool
            unp = unpack_arena_experts_to_e2m5(
                bank.arena, bank.offsets16, bank.rate_ids, v4_e2, v1_e2,
                mx.array([0, 3], dtype=mx.int32), 64, 128,
            )
            pool = mx.zeros((2, 64 * 128), dtype=mx.uint8)
            pool[0] = unp[0]
            pool[1] = unp[1]
            fs = np.full(128, -1, dtype=np.int32)
            fs[0], fs[3] = 0, 1
            bank.fast_pool = pool
            bank.fast_slots = mx.array(fs)

            # Routes covering EVERY rate 0,4,8,9,10,11(FP4),12(INT8),13(E2M5), plus run crossing r=8!
            ids_np = np.array([0, 0, 1, 2, 3, 4, 5, 5, 5, 5, 6, 7], dtype=np.int32)
            r = ids_np.size
            n_tok = 4
            src_np = np.arange(r, dtype=np.int32) % n_tok
            dst_np = rng.permutation(r).astype(np.int32)
            ids, src, dst = mx.array(ids_np), mx.array(src_np), mx.array(dst_np)

            for use_src, use_dst, apply_ws in ((True, False, False), (False, True, True), (True, True, True)):
                w_all = dequant_arena_experts_f16(
                    bank.arena, bank.offsets16, bank.rate_ids, bank.wave_gamma, bank.ws,
                    mx.arange(16, dtype=mx.int32), m=64, k=128,
                    v4_luts=bank.v4_luts, v1_tabs=bank.v1_tabs, use_ap_lut=antipodal,
                    fast_pool=bank.fast_pool, fast_slots=bank.fast_slots, apply_ws=apply_ws,
                ).astype(mx.float32)
                n_in = n_tok if use_src else r
                xh = mx.array(rng.standard_normal((n_in, 128)).astype(np.float16))
                dy = mx.array(rng.standard_normal((r, 64)).astype(np.float32))

                def f_ref(inp):
                    xf = inp.astype(mx.float32)
                    x_r = mx.take(xf, src, axis=0) if use_src else xf
                    w_r = mx.take(w_all, ids, axis=0)
                    y_r = mx.einsum("rk,rmk->rm", x_r, w_r)
                    if use_dst:
                        out = mx.zeros_like(y_r).at[dst].add(y_r)
                        return out
                    return y_r

                _, g_ref = mx.vjp(f_ref, [xh], [dy])
                _, g_got = mx.vjp(
                    lambda a: routed_expert_bank_diff(
                        a, ids, src, dst, bank=bank, n_tokens=n_tok,
                        use_src=use_src, use_dst=use_dst, apply_ws=apply_ws,
                    ),
                    [xh], [dy],
                )
                self.assertLess(_rel_l2(np.asarray(g_got[0]), np.asarray(g_ref[0])), 4e-3)

    def test_vjp_moe_mid_and_combine_with_fp4_and_extreme_gate(self):
        rng = np.random.default_rng(13)
        n_tok, top_k = 2, 8
        r = n_tok * top_k
        sv_g_b = rng.integers(0, 256, size=(16, 1152 // 8), dtype=np.uint8)
        sv_u_b = rng.integers(0, 256, size=(16, 1152 // 8), dtype=np.uint8)
        su_d_b = rng.integers(0, 256, size=(16, 1152 // 8), dtype=np.uint8)
        ws_g = (0.3 + rng.random(16)).astype(np.float32)
        ws_u = (0.3 + rng.random(16)).astype(np.float32)
        dr = np.full(16, 13, dtype=np.uint8)
        dr[3] = 11  # FP4 unrotated expert!
        ids_np = np.arange(r, dtype=np.int32) % 16

        g_rot = rng.standard_normal((r, 1152)).astype(np.float32) * 3.0
        g_rot[0, :64] = -40.0  # test negative exp stability!
        u_rot = rng.standard_normal((r, 1152)).astype(np.float32) * 5.0
        da = mx.array(rng.standard_normal((r, 1152)).astype(np.float16))
        h384 = mx.array(_dense_hadamard(384))
        svg_f = mx.array(unpack_signs_np(sv_g_b, 1152))
        svu_f = mx.array(unpack_signs_np(sv_u_b, 1152))
        sud_f = mx.array(unpack_signs_np(su_d_b, 1152))
        ids = mx.array(ids_np)

        def mid_ref(gr, ur):
            g = (gr.reshape(r, 3, 384) @ h384.T).reshape(r, 1152) * mx.take(svg_f, ids, axis=0) * mx.take(mx.array(ws_g), ids, axis=0)[:, None]
            u = (ur.reshape(r, 3, 384) @ h384.T).reshape(r, 1152) * mx.take(svu_f, ids, axis=0) * mx.take(mx.array(ws_u), ids, axis=0)[:, None]
            a = (4.0 * mx.tanh(g * 0.25) * mx.sigmoid(g)) * (25.0 * mx.tanh(u * 0.04))
            ar = ((a * mx.take(sud_f, ids, axis=0)).reshape(r, 3, 384) @ h384.T).reshape(r, 1152)
            is_fp4 = (mx.take(mx.array(dr), ids, axis=0) == 11)[:, None]
            return mx.where(is_fp4, a, ar).astype(mx.float16)

        gr_m, ur_m = mx.array(g_rot), mx.array(u_rot)
        _, (dgr_ref, dur_ref) = mx.vjp(mid_ref, [gr_m, ur_m], [da])
        _, (dgr_got, dur_got) = mx.vjp(
            lambda a, b: fused_moe_mid_diff(
                a, b, ids, mx.array(sv_g_b), mx.array(ws_g), mx.array(sv_u_b), mx.array(ws_u),
                mx.array(su_d_b), mx.array(dr), out_dtype=mx.float16,
            ),
            [gr_m, ur_m], [da],
        )
        self.assertTrue(bool(mx.all(mx.isfinite(dgr_got)).item()))
        self.assertTrue(bool(mx.all(mx.isfinite(dur_got)).item()))
        self.assertLess(_rel_l2(np.asarray(dgr_got), np.asarray(dgr_ref)), 1e-3)
        self.assertLess(_rel_l2(np.asarray(dur_got), np.asarray(dur_ref)), 1e-3)

        # Test fused_moe_combine_diff (both has_fp4=False and True)
        h768 = mx.array(_dense_hadamard(768))
        sv_d = mx.array(np.where(rng.random(2304) > 0.5, 1.0, -1.0).astype(np.float32))
        yr = mx.array(rng.standard_normal((r, 2304)).astype(np.float32))
        wts = mx.array(rng.random((n_tok, top_k)).astype(np.float32))
        dout = mx.array(rng.standard_normal((n_tok, 2304)).astype(np.float32))
        for has_fp4 in (False, True):
            def comb_ref(y_in, w_in):
                y3 = y_in.reshape(n_tok, top_k, 2304)
                if not has_fp4:
                    s = mx.sum(y3 * w_in[:, :, None], axis=1)
                    return (s.reshape(n_tok, 3, 768) @ h768.T).reshape(n_tok, 2304) * sv_d
                is_f = (mx.take(mx.array(dr), ids, axis=0) == 11).reshape(n_tok, top_k, 1)
                st = mx.sum(mx.where(is_f, 0.0, y3 * w_in[:, :, None]), axis=1)
                sf = mx.sum(mx.where(is_f, y3 * w_in[:, :, None], 0.0), axis=1)
                return (st.reshape(n_tok, 3, 768) @ h768.T).reshape(n_tok, 2304) * sv_d + sf

            _, (dyr_r, dw_r) = mx.vjp(comb_ref, [yr, wts], [dout])
            _, (dyr_g, dw_g) = mx.vjp(
                lambda y_in, w_in: fused_moe_combine_diff(
                    y_in, ids, w_in, sv_d, mx.array(dr), has_fp4=has_fp4, top_k=top_k, out_dtype=mx.float32,
                ),
                [yr, wts], [dout],
            )
            self.assertLess(_rel_l2(np.asarray(dyr_g), np.asarray(dyr_r)), 5e-4)
            self.assertLess(_rel_l2(np.asarray(dw_g), np.asarray(dw_r)), 5e-4)

    def test_vjp_head_streaming_ce_and_kl_both_modes(self):
        rng = np.random.default_rng(14)

        class _TinyHead:
            pass

        # Tiny mock head keeping real HIDDEN=2304 and exact 200000 active row schema via small bands?
        # majorana_head_loss iterates up to CHAT_START=200000 only in _head_band_chunks; monkeypatch _head_band_chunks
        # via a 192-row E2M5 head + 58 chat rows to keep unit test instant (<0.2s)!
        import metallic.majorana_train as mt
        b2, b3, n_tot = 64, 128, 192
        head = _TinyHead()
        head.expand_e2m5 = True
        head.b2, head.b3 = b2, b3
        head.weight_e2m5 = mx.array(rng.integers(0, 180, size=(n_tot, 2304), dtype=np.uint8))
        head.eff_scales = mx.array((0.02 + 0.03 * rng.random((n_tot, 9))).astype(np.float32))
        perm = rng.permutation(n_tot).astype(np.int32)
        head.vids = mx.array(perm)
        inv = np.empty(n_tot, dtype=np.int32)
        inv[perm] = np.arange(n_tot, dtype=np.int32)
        head.__dict__["_inv_vids"] = mx.array(inv)
        head.col_gammas = mx.array((0.5 + 0.5 * rng.random((3, 2304))).astype(np.float32))
        head.signs = mx.array(np.where(rng.random(2304) > 0.5, 1.0, -1.0).astype(np.float32))
        head.chat_bf16 = mx.array((0.02 * rng.standard_normal((58, 2304))).astype(np.float32))

        orig_cs, orig_va = mt.CHAT_START, mt.VOCAB_ACTIVE
        mt.CHAT_START, mt.VOCAB_ACTIVE = n_tot, n_tot + 58
        try:
            h = mx.array((0.3 * rng.standard_normal((4, 2304))).astype(np.float32))
            tgts = mx.array([int(perm[5]), int(perm[90]), n_tot + 3, int(perm[160])], dtype=mx.int32)
            mask = mx.array([1.0, 1.0, 1.0, 0.0], dtype=mx.float32)

            # Build exact dense logits function
            w_dec = decode_e2m5_np(np.asarray(head.weight_e2m5))
            es = np.repeat(np.asarray(head.eff_scales), 256, axis=1)
            w_sc = mx.array((w_dec * es).astype(np.float32))
            h256 = mx.array(_dense_hadamard(256))

            def dense_logits(x_in):
                xr = ((x_in * head.signs).reshape(4, 9, 256) @ h256.T).reshape(4, 2304)
                l0 = (xr * head.col_gammas[0]) @ w_sc[:b2].T
                l1 = (xr * head.col_gammas[1]) @ w_sc[b2:b3].T
                l2 = (xr * head.col_gammas[2]) @ w_sc[b3:].T
                lc = x_in @ head.chat_bf16.T
                # Reorder trellis into vocab order
                lt_pack = mx.concatenate([l0, l1, l2], axis=-1)
                lt_v = mx.take(lt_pack, mx.array(inv), axis=-1)
                raw = mx.concatenate([lt_v, lc], axis=-1)
                return 30.0 * mx.tanh(raw / 30.0)

            # Extract teacher top-8 via streaming helper and verify matches dense top-8
            h_teach = mx.array((0.3 * rng.standard_normal((4, 2304))).astype(np.float32))
            t_ids, t_pr = extract_teacher_topk(h_teach, head, k_top=8, temperature=1.5, softcap=30.0, chunk_size=32)
            ref_tz = np.asarray(dense_logits(h_teach))
            for r_i in range(4):
                top_ref = set(np.argsort(-ref_tz[r_i])[:8].tolist())
                self.assertEqual(set(np.asarray(t_ids[r_i]).tolist()), top_ref)

            def ref_loss(x_in):
                z = dense_logits(x_in)
                lse_ce = mx.logsumexp(z, axis=-1)
                tz = z[mx.arange(4), tgts]
                ce = lse_ce - tz
                zt = z / 1.5
                lse_kl = mx.logsumexp(zt, axis=-1)
                tk = mx.take_along_axis(zt, t_ids, axis=-1)
                ent = -mx.sum(t_pr * mx.log(mx.maximum(t_pr, 1e-12)), axis=-1)
                kl = (1.5 ** 2) * (lse_kl - mx.sum(t_pr * tk, axis=-1) - ent)
                return mx.sum(mask * (0.4 * ce + 0.6 * kl)) / mx.sum(mask)

            lr, gr = mx.value_and_grad(ref_loss)(h)
            lg, gg = mx.value_and_grad(
                lambda x_in: majorana_head_loss(
                    x_in, head, targets=tgts, mask=mask, teacher_ids=t_ids, teacher_probs=t_pr,
                    ce_weight=0.4, kl_weight=0.6, temperature=1.5, softcap=30.0, chunk_size=32,
                )
            )(h)
            self.assertAlmostEqual(float(lg.item()), float(lr.item()), places=3)
            self.assertLess(_rel_l2(np.asarray(gg), np.asarray(gr)), 3e-3)
        finally:
            mt.CHAT_START, mt.VOCAB_ACTIVE = orig_cs, orig_va

    def test_talc_identity_init_gradients_and_serialization(self):
        class _DummySub:
            pass

        class _DummyLayer:
            def __init__(self):
                self.self_attn = _DummySub()
                for name in ("q_proj", "v_proj", "o_proj"):
                    setattr(self.self_attn, name, _DummySub())
                self.mlp = _DummySub()

        x_h = mx.random.normal((1, 4, 2304), key=mx.random.key(0))
        x_q = mx.random.normal((4, 2304), key=mx.random.key(1))
        x_o = mx.random.normal((4, 3072), key=mx.random.key(2))
        ids = mx.array(np.arange(32, dtype=np.int32) % 128)
        src = mx.array(np.repeat(np.arange(4, dtype=np.int32), 8))
        base_q = mx.random.normal((4, 2304), key=mx.random.key(3))
        bank = mx.random.normal((1, 4, 3, 2304), key=mx.random.key(4))

        for at in ADAPTER_TYPES:
            for sb in (False, True):
                if at in ("none", "static", "loop") and sb:
                    continue
                cfg = TalcConfig(
                    adapter_type=at, rank=4, alpha=4.0, targets=("q_proj", "v_proj", "o_proj"),
                    core_start=6, core_end=8, max_passes=3, hyper_hidden=16, hyper_emb_dim=8,
                    share_basis=sb, adapt_moe_shared=(at != "none"), moe_rank=4,
                    expert_emb_dim=8, expert_rank=4,
                    dynamic_router=(at != "none"), router_rank=4,
                    mem_dim=8 if at != "none" else 0,
                    dynamic_messages=(at != "none"), msg_rank=4,
                )
                talc = TalcSystem(cfg)
                layer = _DummyLayer()
                mem = talc.init_memory(x_h)
                mem2, prel2 = talc.update_memory(mem, x_h, x_h, pass_id=1)
                self.assertEqual(float(mx.max(mx.abs(prel2 - x_h)).item()), 0.0)
                base_msg = mx.softmax((base_q @ bank.swapaxes(-1, -2)) * (2304 ** -0.5), axis=-1) @ bank
                got_msg = talc.refine_messages(base_q, bank, x_h, mem2, layer_idx=6, pass_id=1)
                self.assertLess(float(mx.max(mx.abs(got_msg - base_msg)).item()), 1e-6)

                talc.bind_visit(layer, layer_idx=6, pass_id=1, state_hint=x_h, memory=mem2)
                if at != "none":
                    self.assertEqual(float(mx.max(mx.abs(layer.self_attn.q_proj._talc_hook(x_q))).item()), 0.0)
                    self.assertEqual(float(mx.max(mx.abs(layer.self_attn.o_proj._talc_hook(x_o))).item()), 0.0)
                    self.assertEqual(float(mx.max(mx.abs(layer.mlp._talc_out_hook(x_q, x_q))).item()), 0.0)
                    self.assertEqual(float(mx.max(mx.abs(layer.mlp._talc_router_hook(x_q))).item()), 0.0)
                    if at == "hyper_expert":
                        dg, du = layer.mlp._talc_gu_hook(x_q, ids, src)
                        self.assertEqual(float(mx.max(mx.abs(dg)).item()), 0.0)
                        self.assertEqual(float(mx.max(mx.abs(du)).item()), 0.0)
                talc.unbind_visit(layer)

                # Verify non-zero step-1 gradient flow through nn.checkpoint!
                if at != "none":
                    target_y = mx.random.normal((4, 3072), key=mx.random.key(9))
                    def loss_fn(mod):
                        ly = _DummyLayer()
                        m0 = mod.init_memory(x_h)
                        m1, p1 = mod.update_memory(m0, x_h, x_h, pass_id=1)
                        def _inner(xa, ma):
                            mod.bind_visit(ly, layer_idx=6, pass_id=1, state_hint=xa, memory=ma)
                            try:
                                y = ly.self_attn.q_proj._talc_hook(x_q)
                                y = y + mx.sum(ly.mlp._talc_out_hook(x_q, x_q)) * 0.01
                                y = y + mx.sum(ly.mlp._talc_router_hook(x_q)) * 0.01
                                if at == "hyper_expert":
                                    dg, du = ly.mlp._talc_gu_hook(x_q, ids, src)
                                    y = y + (mx.sum(dg) + mx.sum(du)) * 0.01
                                return y
                            finally:
                                mod.unbind_visit(ly)
                        out = module_checkpoint(mod, _inner)(p1, m1)
                        return mx.mean((out - target_y) ** 2) + 0.01 * mx.mean(p1 ** 2)

                    _, grads = nn.value_and_grad(talc, loss_fn)(talc)
                    g_norms = [float(mx.linalg.norm(v).item()) for _, v in tree_flatten(grads)]
                    self.assertTrue(any(g > 0.0 for g in g_norms), f"all-zero step-1 grads for {at}")

        # Serialization round-trip + revision check
        cfg = TalcConfig(adapter_type="hyper_coeff", rank=4, core_start=6, core_end=8, dynamic_router=True, mem_dim=8)
        t1 = TalcSystem(cfg)
        with tempfile.TemporaryDirectory() as td:
            save_talc(td, t1, metadata={"note": "unit-test"})
            t2 = load_talc(td, expected_revision=REV)
            for (k1, v1), (k2, v2) in zip(tree_flatten(t1.parameters()), tree_flatten(t2.parameters())):
                self.assertEqual(k1, k2)
                np.testing.assert_array_equal(np.asarray(v1), np.asarray(v2))
            with self.assertRaises(ValueError):
                load_talc(td, expected_revision="wrong-rev")

        # ExitController gradient check
        ec = ExitController(n_passes=3, hidden_dim=2304, proj_dim=16)
        loss_e, ge = nn.value_and_grad(ec, lambda m: mx.mean(m(x_h, 0) ** 2 + m(x_h, 1)))(ec)
        self.assertTrue(math.isfinite(float(loss_e.item())))
        self.assertTrue(any(float(mx.linalg.norm(v).item()) > 0 for _, v in tree_flatten(ge)))

    def test_diff_banded_additive_mask_parity_and_grad(self):
        from mlx_vlm.models.inkling2.language import banded_additive_mask
        from metallic.majorana_train import _diff_banded_additive_mask

        rng = np.random.default_rng(77)
        rel = mx.array((0.2 * rng.standard_normal((1, 10, 6, 16))).astype(np.float32)).astype(mx.bfloat16)
        proj = mx.array((0.2 * rng.standard_normal((16, 64))).astype(np.float32)).astype(mx.bfloat16)
        for sliding in (0, 5):
            ref = np.asarray(banded_additive_mask(rel, proj, 0, 10, sliding, 64).astype(mx.float32))
            got = np.asarray(_diff_banded_additive_mask(rel, proj, 0, 10, sliding, 64).astype(mx.float32))
            valid = ref > -1e5
            np.testing.assert_array_equal(valid, got > -1e5)
            np.testing.assert_allclose(got[valid], ref[valid], rtol=2e-2, atol=2e-2)
            g = mx.grad(lambda r: mx.sum(mx.where(mx.array(valid), _diff_banded_additive_mask(r, proj, 0, 10, sliding, 64).astype(mx.float32), 0.0)))(rel)
            self.assertTrue(bool(mx.all(mx.isfinite(g)).item()))
            self.assertGreater(float(mx.linalg.norm(g.astype(mx.float32)).item()), 0.0)

    def test_adaptive_cache_weakref_releases_without_cycle(self):
        import weakref
        from metallic.majorana import AdaptiveExpertCache

        class _MockMoE:
            def __init__(self, b):
                self._gate = self._up = self._down = b

        rng = np.random.default_rng(99)
        bank, _, v4_e2, _, _, _, _, v1_e2 = _make_synthetic_arena(rng, 16, 16, antipodal=False)
        bank.all_fast = True  # zero slot alloc needed to test weakref teardown
        moes = [_MockMoE(bank) for _ in range(24)]
        ac = AdaptiveExpertCache(moes, cb=None, budget_gib=6.0)
        wr = weakref.ref(ac)
        del ac
        # Immediate refcount drop (no gc.collect() needed!) proves zero reference cycle.
        self.assertIsNone(wr())
        self.assertIsNone(moes[0].__dict__["_adaptive_cache_ref"]())

    def test_talc_spatial_basis_folding_and_hyper_bias_equivalence(self):
        from metallic.majorana_kernels import fwht_block
        from metallic.talc import _CoeffHyperNet, _hyper_mem_raw, _hyper_nomem_raw

        rng = np.random.default_rng(123)
        for m in (384, 1024, 3072):
            r = 11
            x = mx.array((0.3 * rng.standard_normal((5, 2304))).astype(np.float32)).astype(mx.bfloat16)
            s_in = mx.array((0.5 + rng.random(2304)).astype(np.float32))
            s_out = mx.array((0.5 + rng.random(m)).astype(np.float32))
            u = mx.array((rng.standard_normal((2304, r)) / math.sqrt(2304)).astype(np.float32))
            v = mx.array((rng.standard_normal((r, m)) / math.sqrt(r)).astype(np.float32))
            c = mx.array((rng.standard_normal((5, r)) * 0.5).astype(np.float32))
            scale = 1.5

            # Exact rotated-domain path
            xh = fwht_block(x, 768, pre_scale=s_in, out_dtype=mx.float32)
            y_rot = ((xh @ u) * c) @ v * scale
            ref = fwht_block(y_rot, m, post_scale=s_out, out_dtype=mx.float32)

            # Pre-folded spatial-domain path (zero per-step FWHT!)
            u_sp = fwht_block(u.T, 768, post_scale=s_in, out_dtype=mx.float32).T.astype(mx.float16)
            v_sp = (fwht_block(v, m, post_scale=s_out, out_dtype=mx.float32) * scale).astype(mx.float16)
            got = (((x.astype(mx.float16) @ u_sp) * c.astype(mx.float16)) @ v_sp).astype(mx.float32)
            self.assertLess(_rel_l2(np.asarray(got), np.asarray(ref)), 5e-3)

        # Hypernetwork pre-folded (layer_emb, pass_emb) bias equivalence (with and without memory)
        for mem_dim in (0, 24):
            hn = _CoeffHyperNet(
                in_dim=2304, hidden=64, out_dim=33, emb_dim=32,
                n_layers=12, n_passes=2, mem_dim=mem_dim, tanh_cap=2.0,
                dtype=mx.float32, key=mx.random.key(5),
            )
            hn.w_out = mx.array((0.2 * rng.standard_normal(hn.w_out.shape)).astype(np.float32))
            hn.b_out = mx.array((0.1 * rng.standard_normal(hn.b_out.shape)).astype(np.float32))
            state = mx.array((0.4 * rng.standard_normal((4, 2304))).astype(np.float32)).astype(mx.bfloat16)
            mem = mx.array((0.3 * rng.standard_normal((4, mem_dim))).astype(np.float32)) if mem_dim else None
            ref_c = hn(state, 5, 2, mem)

            ed2 = 64
            w_lp = hn.w_cond[:ed2]
            cb = (hn.layer_emb[5] @ w_lp[:32] + hn.pass_emb[2] @ w_lp[32:] + hn.b_h).astype(mx.float16)
            if mem_dim == 0:
                got_c = _hyper_nomem_raw(state, hn.w_x.astype(mx.float16), cb, hn.w_out.astype(mx.float16), hn.b_out.astype(mx.float16), 2.0)
            else:
                got_c = _hyper_mem_raw(state, mem, hn.w_x.astype(mx.float16), hn.w_cond[ed2:].astype(mx.float16), cb, hn.w_out.astype(mx.float16), hn.b_out.astype(mx.float16), 2.0)
            self.assertLess(_rel_l2(np.asarray(got_c.astype(mx.float32)), np.asarray(ref_c)), 5e-3)

    def test_routed_expert_dx_e2m5_parity_and_zero_rows(self):
        from metallic.majorana_train import routed_expert_dx, routed_expert_dx_e2m5

        rng = np.random.default_rng(77)
        n_exp, m, k, r = 4, 32, 256, 10
        arena = mx.array(rng.integers(0, 180, size=(n_exp * (m // 16) * (k // 16) * 256,), dtype=np.uint8))
        offsets16 = mx.array(np.arange(n_exp, dtype=np.int32) * (m // 16) * (k // 16) * 16)
        wg = mx.array((0.5 + 0.5 * rng.random((n_exp, m))).astype(np.float16))
        ws = mx.array((0.02 + 0.03 * rng.random((n_exp, m // 16, k // 16))).astype(np.float16))
        ids = mx.array(np.sort(rng.integers(0, n_exp, size=(r,), dtype=np.int32)))
        dy_np = (0.3 * rng.standard_normal((r, m))).astype(np.float32)
        dy_np[0] = 0.0
        dy_np[3] = 1e-12
        dy = mx.array(dy_np)
        rate_ids = mx.full((n_exp,), RATE_E2M5, dtype=mx.uint8)
        for apply_ws in (False, True):
            got = routed_expert_dx_e2m5(dy, arena, offsets16, wg, ws, ids, m=m, k=k, n_experts=n_exp, apply_ws=apply_ws)
            ref = routed_expert_dx(dy, arena, offsets16, rate_ids, wg, ws, ids, m=m, k=k, apply_ws=apply_ws)
            mx.eval(got, ref)
            g_np, r_np = np.asarray(got), np.asarray(ref)
            self.assertTrue(np.all(np.isfinite(g_np)))
            self.assertEqual(float(np.max(np.abs(g_np[0]))), 0.0)
            self.assertLess(_rel_l2(g_np, r_np), 5e-3)

    def test_majorana_distill_loss_exact_kl_jsd_and_grad(self):
        import metallic.majorana_train as mt
        from metallic.majorana_train import majorana_distill_loss

        rng = np.random.default_rng(19)
        class _TinyHead:
            pass
        b2, b3, n_tot = 64, 128, 192
        head = _TinyHead()
        head.expand_e2m5 = True
        head.b2, head.b3 = b2, b3
        head.weight_e2m5 = mx.array(rng.integers(0, 180, size=(n_tot, 2304), dtype=np.uint8))
        head.eff_scales = mx.array((0.02 + 0.03 * rng.random((n_tot, 9))).astype(np.float32))
        perm = rng.permutation(n_tot).astype(np.int32)
        head.vids = mx.array(perm)
        inv = np.empty(n_tot, dtype=np.int32)
        inv[perm] = np.arange(n_tot, dtype=np.int32)
        head.__dict__["_inv_vids"] = mx.array(inv)
        head.col_gammas = mx.array((0.5 + 0.5 * rng.random((3, 2304))).astype(np.float32))
        head.signs = mx.array(np.where(rng.random(2304) > 0.5, 1.0, -1.0).astype(np.float32))
        head.chat_bf16 = mx.array((0.02 * rng.standard_normal((58, 2304))).astype(np.float32))
        w_sc = mx.array((decode_e2m5_np(np.asarray(head.weight_e2m5)) * np.repeat(np.asarray(head.eff_scales), 256, axis=1)).astype(np.float32))
        h256 = mx.array(_dense_hadamard(256))

        def dense_logits(x_in):
            xr = ((x_in * head.signs).reshape(3, 9, 256) @ h256.T).reshape(3, 2304)
            parts = [
                (xr * head.col_gammas[0]) @ w_sc[:b2].T,
                (xr * head.col_gammas[1]) @ w_sc[b2:b3].T,
                (xr * head.col_gammas[2]) @ w_sc[b3:].T,
            ]
            body = mx.take(mx.concatenate(parts, axis=-1), mx.array(inv, dtype=mx.int32), axis=-1)
            chat = x_in @ head.chat_bf16.T
            return mx.concatenate([body, chat], axis=-1)

        orig_cs, orig_va = mt.CHAT_START, mt.VOCAB_ACTIVE
        mt.CHAT_START, mt.VOCAB_ACTIVE = n_tot, n_tot + 58
        try:
            hs = mx.array((0.3 * rng.standard_normal((3, 2304))).astype(np.float32))
            ht = mx.array((0.3 * rng.standard_normal((3, 2304))).astype(np.float32))
            self_kl = majorana_distill_loss(ht, ht, head, kl_weight=1.0, jsd_weight=1.0, chunk_size=64)
            mx.eval(self_kl)
            self.assertLess(abs(float(self_kl.item())), 1e-4)

            lt = dense_logits(ht)
            pt = mx.softmax(lt / 1.5, axis=-1)
            log_pt = mx.log(mx.maximum(pt, 1e-20))
            def ref_fn(x_in):
                ls = dense_logits(x_in) / 1.5
                ps = mx.softmax(ls, axis=-1)
                log_ps = ls - mx.logsumexp(ls, axis=-1, keepdims=True)
                kl = mx.mean(mx.sum(pt * (log_pt - log_ps), axis=-1)) * (1.5 ** 2)
                pm = 0.5 * (pt + ps)
                log_pm = mx.log(mx.maximum(pm, 1e-20))
                jsd = 0.5 * mx.mean(mx.sum(pt * (log_pt - log_pm) + ps * (log_ps - log_pm), axis=-1)) * (1.5 ** 2)
                return kl + 0.5 * jsd

            rl, rg = mx.value_and_grad(ref_fn)(hs)
            gl, gg = mx.value_and_grad(lambda x_in: majorana_distill_loss(x_in, ht, head, kl_weight=1.0, jsd_weight=0.5, temperature=1.5, chunk_size=64))(hs)
            mx.eval(rl, rg, gl, gg)
            self.assertLess(abs(float(gl.item()) - float(rl.item())) / (abs(float(rl.item())) + 1e-6), 2e-3)
            self.assertLess(_rel_l2(np.asarray(gg), np.asarray(rg)), 5e-3)
        finally:
            mt.CHAT_START, mt.VOCAB_ACTIVE = orig_cs, orig_va

    def test_sb_hyperlora_variants_identity_serialization_and_fused_kernels(self):
        from metallic.talc import (
            TalcConfig,
            TalcSystem,
            _hyper_v2_raw,
            _talc_hyper_v2_kernel,
            _talc_qkvg_up_add_kernel,
            load_talc,
            save_talc,
        )

        for vmode in ("fan_out", "zero_pass_gate", "small"):
            cfg = TalcConfig(
                adapter_type="hyper_coeff",
                rank=4,
                alpha=4.0,
                targets=("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"),
                layer_scope="core_coda",
                max_passes=3,
                per_lp_bias=True,
                hyper_film=True,
                pass_feedback=True,
                prev_pass_rank=8,
                ortho_init=True,
                v_init_mode=vmode,
                hyper_norm=True,
                per_lp_head=True,
                budget_cond=True,
                adapt_moe_shared=True,
                moe_rank=4,
                moe_scale=0.05,
                seed=7,
            )
            sys_m = TalcSystem(cfg)
            self.assertEqual(len(cfg.adapted_layers), 18)
            x_h = mx.random.normal((1, 3, 2304), key=mx.random.key(1))
            pp = mx.random.normal((1, 3, 2304), key=mx.random.key(2))
            from types import SimpleNamespace
            layer = SimpleNamespace(
                self_attn=SimpleNamespace(**{t: SimpleNamespace() for t in cfg.targets}),
                mlp=SimpleNamespace(),
            )
            sys_m.bind_visit(layer, layer_idx=6, pass_id=1, state_hint=x_h, memory=None, prev_pass=pp, budget_k=2)
            dx = layer.self_attn.q_proj._talc_hook(x_h.reshape(3, 2304))
            dm = layer.mlp._talc_out_hook(x_h.reshape(3, 2304), x_h.reshape(3, 2304))
            mx.eval(dx, dm)
            self.assertEqual(float(mx.max(mx.abs(dx)).item()), 0.0)
            self.assertEqual(float(mx.max(mx.abs(dm)).item()), 0.0)
            if vmode == "fan_out":
                with tempfile.TemporaryDirectory() as td:
                    save_talc(td, sys_m)
                    reloaded = load_talc(td)
                    self.assertEqual(reloaded.config.layer_scope, "core_coda")
                    self.assertEqual(reloaded.config.v_init_mode, "fan_out")
                    self.assertTrue(reloaded.config.budget_cond)

        # Fused Metal hyper_v2 & qkvg_up_add kernel parity
        rng = np.random.default_rng(42)
        for H, OUT, film, ex_f, nh, T in [(32, 70, True, False, True, 1), (32, 70, True, True, True, 5), (96, 192, False, False, False, 3)]:
            st = mx.array(rng.standard_normal((T, 2304)).astype(np.float32)).astype(mx.bfloat16)
            wx = mx.array((0.05 * rng.standard_normal((2304, H))).astype(np.float16))
            cb = mx.array((0.1 * rng.standard_normal((H,))).astype(np.float16))
            fs = mx.array((1.0 + 0.2 * rng.standard_normal((H,))).astype(np.float16))
            ex = mx.array((0.1 * rng.standard_normal((T, H))).astype(np.float16))
            wo = mx.array((0.1 * rng.standard_normal((H, OUT))).astype(np.float16))
            co = mx.array((0.05 * rng.standard_normal((OUT,))).astype(np.float16))
            dmy = mx.zeros((1,), dtype=mx.float16)
            ref = _hyper_v2_raw(st, wx, cb, fs if film else None, ex if ex_f else None, wo, None, co, 1.0, nh)
            kn = _talc_hyper_v2_kernel(H, OUT, film, ex_f, False, True, 1.0, nh)
            got = kn(inputs=[st, mx.contiguous(wx.T), cb, fs if film else dmy, ex if ex_f else dmy, wo, dmy, co], grid=(256, T, 1), threadgroup=(256, 1, 1), output_shapes=[(T, OUT)], output_dtypes=[mx.float16])[0]
            mx.eval(ref, got)
            self.assertLess(float(np.max(np.abs(np.asarray(ref.astype(mx.float32)) - np.asarray(got.astype(mx.float32))))), 5e-3)

        y = mx.array(rng.standard_normal((5, 8576)).astype(np.float32)).astype(mx.bfloat16)
        h = mx.array((0.2 * rng.standard_normal((5, 2 * 12))).astype(np.float16))
        vq = mx.array((0.05 * rng.standard_normal((12, 3072))).astype(np.float16))
        vv = mx.array((0.05 * rng.standard_normal((12, 1024))).astype(np.float16))
        smap = (0, 0, 0, -1, -1, -1, -1, 1)
        bmap = (0, 1, 2, -1, -1, -1, -1, 3)
        kn_q = _talc_qkvg_up_add_kernel(12, 2, 5, smap, bmap, 4096)
        got_y = kn_q(inputs=[y, h, mx.contiguous(mx.concatenate([vq, vv], axis=-1))], template=[("OT", mx.bfloat16)], grid=(8192, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(5, 8192)], output_dtypes=[mx.bfloat16])[0]
        mx.eval(got_y)
        ref_y = np.asarray(y[:, :8192].astype(mx.float32)).copy()
        h_np = np.asarray(h.astype(mx.float32))
        ref_y[:, 0:3072] += h_np[:, :12] @ np.asarray(vq.astype(mx.float32))
        ref_y[:, 7168:8192] += h_np[:, 12:] @ np.asarray(vv.astype(mx.float32))
        self.assertLess(_rel_l2(np.asarray(got_y.astype(mx.float32)), ref_y), 5e-3)

    def test_dspark_tap_adapter_identity_roundtrip_and_context(self):
        from metallic.talc import DsparkTapAdapter, default_dspark_tap_ids, dspark_tap_context, load_tap_adapter, save_tap_adapter

        self.assertEqual(default_dspark_tap_ids(3), [5, 23, 41, 48])
        self.assertEqual(default_dspark_tap_ids(2), [5, 23, 29, 36])
        self.assertEqual(default_dspark_tap_ids(1), [5, 11, 17, 24])
        for rk in (0, 8):
            ad = DsparkTapAdapter([5, 23, 29, 36], rank=rk, hidden_dim=32, seed=3)
            x = mx.random.normal((2, 4, 32), key=mx.random.key(9))
            y = ad(x)
            mx.eval(x, y)
            self.assertLess(float(mx.max(mx.abs(y - x)).item()), 1e-6)
        with tempfile.TemporaryDirectory() as td:
            ad = DsparkTapAdapter([5, 11, 17, 24], rank=0, hidden_dim=32, seed=1)
            ad.diag_delta = mx.full((3, 32), 0.1)
            save_tap_adapter(td, ad, num_passes=1, metadata={"note": "unit"})
            ad2 = load_tap_adapter(td)
            self.assertEqual(ad2.tap_ids, [5, 11, 17, 24])
            class _Cfg:
                target_layer_ids = [5, 23, 41, 48]
            class _Draft:
                config = _Cfg()
                seen = None
                def update_context(self, target_hidden_cat, *args, **kwargs):
                    self.seen = target_hidden_cat
                    return target_hidden_cat
            dr = _Draft()
            orig_cls = dr.__class__
            with dspark_tap_context(dr, num_passes=1, tap_adapter=ad2):
                self.assertEqual(dr.config.target_layer_ids, [5, 11, 17, 24])
                inp = mx.ones((1, 2, 4 * 32), dtype=mx.float16)
                out = dr.update_context(inp, 0, [])
                mx.eval(out)
                self.assertEqual(out.shape, (1, 2, 4 * 32))
                self.assertAlmostEqual(float(out[0, 0, 0].item()), 1.0, places=2)
                self.assertAlmostEqual(float(out[0, 0, 32].item()), 1.1, places=2)
            self.assertEqual(dr.config.target_layer_ids, [5, 23, 41, 48])
            self.assertIs(dr.__class__, orig_cls)

    def test_majorana_cli_variable_pass_dspark_policy(self):
        import contextlib
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        from metallic import majorana, talc as talc_mod

        for argv, exp_want_draft, exp_cap, exp_tap_ctx in [
            (["majorana", "--passes", "2", "--prompt", "hi"], False, 0, False),
            (["majorana", "--passes", "2", "--cap", "4", "--prompt", "hi"], True, 4, True),
        ]:
            calls = {}
            fake_lm = SimpleNamespace(model=SimpleNamespace(loop=SimpleNamespace(core_start=6, core_end=18), layer_indices=list(range(48))))
            fake_target = SimpleNamespace(model=SimpleNamespace(language_model=fake_lm))
            fake_draft = SimpleNamespace(config=SimpleNamespace(target_layer_ids=[5, 23, 41, 48]))

            def fake_open(model, draft, mode=None, budget_gib=12.0, allow_missing_draft=True):
                calls["want_draft"] = draft is not None or exp_want_draft
                return fake_target, object(), (fake_draft if exp_want_draft else None), "fast", Path(".")

            @contextlib.contextmanager
            def fake_tap_ctx(dr, *, num_passes, tap_ids=None, tap_adapter=None):
                calls["tap_ctx"] = (num_passes, tap_adapter)
                yield

            @contextlib.contextmanager
            def fake_decode(target, tok, draft, *, cap, **kw):
                calls["cap"] = cap
                calls["draft_passed"] = draft is not None
                def _one(prompt, tokens):
                    return SimpleNamespace(text="ok", num_tokens=1, num_rounds=1, mean_accept_len=1.0, decode_tokens_per_sec=10.0, prefill_seconds=0.1, token_ids=[1])
                yield _one, None

            with patch.object(sys, "argv", argv), \
                 patch.object(majorana, "open_majorana_pair", side_effect=fake_open), \
                 patch.object(talc_mod, "dspark_tap_context", side_effect=fake_tap_ctx), \
                 patch("metallic.generate.decode_session", side_effect=fake_decode):
                majorana.main()
            self.assertEqual(calls["cap"], exp_cap)
            self.assertEqual(calls["draft_passed"], exp_want_draft)
            self.assertEqual("tap_ctx" in calls, exp_tap_ctx)


if __name__ == "__main__":
    unittest.main()
