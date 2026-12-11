"""Offline unit tests for SyzygyResearch/Majorana-1 (inkling_packed_v1) kernels and plumbing.

Runs entirely on small synthetic fixtures with no checkpoint download or PyTorch required.
"""
from __future__ import annotations

from contextlib import nullcontext, redirect_stdout
from importlib.util import find_spec
import io
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mlx.core as mx
import numpy as np

from metallic._model_catalog import discover_models
from metallic.majorana import (
    FORMAT,
    NLAYERS,
    REPO,
    is_majorana_dir,
    is_majorana_model,
    resolve_mode,
)
from metallic.majorana_kernels import (
    FP4_DEN,
    QKVGR_OFFSETS,
    QKVGR_SIZES,
    RATE_E2M5,
    RATE_ID,
    RATE_INT8,
    S1_COEFFS,
    V1_KBITS,
    V4_CODES,
    V4_TBITS,
    _dct9_matrix,
    _decode_fp4_mlx,
    _paley_hadamard_12_unscaled,
    build_v1_table_e2m5_bytes,
    build_v1_table_half,
    decode_e2m5_np,
    dense_e2m5_project,
    dense_v1_4_project,
    embed_lookup,
    fused_moe_combine,
    fused_moe_mid,
    fwht_block,
    qkvgr_fused_forward,
    routed_expert_fast_gate_up,
    routed_expert_fast_project,
    routed_expert_project,
    unpack_signs_np,
    unpack_v1_to_e2m5,
    unpack_v4_to_int8,
    wave_map_np,
)


def _np_fwht(x: np.ndarray) -> np.ndarray:
    orig = x.shape
    n = orig[-1]
    if n & (n - 1) != 0:
        radix = 12
        m = n // radix
        xb = _np_fwht(x.reshape(-1, radix, m)) if m > 1 else x.reshape(-1, radix, 1)
        hr = _paley_hadamard_12_unscaled().astype(np.float64)
        return (np.einsum("ac,rcb->rab", hr, xb) / math.sqrt(radix)).reshape(orig)
    y = x.reshape(-1, n).astype(np.float64).copy()
    h = 1
    while h < n:
        y = y.reshape(-1, n // (2 * h), 2, h)
        a, b = y[:, :, 0, :].copy(), y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, n)
        h *= 2
    return (y / math.sqrt(n)).reshape(orig)


def _np_rot_inv(x: np.ndarray, block: int) -> np.ndarray:
    n = x.shape[-1]
    if block <= 0 or block == n:
        return _np_fwht(x)
    return _np_fwht(x.reshape(*x.shape[:-1], n // block, block)).reshape(x.shape)


def _np_wave_map_literal(rb: int, cb: int) -> np.ndarray:
    starts = [
        *((r, cb - 1) for r in range(rb - 1, -1, -1)),
        *((0, c) for c in range(cb - 2, -1, -1)),
    ]
    waves = []
    for sr, sc in starts:
        pos = []
        r, c = sr, sc
        while r < rb and c >= 0:
            pos.append((r, c))
            r += 1
            c -= 1
        waves.append(pos)
    waves.insert(rb, waves[rb - 1])
    idx = np.zeros((rb, cb), dtype=np.int32)
    for w, wave in enumerate(waves):
        for jm, jn in wave:
            idx[jm, jn] = w
    return idx


def _np_unpack_states(words_u16: np.ndarray, steps: int, tbits: int) -> np.ndarray:
    w = words_u16.astype(np.int32) & 0xFFFF
    shifts = np.arange(15, -1, -1, dtype=np.int32)
    bits = ((w[..., None] >> shifts) & 1).reshape(w.shape[0], -1)[:, : steps * tbits]
    tail = 16 - tbits
    if tail:
        bits = np.concatenate([bits, bits[:, :tail]], axis=1)
    sw = 1 << np.arange(15, -1, -1, dtype=np.int64)
    idx = np.arange(steps)[:, None] * tbits + np.arange(16)[None, :]
    return (bits[:, idx].astype(np.int64) * sw).sum(axis=-1).astype(np.int32)


def _np_v1_lut(tlo_u8: np.ndarray, k: int) -> np.ndarray:
    a0, a1 = S1_COEFFS[k]
    q = np.arange(1 << 16, dtype=np.int64)
    idx = (((q * a0) & 0xFFFF) >> 10) + (((q * a1) & 0xFFFF) >> 10)
    t_lo = decode_e2m5_np(tlo_u8)
    t_full = np.concatenate([t_lo, -t_lo[:-1][::-1]])
    return t_full[idx]


def _make_fake_majorana_dir(root: Path, *, complete: bool = True) -> None:
    (root / "packed" / "experts").mkdir(parents=True)
    (root / "packed" / "head").mkdir(parents=True)
    (root / "packed" / "ne").mkdir(parents=True)
    (root / "MANIFEST.json").write_text(json.dumps({"format": FORMAT, "model": "Majorana 1"}))
    (root / "config.json").write_text(json.dumps({"model_type": "inkling2_loop"}))
    (root / "tokenizer_config.json").write_text("{}")
    files = [
        root / "extras.safetensors",
        root / "packed" / "experts" / "codebook.safetensors",
        root / "packed" / "head" / "unembed.safetensors",
        root / "packed" / "ne" / "attn.safetensors",
        root / "packed" / "ne" / "embed.safetensors",
        root / "packed" / "ne" / "spine.safetensors",
        *(root / "packed" / "experts" / f"L{i:02d}.safetensors" for i in range(NLAYERS)),
    ]
    for p in files if complete else files[:-1]:
        p.write_bytes(b"packed")


class MajoranaMathAndCatalogTests(unittest.TestCase):
    def test_wave_map_matches_literal_decode_py(self):
        for rb, cb in ((2, 144), (24, 144), (64, 144), (72, 144), (144, 72), (144, 192), (192, 144)):
            np.testing.assert_array_equal(wave_map_np(rb, cb), _np_wave_map_literal(rb, cb))

    def test_catalog_discovers_only_complete_majorana_snapshots(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            hub = root / "hub"
            repo = hub / "models--SyzygyResearch--Majorana-1" / "snapshots"
            full = repo / "complete"
            part = repo / "partial"
            _make_fake_majorana_dir(full, complete=True)
            _make_fake_majorana_dir(part, complete=False)
            self.assertTrue(is_majorana_dir(full))
            self.assertFalse(is_majorana_dir(part))
            self.assertTrue(is_majorana_model(full))
            self.assertTrue(is_majorana_model(REPO))
            items = discover_models(hub)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].path.resolve(), full.resolve())
            self.assertEqual(items[0].backend, "inkling")
            self.assertIn("1.716-bit", items[0].quant)
            self.assertEqual(items[0].weight_bytes, (6 + NLAYERS) * len(b"packed"))

    def test_resolve_mode_rejects_unknown(self):
        with self.assertRaises(ValueError):
            resolve_mode("bogus")
        for m in ("compact", "core", "fast-v4", "fast", "reference"):
            self.assertEqual(resolve_mode(m), m)

    @unittest.skipUnless(find_spec("mlx_dspark") and find_spec("mlx_vlm"), "requires Inkling runtime")
    def test_launcher_routes_majorana_without_bf16_attention_hook(self):
        from metallic import generate

        target = SimpleNamespace(model=SimpleNamespace(language_model=object()))
        res = SimpleNamespace(text="Paris", decode_tokens_per_sec=50.0, num_tokens=5, num_rounds=2)
        with (
            patch("sys.argv", ["generate", "--model", REPO, "--prompt", "hi"]),
            patch("metallic.majorana.open_majorana_pair", return_value=(target, None, object(), "fast", Path("/tmp/m"))) as load,
            patch.object(generate, "open_pair", side_effect=AssertionError("attempted native load")),
            patch.object(generate, "decode_session", return_value=nullcontext((Mock(return_value=res, prefix=None), 0))) as sess,
            redirect_stdout(io.StringIO()),
        ):
            generate.main()
            load.assert_called_once_with(REPO, None, mode="auto")
            self.assertEqual(sess.call_args.kwargs["kernel"], False)
            self.assertEqual(sess.call_args.kwargs["cap"], 4)


@unittest.skipUnless(mx.metal.is_available(), "requires Apple Metal GPU")
class MajoranaMetalKernelTests(unittest.TestCase):
    def test_e2m5_bit_trick_is_bit_exact_for_all_256_codes(self):
        from metallic.majorana_kernels import _COMMON_HDR, _SAFE

        k = mx.fast.metal_kernel(
            "test_maj_e2m5_all256",
            ["u"],
            ["out"],
            header=_COMMON_HDR,
            source=r"""
                uint i = thread_position_in_grid.x;
                half4 v = e2m5x4_h(u[i]);
                out[i*4+0] = float(v.x); out[i*4+1] = float(v.y);
                out[i*4+2] = float(v.z); out[i*4+3] = float(v.w);
            """,
            compile_options=_SAFE,
        )
        codes = np.arange(256, dtype=np.uint8)
        got = np.asarray(
            k(inputs=[mx.array(codes).view(mx.uint32)], grid=(64, 1, 1), threadgroup=(64, 1, 1),
              output_shapes=[(256,)], output_dtypes=[mx.float32])[0]
        )
        np.testing.assert_array_equal(got, decode_e2m5_np(codes))

    def test_fwht_all_supported_blocks(self):
        rng = np.random.default_rng(101)
        for blk, dim in ((256, 512), (384, 1152), (768, 2304), (1024, 1024), (3072, 3072)):
            with self.subTest(blk=blk, dim=dim):
                x = rng.normal(0, 0.5, (2, dim)).astype(np.float32)
                sc = rng.normal(0, 1.0, (dim,)).astype(np.float32)
                got_pre = np.asarray(fwht_block(mx.array(x), blk, pre_scale=mx.array(sc), out_dtype=mx.float32))
                ref_pre = _np_rot_inv(x * sc, blk).astype(np.float32)
                np.testing.assert_allclose(got_pre, ref_pre, atol=2e-5, rtol=1e-4)
                got_post = np.asarray(fwht_block(mx.array(x), blk, post_scale=mx.array(sc), out_dtype=mx.float32))
                ref_post = (_np_rot_inv(x, blk) * sc).astype(np.float32)
                np.testing.assert_allclose(got_post, ref_post, atol=2e-5, rtol=1e-4)

    def test_embed_lookup_all_rates_k1_to_k4(self):
        rng = np.random.default_rng(202)
        tlos = [rng.integers(0, 256, 64, dtype=np.uint8) for _ in range(4)]
        ne_tabs = mx.stack([build_v1_table_half(t) for t in tlos], axis=0)
        signs_bits = rng.integers(0, 256, 2304 // 8, dtype=np.uint8)
        signs = unpack_signs_np(signs_bits, 2304)
        row_fmt = np.array([1, 2, 3, 4], dtype=np.uint8)
        row_scale = np.array([0.05, 0.12, 0.08, 0.2], dtype=np.float16)
        parts = []
        offs = []
        cur = 0
        pks = {}
        for k in (1, 2, 3, 4):
            pk = rng.integers(0, 65536, (9, 16 * k), dtype=np.uint16)
            pks[k] = pk
            offs.append(cur)
            parts.append(pk.ravel())
            cur += pk.size
        arena = mx.array(np.concatenate(parts))
        got = np.asarray(
            embed_lookup(
                mx.array([[0, 1, 2, 3]], dtype=mx.int32),
                arena,
                mx.array(row_fmt),
                mx.array(offs, dtype=mx.uint32),
                mx.array(row_scale),
                ne_tabs,
                mx.array(signs),
                out_dtype=mx.float32,
            )
        )[0]
        dct9 = _dct9_matrix().astype(np.float64)
        for i, k in enumerate((1, 2, 3, 4)):
            st = _np_unpack_states(pks[k], 256, k)
            lut = _np_v1_lut(tlos[k - 1], k)
            hat = lut[st].reshape(9, 256) * float(row_scale[i])
            ref = _np_fwht(np.einsum("ij,id->jd", dct9, hat)).reshape(2304) * signs
            np.testing.assert_allclose(got[i], ref, atol=2e-5, rtol=1e-4)

    def test_v1_and_v4_unpack_and_dense_projections(self):
        rng = np.random.default_rng(303)
        m, k = 32, 64
        rb, cb = m // 16, k // 16
        # V1 bit-exact E2M5 unpack for K=2,3,4
        for kb in V1_KBITS:
            tlo = rng.integers(0, 256, 64, dtype=np.uint8)
            tr = rng.integers(0, 65536, (2, rb * cb, 16 * kb), dtype=np.uint16)
            te = mx.array(build_v1_table_e2m5_bytes(tlo))
            u8 = np.asarray(unpack_v1_to_e2m5(mx.array(tr), te, (m, k), kb))
            got = decode_e2m5_np(u8)
            lut = _np_v1_lut(tlo, kb)
            st = _np_unpack_states(tr.reshape(-1, 16 * kb), 256, kb).reshape(2, rb, cb, 16, 16).transpose(0, 1, 3, 2, 4).reshape(2, m, k)
            np.testing.assert_array_equal(got, lut[st])

        # Dense V1_4 and E2M5 projections for T=1, T=5, T=11 (prefill fallback)
        tlo4 = rng.integers(0, 256, 64, dtype=np.uint8)
        tr4 = rng.integers(0, 65536, (1, rb * cb, 64), dtype=np.uint16)
        wg = rng.uniform(0.8, 1.5, rb + cb).astype(np.float16)
        u8 = unpack_v1_to_e2m5(mx.array(tr4), mx.array(build_v1_table_e2m5_bytes(tlo4)), (m, k), 4)[0]
        w_ref = decode_e2m5_np(np.asarray(u8)) * np.repeat(np.repeat(wg.astype(np.float32)[wave_map_np(rb, cb)], 16, 0), 16, 1)
        th = build_v1_table_half(tlo4)
        for t in (1, 5, 11):
            xh = mx.array(rng.normal(0, 0.4, (t, k)).astype(np.float16))
            ref = np.asarray(xh.astype(mx.float32)) @ w_ref.T
            g_e2 = np.asarray(dense_e2m5_project(xh, u8, mx.array(wg)))
            g_v1 = np.asarray(dense_v1_4_project(xh, mx.array(tr4[0]), th, mx.array(wg), m))
            self.assertLess(np.linalg.norm(g_e2 - ref) / np.linalg.norm(ref), 2e-3)
            self.assertLess(np.linalg.norm(g_v1 - ref) / np.linalg.norm(ref), 2e-3)

        # V4 unpack -> INT8 for ALL 8 TBITS rates
        lut_np = rng.normal(0, 1.0, (65536, 4)).astype(np.float16)
        vmax = float(np.max(np.abs(lut_np.astype(np.float32))))
        inv_step = 127.0 / vmax
        lut_mx = mx.array(lut_np)
        for tb in V4_TBITS:
            with self.subTest(tbits=tb):
                tr = rng.integers(0, 65536, (1, rb * cb, 4 * tb), dtype=np.uint16)
                got_i8 = np.asarray(unpack_v4_to_int8(mx.array(tr), lut_mx, inv_step, (m, k), tb)).view(np.int8)
                st = _np_unpack_states(tr.reshape(-1, 4 * tb), 64, tb)
                ref_f = lut_np[st].astype(np.float32).reshape(1, rb, cb, 16, 4, 4).transpose(0, 1, 3, 2, 4, 5).reshape(1, m, k)
                ref_i8 = np.clip(np.rint(ref_f * inv_step), -127, 127).astype(np.int8)
                # Ties-to-even rint agrees to within at most 1 LSB on exact half-integers.
                self.assertLessEqual(int(np.max(np.abs(got_i8.astype(np.int32) - ref_i8.astype(np.int32)))), 1)

    def test_routed_experts_mixed_fast_gate_up_and_fp4(self):
        rng = np.random.default_rng(404)
        m, k = 64, 128
        rb, cb = m // 16, k // 16
        # Build 4 experts: e0=v4_100 (tbits=4), e1=v1_200, e2=v1_300, e3=fp4 (with mult)
        v4_luts_np = rng.normal(0, 0.8, (8, 65536, 4)).astype(np.float16)
        v4_luts = mx.array(v4_luts_np)
        tlos = [rng.integers(0, 256, 64, dtype=np.uint8) for _ in V1_KBITS]
        v1_tabs = mx.stack([build_v1_table_half(t) for t in tlos], axis=0)
        t_e2 = [mx.array(build_v1_table_e2m5_bytes(t)) for t in tlos]

        tr_v4 = rng.integers(0, 65536, (1, rb * cb, 16), dtype=np.uint16)
        tr_v1_2 = rng.integers(0, 65536, (1, rb * cb, 32), dtype=np.uint16)
        tr_v1_3 = rng.integers(0, 65536, (1, rb * cb, 48), dtype=np.uint16)
        fp4_codes = rng.integers(0, 256, (m, k // 2), dtype=np.uint8)
        # Valid positive finite E4M3FN scales (avoid NaN 0x7F/0xFF)
        fp4_scales = rng.integers(16, 100, (m, k // 16), dtype=np.uint8)
        fp4_amax = np.array([1.7], dtype=np.float32)
        fp4_mult = np.array([0.85], dtype=np.float32)
        wgs = rng.uniform(0.85, 1.5, (4, rb + cb)).astype(np.float16)
        ws_orig = np.array([0.3, 0.5, 0.4, float(fp4_amax[0] * fp4_mult[0] / FP4_DEN)], dtype=np.float32)

        def pack_arena(blobs):
            offs, padded, cur = [], [], 0
            for b in blobs:
                rem = (-b.size) % 16
                if rem:
                    b = mx.pad(b, ((0, rem),))
                offs.append(cur // 16)
                padded.append(b)
                cur += b.size
            return mx.concatenate(padded, axis=0), mx.array(offs, dtype=mx.uint32)

        fp4_blob = mx.array(np.concatenate([fp4_codes.ravel(), fp4_scales.ravel()]))
        arena_c, off_c = pack_arena([
            mx.array(tr_v4).view(mx.uint8).reshape(-1),
            mx.array(tr_v1_2).view(mx.uint8).reshape(-1),
            mx.array(tr_v1_3).view(mx.uint8).reshape(-1),
            fp4_blob,
        ])
        rates_c = mx.array([RATE_ID["v4_100"], RATE_ID["v1_200"], RATE_ID["v1_300"], RATE_ID["fp4"]], dtype=mx.uint8)

        vmax = float(np.max(np.abs(v4_luts_np[2].astype(np.float32))))
        e0_i8 = unpack_v4_to_int8(mx.array(tr_v4), v4_luts[2], 127.0 / vmax, (m, k), 4).reshape(-1)
        e1_e2 = unpack_v1_to_e2m5(mx.array(tr_v1_2), t_e2[0], (m, k), 2).reshape(-1)
        e2_e2 = unpack_v1_to_e2m5(mx.array(tr_v1_3), t_e2[1], (m, k), 3).reshape(-1)
        arena_f, off_f = pack_arena([e0_i8, e1_e2, e2_e2, fp4_blob])
        rates_f = mx.array([RATE_INT8, RATE_E2M5, RATE_E2M5, RATE_ID["fp4"]], dtype=mx.uint8)
        ws_f = ws_orig.copy()
        ws_f[0] *= vmax / 127.0

        # Reference matrices (with wave_gamma and ws applied)
        gm = wave_map_np(rb, cb)
        st0 = _np_unpack_states(tr_v4.reshape(-1, 16), 64, 4)
        c0 = v4_luts_np[2][st0].astype(np.float32).reshape(rb, cb, 16, 4, 4).transpose(0, 2, 1, 3, 4).reshape(m, k)
        w_refs = [
            c0 * np.repeat(np.repeat(wgs[0].astype(np.float32)[gm], 16, 0), 16, 1) * ws_orig[0],
            decode_e2m5_np(np.asarray(e1_e2).reshape(m, k)) * np.repeat(np.repeat(wgs[1].astype(np.float32)[gm], 16, 0), 16, 1) * ws_orig[1],
            decode_e2m5_np(np.asarray(e2_e2).reshape(m, k)) * np.repeat(np.repeat(wgs[2].astype(np.float32)[gm], 16, 0), 16, 1) * ws_orig[2],
            np.asarray(_decode_fp4_mlx(mx.array(fp4_codes), mx.array(fp4_scales), mx.array(fp4_amax), mx.array(fp4_mult))),
        ]

        # Test sorted routes crossing an 8-route boundary + singletons + repeated FP4!
        ids_np = np.array([0, 0, 1, 2, 2, 2, 2, 2, 2, 3, 3], dtype=np.int32)
        src_np = rng.integers(0, 5, len(ids_np), dtype=np.int32)
        dst_np = rng.permutation(len(ids_np)).astype(np.int32)
        ids, src, dst = mx.array(ids_np), mx.array(src_np), mx.array(dst_np)
        xh = mx.array(rng.normal(0, 0.3, (5, k)).astype(np.float16))
        xf = np.asarray(xh.astype(mx.float32))
        ref_out = np.zeros((len(ids_np), m), dtype=np.float32)
        for i, (e, s, d) in enumerate(zip(ids_np, src_np, dst_np)):
            ref_out[d] = xf[s] @ w_refs[e].T

        yc = np.asarray(routed_expert_project(
            xh, arena_c, off_c, rates_c, mx.array(wgs), mx.array(ws_orig),
            v4_luts, v1_tabs, ids, src, dst, m=m, k=k, use_src=True, use_dst=True, apply_ws=True,
        ))
        yf = np.asarray(routed_expert_fast_project(
            xh, arena_f, off_f, rates_f, mx.array(wgs), mx.array(ws_f),
            ids, src, dst, m=m, k=k, n_tokens=5, use_src=True, use_dst=True, apply_ws=True,
        ))
        self.assertLess(np.linalg.norm(yc - ref_out) / np.linalg.norm(ref_out), 2e-3)
        self.assertLess(np.linalg.norm(yf - ref_out) / np.linalg.norm(ref_out), 0.015)

        # Also test single-launch fused gate+up on n_tokens=1 and n_tokens=5 (trellis experts 0..2).
        bank = SimpleNamespace(
            arena=arena_f, offsets16=off_f, rate_ids=rates_f, wave_gamma=mx.array(wgs), m=m, k=k,
        )
        for nt, ids_sub in ((1, np.array([0, 1, 2], np.int32)), (5, np.array([0, 0, 1, 2, 2, 2], np.int32))):
            ss = mx.array(np.arange(len(ids_sub), dtype=np.int32) % nt)
            ie = mx.array(ids_sub)
            gg, uu = routed_expert_fast_gate_up(xh[:nt], bank, bank, ie, ss, n_tokens=nt)
            ref_g = routed_expert_fast_project(
                xh[:nt], arena_f, off_f, rates_f, mx.array(wgs), mx.array(ws_f),
                ie, ss, ss, m=m, k=k, n_tokens=nt, use_src=True, use_dst=False, apply_ws=False,
            )
            np.testing.assert_allclose(np.asarray(gg), np.asarray(ref_g), rtol=2e-3, atol=2e-3)
            np.testing.assert_allclose(np.asarray(uu), np.asarray(ref_g), rtol=2e-3, atol=2e-3)

    def test_fused_moe_mid_and_combine_with_and_without_fp4(self):
        rng = np.random.default_rng(505)
        r = 8
        g_rot = rng.normal(0, 0.5, (r, 1152)).astype(np.float32)
        u_rot = rng.normal(0, 0.5, (r, 1152)).astype(np.float32)
        ids = np.arange(r, dtype=np.int32)
        sv_g = rng.integers(0, 256, (r, 144), dtype=np.uint8)
        sv_u = rng.integers(0, 256, (r, 144), dtype=np.uint8)
        su_d = rng.integers(0, 256, (r, 144), dtype=np.uint8)
        ws_g = rng.uniform(0.1, 0.5, r).astype(np.float32)
        ws_u = rng.uniform(0.1, 0.5, r).astype(np.float32)
        down_rate = np.array([12, 12, 11, 13, 12, 12, 11, 12], dtype=np.uint8)
        got = np.asarray(fused_moe_mid(
            mx.array(g_rot), mx.array(u_rot), mx.array(ids),
            mx.array(sv_g), mx.array(ws_g), mx.array(sv_u), mx.array(ws_u),
            mx.array(su_d), mx.array(down_rate), out_dtype=mx.float32,
        ))
        g = _np_rot_inv(g_rot, 384) * unpack_signs_np(sv_g, 1152) * ws_g[:, None]
        u = _np_rot_inv(u_rot, 384) * unpack_signs_np(sv_u, 1152) * ws_u[:, None]
        a = (4.0 * np.tanh(g / 4.0) / (1.0 + np.exp(-g))) * (25.0 * np.tanh(u / 25.0))
        ref_a = np.where(
            (down_rate == 11)[:, None],
            a,
            _np_rot_inv(a * unpack_signs_np(su_d, 1152), 384),
        )
        np.testing.assert_allclose(got, ref_a, rtol=1e-4, atol=2e-5)

        # Combine check (both has_fp4=False and has_fp4=True)
        y_rot = rng.normal(0, 0.4, (r, 2304)).astype(np.float32)
        w = rng.uniform(0.1, 1.5, (1, r)).astype(np.float32)
        sv_d = unpack_signs_np(rng.integers(0, 256, 288, dtype=np.uint8), 2304)
        for has_fp4 in (False, True):
            out = np.asarray(fused_moe_combine(
                mx.array(y_rot), mx.array(ids), mx.array(w), mx.array(sv_d),
                mx.array(down_rate), has_fp4=has_fp4, top_k=r, out_dtype=mx.float32,
            ))[0]
            if not has_fp4:
                ref_o = _np_rot_inv((y_rot * w[0, :, None]).sum(0), 768) * sv_d
            else:
                mask = down_rate == 11
                s_rot = (y_rot[~mask] * w[0, ~mask, None]).sum(0)
                s_fp4 = (y_rot[mask] * w[0, mask, None]).sum(0)
                ref_o = _np_rot_inv(s_rot, 768) * sv_d + s_fp4
            np.testing.assert_allclose(out, ref_o, rtol=1e-4, atol=5e-5)

    def test_qkvgr_fused_matches_separate_projections(self):
        rng = np.random.default_rng(606)
        tlo = rng.integers(0, 256, 64, dtype=np.uint8)
        th = build_v1_table_half(tlo)
        te = mx.array(build_v1_table_e2m5_bytes(tlo))
        tr_parts, e2_parts, wg_parts = [], [], []
        for m in QKVGR_SIZES:
            rb, cb = m // 16, 2304 // 16
            tr = mx.array(rng.integers(0, 65536, (1, rb * cb, 64), dtype=np.uint16))
            tr_parts.append(tr[0])
            e2_parts.append(unpack_v1_to_e2m5(tr, te, (m, 2304), 4)[0])
            wg_parts.append(mx.array(rng.uniform(0.85, 1.15, rb + cb).astype(np.float16)))
        tr_all = mx.concatenate(tr_parts, axis=0)
        e2_all = mx.concatenate(e2_parts, axis=0)
        wg_all = mx.concatenate(wg_parts, axis=0)
        in_sc = mx.array(rng.normal(0, 1.0, (5, 2304)).astype(np.float32))
        out_sc = mx.array(rng.normal(0, 0.1, (sum(QKVGR_SIZES),)).astype(np.float32))
        for t in (1, 3):
            xq = mx.array(rng.normal(0, 0.3, (t, 2304)).astype(np.float32)).astype(mx.bfloat16)
            xk = mx.array(rng.normal(0, 0.3, (t, 2304)).astype(np.float32)).astype(mx.bfloat16)
            xv = mx.array(rng.normal(0, 0.3, (t, 2304)).astype(np.float32)).astype(mx.bfloat16)
            yf_e2 = np.asarray(qkvgr_fused_forward(xq, xk, xv, in_sc, out_sc, wg_all, e2_all, is_e2m5=True).astype(mx.float32))
            yf_v1 = np.asarray(qkvgr_fused_forward(xq, xk, xv, in_sc, out_sc, wg_all, tr_all, is_e2m5=False, t_tab_h=th).astype(mx.float32))
            self.assertTrue(np.all(np.isfinite(yf_e2)) and np.all(np.isfinite(yf_v1)))
            rel = np.linalg.norm(yf_e2 - yf_v1) / np.linalg.norm(yf_e2)
            self.assertLess(rel, 5e-3)
            # Check slice 2 (k_proj uses xk) and slice 4 (r_proj uses xq) against standalone dense_e2m5_project.
            for pid, xin in ((2, xk), (4, xq)):
                r0, r1 = QKVGR_OFFSETS[pid], QKVGR_OFFSETS[pid + 1]
                xh = fwht_block(xin, 768, pre_scale=in_sc[pid], out_dtype=mx.float16)
                yr = dense_e2m5_project(xh, e2_parts[pid], wg_parts[pid])
                ys = np.asarray(fwht_block(yr, QKVGR_SIZES[pid], post_scale=out_sc[r0:r1], out_dtype=mx.bfloat16).astype(mx.float32))
                self.assertLess(np.linalg.norm(yf_e2[:, r0:r1] - ys) / np.linalg.norm(ys), 5e-3)


if __name__ == "__main__":
    unittest.main()
