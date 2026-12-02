from importlib.util import find_spec
import unittest

import mlx.core as mx

from metallic.qsdpa import (
    _reference_qsdpa,
    quantized_scaled_dot_product_attention,
    supports_fused_qsdpa,
    use_fused_qsdpa,
)


class QSDPATests(unittest.TestCase):
    @unittest.skipUnless(mx.metal.is_available(), "Metal GPU required")
    def test_decode_and_prefill_parity_matrix(self):
        mx.random.seed(123)
        cases = [
            # (B, Hq, Hkv, L, S, cap_S, D, bits, gs, dtype, mask, transpose_q)
            (1, 32, 8, 1, 100, 256, 128, 4, 64, mx.bfloat16, None, False),
            (1, 32, 8, 1, 513, 768, 128, 4, 64, mx.bfloat16, "causal", False),
            (1, 32, 8, 1, 333, 512, 128, 8, 64, mx.bfloat16, None, False),
            (1, 32, 8, 1, 333, 512, 128, 2, 64, mx.bfloat16, None, False),
            (1, 28, 4, 1, 257, 512, 128, 4, 64, mx.float16, None, False),    # G=7
            (1, 24, 2, 1, 257, 512, 128, 4, 128, mx.bfloat16, None, False),  # G=12 (>8)
            (2, 16, 4, 1, 193, 256, 64, 4, 32, mx.bfloat16, None, False),    # B=2, D=64, gs=32
            (1, 8, 8, 1, 129, 256, 64, 8, 32, mx.float16, None, False),      # G=1, D=64
            (1, 8, 4, 1, 129, 256, 256, 4, 64, mx.bfloat16, None, False),    # D=256
            (1, 8, 4, 1, 7, 256, 128, 4, 64, mx.bfloat16, None, False),      # tiny S=7
            # Prefill (L >= 2) with transposed Q and sliced non-contiguous KV
            (1, 16, 4, 65, 65, 256, 128, 4, 64, mx.bfloat16, "causal", True),
            (1, 16, 4, 37, 293, 512, 128, 4, 64, mx.bfloat16, "causal", True),
            (1, 16, 4, 37, 293, 512, 128, 8, 32, mx.float16, "causal", True),
            (1, 16, 4, 37, 293, 512, 128, 2, 64, mx.bfloat16, None, True),
            (2, 8, 2, 40, 100, 256, 64, 4, 64, mx.bfloat16, "causal", True),
            (1, 8, 4, 25, 130, 256, 256, 4, 128, mx.bfloat16, "causal", True),
            (1, 8, 4, 5, 5, 256, 128, 4, 64, mx.bfloat16, "causal", True),
            # Packed (G, L) rows: ragged tile, batch strides, and G > 8.
            (2, 10, 2, 3, 1025, 1280, 128, 4, 64, mx.float16, "causal", True),
            (1, 8, 8, 7, 1031, 1280, 64, 2, 32, mx.bfloat16, None, True),
            (1, 24, 2, 16, 1024, 1280, 128, 8, 128, mx.bfloat16, "causal", True),
            # Wide heads stay on cooperative prefill at both dispatch boundaries.
            (1, 4, 2, 8, 1024, 1280, 256, 4, 128, mx.float16, "causal", True),
            (1, 4, 2, 128, 131, 256, 256, 8, 64, mx.bfloat16, "causal", True),
            # Sliced-Q: odd query and KV tail tiles, right-aligned and no mask.
            (2, 6, 2, 129, 133, 256, 64, 8, 32, mx.float16, "causal", True),
            (1, 8, 2, 129, 129, 256, 128, 4, 128, mx.bfloat16, "causal", True),
            (1, 8, 2, 135, 291, 512, 128, 2, 64, mx.float16, None, True),
            (1, 8, 2, 128, 33, 256, 64, 4, 64, mx.bfloat16, None, True),
        ]
        for cfg in cases:
            b, hq, hkv, l, s, cap_s, d, bits, gs, dtype, mask, tr_q = cfg
            with self.subTest(cfg=cfg):
                scale = d ** -0.5
                q = (
                    mx.random.normal((b, l, hq, d), dtype=dtype).transpose(0, 2, 1, 3)
                    if tr_q
                    else mx.random.normal((b, hq, l, d), dtype=dtype)
                )
                k_cap = mx.random.normal((b, hkv, cap_s, d), dtype=dtype)
                v_cap = mx.random.normal((b, hkv, cap_s, d), dtype=dtype)
                kq = tuple(x[..., :s, :] for x in mx.quantize(k_cap, group_size=gs, bits=bits))
                vq = tuple(x[..., :s, :] for x in mx.quantize(v_cap, group_size=gs, bits=bits))
                mx.eval(q, kq, vq)

                self.assertTrue(supports_fused_qsdpa(q, kq, vq, mask, gs, bits))
                out = quantized_scaled_dot_product_attention(q, kq, vq, scale=scale, mask=mask, group_size=gs, bits=bits)
                ref = _reference_qsdpa(q, kq, vq, scale=scale, mask=mask, group_size=gs, bits=bits)
                mx.eval(out, ref)
                self.assertEqual(out.shape, q.shape)
                self.assertEqual(out.dtype, q.dtype)
                max_err = mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()
                tol = 0.03 if dtype == mx.bfloat16 else 0.008
                self.assertLessEqual(max_err, tol)

    @unittest.skipUnless(mx.metal.is_available(), "Metal GPU required")
    def test_packed_chunk_cannot_attend_to_future_suffix(self):
        # The last three keys dominate. Random long-context inputs can hide an
        # off-by-one causal error because each missed key usually has tiny mass.
        dtype = mx.float16
        q = mx.tile(mx.array([1, -1], dtype), (1, 3, 6, 64))[..., ::2].transpose(0, 2, 1, 3)
        prefix = mx.zeros((1, 2, 1022, 64), dtype)
        tail = mx.ones((1, 2, 3, 64), dtype)
        k = mx.quantize(mx.concatenate([prefix, tail], axis=2), bits=4)
        v = mx.quantize(mx.concatenate([prefix, tail * mx.array([1, 3, 7], dtype)[None, None, :, None]], axis=2), bits=4)
        for mask in (None, "causal"):
            opts = dict(scale=0.25, mask=mask, group_size=64, bits=4)
            ref = _reference_qsdpa(q, k, v, **opts)
            for splits in (1, None, 35):  # direct, automatic, last-key-only and empty partitions
                with self.subTest(mask=mask, splits=splits):
                    out = quantized_scaled_dot_product_attention(q, k, v, **opts, num_splits=splits)
                    self.assertTrue(mx.allclose(out, ref, atol=0.006, rtol=0.002).item())
            expected_first = 1.0 if mask else 11.0 / 3.0
            self.assertAlmostEqual(ref[0, 0, 0, 0].item(), expected_first, delta=0.01)

    def test_unsupported_shapes_and_masks_fall_back_cleanly(self):
        mx.random.seed(9)
        # Unsupported head dim D=32 -> fallback matches reference exactly
        q32 = mx.random.normal((1, 4, 4, 32), dtype=mx.bfloat16)
        k32 = mx.quantize(mx.random.normal((1, 2, 16, 32), dtype=mx.bfloat16), group_size=32, bits=4)
        v32 = mx.quantize(mx.random.normal((1, 2, 16, 32), dtype=mx.bfloat16), group_size=32, bits=4)
        self.assertFalse(supports_fused_qsdpa(q32, k32, v32, "causal", 32, 4))
        out = quantized_scaled_dot_product_attention(q32, k32, v32, scale=32**-0.5, mask="causal", group_size=32, bits=4)
        ref = _reference_qsdpa(q32, k32, v32, scale=32**-0.5, mask="causal", group_size=32, bits=4)
        mx.eval(out, ref)
        self.assertTrue(mx.allclose(out, ref, atol=1e-5).item())

        # Custom 4D bool mask & float32 dtype -> fallback
        q64 = mx.random.normal((1, 4, 4, 64), dtype=mx.bfloat16)
        k64 = mx.quantize(mx.random.normal((1, 2, 8, 64), dtype=mx.bfloat16), group_size=64, bits=4)
        v64 = mx.quantize(mx.random.normal((1, 2, 8, 64), dtype=mx.bfloat16), group_size=64, bits=4)
        custom_mask = mx.ones((1, 1, 4, 8), dtype=mx.bool_)
        self.assertFalse(supports_fused_qsdpa(q64, k64, v64, custom_mask, 64, 4))
        self.assertFalse(supports_fused_qsdpa(q64.astype(mx.float32), k64, v64, None, 64, 4))
        self.assertFalse(supports_fused_qsdpa(q64, k64, v64, None, 64, 3))
        out_m = quantized_scaled_dot_product_attention(q64, k64, v64, scale=64**-0.5, mask=custom_mask, group_size=64, bits=4)
        ref_m = _reference_qsdpa(q64, k64, v64, scale=64**-0.5, mask=custom_mask, group_size=64, bits=4)
        mx.eval(out_m, ref_m)
        self.assertTrue(mx.allclose(out_m, ref_m, atol=1e-5).item())

        # A right-aligned causal mask with S < L has fully masked leading rows.
        short_k = tuple(x[:, :, :2] for x in k64)
        short_v = tuple(x[:, :, :2] for x in v64)
        self.assertFalse(supports_fused_qsdpa(q64, short_k, short_v, "causal", 64, 4))
        opts = dict(scale=0.125, mask="causal", group_size=64, bits=4)
        out = quantized_scaled_dot_product_attention(q64, short_k, short_v, **opts)
        self.assertTrue(mx.array_equal(out, _reference_qsdpa(q64, short_k, short_v, **opts)).item())

    @unittest.skipUnless(find_spec("mlx_lm") is not None and mx.metal.is_available(), "requires MLX-LM and Metal")
    def test_context_manager_nesting_and_restore_on_error(self):
        from metallic.qsdpa import _mlx_lm_attention_module
        from mlx_lm.models.cache import QuantizedKVCache
        from mlx_lm.models.llama import Model, ModelArgs

        attn_mod = _mlx_lm_attention_module()

        orig = attn_mod.quantized_scaled_dot_product_attention
        with use_fused_qsdpa(enabled=False) as active:
            self.assertFalse(active)
            self.assertIs(attn_mod.quantized_scaled_dot_product_attention, orig)

        with use_fused_qsdpa(enabled=True) as active:
            self.assertTrue(active)
            patched = attn_mod.quantized_scaled_dot_product_attention
            self.assertIsNot(patched, orig)
            with use_fused_qsdpa(enabled=True):
                self.assertIs(attn_mod.quantized_scaled_dot_product_attention, patched)
            self.assertIs(attn_mod.quantized_scaled_dot_product_attention, patched)
        self.assertIs(attn_mod.quantized_scaled_dot_product_attention, orig)

        with self.assertRaises(RuntimeError):
            with use_fused_qsdpa(enabled=True):
                self.assertIsNot(attn_mod.quantized_scaled_dot_product_attention, orig)
                raise RuntimeError("boom")
        self.assertIs(attn_mod.quantized_scaled_dot_product_attention, orig)

        # End-to-end model prefill + decode parity with QuantizedKVCache
        mx.random.seed(11)
        model = Model(ModelArgs(
            model_type="llama", hidden_size=128, intermediate_size=256,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
            vocab_size=128, rms_norm_eps=1e-5,
        ))
        model.set_dtype(mx.bfloat16)
        model.eval()
        mx.eval(model.parameters())
        prompt = (mx.arange(1023, dtype=mx.int32) % 128)[None]
        suffix = mx.array([[6, 7, 8]], mx.int32)
        nxt = mx.array([[9]], mx.int32)

        def run_once(fused):
            cache = [QuantizedKVCache(group_size=64, bits=4) for _ in model.layers]
            with use_fused_qsdpa(enabled=fused):
                l_pre = model(prompt, cache=cache)
                l_short = model(suffix, cache=cache)
                l_dec = model(nxt, cache=cache)
            mx.eval(l_pre, l_short, l_dec)
            return l_pre, l_short, l_dec

        p0, s0, d0 = run_once(False)
        p1, s1, d1 = run_once(True)
        self.assertTrue(mx.allclose(s0.astype(mx.float32), s1.astype(mx.float32), rtol=1e-2, atol=0.1).item())
        self.assertTrue(mx.allclose(p0.astype(mx.float32), p1.astype(mx.float32), rtol=1e-2, atol=0.1).item())
        self.assertTrue(mx.allclose(d0.astype(mx.float32), d1.astype(mx.float32), rtol=1e-2, atol=0.1).item())
        self.assertEqual(mx.argmax(d0[0, -1]).item(), mx.argmax(d1[0, -1]).item())


if __name__ == "__main__":
    unittest.main()
