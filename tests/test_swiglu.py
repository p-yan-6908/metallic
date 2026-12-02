from importlib.util import find_spec
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from metallic.swiglu import reference, swiglu, use_fused_swiglu


class SwiGLUTests(unittest.TestCase):
    def test_dtypes_shapes_extremes_and_vjp(self):
        mx.random.seed(77)
        for dtype, rtol, atol in ((mx.bfloat16, 1.5e-2, 1e-3), (mx.float16, 2e-3, 1e-4), (mx.float32, 1e-5, 1e-5)):
            for shape in ((17,), (3, 19), (2, 11, 33)):
                with self.subTest(dtype=dtype, shape=shape):
                    a = mx.random.normal(shape, dtype=dtype) * 2.0
                    b = mx.random.normal(shape, dtype=dtype) * 2.0
                    dy = mx.random.normal(shape, dtype=dtype) * 0.5
                    mx.eval(a, b, dy)
                    (y0,), (da0, db0) = mx.vjp(
                        reference, [a.astype(mx.float32), b.astype(mx.float32)], [dy.astype(mx.float32)],
                    )
                    (y1,), (da1, db1) = mx.vjp(swiglu, [a, b], [dy])
                    mx.eval(y0, da0, db0, y1, da1, db1)
                    for ref_t, got_t in ((y0, y1), (da0, da1), (db0, db1)):
                        self.assertEqual(got_t.shape, ref_t.shape)
                        self.assertEqual(got_t.dtype, dtype)
                        self.assertTrue(mx.allclose(got_t.astype(mx.float32), ref_t, rtol=rtol, atol=atol).item())

        # Extreme negative values stay finite (no NaN from (-inf) * 0)
        ext_a = mx.array([-1000.0, -88.0, 0.0, 50.0, 100.0], dtype=mx.float32)
        ext_b = mx.ones_like(ext_a)
        ext_g = mx.ones_like(ext_a)
        (y,), (da, db) = mx.vjp(swiglu, [ext_a, ext_b], [ext_g])
        mx.eval(y, da, db)
        self.assertTrue(mx.all(mx.isfinite(y)).item())
        self.assertTrue(mx.all(mx.isfinite(da)).item())
        self.assertTrue(mx.all(mx.isfinite(db)).item())

        # Empty and CPU fallback
        empty = mx.zeros((0, 8), dtype=mx.bfloat16)
        self.assertEqual(swiglu(empty, empty).shape, (0, 8))
        with mx.stream(mx.cpu):
            x = mx.array([1.0, -2.0, 3.0], dtype=mx.float32)
            out_cpu = swiglu(x, x)
            ref_cpu = reference(x, x)
            mx.eval(out_cpu, ref_cpu)
            self.assertTrue(mx.allclose(out_cpu, ref_cpu, atol=1e-6).item())

    @unittest.skipUnless(find_spec("mlx_lm") is not None and mx.metal.is_available(), "requires MLX-LM and Metal")
    def test_use_fused_swiglu_context_manager_and_gradients(self):
        import sys
        from metallic.swiglu import _mlx_lm_stock_swiglu
        from mlx_lm.models import llama

        stock_swiglu = _mlx_lm_stock_swiglu()

        mx.random.seed(5)
        model = llama.Model(llama.ModelArgs(
            model_type="llama", hidden_size=64, intermediate_size=128,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            vocab_size=64, rms_norm_eps=1e-5,
        ))
        model.set_dtype(mx.float32)
        toks = mx.array([[1, 2, 3, 4, 5]], mx.int32)
        llama_layers = sys.modules[type(model.layers[0].mlp).__module__]

        self.assertIs(llama_layers.swiglu, stock_swiglu)
        l0, g0 = nn.value_and_grad(model, lambda m: m(toks).sum())(model)
        with use_fused_swiglu(model, enabled=True) as patched_count:
            self.assertEqual(patched_count, 1)
            self.assertIs(llama_layers.swiglu, swiglu)
            with use_fused_swiglu(model, enabled=True):
                self.assertIs(llama_layers.swiglu, swiglu)
            self.assertIs(llama_layers.swiglu, swiglu)
            l1, g1 = nn.value_and_grad(model, lambda m: m(toks).sum())(model)
        self.assertIs(llama_layers.swiglu, stock_swiglu)

        with self.assertRaises(RuntimeError):
            with use_fused_swiglu(model, enabled=True):
                self.assertIs(llama_layers.swiglu, swiglu)
                raise RuntimeError("boom")
        self.assertIs(llama_layers.swiglu, stock_swiglu)

        mx.eval(l0, g0, l1, g1)
        self.assertLess(abs(l0.item() - l1.item()), 1e-4)
        f0, f1 = dict(tree_flatten(g0)), dict(tree_flatten(g1))
        for k in f0:
            self.assertLess(mx.max(mx.abs(f0[k] - f1[k])).item(), 1e-4, k)


if __name__ == "__main__":
    unittest.main()
