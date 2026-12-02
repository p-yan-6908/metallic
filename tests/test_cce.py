from importlib.util import find_spec
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from metallic.cce import extract_lm_head, linear_cross_entropy, reference
from metallic.loss import cross_entropy


class CCETests(unittest.TestCase):
    def test_dtypes_shapes_softcap_masks_and_gradients(self):
        mx.random.seed(123)
        for dtype, tol_l, tol_g in (
            (mx.bfloat16, 1e-3, 1e-2),
            (mx.float16, 1e-3, 2e-3),
            (mx.float32, 1e-4, 1e-4),
        ):
            for softcap in (0.0, 30.0):
                for shape in ((2, 37, 131), (65, 64), (1, 13)):
                    with self.subTest(dtype=dtype, softcap=softcap, shape=shape):
                        *lead, dim = shape
                        vocab = 521
                        h = mx.random.normal(shape, dtype=dtype) * 0.2
                        w = mx.random.normal((vocab, dim), dtype=dtype) * 0.2
                        y = mx.random.randint(-30, vocab + 20, tuple(lead)).astype(mx.int32)
                        mx.eval(h, w, y)
                        l0, (dh0, dw0) = mx.value_and_grad(
                            lambda a, b: reference(a, b, y, softcap).sum(), argnums=(0, 1),
                        )(h, w)
                        l1, (dh1, dw1) = mx.value_and_grad(
                            lambda a, b: linear_cross_entropy(a, b, y, softcap).sum(), argnums=(0, 1),
                        )(h, w)
                        mx.eval(l0, dh0, dw0, l1, dh1, dw1)
                        self.assertLessEqual(abs(l0.item() - l1.item()), tol_l)
                        for g0, g1 in ((dh0, dh1), (dw0, dw1)):
                            diff = mx.sqrt(mx.sum((g0.astype(mx.float32) - g1.astype(mx.float32)) ** 2)).item()
                            norm = max(mx.sqrt(mx.sum(g0.astype(mx.float32) ** 2)).item(), 1e-8)
                            self.assertLessEqual(diff / norm, tol_g)

    def test_all_masked_frozen_weight_empty_and_cpu(self):
        mx.random.seed(7)
        h = mx.random.normal((70, 64), dtype=mx.bfloat16)
        w = mx.random.normal((300, 64), dtype=mx.bfloat16)
        masked = mx.full((70,), -100, dtype=mx.int32)
        loss, (dh, dw) = mx.value_and_grad(
            lambda a, b: linear_cross_entropy(a, b, masked).sum(), argnums=(0, 1),
        )(h, w)
        mx.eval(loss, dh, dw)
        self.assertEqual(loss.item(), 0.0)
        self.assertTrue((dh == 0).all().item())
        self.assertTrue((dw == 0).all().item())

        # Frozen-weight (LoRA-style argnums=0) gradient matches reference
        y = mx.random.randint(0, 300, (70,)).astype(mx.int32)
        dh_ref = mx.grad(lambda a: reference(a, w, y).mean())(h)
        dh_cce = mx.grad(lambda a: linear_cross_entropy(a, w, y).mean())(h)
        mx.eval(dh_ref, dh_cce)
        rel = (mx.sqrt(mx.sum((dh_ref.astype(mx.float32) - dh_cce.astype(mx.float32)) ** 2))
               / mx.sqrt(mx.sum(dh_ref.astype(mx.float32) ** 2))).item()
        self.assertLess(rel, 1e-2)

        # Empty and CPU fallback
        empty_h = mx.zeros((0, 64), dtype=mx.bfloat16)
        empty_y = mx.zeros((0,), dtype=mx.int32)
        self.assertEqual(linear_cross_entropy(empty_h, w, empty_y).shape, (0,))
        with mx.stream(mx.cpu):
            out = linear_cross_entropy(h[:4], w, mx.array([1, -100, 3, 500], mx.int32))
            mx.eval(out)
            self.assertEqual(out.shape, (4,))
            self.assertEqual(out[1].item(), 0.0)
            self.assertEqual(out[3].item(), 0.0)

    def test_invalid_inputs(self):
        h = mx.zeros((4, 8), dtype=mx.bfloat16)
        w = mx.zeros((16, 8), dtype=mx.bfloat16)
        y = mx.zeros((4,), dtype=mx.int32)
        with self.assertRaises(ValueError):
            linear_cross_entropy(h, mx.zeros((16, 4), dtype=mx.bfloat16), y)
        with self.assertRaises(ValueError):
            linear_cross_entropy(h, w, mx.zeros((3,), dtype=mx.int32))
        with self.assertRaises(TypeError):
            linear_cross_entropy(h, w.astype(mx.float32), y)
        with self.assertRaises(TypeError):
            linear_cross_entropy(h, w, y.astype(mx.int64))
        with self.assertRaises(ValueError):
            linear_cross_entropy(h, w, y, softcap=-1.0)
        with self.assertRaises(ValueError):
            linear_cross_entropy(h, w, y, softcap=float("nan"))

    @unittest.skipUnless(find_spec("mlx_lm") is not None, "requires the MLX-LM extra")
    def test_extract_lm_head_and_model_parity(self):
        from mlx_lm.models import gemma2, llama, qwen2

        mx.random.seed(19)
        m_llama = llama.Model(llama.ModelArgs(
            model_type="llama", hidden_size=64, num_hidden_layers=1, intermediate_size=128,
            num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=100,
            tie_word_embeddings=True,
        ))
        m_qwen = qwen2.Model(qwen2.ModelArgs(
            model_type="qwen2", hidden_size=64, num_hidden_layers=1, intermediate_size=128,
            num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=100,
            tie_word_embeddings=False,
        ))
        m_gemma2 = gemma2.Model(gemma2.ModelArgs(
            model_type="gemma2", hidden_size=64, num_hidden_layers=1, intermediate_size=128,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-5,
            vocab_size=100, final_logit_softcapping=30.0,
        ))
        m_q4 = qwen2.Model(qwen2.ModelArgs(
            model_type="qwen2", hidden_size=64, num_hidden_layers=1, intermediate_size=128,
            num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=100,
            tie_word_embeddings=False,
        ))
        nn.quantize(m_q4, group_size=32, bits=4)
        self.assertIsNone(extract_lm_head(m_q4))
        self.assertIsNone(extract_lm_head(nn.Linear(8, 8)))

        toks = mx.array([[1, 2, 3, 4, 5]], mx.int32)
        targs = toks[:, 1:]
        for name, mod in (("llama", m_llama), ("qwen2", m_qwen), ("gemma2", m_gemma2)):
            with self.subTest(model=name):
                mod.set_dtype(mx.float32)
                self.assertIsNotNone(extract_lm_head(mod))

                def loss_stock(m):
                    return cross_entropy(m(toks[:, :-1]), targs, backend="native").mean()

                def loss_cce(m):
                    bb, gw, sc = extract_lm_head(m)
                    return linear_cross_entropy(bb(toks[:, :-1]), gw(), targs, softcap=sc).mean()

                l0, g0 = nn.value_and_grad(mod, loss_stock)(mod)
                l1, g1 = nn.value_and_grad(mod, loss_cce)(mod)
                mx.eval(l0, g0, l1, g1)
                f0, f1 = dict(tree_flatten(g0)), dict(tree_flatten(g1))
                self.assertEqual(f0.keys(), f1.keys())
                self.assertLess(abs(l0.item() - l1.item()), 1e-5)
                for k in f0:
                    self.assertLess(mx.max(mx.abs(f0[k] - f1[k])).item(), 1e-4, k)


if __name__ == "__main__":
    unittest.main()
