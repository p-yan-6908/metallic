from importlib.util import find_spec
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from metallic.cce import (
    extract_cce_head,
    extract_lm_head,
    linear_cross_entropy,
    quantized_linear_cross_entropy,
    quantized_reference,
    reference,
)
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
        with self.assertRaises(ValueError):
            linear_cross_entropy(h, w, y, filter_eps=-1e-4)

    def test_quantized_cce_dtypes_bits_group_sizes_and_filter_eps(self):
        mx.random.seed(42)
        for dtype, tol_l, tol_g in (
            (mx.bfloat16, 2e-3, 1.5e-2),
            (mx.float16, 2e-3, 3e-3),
            (mx.float32, 2e-4, 2e-4),
        ):
            for bits, gs in ((4, 64), (4, 32), (8, 64), (2, 128)):
                for softcap in (0.0, 30.0):
                    with self.subTest(dtype=dtype, bits=bits, gs=gs, softcap=softcap):
                        dim = max(128, gs * 2)
                        vocab = 277
                        h = mx.random.normal((2, 33, dim), dtype=dtype) * 0.2
                        wf = mx.random.normal((vocab, dim), dtype=dtype) * 0.2
                        qw, qs, qb = mx.quantize(wf, group_size=gs, bits=bits)
                        y = mx.random.randint(-15, vocab + 15, (2, 33)).astype(mx.int32)
                        mx.eval(h, qw, qs, qb, y)

                        l0, dh0 = mx.value_and_grad(
                            lambda x: quantized_reference(
                                x, qw, qs, qb, y, group_size=gs, bits=bits, softcap=softcap,
                            ).sum()
                        )(h)
                        l1, dh1 = mx.value_and_grad(
                            lambda x: quantized_linear_cross_entropy(
                                x, qw, qs, qb, y, group_size=gs, bits=bits, softcap=softcap,
                            ).sum()
                        )(h)
                        mx.eval(l0, dh0, l1, dh1)
                        self.assertLessEqual(abs(l0.item() - l1.item()), tol_l)
                        diff = mx.sqrt(mx.sum((dh0.astype(mx.float32) - dh1.astype(mx.float32)) ** 2)).item()
                        norm = max(mx.sqrt(mx.sum(dh0.astype(mx.float32) ** 2)).item(), 1e-8)
                        self.assertLessEqual(diff / norm, tol_g)

        # Opt-in filter_eps on dense and quantized CCE produces finite, accurate gradients
        h = mx.random.normal((64, 64), dtype=mx.bfloat16) * 0.2
        w = mx.random.normal((300, 64), dtype=mx.bfloat16) * 0.2
        y = mx.random.randint(0, 300, (64,), dtype=mx.int32)
        qw, qs, qb = mx.quantize(w, group_size=64, bits=4)
        mx.eval(h, w, qw, qs, qb, y)
        _, (dh_e, dw_e) = mx.value_and_grad(lambda a, b: linear_cross_entropy(a, b, y, filter_eps=0.0).mean(), argnums=(0, 1))(h, w)
        _, (dh_f, dw_f) = mx.value_and_grad(lambda a, b: linear_cross_entropy(a, b, y, filter_eps=1e-4).mean(), argnums=(0, 1))(h, w)
        _, qdh_e = mx.value_and_grad(lambda a: quantized_linear_cross_entropy(a, qw, qs, qb, y, filter_eps=0.0).mean())(h)
        _, qdh_f = mx.value_and_grad(lambda a: quantized_linear_cross_entropy(a, qw, qs, qb, y, filter_eps=1e-4).mean())(h)
        mx.eval(dh_e, dw_e, dh_f, dw_f, qdh_e, qdh_f)
        for a, b in ((dh_e, dh_f), (dw_e, dw_f), (qdh_e, qdh_f)):
            self.assertTrue(mx.all(mx.isfinite(b)).item())
            rel = (mx.sqrt(mx.sum((a.astype(mx.float32) - b.astype(mx.float32)) ** 2))
                   / max(mx.sqrt(mx.sum(a.astype(mx.float32) ** 2)).item(), 1e-8)).item()
            self.assertLess(rel, 0.05)

        # All-masked, empty, CPU fallback, and invalid quantized arguments
        masked = mx.full((64,), -100, dtype=mx.int32)
        lm, ghm = mx.value_and_grad(lambda a: quantized_linear_cross_entropy(a, qw, qs, qb, masked).sum())(h)
        mx.eval(lm, ghm)
        self.assertEqual(lm.item(), 0.0)
        self.assertTrue((ghm == 0).all().item())
        self.assertEqual(
            quantized_linear_cross_entropy(mx.zeros((0, 64), mx.bfloat16), qw, qs, qb, mx.zeros((0,), mx.int32)).shape,
            (0,),
        )
        with mx.stream(mx.cpu):
            out_cpu = quantized_linear_cross_entropy(h[:2], qw, qs, qb, mx.array([1, -100], mx.int32))
            mx.eval(out_cpu)
            self.assertEqual(out_cpu[1].item(), 0.0)
        with self.assertRaises(ValueError):
            quantized_linear_cross_entropy(h, qw, qs, qb, y, bits=3)
        with self.assertRaises(ValueError):
            quantized_linear_cross_entropy(h, qw, qs, qb, y, group_size=16)
        with self.assertRaises(TypeError):
            quantized_linear_cross_entropy(h, qw.astype(mx.int32), qs, qb, y)

    def test_fp16_scaling_stress_partial_masks_and_q_non64_dims(self):
        mx.random.seed(99)
        # 1. FP16 tiny-probability & high-logit stress (would underflow unscaled half DP)
        for vocab, scale, label in ((8192, 0.2, "large_vocab_tiny_p"), (1024, 1.5, "high_logit_range")):
            with self.subTest(case=label):
                h = mx.random.normal((128, 128), dtype=mx.float16) * scale
                w = mx.random.normal((vocab, 128), dtype=mx.float16) * scale
                y = mx.random.randint(0, vocab, (128,), dtype=mx.int32)
                mx.eval(h, w, y)
                l0, (dh0, dw0) = mx.value_and_grad(
                    lambda a, b: reference(a, b, y).mean(), argnums=(0, 1),
                )(h, w)
                l1, (dh1, dw1) = mx.value_and_grad(
                    lambda a, b: linear_cross_entropy(a, b, y).mean(), argnums=(0, 1),
                )(h, w)
                mx.eval(l0, dh0, dw0, l1, dh1, dw1)
                self.assertLessEqual(abs(l0.item() - l1.item()), 1e-3)
                for g0, g1 in ((dh0, dh1), (dw0, dw1)):
                    self.assertTrue(mx.all(mx.isfinite(g1)).item())
                    diff = mx.sqrt(mx.sum((g0.astype(mx.float32) - g1.astype(mx.float32)) ** 2)).item()
                    norm = max(mx.sqrt(mx.sum(g0.astype(mx.float32) ** 2)).item(), 1e-8)
                    self.assertLessEqual(diff / norm, 2e-3)

        # 2. Mixed masked tiles + zero cotangent + filter_eps skipping all tiles (lazy first_write exit zeroing)
        for dtype in (mx.bfloat16, mx.float16):
            with self.subTest(dtype=dtype, case="mixed_masks_and_lazy_zero"):
                h = mx.random.normal((192, 128), dtype=dtype) * 0.2
                w = mx.random.normal((256, 128), dtype=dtype) * 0.2
                # Tile 0 all masked, tile 1 valid, tile 2 all masked
                y = mx.concatenate([
                    mx.full((64,), -100, dtype=mx.int32),
                    mx.random.randint(0, 256, (64,), dtype=mx.int32),
                    mx.full((64,), 999, dtype=mx.int32),
                ])
                mx.eval(h, w, y)
                l0, (dh0, dw0) = mx.value_and_grad(
                    lambda a, b: reference(a, b, y).sum(), argnums=(0, 1),
                )(h, w)
                l1, (dh1, dw1) = mx.value_and_grad(
                    lambda a, b: linear_cross_entropy(a, b, y).sum(), argnums=(0, 1),
                )(h, w)
                mx.eval(l0, dh0, dw0, l1, dh1, dw1)
                self.assertLessEqual(abs(l0.item() - l1.item()), 1e-3)
                tol = 1e-2 if dtype == mx.bfloat16 else 2e-3
                for g0, g1 in ((dh0, dh1), (dw0, dw1)):
                    diff = mx.sqrt(mx.sum((g0.astype(mx.float32) - g1.astype(mx.float32)) ** 2)).item()
                    norm = max(mx.sqrt(mx.sum(g0.astype(mx.float32) ** 2)).item(), 1e-8)
                    self.assertLessEqual(diff / norm, tol)
                self.assertTrue((dh1[:64] == 0).all().item())
                self.assertTrue((dh1[128:] == 0).all().item())

                # Zero loss scale -> zero cotangent (tests rmax=0 / cmax=0)
                _, (dhz, dwz) = mx.value_and_grad(
                    lambda a, b: linear_cross_entropy(a, b, y).sum() * 0.0, argnums=(0, 1),
                )(h, w)
                mx.eval(dhz, dwz)
                self.assertTrue((dhz == 0).all().item())
                self.assertTrue((dwz == 0).all().item())

                # filter_eps > 1 skips every tile -> must return exact zeros, not uninitialized memory
                _, (dhf, dwf) = mx.value_and_grad(
                    lambda a, b: linear_cross_entropy(a, b, y, filter_eps=10.0).mean(), argnums=(0, 1),
                )(h, w)
                mx.eval(dhf, dwf)
                self.assertTrue((dhf == 0).all().item())
                self.assertTrue((dwf == 0).all().item())

                # Quantized all-filtered + all-masked in BF16 and FP16
                qw, qs, qb = mx.quantize(w, group_size=64, bits=4)
                mx.eval(qw, qs, qb)
                _, qdhf = mx.value_and_grad(
                    lambda a: quantized_linear_cross_entropy(a, qw, qs, qb, y, filter_eps=10.0).mean()
                )(h)
                mx.eval(qdhf)
                self.assertTrue((qdhf == 0).all().item())

        # 3. Quantized non-multiple-of-64 D (gs=32, D=32 and D=96) across 2/4/8-bit in BF16 & FP16
        for dtype, tol_g in ((mx.bfloat16, 1.5e-2), (mx.float16, 3e-3)):
            for bits in (2, 4, 8):
                for dim in (32, 96):
                    with self.subTest(dtype=dtype, bits=bits, dim=dim):
                        vocab = 195
                        h = mx.random.normal((71, dim), dtype=dtype) * 0.2
                        wf = mx.random.normal((vocab, dim), dtype=dtype) * 0.2
                        qw, qs, qb = mx.quantize(wf, group_size=32, bits=bits)
                        y = mx.random.randint(-10, vocab + 10, (71,), dtype=mx.int32)
                        mx.eval(h, qw, qs, qb, y)
                        l0, dh0 = mx.value_and_grad(
                            lambda x: quantized_reference(x, qw, qs, qb, y, group_size=32, bits=bits).mean()
                        )(h)
                        l1, dh1 = mx.value_and_grad(
                            lambda x: quantized_linear_cross_entropy(x, qw, qs, qb, y, group_size=32, bits=bits).mean()
                        )(h)
                        mx.eval(l0, dh0, l1, dh1)
                        self.assertLessEqual(abs(l0.item() - l1.item()), 2e-3)
                        diff = mx.sqrt(mx.sum((dh0.astype(mx.float32) - dh1.astype(mx.float32)) ** 2)).item()
                        norm = max(mx.sqrt(mx.sum(dh0.astype(mx.float32) ** 2)).item(), 1e-8)
                        self.assertLessEqual(diff / norm, tol_g)

        # 4. Tiny boundary shapes: M=1, V=1, D=1 in BF16 & FP16
        for dtype in (mx.bfloat16, mx.float16):
            with self.subTest(dtype=dtype, case="tiny_1x1x1"):
                h = mx.array([[0.5]], dtype=dtype)
                w = mx.array([[0.25]], dtype=dtype)
                y = mx.array([0], dtype=mx.int32)
                l0, (dh0, dw0) = mx.value_and_grad(lambda a, b: reference(a, b, y).sum(), argnums=(0, 1))(h, w)
                l1, (dh1, dw1) = mx.value_and_grad(lambda a, b: linear_cross_entropy(a, b, y).sum(), argnums=(0, 1))(h, w)
                mx.eval(l0, dh0, dw0, l1, dh1, dw1)
                self.assertLessEqual(abs(l0.item() - l1.item()), 1e-4)
                self.assertLessEqual(mx.max(mx.abs(dh0.astype(mx.float32) - dh1.astype(mx.float32))).item(), 1e-3)
                self.assertLessEqual(mx.max(mx.abs(dw0.astype(mx.float32) - dw1.astype(mx.float32))).item(), 1e-3)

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
        self.assertIsNone(extract_lm_head(m_q4))  # dense-only helper stays None for quantized heads
        head_q4 = extract_cce_head(m_q4)
        self.assertIsNotNone(head_q4)
        self.assertTrue(head_q4.quantized)
        self.assertIsNone(extract_lm_head(nn.Linear(8, 8)))
        self.assertIsNone(extract_cce_head(nn.Linear(8, 8)))

        # Tied quantized Llama head is also supported by extract_cce_head
        m_llama_q4 = llama.Model(llama.ModelArgs(
            model_type="llama", hidden_size=64, num_hidden_layers=1, intermediate_size=128,
            num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=100,
            tie_word_embeddings=True,
        ))
        nn.quantize(m_llama_q4, group_size=32, bits=4)
        head_lq4 = extract_cce_head(m_llama_q4)
        self.assertIsNotNone(head_lq4)
        self.assertTrue(head_lq4.quantized)

        # Quantized model QLoRA parity via extract_cce_head
        from mlx_lm.tuner.utils import linear_to_lora_layers
        toks = mx.array([[1, 2, 3, 4, 5]], mx.int32)
        targs = toks[:, 1:]
        for qname, qmod in (("qwen2-q4", m_q4), ("llama-q4", m_llama_q4)):
            with self.subTest(model=qname):
                qmod.freeze()
                linear_to_lora_layers(qmod, 1, {"rank": 4, "scale": 10.0, "dropout": 0.0})
                qhead = extract_cce_head(qmod)
                l0, g0 = nn.value_and_grad(qmod, lambda m: cross_entropy(m(toks[:, :-1]), targs, backend="native").mean())(qmod)
                l1, g1 = nn.value_and_grad(qmod, lambda m: qhead.loss_fn(qhead.backbone(toks[:, :-1]), targs).mean())(qmod)
                mx.eval(l0, g0, l1, g1)
                self.assertLess(abs(l0.item() - l1.item()), 1e-4)
                f0, f1 = dict(tree_flatten(g0)), dict(tree_flatten(g1))
                for k in f0:
                    self.assertLess(mx.max(mx.abs(f0[k] - f1[k])).item(), 5e-4, k)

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
