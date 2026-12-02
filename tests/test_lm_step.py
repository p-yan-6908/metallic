from importlib.util import find_spec
import unittest

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from metallic.lm import LM_LOSS_BACKENDS, make_training_loss, resolve_training_backend


class TrainingDispatchSafetyTests(unittest.TestCase):
    def test_dense_and_quantized_backends_resolve_consistently(self):
        for name in LM_LOSS_BACKENDS:
            for quantized in (False, True):
                self.assertEqual(resolve_training_backend(name, quantized=quantized), name)

    @unittest.skipUnless(find_spec("mlx_lm") is not None and mx.metal.is_available(), "requires MLX-LM and Metal")
    def test_dense_and_4bit_qlora_step1_gradients_match_native(self):
        from mlx_lm.models.llama import Model, ModelArgs
        from mlx_lm.tuner.utils import linear_to_lora_layers

        for quantized in (False, True):
            with self.subTest(quantized=quantized):
                mx.random.seed(91)
                model = Model(ModelArgs(
                    model_type="llama", hidden_size=64, intermediate_size=128,
                    num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                    vocab_size=256, rms_norm_eps=1e-5, tie_word_embeddings=True,
                ))
                model.set_dtype(mx.bfloat16)
                if quantized:
                    nn.quantize(model, group_size=32, bits=4)
                model.freeze()
                linear_to_lora_layers(model, 1, {"rank": 4, "scale": 1.0, "dropout": 0.0})
                model.train()
                tokens = mx.arange(1, 34, dtype=mx.int32).reshape(1, 33)
                lengths = mx.array([[8, 32]], mx.int32)
                (l0, c0), g0 = nn.value_and_grad(model, make_training_loss("native"))(model, tokens, lengths)
                (l1, c1), g1 = nn.value_and_grad(model, make_training_loss("metal"))(model, tokens, lengths)
                mx.eval(l0, c0, g0, l1, c1, g1)
                self.assertEqual(c0.item(), c1.item())
                self.assertLess(abs(l0.item() - l1.item()), 1e-4)
                fg0, fg1 = dict(tree_flatten(g0)), dict(tree_flatten(g1))
                diff = sum(mx.sum((fg0[k] - fg1[k]) ** 2).item() for k in fg0) ** 0.5
                norm = sum(mx.sum(fg0[k] ** 2).item() for k in fg0) ** 0.5
                self.assertLess(diff / max(norm, 1e-12), 5e-3)


if __name__ == "__main__":
    unittest.main()
