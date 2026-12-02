import unittest
from unittest.mock import patch

import mlx.core as mx

from metallic.dispatch import loss_backend
from metallic.loss import cross_entropy


class LossDispatchTests(unittest.TestCase):
    def test_auto_is_scoped_to_measured_signatures(self):
        device = {"device_name": "Apple M1 Max", "architecture": "applegpu_g13s"}
        with (patch.object(mx, "device_info", return_value=device) as info,
              patch.object(mx, "default_device", return_value=mx.Device(mx.gpu)),
              patch.object(mx.metal, "is_available", return_value=True),
              patch.object(mx, "__version__", "0.32.5")):
            self.assertEqual(loss_backend((4, 32, 128256), mx.bfloat16, 0), "metal")
            self.assertEqual(loss_backend((256, 65536), mx.bfloat16, 0), "metal")
            self.assertEqual(loss_backend((256, 151936), mx.float16, 0), "metal")
            self.assertEqual(loss_backend((2, 256, 128256), mx.bfloat16, 0), "metal")
            self.assertEqual(loss_backend((1023, 151936), mx.bfloat16, 0), "metal")
            self.assertEqual(loss_backend((1024, 152064), mx.bfloat16, 0), "metal")
            self.assertEqual(loss_backend((128, 200058), mx.bfloat16, 30), "metal")
            self.assertEqual(loss_backend((128, 128256), mx.bfloat16, 1), "metal")
            self.assertEqual(loss_backend((127, 151936), mx.bfloat16, 0), "native")
            self.assertEqual(loss_backend((128, 65536), mx.bfloat16, 0), "native")
            self.assertEqual(loss_backend((32, 151936), mx.bfloat16, 0), "native")
            self.assertEqual(loss_backend((512, 32768), mx.bfloat16, 0), "native")
            self.assertEqual(loss_backend((128, 32768), mx.bfloat16, 30), "native")
            self.assertEqual(loss_backend((512, 128256), mx.float32, 0), "native")
            with patch.object(mx, "__version__", "0.32.6"):
                self.assertEqual(loss_backend((128, 128256), mx.bfloat16, 0), "native")
            info.return_value = {**device, "device_name": "Apple M1 Ultra"}
            self.assertEqual(loss_backend((128, 128256), mx.bfloat16, 0), "native")

    def test_cpu_empty_and_invalid_backend(self):
        with mx.stream(mx.cpu):
            self.assertEqual(loss_backend((128, 128256), mx.bfloat16, 0), "native")
            self.assertEqual(loss_backend((2, 4), mx.float32, 0, backend=None), "native")
            with self.assertRaisesRegex(RuntimeError, "active MLX Metal GPU"):
                loss_backend((2, 4), mx.float32, 0, backend="metal")
            logits, targets = mx.zeros((0, 5)), mx.zeros((0,), mx.int32)
            self.assertEqual(cross_entropy(logits, targets, backend="metal").shape, (0,))
            with self.assertRaisesRegex(ValueError, "loss backend"):
                cross_entropy(logits, targets, backend="wrong")

    @unittest.skipUnless(mx.metal.is_available(), "Metal GPU required")
    def test_explicit_backends_match_values_and_gradients(self):
        logits = (mx.arange(111, dtype=mx.float32).reshape(3, 37) - 20) / 11
        targets = mx.array([30, -100, 13], mx.int32)

        def step(backend):
            return mx.compile(mx.value_and_grad(lambda x: cross_entropy(x, targets, backend=backend).sum()))

        with mx.stream(mx.gpu):
            reference, expected_grad = step("native")(logits)
            actual, actual_grad = step("metal")(logits)
            self.assertTrue(mx.allclose(actual, reference, atol=1e-6).item())
            self.assertTrue(mx.allclose(actual_grad, expected_grad, atol=1e-6).item())
