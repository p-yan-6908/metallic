from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import mlx.core as mx

from metallic.lm_prefix import NativePrefixMemo, common_prefix_chunks


class PrefixBoundaryTests(unittest.TestCase):
    def test_rounds_token_prefix_down_and_never_caches_last_token(self):
        prefix = list(range(8))
        self.assertEqual(common_prefix_chunks([prefix + [8, 9], prefix + [7]], 4), 8)
        self.assertEqual(common_prefix_chunks([prefix, prefix + [11]], 4), 4)
        self.assertEqual(common_prefix_chunks([prefix, [10] + prefix[1:]], 4), 0)
        self.assertEqual(common_prefix_chunks([prefix], 4), 0)
        self.assertEqual(common_prefix_chunks([prefix, []], 4), 0)
        with self.assertRaises(ValueError):
            common_prefix_chunks([prefix, prefix], 0)


@unittest.skipUnless(find_spec("mlx_lm") is not None, "requires the MLX-LM extra")
class NativePrefixMemoTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(layers=[None], training=False)
        self.prompt = [2, 5, 7, 9, 12, 13]
        self.kv = mx.full((1, 2, 4, 8), 3.0)

    def test_matching_token_ids_restore_isolated_state(self):
        memo = NativePrefixMemo(self.model, tokens=4, budget_bytes=2**20, step=4)
        ids, opts, reused = memo.plan(self.prompt)
        self.assertEqual((ids, reused), (self.prompt, 0))
        cache = opts["prompt_cache"][0]
        opts["prompt_progress_callback"](4, len(self.prompt))
        self.assertEqual(memo.nbytes, 0)  # offset must match an actually populated cache
        cache.update_and_fetch(self.kv, self.kv)
        mx.eval(cache.keys, cache.values)
        opts["prompt_progress_callback"](4, len(self.prompt))
        self.assertEqual(memo.nbytes, cache.nbytes)
        cache.keys[..., :4, :] = 10
        cache.offset += 1

        tail, hit, reused = memo.plan(self.prompt[:4] + [19])
        self.assertEqual((tail, reused), ([19], 4))
        restored = hit["prompt_cache"][0]
        self.assertEqual(restored.offset, 4)
        self.assertEqual(restored.keys[0, 0, 0, 0].item(), 3)
        restored.values[..., :4, :] = 99
        _, second_hit, _ = memo.plan(self.prompt)
        self.assertEqual(second_hit["prompt_cache"][0].values[0, 0, 0, 0].item(), 3)
        self.assertEqual(memo.plan([123] + self.prompt[1:])[2], 0)
        self.assertEqual(memo.plan(self.prompt[:4])[2], 0)
        self.model.training = True
        self.assertEqual(memo.plan(self.prompt)[2], 0)
        self.assertEqual(memo.nbytes, 0)

    def test_budget_and_unsupported_cache_leave_stock_path(self):
        from mlx_lm.models.cache import RotatingKVCache

        memo = NativePrefixMemo(self.model, tokens=4, budget_bytes=1, step=4)
        _, opts, _ = memo.plan(self.prompt)
        opts["prompt_cache"][0].update_and_fetch(self.kv, self.kv)
        opts["prompt_progress_callback"](4, len(self.prompt))
        self.assertEqual(memo.nbytes, 0)
        self.assertEqual(memo.plan(self.prompt)[2], 0)

        self.model.make_cache = lambda: [RotatingKVCache(max_size=32)]
        memo = NativePrefixMemo(self.model, tokens=4, budget_bytes=2**20, step=4)
        ids, opts, reused = memo.plan(self.prompt)
        self.assertEqual((ids, reused), (self.prompt, 0))
        self.assertIsInstance(opts["prompt_cache"][0], RotatingKVCache)
        self.assertNotIn("prompt_progress_callback", opts)
