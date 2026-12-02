from importlib.util import find_spec
import unittest
from types import SimpleNamespace
import mlx.core as mx
from metallic.prefix import PrefixMemo,preamble_boundary


def make_target(): return [SimpleNamespace(state=(mx.zeros((3,4)),('kind',4)))]
def make_ctx(): return [SimpleNamespace(k=mx.arange(3),v=mx.arange(3))]


class PrefixTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("mlx_dspark") is not None, "optional mlx-dspark not installed")
    def test_exact_token_key_and_isolated_target_and_draft(self):
        p=PrefixMemo(make_target,make_ctx,tokens=3,mib=1)
        first=[7,3,4,90]; plan=p.plan(first); self.assertEqual(plan['prefill_marks'],[3])
        cache,ctx=make_target(),make_ctx(); plan['on_prefill'](cache,ctx,4); self.assertIsNone(p.key)
        plan['on_prefill'](cache,ctx,3); self.assertEqual(p.nbytes,72)
        obj=p.plan([7,3,4,65]); self.assertEqual(obj['reuse_len'],3); self.assertIsNot(obj['cache'],cache)
        obj['cache'][0].state=(mx.ones((3,4)),('kind',4)); obj['ctx_caches'][0].k=mx.ones((3,))
        nxt=p.plan(first); self.assertEqual(nxt['cache'][0].state[0].sum().item(),0.); self.assertEqual(nxt['ctx_caches'][0].k.tolist(),[0,1,2])
        bad=p.plan([7,4,3,65]); self.assertNotIn('reuse_len',bad); self.assertEqual(p.last_reused,0)
        bad['on_prefill'](make_target(),make_ctx(),3); self.assertNotIn('reuse_len',p.plan(first))
        self.assertEqual(p.plan([7,4,3]),{}); p.clear(); self.assertIsNone(p.key); self.assertEqual(p.nbytes,0)

    @unittest.skipUnless(find_spec("mlx_dspark") is not None, "optional mlx-dspark not installed")
    def test_zero_budget_and_preallocation_limit(self):
        p=PrefixMemo(make_target,tokens=2,mib=0); self.assertEqual(p.plan([1,2,3]),{'prefill_marks':[2]})
        p=PrefixMemo(make_target,tokens=2,mib=1); save=p.plan([1,2,3])['on_prefill']
        save([SimpleNamespace(state=mx.zeros((2**18+1,),mx.float32))],None,2)
        self.assertGreater(p.last_required,2**20); self.assertEqual(p.nbytes,0); self.assertIsNone(p.key)
        save(make_target(),None,2); obj=p.plan([1,2,9]); self.assertNotIn('ctx_caches',obj)

    def test_chunk_boundary_not_text_length(self):
        encode=lambda s:[99,98]+list(map(ord,s))+[97]
        self.assertEqual(preamble_boundary(encode,'doc\n'),6)
        with self.assertRaises(ValueError): preamble_boundary(lambda s:[1,3], 'doc')


if __name__=='__main__': unittest.main()
