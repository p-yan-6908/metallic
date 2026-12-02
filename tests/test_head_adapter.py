from importlib.util import find_spec
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import mlx.core as mx
import mlx.nn as nn
from metallic.head_adapter import save_adapter,load_adapter,apply_delta,adapted_readout


class Stub(nn.Module):
    def __init__(self):
        super().__init__(); self.lm_head=nn.Linear(64,37,bias=False)
        self.lm_head.weight=self.lm_head.weight.astype(mx.bfloat16)
        self.model=SimpleNamespace(embed_norm=SimpleNamespace(weight=mx.ones((64,),mx.bfloat16)))
        self.config=SimpleNamespace(unpadded_vocab_size=33,final_logit_softcapping=2.)
        self.eval()
    def _logits_from_norm(self,h): return 'original'


class AdapterUseTests(unittest.TestCase):
    def test_artifact_round_trip_refuses_revision_and_overwrite(self):
        a,b=mx.ones((5,2)),mx.zeros((2,7))
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'a.npz'; save_adapter(p,'abc',a,b); aa,bb=load_adapter(p,'abc',5,7)
            self.assertTrue(mx.array_equal(aa,a).item()); self.assertTrue(mx.array_equal(bb,b).item())
            with self.assertRaises(FileExistsError): save_adapter(p,'abc',b,a)
            with self.assertRaises(ValueError): load_adapter(p,'wrong',5,7)
            with self.assertRaises(ValueError): load_adapter(p,'abc',5,9)
    @unittest.skipUnless(find_spec("mlx_dspark") is not None, "optional mlx-dspark not installed")
    def test_restore_after_error_and_apply_before_softcap(self):
        lm=Stub(); w=lm.lm_head.weight; a,b=mx.ones((64,1))*.05,mx.ones((1,33))*.2
        h=mx.ones((1,3,64),mx.bfloat16); z=h.astype(mx.float32); raw=z@w[:33].astype(mx.float32).T
        expected=2*mx.tanh((raw+(z@a)@b)/2)
        self.assertTrue(mx.array_equal(apply_delta(raw,h,a,b,2.),expected).item())
        with self.assertRaisesRegex(RuntimeError,'intentional'):
            with adapted_readout(lm,(a,b)) as calls:
                actual=lm._logits_from_norm(h); self.assertTrue(mx.allclose(actual,expected,atol=1e-6).item()); self.assertEqual(calls,[1])
                raise RuntimeError('intentional')
        self.assertIs(lm.lm_head.weight,w); self.assertEqual(lm._logits_from_norm(h),'original')


if __name__=='__main__': unittest.main()
