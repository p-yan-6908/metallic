import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
from metallic.train import make_step, run
from metallic.spec import first_difference


class StepTests(unittest.TestCase):
    def test_masked_step_updates_only_adapter(self):
        mx.random.seed(17)
        x=mx.random.normal((5,16),dtype=mx.bfloat16); w=mx.random.normal((9,16),dtype=mx.bfloat16)
        a=mx.random.normal((16,2)); b=mx.zeros((2,9)); ids=mx.array([0,3,-100,1,8]); orig=w.tolist()
        p,q,l=make_step()(a,b,w,x,ids); pp,qq,ll=make_step(fused=False)(a,b,w,x,ids)
        self.assertAlmostEqual(l.item(),ll.item(),places=5)
        self.assertTrue(mx.array_equal(p,pp).item())
        self.assertTrue(mx.allclose(q,qq,atol=2e-5,rtol=1e-3).item())
        self.assertGreater(mx.abs(q).max().item(),0); self.assertEqual(w.tolist(),orig)

    def test_training_npz_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            data=Path(folder)/'features.npz'; save=Path(folder)/'adapter.npz'
            w=mx.ones((7,8)); x=mx.eye(8); y=mx.array([0,1,2,3,4,5,6,-100])
            mx.savez(str(data),weight=w,hidden=x,targets=y)
            args=SimpleNamespace(seed=8,rank=2,rows=4,steps=3,repeats=1,inner=1,hidden=8,vocab=7,
                                 data=str(data),save=str(save),benchmark=False,softcap=3.,lr=.1)
            with redirect_stdout(io.StringIO()): run(args)
            adapter=mx.load(str(save))
            self.assertEqual(adapter['a'].shape,(8,2)); self.assertEqual(adapter['b'].shape,(2,7))
            self.assertGreater(mx.abs(adapter['b']).max().item(),0)
            self.assertTrue(mx.array_equal(w,mx.load(str(data))['weight']).item())
            with self.assertRaisesRegex(ValueError,'overwrite'): run(args)

    def test_parity_metric(self):
        self.assertIsNone(first_difference([3,1],[3,1])); self.assertEqual(first_difference([1],[1,2]),1)
        self.assertEqual(first_difference([1,3],[1,2]),1); self.assertIsNone(first_difference([],[]))


if __name__=='__main__': unittest.main()
