import unittest
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
from metallic.inkling import attention_kernel
from metallic.matmul import skinny
from metallic.projection import head


class KernelTests(unittest.TestCase):
    def test_mma_small_irregular_and_strided(self):
        mx.random.seed(31)
        for r,k,n in ((1,64,8),(2,192,24),(5,256,40),(8,320,64)):
            x=mx.random.normal((k,r),dtype=mx.bfloat16).T
            w=mx.random.normal((n,k*2),dtype=mx.bfloat16)[:,::2]
            ref=x.astype(mx.float32)@w.astype(mx.float32).T
            for split in (1,8,16):
                y=skinny(x,w,split=split,out_dtype=mx.float32)
                self.assertTrue(mx.allclose(y,ref,atol=8e-5,rtol=3e-5).item())

    def test_unaligned_contiguous_views(self):
        r,k,n=3,256,24
        def off(shape):
            count=shape[0]*shape[1]
            return mx.random.normal((count+1,),dtype=mx.bfloat16)[1:].reshape(*shape)
        x,w=off((r,k)),off((n,k))
        ref=x.astype(mx.float32)@w.astype(mx.float32).T
        for fn in (lambda:skinny(x,w,out_dtype=mx.float32),lambda:head(x,w)):
            self.assertTrue(mx.allclose(fn(),ref,rtol=1e-5,atol=1e-4).item())

    def test_exact_projection_and_vocab_tail(self):
        try: from mlx_dspark.inkling_kernels import head_f32
        except ImportError: self.skipTest('optional mlx-dspark not installed')
        mx.random.seed(118)
        for r in (1,3,7):
            x=mx.random.normal((r,512),dtype=mx.bfloat16)
            w=mx.random.normal((131,512),dtype=mx.bfloat16)
            self.assertTrue(mx.array_equal(head(x,w),head_f32(x,w)).item())

    def test_reject_bad_shapes(self):
        x=mx.zeros((1,65),mx.bfloat16)
        with self.assertRaises(ValueError): skinny(x,x)
        with self.assertRaises(ValueError): head(x,x)
        with self.assertRaises(TypeError): skinny(mx.zeros((2,64)),mx.zeros((8,64)))

    def test_instance_scope_and_fallback(self):
        if mx.device_info().get('device_name')!='Apple M1 Max': self.skipTest('M1 Max dispatch only')
        layer=nn.Linear(2304,1024,bias=False); layer.weight=layer.weight.astype(mx.bfloat16); layer.eval()
        attn=SimpleNamespace(q_proj=layer); lm=SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)]))
        x=mx.ones((1,1,2304),mx.bfloat16)
        with self.assertRaisesRegex(RuntimeError,'restore'):
            with attention_kernel(lm) as n:
                self.assertEqual(n,1)
                self.assertIsNot(attn.q_proj,layer)
                self.assertTrue(mx.array_equal(attn.q_proj(x),layer(x)).item())  # single-token path stays stock
                raise RuntimeError('restore')
        self.assertIs(attn.q_proj,layer)


if __name__=='__main__': unittest.main()
