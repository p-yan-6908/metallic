import unittest

import mlx.core as mx
from metallic.loss import cross_entropy, reference


class LossTests(unittest.TestCase):
    def test_shapes_types_softcap_masks_and_gradients(self):
        mx.random.seed(121)
        for dt in (mx.float16,mx.bfloat16,mx.float32):
            for v in (1,31,255,256,257,2053):
                x=(mx.random.normal((v,2,3))*8).astype(dt).transpose(1,2,0)
                ids=mx.array([[0,-100,v],[v-1,0,v//2]],mx.int32)
                dy=mx.array([[0.5,-1.,2.],[1.25,-0.3,0.8]])
                for cap in (0.0,4.0):
                    with self.subTest(dtype=dt,vocab=v,cap=cap):
                        fn=lambda z:cross_entropy(z,ids,cap)
                        ref=lambda z:reference(z,ids,cap)
                        self.assertTrue(mx.allclose(fn(x),ref(x),rtol=1e-5,atol=5e-6).item())
                        g=mx.grad(lambda z:(fn(z)*dy).sum())(x)
                        gr=mx.grad(lambda z:(ref(z)*dy).sum())(x)
                        self.assertEqual(g.dtype,dt)
                        self.assertTrue(mx.allclose(g.astype(mx.float32),gr.astype(mx.float32),rtol=.011,atol=2e-6).item())
                        self.assertTrue((g[0,1:]==0).all().item())

    def test_extreme_offsets_and_scalar_target(self):
        x=mx.array([10000.,10001.,9999.]); target=mx.array(2,mx.int32)
        y=cross_entropy(x,target); expected=mx.logsumexp(x-9999.)
        self.assertEqual(y.shape,())
        self.assertAlmostEqual(y.item(),expected.item(),places=5)
        self.assertTrue(mx.isfinite(mx.grad(lambda z:cross_entropy(z,target))(x)).all().item())
        self.assertEqual(cross_entropy(mx.array([3.]),mx.array(0,mx.int32)).item(),0.0)

    def test_all_masked_high_magnitude_and_cpu(self):
        x=mx.array([[10000.,-10000.,0.],[10000.,-10000.,0.]])
        y=mx.array([-100,4],mx.int32)
        for dev in (mx.cpu,mx.gpu):
            with mx.stream(dev):
                loss=cross_entropy(x,y,2.0)
                self.assertTrue((loss==0).all().item())
                self.assertTrue((mx.grad(lambda z:cross_entropy(z,y,2.).sum())(x)==0).all().item())

    def test_invalid_inputs(self):
        x=mx.zeros((2,3)); y=mx.zeros((2,),mx.int32)
        for c in (-.1,float('inf'),float('nan')):
            with self.assertRaises(ValueError): cross_entropy(x,y,c)
        with self.assertRaises(ValueError): cross_entropy(x,y[:1])
        with self.assertRaises(TypeError): cross_entropy(x,y.astype(mx.float32))
        with self.assertRaises(TypeError): cross_entropy(x.astype(mx.int32),y)


if __name__=='__main__': unittest.main()
