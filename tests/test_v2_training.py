import math
import unittest
import mlx.core as mx
from metallic.adapter import lora_add
from metallic.bounded_loss import bounded_cross_entropy
from metallic.loss import reference
from metallic.train import cache_frozen_logits,make_step


class TrainingV2(unittest.TestCase):
    def test_budget_and_last_minibatch(self):
        mx.random.seed(83); w=mx.random.normal((91,16),dtype=mx.bfloat16)
        batches=[(mx.random.normal((m,16),dtype=w.dtype),mx.arange(m,dtype=mx.int32)) for m in (8,3)]
        empty,p=cache_frozen_logits(w,batches,0); self.assertIsNone(empty); self.assertEqual(p['allocated_bytes'],0)
        values,p=cache_frozen_logits(w,batches,1); self.assertEqual(p['allocated_bytes'],2*91*11)
        a=mx.random.normal((16,4)); b=mx.zeros((4,91)); c,d=a,b
        f=make_step(softcap=5); g=make_step(softcap=5,cached_base=True)
        for i in range(7):
            j=i%2; x,y=batches[j]
            a,b,loss=f(a,b,w,x,y); c,d,other=g(c,d,values[j],x,y)
            self.assertTrue(all(mx.array_equal(z,v).item() for z,v in zip((a,b,loss),(c,d,other))))
        large=[(mx.zeros((65536,16),w.dtype),None)]
        no,p=cache_frozen_logits(w,large,1); self.assertIsNone(no); self.assertGreater(p['required_bytes'],2**20)

    def test_bounded_label_cancellation(self):
        x=mx.array([[25.,-25.]]); y=mx.array([0],mx.int32); cap=30
        val,grad=mx.value_and_grad(lambda a:bounded_cross_entropy(a,y,cap).sum())(x)
        h=math.tanh(25/cap); z=math.exp(-2*h*cap)
        self.assertAlmostEqual(val.item()/math.log1p(z),1.,places=4)
        self.assertAlmostEqual(grad[0,0].item()/(-z/(1+z)*(1-h*h)),1.,places=4)

    def test_bounded_loss_masks_and_fallback(self):
        mx.random.seed(7); y=mx.array([2,-100,518,17]); x=mx.random.normal((519,4),dtype=mx.float32).T
        for c in (0.,3.,30.,100.):
            a,da=mx.value_and_grad(lambda z:bounded_cross_entropy(z,y,c).sum())(x)
            b,db=mx.value_and_grad(lambda z:reference(z,y,c).sum())(x)
            self.assertTrue(mx.allclose(a,b,atol=1e-5).item()); self.assertTrue(mx.allclose(da,db,atol=1e-6).item())
            self.assertTrue((da[1]==0).all().item())

    def test_fused_adapter_all_three_adjoints(self):
        mx.random.seed(123); r=7; n=99; k=8
        args=[mx.random.normal(shape,dtype=mx.bfloat16) for shape in ((r,n),(r,k),(k,n))]
        cot=mx.random.normal((r,n),dtype=mx.bfloat16)
        ys,gs=mx.vjp(lora_add,args,[cot]); zs,hs=mx.vjp(lambda base,a,b:base+a@b,args,[cot])
        self.assertTrue(mx.allclose(ys[0].astype(mx.float32),zs[0].astype(mx.float32),atol=.02,rtol=.01).item())
        self.assertTrue(all(mx.array_equal(g,h).item() for g,h in zip(gs,hs)))


if __name__=='__main__': unittest.main()
