import unittest
import mlx.core as mx
from metallic.supervised import prepare_rows
from metallic.fit_head import teacher_force,real_step
from metallic.wide_head import wide_head


class SupervisedTests(unittest.TestCase):
    def test_shift_and_masks(self):
        x,y=teacher_force([1,2,3],[10,11]); self.assertEqual(x,[1,2,3,10]); self.assertEqual(y,[-100,-100,10,11])
        with self.assertRaises(ValueError): teacher_force([1],[])

    def test_bucket_and_gradient_of_gather(self):
        ids=mx.array([-100,7,2,23,9,11,-1,99]); p=prepare_rows(ids,10,bucket=4)
        self.assertEqual((p.total,p.valid),(8,3)); self.assertEqual(p.targets.tolist(),[7,2,9,-100])
        x=mx.arange(8,dtype=mx.float32)[:,None]
        xs,ys=p.take(x); self.assertEqual(xs[:,0].tolist(),[1.,2.,4.,4.])
        grad=mx.grad(lambda z: (p.take(z)[0][:,0]*(ys>=0)).sum())(x)
        self.assertEqual(grad[:,0].tolist(),[0.,1.,1.,0.,1.,0.,0.,0.])

    def test_slice_noop_empty_and_int64(self):
        x=mx.arange(10)[:,None]; p=prepare_rows([-1]*7+[4,5,6],8,bucket=1)
        self.assertEqual(p.start,7); self.assertEqual(p.take(x)[0][:,0].tolist(),[7,8,9])
        yy=mx.arange(4,dtype=mx.int32); p=prepare_rows(yy,4); self.assertIs(p.targets,yy); self.assertIsNone(p.indices)
        p=prepare_rows([-1,500,1000],10); self.assertEqual(p.targets.tolist(),[-100]); self.assertEqual(p.valid,0)
        p=prepare_rows(mx.array([2**32,1],mx.int64),2,bucket=8); self.assertEqual(p.targets.tolist(),[-100,1])
        with self.assertRaises(ValueError): prepare_rows([],8)
        with self.assertRaises(ValueError): p.take(x)

    def test_wide_head_class_and_row_tails(self):
        mx.random.seed(221); k=320
        w=mx.random.normal((53,k+1),dtype=mx.bfloat16)[:,1:]; x=mx.random.normal((11,k+1),dtype=w.dtype)[:,1:]
        ref=x.astype(mx.float32)@w.astype(mx.float32).T
        for s in (1,2,4,8):
            self.assertTrue(mx.allclose(wide_head(x,w,s),ref,atol=7e-5,rtol=2e-5).item())
        with self.assertRaises(ValueError): wide_head(x,w,3)

    def test_real_head_update_matches_reference_for_wide_and_narrow(self):
        mx.random.seed(440); w=mx.random.normal((311,256),dtype=mx.bfloat16); x=mx.random.normal((17,256),dtype=w.dtype)
        y=mx.array([-100]*10+[2,1,0,-100,8,3,-100],mx.int32); p=prepare_rows(y,311,bucket=1); xx,yy=p.take(x)
        a=mx.random.normal((256,4))*.01; b=mx.random.normal((4,311))*.01
        ref=real_step(8,.002)(a,b,w.astype(mx.float32),x,y); test=real_step(8,.002,True)(a,b,w,xx,yy)
        for z,q in zip(ref,test): self.assertTrue(mx.allclose(z,q,rtol=2e-4,atol=2e-5).item())
        self.assertGreater(mx.abs(ref[1]-b).max().item(),0)
        n=prepare_rows([-100]*17,311,bucket=8); xx,yy=n.take(x)
        aa,bb,l=real_step(8,.002,True)(a,b,w,xx,yy)
        self.assertEqual(l.item(),0.); self.assertTrue(mx.array_equal(aa,a).item()); self.assertTrue(mx.array_equal(bb,b).item())


if __name__=='__main__': unittest.main()
