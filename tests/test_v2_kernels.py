import unittest
import mlx.core as mx
from metallic.bundle import four
from metallic.packed import pack,project
from metallic.matmul import skinny


class V2Kernels(unittest.TestCase):
    def test_packed_reduction_order(self):
        mx.random.seed(9); w=mx.random.normal((48,576),dtype=mx.bfloat16); x=mx.random.normal((5,576),dtype=mx.bfloat16)
        ref=skinny(x,w,out_dtype=mx.float32)
        for stripe in (False,True):
            out=project(x,pack(w,stripe=stripe),stripe=stripe,out_dtype=mx.float32)
            self.assertTrue(mx.array_equal(out,ref).item())

    def test_bundle_different_q_k_v_odd_rows_and_strides(self):
        mx.random.seed(91); k=256; r=3
        inputs=[mx.random.normal((1,r,2*k),dtype=mx.bfloat16)[:,:,::2] for _ in range(3)]
        ws=[mx.random.normal((n,k),dtype=mx.bfloat16) for n in (72,72,24,24)]
        outs=four(*inputs,*ws)
        for a,x,w in zip(outs,[inputs[0],*inputs],ws): self.assertTrue(mx.array_equal(a[0],skinny(x[0],w)).item())
        with self.assertRaises(ValueError): four(*inputs,ws[0],ws[2],ws[2],ws[3])


if __name__=='__main__': unittest.main()
