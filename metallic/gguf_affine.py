"""Rearrange GGUF scalar codes into MLX affine words without fitting new weights.

Q5_K has eight affine 32-element groups per superblock. Q8_0 is signed
symmetric per 32 elements. Use FP32 scales/offsets to preserve the products
of the stored half super-scale and the stored integer sub-scale.
"""
import numpy as np
import mlx.core as mx
import mlx.nn as nn


def affine_blocks(raw, kind):
    """Return (uint32 words, FP32 scales, FP32 biases), one row per GGUF block."""
    raw=np.ascontiguousarray(raw).view(np.uint8)
    if kind==8:  # Q8_0: d * int8
        z=raw.reshape(-1,34)
        d=z[:,:2].copy().view('<f2').astype(np.float32)
        return (np.ascontiguousarray(z[:,2:] ^ np.uint8(128)).view('<u4'), d, -128*d)
    if kind!=13: raise ValueError('expected Q5_K or Q8_0')
    z=raw.reshape(-1,176)
    dm=z[:,:4].copy().view('<f2').astype(np.float32)
    a,b,c=np.split(z[:,4:16],3,axis=1)
    ds=np.concatenate((a&63,(c&15)|((a>>2)&48)),axis=1)*dm[:,0:1]
    bs=-np.concatenate((b&63,(c>>4)|((b>>2)&48)),axis=1).astype(np.float32)*dm[:,1:2]
    lo=z[:,48:].reshape(-1,4,1,32)>>np.array([0,4],np.uint8).reshape(1,1,2,1)
    hi=z[:,16:48,None].transpose(0,2,1)>>np.arange(8,dtype=np.uint8).reshape(1,8,1)
    q=(lo.reshape(-1,8,32)&15)|((hi&1)<<4)
    # MLX's little-endian stream: eight 5-bit codes occupy exactly five bytes.
    word=np.bitwise_or.reduce(q.reshape(-1,8).astype(np.uint64)<<(5*np.arange(8,dtype=np.uint64)),axis=1)
    data=(word[:,None]>>(8*np.arange(5,dtype=np.uint64))).astype(np.uint8).reshape(-1,160)
    return data.view('<u4'),ds.astype(np.float32),bs.astype(np.float32)


class AffineGGUF(nn.Module):
    def __init__(self,kind,shape,raw):
        super().__init__()
        if kind not in (8,13) or len(shape)!=2 or min(shape)<=0: raise ValueError('invalid affine GGUF matrix')
        n,k=shape; block,size,bits=(32,34,8) if kind==8 else (256,176,5)
        if k%block or raw.nbytes!=n*(k//block)*size: raise ValueError('incorrect GGUF affine payload size')
        self.bits=bits; chunks=[[],[],[]]; packed=raw.reshape(n,-1)
        for i in range(0,n,512):
            a=packed[i:i+512]; parts=affine_blocks(a,kind)
            for dest,part in zip(chunks,parts): dest.append(mx.array(part.reshape(len(a),-1)))
        self.weight,self.scales,self.biases=(mx.concatenate(parts,axis=0) for parts in chunks)
        mx.eval(self.parameters())

    def __call__(self,x):
        return mx.quantized_matmul(x.astype(mx.float32),self.weight,self.scales,self.biases,
                                  transpose=True,group_size=32,bits=self.bits).astype(x.dtype)
