"""Forward-only MLX/Metal routed matmuls for Inkling's mixed IQ3_S GGUF.

At load time, expand each GGUF grid index/sign into four-bit labels and FP32
subgroup scales. This uses more RAM than the file, but changes no weight levels.
During inference an 8x8 matrix-unit tile shares one weight read across up to
eight sorted routes to the same expert. No CPU callbacks or stream fences.
"""
from functools import lru_cache
from math import prod

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# Type ID: name, values per GGUF block, bytes per GGUF block.
BLOCKS = {16: ('IQ2_XXS', 256, 66), 17: ('IQ2_XS', 256, 74),
          18: ('IQ3_XXS', 256, 98), 19: ('IQ1_S', 256, 50),
          20: ('IQ4_NL', 32, 18), 21: ('IQ3_S', 256, 110),
          22: ('IQ2_S', 256, 82), 42: ('Q2_0', 64, 18)}
_IQ2 = (-43,-25,-8,8,25,43)
_LEVELS = {16:_IQ2, 17:_IQ2, 22:_IQ2, 19:(-9,-7,-1,1,7,9), 42:(-1,0,1,2),
           20:(-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113),
           18:(-62,-52,-44,-36,-28,-20,-12,-4,4,12,20,28,36,44,52,62), 21:tuple(range(-15,16,2))}
_GROUP = {16:32, 17:16, 18:32, 19:32, 20:32, 21:32, 22:16, 42:64}


@lru_cache(maxsize=len(BLOCKS))
def _tables(kind):
    """GGUF vector grid, integer -> label, and two labels -> two half values."""
    grid=mx.zeros((16,),mx.uint32)
    if kind not in (20,42):
        from gguf import quants
        q=getattr(quants,BLOCKS[kind][0]); q.init_grid()
        grid=mx.array(np.ascontiguousarray(q.grid,dtype=np.int8).reshape(-1).view('<u4'))
    vals=np.zeros(16,np.int8); levels=_LEVELS[kind]; vals[:len(levels)]=levels
    inverse=np.zeros(256,np.uint8); inverse[np.array(levels)+128]=np.arange(len(levels),dtype=np.uint8)
    pair=np.arange(256); pairs=np.stack((vals[pair&15],vals[pair>>4]),axis=1).astype('<f2').view('<u4')
    return grid,mx.array(inverse),mx.array(pairs.reshape(-1))


_PACK_HEADER = r'''
inline uint iq_u16(device const uchar* p){return *(device const ushort*)p;}
inline uint iq_u32(device const uchar* p){return iq_u16(p)|(iq_u16(p+2)<<16);}
inline uint iq_sign(uint x){return x|((popcount(x)&1u)<<7);}
'''
_PACK = r'''
    uint pos=thread_position_in_grid.x, j=pos%(B/8), g=j/4, sub=j%4;
    device const uchar *p=(device const uchar*)raw+size_t(pos/(B/8))*BYTES, *z=p+2;
    float scale=float(*(device const half*)p); uint labels8=0;
    if constexpr(Q==20){  // IQ4_NL labels are already the desired nibbles
        for(uint h=0;h<8;++h) labels8|=((uint(z[sub%2*8+h])>>(4*(sub/2)))&15u)<<(4*h);
    } else if constexpr(Q==42){  // Q2_0 levels are exactly [-1,0,1,2]
        for(uint h=0;h<8;++h) labels8|=((uint(z[j*2+h/4])>>(2*(h%4)))&3u)<<(4*h);
    } else {
        uint ix,ix_hi=0,sign=0,step=2; int mul=1,add=0;
        if constexpr(Q==19){
            uint hi=iq_u16(z+32+2*g); ix=z[j]|(((hi>>(3*sub))&7u)<<8);
            mul=8; add=(hi&32768u)?-1:1; scale*=float(1+2*((hi>>12)&7u))*.125f;
        } else if constexpr(Q==16){
            uint hi=iq_u32(z+8*g+4); ix=z[8*g+sub]; sign=iq_sign((hi>>(7*sub))&127u);
            scale*=.25f*(.5f+float(hi>>28));
        } else if constexpr(Q==17 || Q==22){
            uint sc;
            if constexpr(Q==17){uint v=iq_u16(z+2*j);ix=v&511u;sign=iq_sign(v>>9);sc=z[64+g];}
            else {ix=z[j]|(((uint(z[64+g])>>(2*sub))&3u)<<8);sign=z[32+j];sc=z[72+g];}
            scale*=.25f*(.5f+float((sc>>(4*(sub/2)))&15u));
        } else if constexpr(Q==18){
            uint hi=iq_u32(z+64+4*g);ix=z[2*j];ix_hi=z[2*j+1];step=1;
            sign=iq_sign((hi>>(7*sub))&127u);scale*=.5f*(.5f+float(hi>>28));
        } else if constexpr(Q==21){
            uint hi=uint(z[64+g])>>(2*sub);ix=z[2*j]|((hi&1u)<<8);ix_hi=z[2*j+1]|((hi&2u)<<7);step=1;
            sign=z[72+j];scale*=float(1+2*((uint(z[104+g/2])>>(4*(g%2)))&15u));
        }
        int4 a=int4(as_type<char4>(grid[ix*step])),b=int4(as_type<char4>(grid[step==2?ix*2+1:ix_hi]));
        for(uint h=0;h<8;++h){int v=(h<4?a[h%4]:b[h%4])*mul+add;if(sign&(1u<<h))v=-v;
            labels8|=uint(inverse[v+128])<<(4*h);}
    }
    labels[pos]=labels8;
    if(pos%(GS/8)==0) scales[pos/(GS/8)]=scale;
'''


@lru_cache(maxsize=1)
def _pack_kernel():
    return mx.fast.metal_kernel(name='metallic_iq_pack',input_names=['raw','grid','inverse'],
                                output_names=['labels','scales'],header=_PACK_HEADER,source=_PACK)


_MMA_HEADER = r'''
inline float2x4 iq_decode(uint code,device const uint *pairs){
    return float2x4(float4(float2(as_type<half2>(pairs[code&255])),float2(as_type<half2>(pairs[(code>>8)&255]))),
                    float4(float2(as_type<half2>(pairs[(code>>16)&255])),float2(as_type<half2>(pairs[code>>24]))));
}
'''
_MMA = r'''
    const uint lane=thread_index_in_simdgroup;
    // Apple SIMD matrix mapping: each lane owns two adjacent columns of one row.
    const uint vr=((lane>>4)<<2)|((lane>>1)&3), tc=((lane>>3)&1)*4+(lane&1)*2;
    const uint r=threadgroup_position_in_grid.y,e=ids[r];
    if(r%8 && ids[r-1]==int(e)) return;
    uint m=1; while(m<8-r%8 && r+m<R && ids[r+m]==int(e)) ++m;
    const uint row=threadgroup_position_in_grid.x*8+vr, wr=e*(GATE?2*N:N)+min(row,uint(N-1));
    device const uint *wp=(device const uint*)w+size_t(wr)*(K/8);
    device const float *sp=sc+size_t(wr)*(K/GS);
    uint r0=r+min(tc,m-1),r1=r+min(tc+1,m-1);
    device const XT *x0=x+size_t(GATE?src[r0]:int(r0))*K,*x1=x+size_t(GATE?src[r1]:int(r1))*K;
    simdgroup_matrix<float,8,8> gate_acc(0.f),up_acc(0.f);
    for(uint block=0;block<K;block+=64){
        uint i=block+tc*8; float2x4 w0=iq_decode(wp[i/8],lut),w1=iq_decode(wp[i/8+1],lut),u0,u1;
        float d0=sp[i/GS],d1=sp[(i+8)/GS]; w0[0]*=d0;w0[1]*=d0;w1[0]*=d1;w1[1]*=d1;
        if constexpr(GATE){u0=iq_decode(wp[N*(K/8)+i/8],lut);u1=iq_decode(wp[N*(K/8)+i/8+1],lut);
            d0=sp[N*(K/GS)+i/GS];d1=sp[N*(K/GS)+(i+8)/GS];u0[0]*=d0;u0[1]*=d0;u1[0]*=d1;u1[1]*=d1;}
        uint jx=block+vr*8;
        device const vec<XT,4>* xa=(device const vec<XT,4>*)(x0+jx),*xb=(device const vec<XT,4>*)(x1+jx);
        float4 a[2]={float4(xa[0]),float4(xa[1])},b[2]={float4(xb[0]),float4(xb[1])};
        #pragma clang loop unroll(full)
        for(uint j=0;j<8;++j){simdgroup_matrix<float,8,8> wm,xm;
            wm.thread_elements()[0]=w0[j/4][j%4];wm.thread_elements()[1]=w1[j/4][j%4];
            xm.thread_elements()[0]=a[j/4][j%4];xm.thread_elements()[1]=b[j/4][j%4];
            simdgroup_multiply_accumulate(gate_acc,wm,xm,gate_acc);
            if constexpr(GATE){wm.thread_elements()[0]=u0[j/4][j%4];wm.thread_elements()[1]=u1[j/4][j%4];
                simdgroup_multiply_accumulate(up_acc,wm,xm,up_acc);}}
    }
    float2 a(gate_acc.thread_elements()[0],gate_acc.thread_elements()[1]);
    if constexpr(GATE){float2 u(up_acc.thread_elements()[0],up_acc.thread_elements()[1]);
        a=4.f*metal::precise::tanh(a/4.f)/(1.f+metal::precise::exp(-a))*25.f*metal::precise::tanh(u/25.f);}
    if(row<N && tc<m) out[size_t(GATE?int(r0):dst[r0])*N+row]=a.x;
    if(row<N && tc+1<m) out[size_t(GATE?int(r1):dst[r1])*N+row]=a.y;
'''


@lru_cache(maxsize=1)
def _project_kernel():
    return mx.fast.metal_kernel(name='metallic_iq_grouped_mma',input_names=['x','w','sc','lut','ids','src','dst'],
                                output_names=['out'],header=_MMA_HEADER,source=_MMA)


class PackedMatrix:
    def __init__(self,kind,shape,raw):
        if kind not in BLOCKS: raise ValueError(f'unsupported GGUF expert type {kind}')
        _,block,size=BLOCKS[kind]; self.shape=tuple(shape); self.group=_GROUP[kind]
        if len(shape)!=3 or min(shape)<=0 or shape[-1]%block or shape[-1]%64:
            raise ValueError(f'invalid {BLOCKS[kind][0]} expert shape {shape}')
        data=np.ascontiguousarray(raw).view(np.uint8).reshape(-1); count=prod(shape)
        if len(data)!=count//block*size: raise ValueError('GGUF expert payload size mismatch')
        if len(data)%8: data=np.pad(data,(0,8-len(data)%8))
        grid,inverse,self.lut=_tables(kind)
        labels,self.scales=_pack_kernel()(inputs=[mx.array(data.view('<u8')),grid,inverse],
            template=[('Q',kind),('B',block),('BYTES',size),('GS',self.group)],
            grid=(count//8,1,1),threadgroup=(128,1,1),output_shapes=[(count//8,),(count//self.group,)],
            output_dtypes=[mx.uint32,mx.float32])
        self.weight=labels.view(mx.uint64); mx.eval(self.weight,self.scales,self.lut)

    def project(self,x,ids,src,dst,*,gate=False):
        """Internal: ids, source rows and destination permutation from fused_route/_route_ops."""
        _,n,k=self.shape; r=ids.size
        if gate and n%2: raise ValueError('gate/up requires two equal row banks')
        n=n//2 if gate else n
        if (any(i.dtype!=mx.int32 or i.shape!=(r,) for i in (ids,src,dst)) or x.ndim!=2 or x.shape[1]!=k
                or x.dtype not in (mx.bfloat16,mx.float16,mx.float32) or (not gate and x.shape[0]!=r)):
            raise ValueError('invalid routed matrix inputs')
        if not r: return mx.zeros((0,n),mx.float32)
        return _project_kernel()(inputs=[x,self.weight,self.scales,self.lut,ids,src,dst],
            template=[('R',r),('GATE',gate),('N',n),('K',k),('GS',self.group),('XT',x.dtype)],
            grid=(((n+7)//8)*32,r,1),threadgroup=(32,1,1),output_shapes=[(r,n)],output_dtypes=[mx.float32])[0]


class PackedMoE(nn.Module):
    def __init__(self,gate_up,down,top_k=8,route_scale=8.0):
        super().__init__(); e,n,k=gate_up.shape
        if n%2 or down.shape!=(e,k,n//2) or not 0<top_k<=e: raise ValueError('incompatible expert matrices')
        self.gate_weight=mx.zeros((e,k)); self.e_score_correction_bias=mx.zeros((e,))
        self.top_k=top_k; self.route_scale=route_scale
        self.__dict__['_gu']=gate_up; self.__dict__['_down']=down

    def __call__(self,x,speculative_verify=False):
        from mlx_dspark.inkling_kernels import ROUTE_MAX_THREADS, fused_route, _route_ops
        from mlx_vlm.models.inkling2.language import _combine_routes
        b,t,h=x.shape; n=b*t; e=self.gate_weight.shape[0]; k=self.top_k
        logits=(self.gate_weight.astype(mx.float32)@x.astype(mx.float32).reshape(n,h,1)).reshape(n,e)
        route=fused_route if n*e<=ROUTE_MAX_THREADS else _route_ops
        ids,src,order,weights=route(logits,self.e_score_correction_bias,k,self.route_scale)
        a=self._gu.project(x.reshape(n,h),ids,src,order,gate=True)
        z=self._down.project(a,ids,src,order).reshape(b,t,k,h).astype(x.dtype)
        return _combine_routes(z,weights.reshape(b,t,k))
