"""Train a low-rank adapter for a frozen vocabulary head, or benchmark its entire SGD step."""
import argparse
import json
import math
import time
from pathlib import Path

import mlx.core as mx

from .loss import cross_entropy, reference
from .timing import device_info, interleaved
from .supervised import prepare_rows


def make_step(*, fused=True, softcap=0.0, lr=0.1, cached_base=False, fused_adapter=False):
    loss_fn=cross_entropy if fused else reference
    def objective(a,b,w,x,y):
        # FP32 master adapter weights; base forward and the low-rank products are BF16.
        # In cached mode the third input is the exact frozen contribution for this batch.
        base=w if cached_base else x @ w.T
        hidden=x @ a.astype(x.dtype)
        if fused_adapter:
            from .adapter import lora_add
            logits=lora_add(base,hidden,b.astype(x.dtype))
        else:
            logits=base + hidden @ b.astype(x.dtype)
        losses=loss_fn(logits,y,softcap)
        valid=((y>=0)&(y<logits.shape[-1])).sum()
        return losses.sum()/mx.maximum(valid,1)
    vg=mx.value_and_grad(objective,argnums=(0,1))
    @mx.compile
    def step(a,b,w,x,y):
        loss,(da,db)=vg(a,b,w,x,y)
        return a-lr*da,b-lr*db,loss
    return step


def cache_frozen_logits(weight, batches, budget_mib):
    """All-or-nothing immutable base contribution. Never cache adapter logits or gradients.

    Keep per-minibatch shapes identical to the uncached matmul (including the tail).
    Reject the plan BEFORE allocating if its BF16 payload exceeds the opt-in budget.
    """
    if not isinstance(budget_mib,int) or budget_mib<0: raise ValueError('cache MiB must be a nonnegative integer')
    if weight.ndim!=2 or weight.dtype!=mx.bfloat16: raise ValueError('expected frozen BF16 weight[V,K]')
    if any(x.ndim!=2 or x.dtype!=weight.dtype or x.shape[1]!=weight.shape[1] for x,_ in batches):
        raise ValueError('expected matching BF16 minibatches')
    nbytes=sum(x.shape[0] for x,_ in batches)*weight.shape[0]*weight.itemsize
    plan={'requested_mib':budget_mib,'required_bytes':nbytes,'allocated_bytes':0,'build_ms':0.}
    if budget_mib==0 or nbytes>budget_mib*2**20: return None,plan
    mx.synchronize(); started=time.perf_counter()
    values=[]
    for x,_ in batches:
        value=x @ weight.T
        mx.eval(value)  # bound temporary work to one batch, as in training
        values.append(value)
    mx.synchronize(); plan.update(allocated_bytes=nbytes,build_ms=(time.perf_counter()-started)*1000)
    return values,plan


def run(args):
    mx.random.seed(args.seed)
    if min(args.rank,args.rows,args.steps,args.repeats,args.inner,args.hidden,args.vocab)<1: raise ValueError('dimensions and counts must be positive')
    if args.save and (Path(args.save).suffix!='.npz' or Path(args.save).exists()):
        raise ValueError('--save must name a new .npz file; refusing to overwrite existing data')
    if args.data:
        data=mx.load(args.data)
        w,x,y=(data[name] for name in ('weight','hidden','targets'))
        if w.ndim!=2 or x.ndim!=2 or y.ndim!=1 or x.shape[0]!=y.size or w.shape[1]!=x.shape[1] or not y.size:
            raise ValueError('need weight[V,K], hidden[T,K], targets[T]')
        if y.dtype not in (mx.int32,mx.int64): raise TypeError('targets must be int32 or int64 class IDs')
        w=w.astype(mx.bfloat16); x=x.astype(mx.bfloat16)
        if y.dtype==mx.int64: y=mx.where((y>=0)&(y<w.shape[0]),y,-100).astype(mx.int32)
    else:
        w=(mx.random.normal((args.vocab,args.hidden))*args.hidden**-0.5).astype(mx.bfloat16)
        x=mx.random.normal((args.rows*4,args.hidden),dtype=mx.bfloat16)
        y=mx.random.randint(0,args.vocab,(x.shape[0],))
    v,k=w.shape
    a=mx.random.normal((k,args.rank))*0.02; b=mx.zeros((args.rank,v))
    batches=[(x[i:i+args.rows],y[i:i+args.rows]) for i in range(0,x.shape[0],args.rows)]
    compact_rows=getattr(args,'compact_supervised',False); bucket=getattr(args,'row_bucket',8)
    fraction=getattr(args,'synthetic_supervised',1.)
    if not 0<=fraction<=1 or bucket<1: raise ValueError('require supervised fraction in [0,1] and positive bucket')
    if fraction!=1:
        if args.data: raise ValueError('--synthetic-supervised is only for synthetic workloads')
        # Interleave masked and supervised positions; exactly floor(m*fraction) valid per batch.
        batches=[(xx,mx.where(mx.argsort(mx.random.uniform(shape=(yy.size,)))<int(yy.size*fraction),yy,-100)) for xx,yy in batches]
    if compact_rows and getattr(args,'base_cache_mib',0): raise ValueError('choose row compaction or the fixed base-logit cache in this CLI')
    mx.eval(w,a,b,batches)
    plans=None; row_report=None
    if compact_rows:
        mx.synchronize(); clock=time.perf_counter(); plans=[prepare_rows(yy,v,bucket) for _,yy in batches]
        mx.eval([p.targets for p in plans],*[p.indices for p in plans if p.indices is not None]); mx.synchronize()
        row_report={'total_rows':sum(p.total for p in plans),'supervised_rows':sum(p.valid for p in plans),
                    'projected_rows':sum(p.targets.size for p in plans),'bucket':bucket,'setup_ms':1000*(time.perf_counter()-clock)}
    budget=getattr(args,'base_cache_mib',0)
    if budget<0: raise ValueError('--base-cache-mib must be >= 0')
    # A one-pass job cannot reuse a stored base contribution.
    use_budget=budget if args.benchmark or args.steps>len(batches) else 0
    cache,plan=cache_frozen_logits(w,batches,use_budget)
    if budget:
        print(f'base logit cache: {plan["allocated_bytes"]/2**20:.1f} MiB resident; '
              f'{plan["required_bytes"]/2**20:.1f} MiB would cover all batches; build {plan["build_ms"]:.2f} ms')
    def trainer(fn,base_cache=None,*,compact=None):
        state=[a,b]; index=0
        def tick():
            nonlocal index
            batch=index%len(batches); xx,yy=batches[batch]; index+=1
            if compact:
                p=plans[batch] if compact=='planned' else prepare_rows(yy,v,bucket)
                xx,yy=p.take(xx)
            base=w if base_cache is None else base_cache[batch]
            aa,bb,loss=fn(*state,base,xx,yy); state[:]=[aa,bb]
            return aa,bb,loss
        return tick
    custom=make_step(softcap=args.softcap,lr=args.lr)
    if args.benchmark:
        if args.save: raise ValueError('--save is for training, not benchmarking')
        stock=make_step(fused=False,softcap=args.softcap,lr=args.lr)
        # Check several actual parameter updates, not just a scalar loss.
        t,u=trainer(stock),trainer(custom)
        for _ in range(4):
            for p,q in zip(t(),u()):
                if not mx.allclose(p,q,rtol=1e-3,atol=2e-5).item(): raise ArithmeticError('adapter trajectory mismatch')
        calls={'mlx_compiled':trainer(stock),'metallic':trainer(custom)}
        if cache is not None:
            cached=make_step(softcap=args.softcap,lr=args.lr,cached_base=True)
            control,trial=trainer(custom),trainer(cached,cache)
            for _ in range(min(2*len(batches)+1,16)):
                if not all(mx.array_equal(p,q).item() for p,q in zip(control(),trial())):
                    raise ArithmeticError('cached base changes loss or adapter updates')
            calls['metallic_cached']=trainer(cached,cache)
        if getattr(args,'fuse_adapter',False):
            use_cache=cache is not None
            variant=make_step(softcap=args.softcap,lr=args.lr,cached_base=use_cache,fused_adapter=True)
            u,vv=trainer(custom),trainer(variant,cache)
            for _ in range(8):
                if not all(mx.allclose(p,q,rtol=1e-3,atol=2e-5).item() for p,q in zip(u(),vv())):
                    raise ArithmeticError('fused adapter failed numerical gate')
            calls['cached_fused' if use_cache else 'fused_adapter']=trainer(variant,cache)
        if plans:
            candidate=make_step(softcap=args.softcap,lr=args.lr,fused_adapter=getattr(args,'fuse_adapter',False))
            control,trial=trainer(custom),trainer(candidate,compact='planned')
            err=[0.]*3
            for _ in range(min(2*len(batches)+1,16)):
                expected,actual=control(),trial()
                for i,(p,q) in enumerate(zip(expected,actual)):
                    err[i]=max(err[i],mx.max(mx.abs(p-q)).item())
                    if not mx.allclose(p,q,rtol=.002,atol=3e-5).item(): raise ArithmeticError(f'compacted step mismatch: {err}')
            row_report['max_abs_diff_a_b_loss']=err
            calls['compact_planned']=trainer(candidate,compact='planned')
            calls['compact_including_plan']=trainer(candidate,compact='online')
        res=interleaved(calls,args.repeats,args.inner)
        if cache is not None:
            saving=res['metallic']['median_ms']-res['metallic_cached']['median_ms']
            plan['break_even_steps']=math.ceil(plan['build_ms']/saving) if saving>0 else None
        out={'env':device_info(),'workload':'frozen-head LoRA SGD; forward+loss+backward+update',
             'synthetic':not bool(args.data),'hidden':k,'vocab':v,'rank':args.rank,'batch_rows':args.rows,
             'seed':args.seed,'lr':args.lr,'softcap':args.softcap,'results':res}
        print(json.dumps({key:round(value['median_ms'],3) for key,value in res.items()}),'ms/step')
        out['base_cache']=plan
        if row_report: out['row_compaction']=row_report
        if args.json: Path(args.json).write_text(json.dumps(out,indent=2)+'\n')
    else:
        tick=trainer(make_step(softcap=args.softcap,lr=args.lr,cached_base=cache is not None,
                               fused_adapter=getattr(args,'fuse_adapter',False)),cache,compact='planned' if plans else None)
        for _ in range(args.steps): aa,bb,loss=tick(); mx.eval(aa,bb,loss)
        print(f'{args.steps} SGD steps, final minibatch loss={loss.item():.6f}')
        if args.save: mx.savez(args.save,a=aa,b=bb)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',help='optional NPZ with frozen weight[V,K], hidden[T,K], targets[T]; otherwise synthetic')
    ap.add_argument('--save',help='where to save adapter arrays a,b as NPZ (base never overwritten)')
    ap.add_argument('--fuse-adapter',action='store_true',help='experimental BF16 residual + rank 4/8/16 projection in one kernel')
    ap.add_argument('--compact-supervised',action='store_true',help='only run the vocabulary head on supervised rows (does not skip transformer context)')
    ap.add_argument('--row-bucket',type=int,default=8,help='pad valid row count up to this multiple to limit compiled shapes')
    ap.add_argument('--synthetic-supervised',type=float,default=1.,help='fraction of non-ignored targets in each synthetic minibatch')
    ap.add_argument('--base-cache-mib',type=int,default=0,help='budget for precomputed frozen BF16 base logits on repeated fixed minibatches; 0 disables')
    ap.add_argument('--benchmark',action='store_true'); ap.add_argument('--rows',type=int,default=128)
    ap.add_argument('--hidden',type=int,default=256); ap.add_argument('--vocab',type=int,default=32768)
    ap.add_argument('--rank',type=int,default=8); ap.add_argument('--steps',type=int,default=10)
    ap.add_argument('--lr',type=float,default=0.1); ap.add_argument('--seed',type=int,default=77)
    ap.add_argument('--softcap',type=float,default=30.0); ap.add_argument('--repeats',type=int,default=9)
    ap.add_argument('--inner',type=int,default=4); ap.add_argument('--json'); run(ap.parse_args())
