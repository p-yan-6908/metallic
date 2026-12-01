"""Fit a head-only LoRA to actual frozen Inkling features. Offline; no checkpoint writes."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import mlx.core as mx

from .loss import cross_entropy
from .head_adapter import save_adapter
from .projection import head
from .wide_head import wide_head
from .spec import TARGET,offline_snapshot
from .supervised import prepare_rows
from .timing import device_info,interleaved


def teacher_force(prefix,completion):
    """Teacher-force exactly the supplied continuation IDs; no implicit EOS or prompt loss."""
    if not prefix or not completion: raise ValueError('nonempty prompt and tokenized completion required')
    return list(prefix)+list(completion[:-1]), [-100]*(len(prefix)-1)+list(completion)


def load_features(model,records,preamble,max_rows):
    path=offline_snapshot(model)
    from mlx_dspark.load import load_target
    from mlx_dspark.generate import encode_prompt
    target,tok=load_target(str(path),require_tap=False)
    lm=target.model.language_model
    vocab=int(lm.config.unpadded_vocab_size); w=lm.lm_head.weight[:vocab]
    if w.dtype!=mx.bfloat16 or w.ndim!=2: raise ValueError('expected the released dense BF16 output head')
    mx.eval(w); times=[]; batches=[]; rows=[]
    for rec in records:
        prefix=encode_prompt(tok,preamble+rec['prompt']); answer=tok.encode(rec['completion'],add_special_tokens=False)
        if any(y<0 or y>=vocab for y in answer): raise ValueError('completion token outside the released unpadded vocabulary')
        ids,labels=teacher_force(prefix,answer)
        if len(ids)>max_rows: raise ValueError(f'example has {len(ids)} rows, over --max-rows {max_rows}; not silently truncating it')
        mx.synchronize(); start=time.perf_counter()
        # Full causal context for every row, through all repeated layer visits and the final norm.
        # Only the output head is trained. No inference-only approximation to the hidden states.
        x=mx.stop_gradient(lm.model(mx.array([ids],mx.int32),cache=lm.make_cache())[0]).astype(mx.bfloat16)
        y=mx.array(labels,mx.int32); mx.eval(x,y); mx.synchronize()
        if x.shape!=(len(ids),w.shape[1]): raise ValueError('unexpected final hidden shape')
        times.append(1000*(time.perf_counter()-start)); batches.append((x,y)); rows.append({'input':len(ids),'answer':len(answer)})
    return w,batches,float(lm.config.final_logit_softcapping or 0.),path.name,rows,times


def narrow(x,w):
    return (mx.default_device()==mx.gpu and mx.metal.is_available() and mx.device_info().get('device_name')=='Apple M1 Max'
            and w.dtype==x.dtype==mx.bfloat16 and 1<=x.shape[0]<=16 and w.shape[1]%256==0)


def real_step(cap,lr,stream=False,*,kind=None,split=1):
    """The released head uses FP32 accumulation and pre-softcap output. Adapter is FP32 too."""
    project=head if stream or kind=='stream' else None
    if kind=='stock':
        from mlx_dspark.inkling_kernels import head_f32
        project=head_f32
    if kind=='mma': project=lambda x,w:wide_head(x,w,split)
    def objective(a,b,w,x,y):
        xf=x.astype(mx.float32)
        base=project(x,w) if project else xf @ w.T
        logits=base+(xf@a)@b
        return cross_entropy(logits,y,cap).sum()/mx.maximum(((y>=0)&(y<logits.shape[-1])).sum(),1)
    vg=mx.value_and_grad(objective,argnums=(0,1))
    @mx.compile
    def step(a,b,w,x,y):
        loss,(ga,gb)=vg(a,b,w,x,y)
        return a-lr*ga,b-lr*gb,loss
    return step


def run(opt):
    if min(opt.rank,opt.steps,opt.repeats,opt.inner,opt.max_rows)<1 or not math.isfinite(opt.lr) or opt.lr<=0: raise ValueError('invalid training parameters')
    if opt.save and (opt.benchmark or opt.save.exists() or opt.save.suffix!='.npz'): raise ValueError('--save needs a new adapter.npz (not during --benchmark)')
    records=json.loads(opt.data.read_text(encoding='utf-8'))
    if not isinstance(records,list) or not records or not all(isinstance(r,dict) and all(isinstance(r.get(k),str) and r[k] for k in ('prompt','completion')) for r in records):
        raise ValueError('expected a JSON list of nonempty prompt/completion strings')
    preamble=opt.preamble.read_text(encoding='utf-8')+'\n\n' if opt.preamble else ''
    w,bs,cap,revision,rows,feature_ms=load_features(opt.model,records,preamble,opt.max_rows)
    v,k=w.shape; plans=[prepare_rows(y,v,bucket=1) for _,y in bs]
    stream_ok=[narrow(x[:p.targets.size],w) for (x,_),p in zip(bs,plans)]
    auto_modes=['mma1' if ok and w.shape==(200058,2304) and 5<=p.valid<=7 else 'stock' if ok else 'compact' for p,ok in zip(plans,stream_ok)]
    need_promoted=opt.benchmark or opt.mode in ('dense','compact') or not all(stream_ok)
    w32=w.astype(mx.float32) if need_promoted else None
    mx.random.seed(725); a0=mx.random.normal((k,opt.rank))*0.005; b0=mx.zeros((opt.rank,v)); mx.eval(a0,b0)
    if w32 is not None: mx.eval(w32)
    # The dense baseline gets a pre-promoted weight outside the timer. No arm caches logits.
    dense=real_step(cap,opt.lr)
    kernels={'stream':real_step(cap,opt.lr,stream=True),'stock':real_step(cap,opt.lr,kind='stock')}
    kernels.update({f'mma{s}':real_step(cap,opt.lr,kind='mma',split=s) for s in (1,2,4,8)})
    def trainer(mode):
        state=[a0,b0]; i=0
        def tick():
            nonlocal i
            pos=i%len(bs); i+=1; x,y=bs[pos]
            if mode!='dense': x,y=plans[pos].take(x)
            selected=auto_modes[pos] if mode=='auto' else mode
            use=selected in kernels and stream_ok[pos]
            aa,bb,loss=(kernels[selected] if use else dense)(*state,w if use else w32,x,y)
            state[:]=[aa,bb]; return aa,bb,loss
        return tick
    report=dict(env=device_info(),revision=revision,data_sha256=hashlib.sha256(opt.data.read_bytes()).hexdigest(),
                preamble_sha256=hashlib.sha256(preamble.encode()).hexdigest(),head=[v,k],rank=opt.rank,softcap=cap,lr=opt.lr,
                examples=rows,frozen_feature_ms=feature_ms,stream_eligible=stream_ok,auto_methods=auto_modes,built_fp32_weight=need_promoted,promoted_control_bytes=v*k*4,
                workload='head-only FP32 pre-softcap LoRA SGD on final hidden states from frozen Inkling; no base-logit reuse')
    if opt.benchmark:
        modes=['dense','compact','stock','mma1']+(['mma2','mma4','mma8','stream'] if opt.sweep else [])
        steps=[trainer(m) for m in modes]; errors={m:[0.]*3 for m in modes[1:]}
        for _ in range(2*len(bs)):
            ref=steps[0]()
            for name,g in zip(modes[1:],steps[1:]):
                for j,(p,q) in enumerate(zip(ref,g())):
                    errors[name][j]=max(errors[name][j],mx.max(mx.abs(p-q)).item())
                    if not mx.allclose(p,q,atol=2e-5,rtol=2e-4).item(): raise ArithmeticError(f'{name} update diverged: {errors[name]}')
        report['max_abs_diff_a_b_loss']=errors
        report['step_ms']=interleaved({m:trainer(m) for m in modes},opt.repeats,opt.inner)
        print('actual head SGD ms/step:',{m:round(s['median_ms'],3) for m,s in report['step_ms'].items()},flush=True)
    else:
        update=trainer(opt.mode)
        for _ in range(opt.steps): aa,bb,loss=update(); mx.eval(aa,bb,loss)
        report['steps']=opt.steps; report['last_loss']=float(loss.item())
        if not math.isfinite(report['last_loss']): raise ArithmeticError('nonfinite adapter loss')
        if opt.save: save_adapter(opt.save,revision,aa,bb)
        print(f'{opt.steps} actual head updates, final minibatch loss {report["last_loss"]:.5f}')
    if opt.json: opt.json.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--model',default=TARGET); p.add_argument('--data',type=Path,required=True)
    p.add_argument('--preamble',type=Path); p.add_argument('--max-rows',type=int,default=1024); p.add_argument('--rank',type=int,default=8)
    p.add_argument('--lr',type=float,default=.002); p.add_argument('--steps',type=int,default=6); p.add_argument('--mode',choices=['auto','dense','compact','stream','stock','mma1','mma2','mma4','mma8'],default='auto')
    p.add_argument('--sweep',action='store_true',help='also time the scalar and split-K ablations')
    p.add_argument('--benchmark',action='store_true'); p.add_argument('--repeats',type=int,default=7); p.add_argument('--inner',type=int,default=3)
    p.add_argument('--json',type=Path); p.add_argument('--save',type=Path); run(p.parse_args())
