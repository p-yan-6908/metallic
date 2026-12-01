"""Interleaved end-to-end repeats on the real checkpoint, with independent drafter bindings per arm."""
import argparse
import hashlib
import json
import random
import statistics
import time
from contextlib import ExitStack
from importlib.metadata import version
from pathlib import Path

import mlx.core as mx

from .inkling import attention_kernel
from .verify_head import verify_head
from .resident import ResidentDraft, ShortlistDraft, english_ids
from .bundle import bundled_attention
from .adaptive import PrefixCap, read_costs
from .spec import PROMPTS,TARGET,open_pair
from .timing import device_info


def run(a):
    if not 1<=a.cap<=7 or min(a.tokens,a.trials)<1: raise ValueError('invalid cap/tokens/trials')
    t,tok,first,_,lookup,path=open_pair(a.model)
    from mlx_dspark.generate import speculative_generate
    from mlx_dspark.load import load_drafter
    from mlx_dspark.calibrate import static_tree
    prompts=json.loads(Path(a.prompts).read_text()) if a.prompts else PROMPTS
    if not isinstance(prompts,dict) or not prompts or not all(isinstance(p,str) for p in prompts.values()): raise ValueError('invalid prompt set')
    arms=['v1','resident',*[f'short-{n}' for n in a.shortlist],*[f'english-{n}' for n in a.english]]
    if a.wide_head: arms.append('wide-head')
    if a.bundle: arms.append('bundle')
    costs=None
    if a.adaptive_costs:
        costs=read_costs(a.adaptive_costs,device_info(),path.name); arms.append('adaptive')
    if a.stock: arms.insert(0,'stock')
    def fresh():
        d,_=load_drafter(str(path)); d.ctx_window=first.ctx_window; return d
    # Separate frozen copies so an unmodified control cannot evict the resident fold.
    ds={'v1':first,'resident':ResidentDraft(fresh())}
    if a.stock: ds['stock']=fresh()
    if a.wide_head: ds['wide-head']=ds['resident']
    if a.bundle: ds['bundle']=ds['resident']
    if costs: ds['adaptive']=ds['resident']
    for n in a.english:
        ids=english_ids(path/'tokenizer.json',first.unpadded,n)
        ds[f'english-{n}']=ShortlistDraft(fresh(),n,ids=ids)
    for n in a.shortlist: ds[f'short-{n}']=ShortlistDraft(fresh(),n)
    tree=static_tree(t,first,setting='auto',target_repo=TARGET,drafter_repo=TARGET,cap=a.cap,mode='dspark')
    if tree is not None: raise ValueError('this comparison is for released Inkling greedy chains')
    lm=t.model.language_model
    out={'env':device_info(),'mlx_dspark':version('mlx-dspark'),'revision':path.name,'cap':a.cap,'tokens':a.tokens,'trials':a.trials,
         'prompt_sha256':{k:hashlib.sha256(p.encode()).hexdigest() for k,p in prompts.items()},'lookup':lookup,'samples':[]}
    def call(name,text,limit):
        d=ds[name]; head=d.markov_head; prior=head._fold_q
        with ExitStack() as stack:
            if name!='stock': stack.enter_context(attention_kernel(lm))
            if name=='wide-head': stack.enter_context(verify_head(lm))
            if name=='bundle': stack.enter_context(bundled_attention(lm))
            mx.synchronize(); start=time.perf_counter()
            ctrl=PrefixCap(costs,limit,initial=a.cap) if name=='adaptive' else None
            r=speculative_generate(t,tok,d,text,max_new_tokens=limit,max_draft_tokens=7 if ctrl else a.cap,cap_controller=ctrl,
                                   lookup_drafts=lookup,tree=None,temperature=0)
            mx.synchronize(); wall=time.perf_counter()-start
        return dict(decode_tok_s=r.decode_tokens_per_sec,wall_tok_s=r.num_tokens/wall,wall_ms=wall*1000,
                    num_tokens=r.num_tokens,rounds=r.num_rounds,tokens_per_round=r.mean_accept_len,
                    caps=ctrl.histogram if ctrl else None,fold_built=head._fold_q is not prior,ids_sha256=hashlib.sha256(json.dumps(r.token_ids).encode()).hexdigest())
    # Include cost of the very first request separately, then make the per-shape warmup comparable.
    out['warmup']={}
    for name in arms:
        out['warmup'][name]=call(name,'Name the planets in order from the sun.',12)
        print('warmed',name,flush=True)
    rng=random.Random(191)
    for trial in range(1,a.trials+1):
        for key,text in prompts.items():
            order=list(arms); rng.shuffle(order)
            for name in order:
                s=call(name,text,a.tokens); out['samples'].append(dict(trial=trial,prompt=key,arm=name,**s))
                print(trial,key,name,f'{s["decode_tok_s"]:.1f} tok/s, {s["wall_ms"]:.0f} ms, fold built={s["fold_built"]}',flush=True)
        if a.json: Path(a.json).write_text(json.dumps(out,indent=2)+'\n')
    refs={(s['trial'],s['prompt']):s['ids_sha256'] for s in out['samples'] if s['arm']=='v1'}
    out['summary']={}
    for arm in arms:
        ss=[s for s in out['samples'] if s['arm']==arm]
        stats={k:statistics.mean(statistics.median(s[k] for s in ss if s['prompt']==p) for p in prompts)
               for k in ('decode_tok_s','wall_tok_s','wall_ms','tokens_per_round')}
        out['summary'][arm]=dict(**stats,fold_builds=sum(s['fold_built'] for s in ss),pairs=len(ss),
            exact_vs_v1=sum(s['ids_sha256']==refs[s['trial'],s['prompt']] for s in ss))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out['summary'],indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--model',default=TARGET)
    ap.add_argument('--cap',type=int,default=4); ap.add_argument('--tokens',type=int,default=64); ap.add_argument('--trials',type=int,default=3)
    ap.add_argument('--wide-head',action='store_true')
    ap.add_argument('--adaptive-costs',help='also compare a fresh PrefixCap controller on each request')
    ap.add_argument('--english',type=int,nargs='*',default=[]); ap.add_argument('--bundle',action='store_true')
    ap.add_argument('--shortlist',type=int,nargs='*',default=[]); ap.add_argument('--stock',action='store_true'); ap.add_argument('--prompts'); ap.add_argument('--json'); run(ap.parse_args())
