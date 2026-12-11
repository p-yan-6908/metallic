"""Offline, paired real-checkpoint A/B. Compare caps and verify kernels, not guesses/s."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
from importlib.metadata import version

from .timing import device_info
from .inkling import attention_kernel

TARGET='thinkingmachines/Inkling-2-Mini'
GGUF_REPO='ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF'
PROMPTS={
    'code':'Write a Python function to merge two sorted lists without sorting the result again. Include a short test.',
    'chat':'Why is the sky blue on a clear day? Explain it to a curious teenager.',
    'math':'Compute the sum of all multiples of three from 1 through 300. Show your calculation.',
}


def first_difference(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y), None if len(a)==len(b) else min(len(a),len(b)))


def offline_snapshot(model):
    # Explicitly offline; no downloading external DFlash, no remote code and no wiring pages.
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
    from huggingface_hub import snapshot_download
    path=Path(model).expanduser()
    required=('hf_quant_config.json','mtp.safetensors','config.json','model.safetensors.index.json')
    if not path.is_dir():
        cached=Path(snapshot_download(model,local_files_only=True))
        # Some offline cache managers return a partial hidden snapshot lacking
        # mixed-expert quant metadata. Prefer the requested snapshot when complete.
        choices=[cached]+sorted((p for p in cached.parent.iterdir() if p.is_dir() and not p.name.startswith('.')), reverse=True)
        path=next((p for p in choices if all((p/f).is_file() for f in required)),cached)
    if not all((path/f).is_file() for f in required):
        raise ValueError('incomplete released checkpoint (need mixed-expert hf_quant_config.json and bundled head); pass a complete local --model path')
    print(f'using local snapshot {path.name}',flush=True)
    config=json.loads((path/'config.json').read_text())
    if config.get('model_type')!='inkling2_loop' or not (path/'mtp.safetensors').is_file():
        raise ValueError('expected an Inkling 2 Loop checkpoint with bundled mtp.safetensors')
    return path


def open_pair(model):
    path=offline_snapshot(model)
    from importlib import import_module
    from mlx_dspark.load import load_target,load_drafter,resolve_drafter_window,lookup_drafts_default
    C=import_module('mlx_dspark.calibrate')
    target,tok=load_target(str(path),require_tap=True)
    drafter,_=load_drafter(str(path))
    drafter.ctx_window=resolve_drafter_window(None,TARGET)
    C.apply_small_m(target,drafter,target_repo=TARGET,drafter_repo=TARGET)
    C.apply_sdpa_split(target,target_repo=TARGET)
    C.apply_multirow_attn(target,drafter)
    C.apply_wide_gemm(target,drafter,target_repo=TARGET)
    C.apply_cpu_split(target,drafter,target_repo=TARGET)
    default=C.static_cap(target,drafter,mode='dspark',target_repo=TARGET,drafter_repo=TARGET)
    return target,tok,drafter,default,lookup_drafts_default(TARGET),path


def run(a):
    if min(a.trials,a.tokens)<1 or any(not 1<=c<=7 for c in a.caps):
        raise ValueError('positive trials/tokens and caps 1..7 required')
    target,tok,drafter,default,lookup,path=open_pair(a.model)
    from mlx_dspark.generate import greedy_generate,speculative_generate
    from mlx_dspark.calibrate import static_tree
    caps=list(dict.fromkeys(([default] if a.include_default else [])+a.caps))
    if not caps: raise ValueError('no DSpark caps selected')
    trees={c:static_tree(target,drafter,setting='auto',target_repo=TARGET,drafter_repo=TARGET,cap=c,mode='dspark') for c in caps}
    prompts=json.loads(Path(a.prompts).read_text()) if a.prompts else PROMPTS
    if not prompts or not isinstance(prompts,dict) or not all(isinstance(p,str) for p in prompts.values()):
        raise ValueError('prompts file must contain {name: prompt string}')
    report={'env':device_info(),'mlx_dspark':version('mlx-dspark'),'checkpoint':path.name,'tokens':a.tokens,
            'trials':a.trials,'greedy_temperature':0,'bundled_head':True,'default_cap':default,'trees':trees,
            'lookup':lookup,'prompt_sha256':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in prompts.items()},'samples':[]}
    def call(prompt,cap,metal,n):
        with attention_kernel(target.model.language_model,enabled=metal) as wrapped:
            if cap==0: r=greedy_generate(target,tok,prompt,max_new_tokens=n)
            else: r=speculative_generate(target,tok,drafter,prompt,max_new_tokens=n,max_draft_tokens=cap,
                                         lookup_drafts=lookup,tree=trees[cap])
        return r,wrapped
    cases=[(0,False)]+[(c,m) for c in caps for m in ((False,True) if a.with_kernel else (False,))]
    print(f'default DSpark cap {default}; warming {len(cases)} paths (excluded)',flush=True)
    for c,m in cases: call('Return the first twelve square numbers in order.',c,m,12)
    refs={p:call(text,0,False,a.tokens)[0].token_ids for p,text in prompts.items()}
    rng=random.Random(92)
    for trial in range(a.trials):
        for name,text in prompts.items():
            order=list(cases); rng.shuffle(order)
            for c,m in order:
                r,wrapped=call(text,c,m,a.tokens)
                label='greedy' if not c else f'{"metallic" if m else "stock"}-{c}'
                first=first_difference(r.token_ids,refs[name]); ids=r.token_ids
                report['samples'].append({'trial':trial+1,'prompt':name,'case':label,'cap':c,'metallic':m,
                     'wrapped':wrapped,'decode_tok_s':r.decode_tokens_per_sec,'e2e_tok_s':r.tokens_per_sec,
                     'tokens':len(ids),'rounds':r.num_rounds,'tokens_per_round':r.mean_accept_len,
                     'first_diff_vs_greedy':first,'ids_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest()})
                print(f'{name} {label} {r.decode_tokens_per_sec:.1f} decode tok/s, first diff vs greedy: {first}',flush=True)
        if a.json: Path(a.json).write_text(json.dumps(report,indent=2)+'\n')
    # Gate recommendations on parity AND measured aggregate (equal prompt weighting).
    summary={}
    for label in dict.fromkeys(s['case'] for s in report['samples']):
        samp=[s for s in report['samples'] if s['case']==label]
        med=statistics.mean(statistics.median(s['decode_tok_s'] for s in samp if s['prompt']==name) for name in prompts)
        summary[label]={'mean_prompt_median_decode_tok_s':med,'matches_greedy':all(s['first_diff_vs_greedy'] is None for s in samp)}
    passing=[k for k,res in summary.items() if res['matches_greedy']]
    report['summary']=summary
    report['fastest_matching_tested_case']=max(passing,key=lambda k:summary[k]['mean_prompt_median_decode_tok_s']) if passing else None
    print(json.dumps(summary,indent=2),flush=True)
    if a.json: Path(a.json).write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',default=TARGET); ap.add_argument('--caps',nargs='*',type=int,default=[3,4,6]); ap.add_argument('--tokens',type=int,default=96)
    ap.add_argument('--include-default',action=argparse.BooleanOptionalAction,default=True,help='also benchmark the runner’s default cap')
    ap.add_argument('--trials',type=int,default=3); ap.add_argument('--with-kernel',action='store_true'); ap.add_argument('--prompts',help='JSON object {name: prompt}')
    ap.add_argument('--json'); run(ap.parse_args())
