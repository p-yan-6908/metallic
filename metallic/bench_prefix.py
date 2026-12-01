"""Repeated document QA: measure end-to-end reuse vs ordinary and matched-split cold prefill."""
import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path
from importlib.metadata import version

import mlx.core as mx
from mlx_dspark.generate import encode_prompt,speculative_generate

from .inkling import attention_kernel
from .prefix import PrefixMemo, preamble_boundary
from .resident import ResidentDraft
from .spec import TARGET,open_pair
from .timing import device_info

DOC=Path(__file__).resolve().parent.parent/'tests/harbor-notes.txt'
QUESTIONS={'mean':'What was the Monday mean clarity at Alder Dock?',
           'rain':'How much rain was recorded on Tuesday morning?',
           'missing':'Was water clarity measured on Tuesday?'}


def run(a):
    if min(a.prefix_tokens,a.tokens,a.trials,a.mib)<1: raise ValueError('positive prefix, budget and trials required')
    t,tok,raw,_,lookup,path=open_pair(a.model); d=ResidentDraft(raw)
    doc=a.preamble.read_text(encoding='utf-8')+'\n\n'; prompts={k:doc+q for k,q in QUESTIONS.items()}
    if a.auto or a.native_chunks:
        from mlx_dspark.generate import _target_chunk
        a.prefix_tokens=preamble_boundary(lambda s:encode_prompt(tok,s),doc)
        if a.native_chunks: a.prefix_tokens=a.prefix_tokens//_target_chunk(t)*_target_chunk(t)
        if not a.prefix_tokens: raise ValueError('no complete shared chunk; use a longer preamble')
    ref=encode_prompt(tok,next(iter(prompts.values())))[:a.prefix_tokens]
    if any(len(s:=encode_prompt(tok,text))<=a.prefix_tokens or s[:a.prefix_tokens]!=ref for text in prompts.values()):
        raise ValueError('document is too short for the specified shared boundary')
    memo=PrefixMemo(t.make_cache,d.make_ctx_cache,tokens=a.prefix_tokens,mib=a.mib)
    split=PrefixMemo(t.make_cache,d.make_ctx_cache,tokens=a.prefix_tokens,mib=0)
    def step(mode,text):
        mx.synchronize(); start=time.perf_counter()
        ids=encode_prompt(tok,text)
        obj=PrefixMemo(t.make_cache,d.make_ctx_cache,tokens=a.prefix_tokens,mib=a.mib) if mode=='fill' else {'memo':memo,'split':split,'ordinary':None}[mode]
        kwargs=obj.plan(ids) if obj else {}
        r=speculative_generate(t,tok,d,prompt_ids=ids,temperature=0,tree=None,lookup_drafts=lookup,
                               max_draft_tokens=4,max_new_tokens=a.tokens,**kwargs)
        mx.synchronize(); wall=time.perf_counter()-start
        return dict(wall_ms=1000*wall,setup_prefill_ms=1000*(wall-r.decode_seconds),runner_prefill_ms=1000*r.prefill_seconds,
                    decode_ms=r.decode_seconds*1000,reused=obj.last_reused if obj else 0,retained=obj.nbytes if obj else 0,
                    prompt_tokens=len(ids),generated=r.num_tokens,ids_sha256=hashlib.sha256(json.dumps(r.token_ids).encode()).hexdigest())
    out=dict(env=device_info(),runner=version('mlx-dspark'),revision=path.name,cap=4,lookup=lookup,prefix=a.prefix_tokens,mib=a.mib,
             tokens=a.tokens,trials=a.trials,document_sha256=hashlib.sha256(doc.encode()).hexdigest(),samples=[])
    with attention_kernel(t.model.language_model):
        # Bring up the model and JIT for all three paths, recording the actual miss/copy cost separately.
        out['warmup']={m:step(m,doc+'Which bucket is used?') for m in ('ordinary','split','memo')}
        if memo.nbytes==0: raise RuntimeError(f'no snapshot stored; need {memo.last_required/2**20:.1f} MiB')
        rng=random.Random(65)
        for n in range(a.trials):
            for name,text in prompts.items():
                order=['ordinary','split','memo','fill']; rng.shuffle(order)
                for m in order:
                    rec=step(m,text); out['samples'].append(dict(trial=n+1,prompt=name,mode=m,**rec))
                    print(n+1,name,m,round(rec['wall_ms']),'ms, reused',rec['reused'],flush=True)
                    if rec['reused']!=(a.prefix_tokens if m=='memo' else 0): raise AssertionError('unexpected prefix cache state')
        # An edit in the *cached* token range must miss, and the next use of the edited text can hit.
        other=('A notice about rail timetables. '+doc)+QUESTIONS['rain']
        miss=step('memo',other); hit=step('memo',other); fresh=step('split',other)
        if miss['reused'] or hit['reused']!=a.prefix_tokens or len({x['ids_sha256'] for x in (miss,hit,fresh)})!=1:
            raise AssertionError('prefix edit invalidation or restored output mismatch')
        out['edit_check']={'miss':miss,'hit':hit,'split':fresh}
    refs={(x['trial'],x['prompt'],x['mode']):x['ids_sha256'] for x in out['samples']}; out['summary']={}
    for m in ('ordinary','split','fill','memo'):
        rows=[s for s in out['samples'] if s['mode']==m]
        stats={k:statistics.mean(statistics.median(s[k] for s in rows if s['prompt']==p) for p in prompts)
               for k in ('wall_ms','setup_prefill_ms','decode_ms')}
        out['summary'][m]=dict(**stats,pairs=len(rows),exact_vs_split=sum(x['ids_sha256']==refs[x['trial'],x['prompt'],'split'] for x in rows),
                               exact_vs_ordinary=sum(x['ids_sha256']==refs[x['trial'],x['prompt'],'ordinary'] for x in rows))
    if a.json: Path(a.json).write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out['summary'],indent=2),flush=True)
    if out['summary']['memo']['exact_vs_split']!=len(rows): raise AssertionError('restored tokens differ from fresh prefill with same chunking')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--model',default=TARGET); p.add_argument('--preamble',type=Path,default=DOC)
    group=p.add_mutually_exclusive_group(); group.add_argument('--native-chunks',action='store_true')
    group.add_argument('--auto',action='store_true',help='derive the shared token boundary from the document')
    p.add_argument('--prefix-tokens',type=int,default=192); p.add_argument('--mib',type=int,default=128)
    p.add_argument('--tokens',type=int,default=16); p.add_argument('--trials',type=int,default=3); p.add_argument('--json'); run(p.parse_args())
