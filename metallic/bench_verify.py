"""Price real transactional verify on fixed positions. Arms run on the same loaded checkpoint."""
import argparse
from contextlib import ExitStack, nullcontext
import json
from pathlib import Path
import random
import statistics
import time

import mlx.core as mx
from .inkling import attention_kernel
from .verify_head import verify_head
from .bundle import bundled_attention
from .moe import compiled_experts
from .spec import TARGET,open_pair
from .timing import device_info


def run(args):
    target,tok,drafter,_,_,path=open_pair(args.model)
    lm=target.model.language_model
    tap=list(drafter.config.target_layer_ids)
    cache=target.make_cache()
    ids=(list(tok.encode(target._BENCH_TEXT))*args.ctx)[:args.ctx]
    mx.eval(target.run(mx.array([ids]),cache,tap)[0]); mx.synchronize()
    out={'env':device_info(),'revision':path.name,'ctx':len(ids),'ms':{},'checks':{}}
    rng=random.Random(314)
    with ExitStack() as outer:
        outer.enter_context(attention_kernel(lm))
        # Reuse compiled modules across arms; toggle only layer references. This is
        # a local single-threaded harness, never global class or package mutation.
        orig=[layer.mlp for layer in lm.model.layers]
        if args.candidate=='compiled': outer.enter_context(compiled_experts(lm))
        mods=[layer.mlp for layer in lm.model.layers]
        def select(compiled):
            for layer,mod in zip(lm.model.layers,mods if compiled else orig): layer.mlp=mod
        for rows in args.rows:
            x=target._bench_rows(rows)
            def step():
                logits,fused=target.verify(x,cache,tap)
                mx.eval(logits,fused); target.reset_spec(); mx.synchronize()
                return logits,fused
            def activate(candidate):
                select(candidate and args.candidate=='compiled')
                if candidate and args.candidate=='head': return verify_head(lm)
                return bundled_attention(lm) if candidate and args.candidate=='bundle' else nullcontext()
            with activate(False): ref=step()
            with activate(True): test=step()
            checks={'logits_exact':mx.array_equal(ref[0],test[0]).item(),'taps_exact':mx.array_equal(ref[1],test[1]).item(),
                    'argmax_exact':mx.array_equal(mx.argmax(ref[0],axis=-1),mx.argmax(test[0],axis=-1)).item(),
                    'max_logit_error':mx.max(mx.abs(ref[0]-test[0])).item()}
            print('width',rows,checks,flush=True); out['checks'][rows]=checks
            samples={'v1':[],args.candidate:[]}
            for _ in range(args.trials):
                order=list(samples); rng.shuffle(order)
                for name in order:
                    with activate(name!='v1'):
                        t=time.perf_counter(); step(); samples[name].append((time.perf_counter()-t)*1000)
            print('ms',rows,{k:round(statistics.median(v),2) for k,v in samples.items()},flush=True)
            out['ms'][rows]=samples
    if args.json: Path(args.json).write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--model',default=TARGET); ap.add_argument('--ctx',type=int,default=128)
    ap.add_argument('--candidate',choices=['compiled','bundle','head'],default='compiled')
    ap.add_argument('--rows',type=int,nargs='+',default=[3,5,7]); ap.add_argument('--trials',type=int,default=7); ap.add_argument('--json'); run(ap.parse_args())
