"""Select a tested DSpark verify policy. No runtime probing or global configuration writes."""
import math
import statistics


def choose(report, *, env, revision, runner_version, margin=0.03, match='greedy'):
    """Return (cap, use_metallic); cap 0 is plain greedy. Reject partial/stale profiles.

    Require three repeats, complete coverage and identical generated IDs against
    greedy (default), or against stock DSpark at the same cap on every prompt. Differences under `margin` prefer unmodified target arithmetic.
    This is an empirical gate, not a proof for new prompts.
    """
    if match not in ('greedy','stock-dspark'): raise ValueError('unknown comparison target')
    if (report.get('checkpoint')!=revision or report.get('mlx_dspark')!=runner_version
            or not report.get('bundled_head') or report.get('greedy_temperature')!=0
            or any(report.get('env',{}).get(k)!=env.get(k) for k in ('device','mlx','system'))):
        raise ValueError('profile differs in checkpoint, runtime, device, system, or decoding configuration; recalibrate')
    trials=report.get('trials',0); prompts=set(report.get('prompt_sha256',{}))
    if not isinstance(trials,int) or trials<3 or not prompts or 'summary' not in report:
        raise ValueError('need a completed profile with at least 3 trials and representative prompts')
    cases={}
    for s in report.get('samples',[]):
        c,m=s['cap'],s['metallic']
        if type(c) is not int or not 0<=c<=7 or type(m) is not bool or (c==0 and m):
            raise ValueError('invalid profile case')
        cases.setdefault((c,m),{}).setdefault(s['prompt'],[]).append(s)
    rates={}
    for case,groups in cases.items():
        if set(groups)!=prompts: continue
        med=[]
        for prompt,samples in groups.items():
            trial_ids=set(range(1,trials+1))
            if len(samples)!=trials or {s['trial'] for s in samples}!=trial_ids: break
            if match=='greedy' or case[0]==0:
                if any(s['first_diff_vs_greedy'] is not None for s in samples): break
            else:
                control=cases.get((case[0],False),{}).get(prompt,[])
                if len(control)!=trials or {s['trial'] for s in control}!=trial_ids: break
                hashes={s.get('ids_sha256') for s in [*samples,*control]}
                if len(hashes)!=1 or not all(isinstance(h,str) and len(h)==64 for h in hashes): break
            vs=[s['decode_tok_s'] for s in samples]
            if any(not isinstance(v,(float,int)) or not math.isfinite(v) or v<=0 for v in vs): break
            med.append(statistics.median(vs))
        if len(med)==len(prompts): rates[case]=statistics.mean(med)
    if (0,False) not in rates: raise ValueError('missing passing greedy control')
    winner=max(rates,key=rates.get)
    near=[c for c,r in rates.items() if r*(1+margin)>=rates[winner]]
    return min(near,key=lambda c:(c[1], c[0]!=0, -rates[c]))
