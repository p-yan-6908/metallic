"""Offline greedy-temperature generation on the released Inkling 2 Mini + DSpark."""
import argparse
from contextlib import contextmanager, ExitStack
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time

from .adaptive import PrefixCap, read_costs
from .inkling import attention_kernel
from .verify_head import verify_head
from .head_adapter import adapted_readout,load_adapter
from .policy import choose
from .prefix import PrefixMemo, preamble_boundary
from .resident import ResidentDraft
from .spec import TARGET,open_pair
from .timing import device_info


@contextmanager
def decode_session(target,tok,drafter,*,cap,kernel,lookup,reuse_fold=True,costs=None,prefix_tokens=0,prefix_mib=128,wide=False,adapter=None):
    """One privately owned frozen pair. Only an explicitly enabled exact prompt prefix is reused.

    Yields (generate_one(prompt, token_budget), number_of_wrapped_projections).
    Keep the context open for repeated requests; do not call it concurrently.
    """
    from mlx_dspark.calibrate import static_tree
    from mlx_dspark.generate import encode_prompt,greedy_generate,speculative_generate
    if not 0<=cap<=7: raise ValueError('cap must be 0..7')
    if costs and (not kernel or not cap or lookup): raise ValueError('adaptive pricing requires Metallic greedy chains and no hybrid lookup')
    tree=static_tree(target,drafter,setting='auto',target_repo=TARGET,drafter_repo=TARGET,cap=cap,mode='dspark') if cap else None
    if costs and tree is not None: raise ValueError('width pricing does not cover tree verification')
    d=ResidentDraft(drafter) if reuse_fold and cap else drafter
    memo=PrefixMemo(target.make_cache,d.make_ctx_cache if cap else None,tokens=prefix_tokens,mib=prefix_mib) if prefix_tokens else None
    active=True
    def one(text,tokens):
        if not active: raise RuntimeError('decode session has closed')
        if tokens<1: raise ValueError('tokens must be positive')
        extra={}
        if memo:
            ids=encode_prompt(tok,text,use_chat=True)
            extra={'prompt_ids':ids,**memo.plan(ids)}
        before=adapter_calls[0] if adapter_calls is not None else 0
        if not cap:
            result=greedy_generate(target,tok,text,max_new_tokens=tokens,**extra)
        else:
            ctrl=PrefixCap(costs,tokens,initial=cap) if costs else None
            result=speculative_generate(target,tok,d,text,max_new_tokens=tokens,max_draft_tokens=7 if ctrl else cap,
                                    cap_controller=ctrl,lookup_drafts=lookup,tree=tree,temperature=0,**extra)
        if adapter_calls is not None and before==adapter_calls[0]: raise RuntimeError('target did not invoke the adapted readout')
        return result
    one.prefix=memo
    with ExitStack() as stack:
        lm=target.model.language_model
        count=stack.enter_context(attention_kernel(lm,enabled=kernel))
        adapter_calls=stack.enter_context(adapted_readout(lm,adapter,wide=wide)) if adapter is not None else None
        if wide and adapter is None: stack.enter_context(verify_head(lm))
        try: yield one,count
        finally:
            active=False
            if memo: memo.clear()


def _lines():
    """Read independent requests. EOF or Ctrl-C exits; blank lines are ignored."""
    while True:
        try: line=input('prompt> ' if sys.stdin.isatty() else '')
        except (EOFError,KeyboardInterrupt): return
        if line.strip(): yield line


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    inputs=ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--prompt',action='append',help='repeat for multiple independent requests on one loaded model')
    inputs.add_argument('--interactive',action='store_true',help='one independent prompt per line (also supports piped stdin); EOF exits')
    ap.add_argument('--model',default=TARGET)
    ap.add_argument('--cap',choices=['default',*map(str,range(0,8))],default='default',help='guesses per round (0 = plain greedy), or initial width for --adaptive-costs')
    ap.add_argument('--kernel',action='store_true',help='enable Metallic target attention; FP32 order can change near ties')
    ap.add_argument('--adapter',type=Path,help='optional revision-matched output-head adapter from metallic.fit_head; never merges the base weights')
    ap.add_argument('--wide-head',action='store_true',help='opt-in: M1 matrix-unit target vocabulary head at short verify widths; rounding may change ties')
    ap.add_argument('--profile',help='select a fixed policy from a completed metallic.spec report')
    ap.add_argument('--match',choices=['greedy','stock-dspark'],default='greedy',help='required parity for --profile')
    ap.add_argument('--adaptive-costs',help='experimental request-local cap; needs --kernel and a compatible bench_verify JSON for widths 2..8')
    prefix=ap.add_mutually_exclusive_group()
    prefix.add_argument('--cache-native-chunks',action='store_true',help='cache only complete, naturally occurring prefill chunks in --preamble; no new model chunk boundary')
    prefix.add_argument('--cache-preamble',action='store_true',help='reuse the tokenized prefix shared by questions on --preamble')
    prefix.add_argument('--prefix-tokens',type=int,default=0,help='opt-in: cache this many identical leading token IDs between requests (0 = off)')
    ap.add_argument('--prefix-cache-mib',type=int,default=128,help='max retained prefix tensor payload; 0 = split at the same boundary but never cache')
    ap.add_argument('--preamble',type=Path,help='UTF-8 text file to prepend to each prompt, separated by a blank line')
    ap.add_argument('--no-reuse-fold',action='store_true',help='v1 control: let the runner rebind/rebuild the Markov fold per request')
    ap.add_argument('--tokens',type=int,default=128)
    a=ap.parse_args()
    if a.tokens<=0: ap.error('--tokens must be positive')
    if not a.profile and a.match!='greedy': ap.error('--match requires --profile')
    if a.profile and (a.cap!='default' or a.kernel or a.wide_head or a.adaptive_costs): ap.error('--profile chooses a fixed cap/kernel; do not combine with overrides')
    if a.adaptive_costs and not a.kernel: ap.error('--adaptive-costs requires --kernel')
    if a.adapter and (a.profile or a.adaptive_costs): ap.error('profiles are for the unadapted target; select --cap/--kernel explicitly')
    if a.profile and (a.cache_preamble or a.cache_native_chunks or a.prefix_tokens): ap.error('profiles measured unsplit prefill; choose --cap and --kernel explicitly for prefix reuse')
    if (a.cache_preamble or a.cache_native_chunks) and not a.preamble: ap.error('automatic prefix caching requires --preamble')
    if min(a.prefix_tokens,a.prefix_cache_mib)<0: ap.error('prefix length and cache budget must be nonnegative')
    preamble=a.preamble.read_text(encoding='utf-8')+'\n\n' if a.preamble else ''
    target,tok,drafter,default,lookup,path=open_pair(a.model)
    if a.cache_preamble or a.cache_native_chunks:
        from mlx_dspark.generate import encode_prompt,_target_chunk
        a.prefix_tokens=preamble_boundary(lambda s:encode_prompt(tok,s),preamble)
        if a.cache_native_chunks:
            chunk=_target_chunk(target); a.prefix_tokens=a.prefix_tokens//chunk*chunk
            if not a.prefix_tokens: print(f'no complete {chunk}-token prefix chunk; using ordinary prefill',file=sys.stderr)
    cap=default if a.cap=='default' else int(a.cap); kernel=a.kernel
    if a.profile:
        cap,kernel=choose(json.loads(Path(a.profile).read_text()),env=device_info(),revision=path.name,
                          runner_version=version('mlx-dspark'),match=a.match)
    costs=read_costs(a.adaptive_costs,device_info(),path.name) if a.adaptive_costs else None
    lm=target.model.language_model
    adapter=load_adapter(a.adapter,path.name,lm.lm_head.weight.shape[1],lm.config.unpadded_vocab_size) if a.adapter else None
    with decode_session(target,tok,drafter,cap=cap,kernel=kernel,lookup=lookup,
                        reuse_fold=not a.no_reuse_fold,costs=costs,prefix_tokens=a.prefix_tokens,prefix_mib=a.prefix_cache_mib,wide=a.wide_head,adapter=adapter) as (generate,n):
        for p in _lines() if a.interactive else a.prompt:
            start=time.perf_counter(); res=generate(preamble+p,a.tokens); wall=time.perf_counter()-start
            name='DSpark adaptive' if costs else f'DSpark cap={cap}' if cap else 'plain greedy'
            print(res.text)
            print(f'\n[{name}, Metallic projections={n}, {res.decode_tokens_per_sec:.1f} decode tok/s, '
                  f'{res.num_tokens} tokens / {res.num_rounds} rounds, {wall:.2f}s request'
                  + (f', prefix {generate.prefix.last_reused} reused / {generate.prefix.nbytes/2**20:.1f} MiB retained' if generate.prefix else '') + ']',flush=True)


if __name__=='__main__': main()
