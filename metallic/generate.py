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
from .spec import GGUF_REPO,TARGET,open_pair
from .timing import device_info


def is_gguf_model(model):
    return model == GGUF_REPO or Path(model).suffix.lower() == '.gguf'


def is_majorana_model(model):
    from .majorana import is_majorana_model as _is_majorana
    return _is_majorana(model)


def load_model_pair(model, *, gguf_draft=None, gguf_config=None, majorana_mode='auto', majorana_budget_gib=12.0):
    """Common offline route for generation and chat, with the same default cap and lookup."""
    if is_majorana_model(model):
        if gguf_config is not None:
            raise ValueError('--gguf-config does not apply to Majorana-1 (config/tokenizer are bundled)')
        from .majorana import open_majorana_pair
        kw={'mode':majorana_mode}
        if majorana_mode=='adaptive': kw['budget_gib']=majorana_budget_gib
        target,tok,drafter,resolved,path=open_majorana_pair(model,gguf_draft,**kw)
        return target,tok,drafter,(4 if drafter is not None else 0),False,path
    if is_gguf_model(model):
        from .gguf_inkling import open_gguf_pair
        path=Path(model).expanduser()
        target,tok,drafter=open_gguf_pair(path if path.suffix.lower()=='.gguf' else None,gguf_draft,gguf_config)
        return target,tok,drafter,4,False,path
    if gguf_draft is not None or gguf_config is not None:
        raise ValueError('--gguf-draft and --gguf-config require an Inkling GGUF --model')
    return open_pair(model)


@contextmanager
def decode_session(target,tok,drafter,*,cap,kernel,lookup,reuse_fold=True,costs=None,allow_native_costs=False,prefix_tokens=0,prefix_mib=128,wide=False,adapter=None):
    """One privately owned frozen pair. Only an explicitly enabled exact prompt prefix is reused.

    Yields (generate_one, number_of_wrapped_projections). The callable accepts
    (text, token_budget) or preformatted prompt_ids, plus optional streaming
    callbacks. Keep the context open for sequential requests on the same thread.
    """
    from mlx_dspark.calibrate import static_tree
    from mlx_dspark.generate import encode_prompt,greedy_generate,speculative_generate
    if not 0<=cap<=7: raise ValueError('cap must be 0..7')
    if costs and ((not kernel and not allow_native_costs) or not cap or lookup): raise ValueError('adaptive pricing requires Metallic greedy chains and no hybrid lookup')
    tree=static_tree(target,drafter,setting='auto',target_repo=TARGET,drafter_repo=TARGET,cap=cap,mode='dspark') if cap else None
    if costs and tree is not None: raise ValueError('width pricing does not cover tree verification')
    d=ResidentDraft(drafter) if reuse_fold and cap else drafter
    memo=PrefixMemo(target.make_cache,d.make_ctx_cache if cap else None,tokens=prefix_tokens,mib=prefix_mib) if prefix_tokens else None
    active=True
    def one(text,tokens,*,prompt_ids=None,on_text=None,on_prefill_chunk=None):
        if not active: raise RuntimeError('decode session has closed')
        if tokens<1: raise ValueError('tokens must be positive')
        extra={}
        if memo and prompt_ids is None:
            prompt_ids=encode_prompt(tok,text,use_chat=True)
        if prompt_ids is not None:
            extra['prompt_ids']=prompt_ids
            if memo: extra.update(memo.plan(prompt_ids))
        if on_text is not None: extra['on_text']=on_text
        if on_prefill_chunk is not None: extra['on_prefill_chunk']=on_prefill_chunk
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
    ap.add_argument('--model',default=TARGET,help='native checkpoint, SyzygyResearch/Majorana-1, GSQ-RCO GGUF repo ID, or local IQ3_S .gguf')
    ap.add_argument('--gguf-draft',type=Path,help='published DSpark Q8_0; defaults to sibling of target GGUF or cached draft for Majorana-1')
    ap.add_argument('--gguf-config',type=Path,help='local matching base tokenizer/config directory; no safetensors needed')
    ap.add_argument('--majorana-mode',choices=('auto','compact','slim','adaptive','core','fast-v4','fast','reference'),default='auto',help='Majorana-1 rotated weight layout mode (default: auto)')
    ap.add_argument('--majorana-budget-gib',type=float,default=12.0,help='target active RAM budget (GiB) for --majorana-mode adaptive')
    ap.add_argument('--majorana-adaptive-cap',action='store_true',help='adapt DSpark draft width (1..7) per request on Majorana-1 using PrefixCap')
    ap.add_argument('--cap',choices=['default',*map(str,range(0,8))],default='default',help='guesses per round (0 = plain greedy), or initial width for --adaptive-costs')
    ap.add_argument('--kernel',action=argparse.BooleanOptionalAction,default=None,help='Metallic target attention (default on for IQ3_S GGUF, off for native); rounding can change near ties')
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
    if a.profile and (a.cap!='default' or a.kernel is not None or a.wide_head or a.adaptive_costs): ap.error('--profile chooses a fixed cap/kernel; do not combine with overrides')
    if a.adaptive_costs and not a.kernel: ap.error('--adaptive-costs requires --kernel')
    if a.adapter and (a.profile or a.adaptive_costs): ap.error('profiles are for the unadapted target; select --cap/--kernel explicitly')
    if a.profile and (a.cache_preamble or a.cache_native_chunks or a.prefix_tokens): ap.error('profiles measured unsplit prefill; choose --cap and --kernel explicitly for prefix reuse')
    if (a.cache_preamble or a.cache_native_chunks) and not a.preamble: ap.error('automatic prefix caching requires --preamble')
    if min(a.prefix_tokens,a.prefix_cache_mib)<0: ap.error('prefix length and cache budget must be nonnegative')
    preamble=a.preamble.read_text(encoding='utf-8')+'\n\n' if a.preamble else ''
    gguf_target=is_gguf_model(a.model)
    majorana_target=is_majorana_model(a.model)
    if (gguf_target or majorana_target) and (a.profile or a.adaptive_costs or a.wide_head or a.adapter):
        ap.error('native target profiles, width tables, BF16 head and adapters do not apply to GGUF or Majorana-1')
    if not gguf_target and not majorana_target and (a.gguf_draft or a.gguf_config):
        ap.error('--gguf-draft and --gguf-config require an Inkling GGUF --model')
    if majorana_target and a.gguf_config:
        ap.error('--gguf-config does not apply to Majorana-1 (config/tokenizer are bundled)')
    if majorana_target and a.kernel is True and a.majorana_mode!='reference':
        ap.error('--kernel applies only to BF16 attention projections (use --majorana-mode reference, or omit --kernel for native Majorana-1 Metal attention)')
    target,tok,drafter,default,lookup,path=load_model_pair(
        a.model,gguf_draft=a.gguf_draft,gguf_config=a.gguf_config,
        **(dict(majorana_mode=a.majorana_mode,majorana_budget_gib=a.majorana_budget_gib) if majorana_target else {}),
    )
    if a.cache_preamble or a.cache_native_chunks:
        from mlx_dspark.generate import encode_prompt,_target_chunk
        a.prefix_tokens=preamble_boundary(lambda s:encode_prompt(tok,s),preamble)
        if a.cache_native_chunks:
            chunk=_target_chunk(target); a.prefix_tokens=a.prefix_tokens//chunk*chunk
            if not a.prefix_tokens: print(f'no complete {chunk}-token prefix chunk; using ordinary prefill',file=sys.stderr)
    cap=default if a.cap=='default' else int(a.cap)
    if majorana_target and cap>0 and drafter is None:
        ap.error(f'--cap {cap} requires a cached Q8_0 DSpark draft (pass --gguf-draft or --cap 0)')
    kernel=(a.majorana_mode=='reference' and cap>0) if (majorana_target and a.kernel is None) else (gguf_target if a.kernel is None else a.kernel)
    if a.profile:
        cap,kernel=choose(json.loads(Path(a.profile).read_text()),env=device_info(),revision=path.name,
                          runner_version=version('mlx-dspark'),match=a.match)
    if a.majorana_adaptive_cap and (not majorana_target or cap==0):
        ap.error('--majorana-adaptive-cap requires Majorana-1 with speculative decoding (cap > 0)')
    if a.majorana_adaptive_cap:
        from .majorana import majorana_verify_costs
        costs=majorana_verify_costs(a.majorana_mode,budget_gib=a.majorana_budget_gib)
    else:
        costs=read_costs(a.adaptive_costs,device_info(),path.name) if a.adaptive_costs else None
    lm=target.model.language_model
    adapter=load_adapter(a.adapter,path.name,lm.lm_head.weight.shape[1],lm.config.unpadded_vocab_size) if a.adapter else None
    with decode_session(target,tok,drafter,cap=cap,kernel=kernel,lookup=lookup,
                        reuse_fold=not a.no_reuse_fold,costs=costs,allow_native_costs=bool(a.majorana_adaptive_cap),prefix_tokens=a.prefix_tokens,prefix_mib=a.prefix_cache_mib,wide=a.wide_head,adapter=adapter) as (generate,n):
        for p in _lines() if a.interactive else a.prompt:
            start=time.perf_counter(); res=generate(preamble+p,a.tokens); wall=time.perf_counter()-start
            name='DSpark adaptive' if costs else f'DSpark cap={cap}' if cap else 'plain greedy'
            print(res.text)
            print(f'\n[{name}, Metallic projections={n}, {res.decode_tokens_per_sec:.1f} decode tok/s, '
                  f'{res.num_tokens} tokens / {res.num_rounds} rounds, {wall:.2f}s request'
                  + (f', prefix {generate.prefix.last_reused} reused / {generate.prefix.nbytes/2**20:.1f} MiB retained' if generate.prefix else '') + ']',flush=True)


if __name__=='__main__': main()
