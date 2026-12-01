"""Bounded, one-boundary prefix memo for a private frozen Inkling decode session.

Uses mlx-dspark's checkpoint/restore contract, not a second KV implementation.
Retains target attention/convolution and optional drafter context, never completions.
"""
from __future__ import annotations

import mlx.core as mx


def _size(tree):
    if isinstance(tree,mx.array): return tree.nbytes
    if isinstance(tree,(list,tuple)): return sum(_size(v) for v in tree)
    if tree is None or isinstance(tree,(str,int,float,bool)): return 0
    raise TypeError(f'unsupported prefix state type: {type(tree).__name__}')


def preamble_boundary(encode,preamble):
    """Estimate the tokenized document/QA boundary without assuming BPE is additive.

    Probes are tokenized only, never run through the model. Every real hit still
    compares all captured token IDs; a different tokenization always misses.
    """
    if not preamble: raise ValueError('empty preamble')
    a=encode(preamble+'A'); b=encode(preamble+'9')
    n=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
    if n is None or n==0: raise ValueError('cannot identify a stable boundary; use --prefix-tokens explicitly')
    return n


class PrefixMemo:
    def __init__(self,make_cache,make_ctx=None,*,tokens,mib=128):
        if tokens<1 or mib<0: raise ValueError('positive prefix length and nonnegative budget required')
        self.tokens=tokens; self.budget=mib*2**20; self.make_cache=make_cache; self.make_ctx=make_ctx
        self.clear()

    def clear(self):
        self._store=None; self.key=None; self.nbytes=0; self.last_reused=0; self.last_required=0

    def plan(self,ids):
        """Runner kwargs, provided natively tokenized IDs. Budget zero is a matched split-only control."""
        n=self.tokens; self.last_reused=0; self.last_required=0
        if len(ids)<=n: return {}  # always evaluate at least one new prompt token for its logits
        key=tuple(ids[:n]); split={'prefill_marks':[n]}
        if not self.budget: return split
        if self._store is not None and key==self.key:
            cache,ctx,reused=self._store.acquire(ids)
            if reused!=n: raise RuntimeError('runner did not restore the complete prefix checkpoint')
            self.last_reused=reused
            kwargs={'cache':cache,'reuse_len':reused}
            if self.make_ctx is not None: kwargs['ctx_caches']=ctx
            return kwargs

        def save(cache,ctx,pos):
            if pos!=n: return  # never save generated tokens or a later request-specific suffix
            size=sum(_size(c.state)+_size(getattr(c,'meta_state',None)) for c in cache)
            if ctx is not None: size+=sum(_size(c.k)+_size(c.v) for c in ctx)
            self.last_required=size
            if size>self.budget: return  # do not copy; retain the previous usable entry
            from mlx_dspark.prefix_cache import PrefixCache
            store=PrefixCache(self.make_cache,self.make_ctx,min_reuse=n,slots=1,max_rungs=1,checkpoint=True)
            store.checkpoint(cache,ctx,n,list(key))
            self._store=store; self.key=key; self.nbytes=size
        return {**split,'on_prefill':save}
