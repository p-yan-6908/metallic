"""Private-session reuse for the released, frozen Inkling DSpark drafter (mlx-dspark 0.21.4)."""
import json
from pathlib import Path

import mlx.core as mx


def same_objects(left, right):
    return left is not None and len(left)==len(right) and all(a is b for a,b in zip(left,right))


class ResidentDraft:
    """Hold a stable projection binding while its owner, code and frozen weights are identical.

    Python creates a fresh bound-method object for every read of target.lm_head_proj.
    The upstream drafter keys its derived Markov fold on `is`; keep one canonical
    object per frozen head. No request KV cache, tokens or prompts are reused here.
    This proxy must not be shared concurrently. Unknown binding types use stock logic.
    """
    def __init__(self, drafter):
        self.base=drafter
        self._signature=None
        self._canonical=None
        self.bind_misses=0
        self.bind_hits=0

    def __getattr__(self, name):
        return getattr(self.base,name)

    def bind_lm_head(self, project):
        owner=getattr(project,'__self__',None)
        func=getattr(project,'__func__',None)
        lm=getattr(getattr(owner,'model',None),'language_model',None)
        dense=getattr(lm,'lm_head',None)
        markov=getattr(self.base,'markov_head',None)
        hidden=getattr(markov,'hidden_out',None)
        if (func is None or not getattr(owner,'_inkling',False) or dense is None or hidden is None
                or not hasattr(dense,'weight') or not hasattr(hidden,'weight') or getattr(lm,'training',True)):
            self._signature=self._canonical=None
            return self.base.bind_lm_head(project)
        # Explicit projected tensors: in-place weight swaps must invalidate even if
        # the same Python method object is supplied. MLX arrays themselves are immutable
        # for this frozen inference session; do not train/mutate its weights in place.
        key=(owner,func,lm,dense,dense.weight,getattr(dense,'bias',None),markov,hidden,
             hidden.weight,getattr(hidden,'bias',None))
        if same_objects(self._signature,key):
            self.bind_hits+=1
        else:
            self._signature,self._canonical=key,project
            self.base._folded_for=None
            self.bind_misses+=1
        return self.base.bind_lm_head(self._canonical)


def english_ids(tokenizer_file, vocab, budget):
    """Tokenizer-only heuristic, with no evaluation data: preserve bytes, specials,
    punctuation/digits, then sample space-prefixed and continuation *ASCII* banks.
    In the released tokenizer even ' for' is ID 149887, not a low token ID.
    """
    data=json.loads(Path(tokenizer_file).read_text())
    space=str.maketrans({'Ġ':' ','Ċ':'\n','ĉ':'\t','č':'\r'})
    must={t['id'] for t in data.get('added_tokens',[]) if 0<=t['id']<vocab}
    banks=[[],[],[]]
    for piece,i in sorted(data['model']['vocab'].items(),key=lambda t:t[1]):
        if not 0<=i<vocab: continue
        s=piece.translate(space)
        if len(piece)==1 or (s.isascii() and not any(c.isalpha() for c in s)):
            must.add(i)
        elif s.isascii(): banks[0 if s[:1].isspace() else 1].append(i)
        else: banks[2].append(i)
    if not len(must)<=budget<=vocab: raise ValueError('budget must cover mandatory tokens and fit the vocabulary')
    left=budget-len(must)
    # Sorted per bank, not globally. Unused quota spills over to the other bank.
    must.update(banks[0][:int(left*.59)]); must.update(banks[1][:left-int(left*.59)])
    for bank in banks:
        for i in bank:
            if len(must)>=budget: break
            must.add(i)
    if len(must)!=budget: raise ValueError('incomplete tokenizer vocabulary')
    return sorted(must)


class ShortlistDraft(ResidentDraft):
    """Greedy proposals over low token IDs plus the high special-token tail. Target stays full vocab.

    Approximate: token ranks are only a proxy for frequency. Intended as a measured,
    opt-in ablation, not a multilingual or sampling default.
    """
    def __init__(self,drafter,limit,*,ids=None):
        super().__init__(drafter)
        if not 1<=limit<drafter.unpadded: raise ValueError('invalid proposal vocabulary limit')
        self.limit=limit
        if ids is not None and (len(ids)!=limit or sorted(set(ids))!=ids or ids[0]<0 or ids[-1]>=drafter.unpadded):
            raise ValueError('proposal IDs must be sorted, unique and valid')
        self._selected=None if ids is None else mx.array(ids,mx.int32)
        self._compact_key=None

    def compute_logits(self,hidden):
        d=self.base
        d._ready()
        d._head_hidden=hidden
        q=d._base_head
        m=d.markov_head
        if (q is None or getattr(q,'mode',None)!='affine' or 'bias' in q or m._fold_q is None
                or m._fold_bits not in (4,8)):
            raise ValueError('shortlist needs the released affine proposal head and quantized Markov fold')
        key=(q.weight,q.scales,q.biases,*m._fold_q,m._fold_b)
        if not same_objects(self._compact_key,key):
            v=d.unpadded
            ids=self._selected
            if ids is None:
                ids=mx.concatenate([mx.arange(self.limit,dtype=mx.int32),
                                    mx.arange(max(self.limit,v-256),v,dtype=mx.int32)])
            self._ids=ids
            self._projection=tuple(t[ids] for t in key[:3])
            self._fold=tuple(t[ids] for t in m._fold_q)
            self._bias=m._fold_b[ids]
            mx.eval(self._ids,self._projection,self._fold,self._bias)
            self._compact_key=key
        w,s,b=self._projection
        return mx.quantized_matmul(hidden,w,s,b,transpose=True,group_size=q.group_size,bits=q.bits,mode=q.mode)

    def sample_block(self,base_logits,first_prev_token):
        from mlx_dspark.inkling_kernels import fold_argmax
        d=self.base
        k,ctx,state,_=d._markov_inputs(base_logits)
        prev=first_prev_token.reshape(-1) if isinstance(first_prev_token,mx.array) else mx.array([int(first_prev_token)])
        out=[]
        for i in range(k):
            state,latent=d.markov_head.advance(state,prev,ctx[:,i])
            j=fold_argmax(latent.reshape(-1),self._fold,self._bias,base_logits[i],
                          d.markov_head._fold_bits,self._ids.size)
            prev=self._ids[j]  # the recurrence, embed and verifier all need TARGET ids
            out.append(prev)
        return mx.concatenate(out)

    def sample_block_probs(self,*args,**kwargs):
        raise ValueError('this shortlist is for greedy drafting only; use the full head for sampling')
