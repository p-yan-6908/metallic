"""Local text-only Inkling IQ3_S + its published DSpark GGUF, entirely on MLX.

Run ``python -m metallic.gguf_inkling --prompt '...'``. Reads no target or draft
safetensors and does not download files. --config is only a tokenizer/config dir.
"""
import argparse
import hashlib
import json
from math import prod
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_dspark.gguf_convert import read_gguf_header
from mlx_dspark.inkling import Inkling2DSparkDrafter, _RnnMarkovHead, draft_config
from mlx_dspark.load import resolve_drafter_window
from mlx_dspark.target import Target
from mlx_vlm.models.inkling2 import Model, ModelConfig
from transformers import AutoTokenizer

from .spec import GGUF_REPO as REPO, TARGET as BASE
from .gguf_affine import AffineGGUF
from .gguf_iq import BLOCKS, PackedMatrix, PackedMoE

REV='f0da1097633dd7c2f5733e4077cff861be122245'
BASE_REV='c9d028302cd0f035fdf8e7e91f089a4ce94d2195'
TARGET_FILE='Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf'
DRAFT_FILE='dspark-Inkling-2-Mini-Q8_0.gguf'


def _need(condition,message):
    if not condition: raise ValueError(message)


class Weights:
    def __init__(self,path,arch):
        try:
            from gguf import GGML_QUANT_SIZES
        except ImportError as exc:
            raise ImportError("GGUF loading needs the optional reader: pip install '.[inkling,gguf]'") from exc
        path=Path(path).expanduser()
        self.meta,table,start=read_gguf_header(path)
        _need(self.meta.get('general.architecture')==arch,f'{path}: expected {arch} GGUF')
        self.data=np.memmap(path,mode='r',dtype=np.uint8); self.t={}; prev=start
        for name,ne,kind,off in sorted(table,key=lambda rec:rec[3]):
            shape=tuple(reversed(ne)); bs=GGML_QUANT_SIZES.get(kind)
            if kind in BLOCKS: bs=BLOCKS[kind][1:]  # gguf-py 0.19 predates Q2_0
            _need(bs and shape and min(shape)>0 and shape[-1]%bs[0]==0,f'invalid layout for {name}: type {kind}, shape {shape}')
            length=prod(shape)//bs[0]*bs[1]; pos=start+off
            _need(name not in self.t and prev<=pos and pos+length<=self.data.size,f'invalid tensor range: {name}')
            self.t[name]=(kind,shape,self.data[pos:pos+length]); prev=pos+length

    def dense(self,name):
        from gguf import GGMLQuantizationType, quants
        kind,shape,raw=self.t[name]
        if kind==30: return mx.array(raw.view('<u2').reshape(shape)).view(mx.bfloat16)
        if kind==0: return mx.array(raw.view('<f4').reshape(shape))
        _need(len(shape)==2 and kind in (8,12,13,14,23),f'unsupported dense tensor {name}: type {kind}')
        rows=raw.reshape(shape[0],-1); parts=[]
        for i in range(0,len(rows),512):
            a=mx.array(quants.dequantize(rows[i:i+512],GGMLQuantizationType(kind))).astype(mx.bfloat16)
            mx.eval(a); parts.append(a)
        return mx.concatenate(parts,axis=0)


_GLOBAL={'output_norm.weight':'model.norm.weight','output_res_query.weight':'model.final_input.query',
         'token_embd.weight':'model.embed_tokens.weight','token_embd_norm.weight':'model.embed_norm.weight'}
_LAYER={'attn_q':'self_attn.q_proj.weight','attn_k':'self_attn.k_proj.weight','attn_v':'self_attn.v_proj.weight',
        'attn_gate':'self_attn.gate_proj.weight','attn_output':'self_attn.o_proj.weight','attn_rel':'self_attn.r_proj.weight',
        'attn_rel_bias':'self_attn.rel_proj','attn_rel_clip':'self_attn.rel_scale','attn_q_clip':'self_attn.q_scale',
        'attn_sink_proj':'self_attn.sink_proj.weight','attn_norm':'input_layernorm.weight','attn_q_inp_norm':'q_input_layernorm.weight',
        'attn_k_inp_norm':'k_input_layernorm.weight','attn_v_inp_norm':'v_input_layernorm.weight','ffn_norm':'post_attention_layernorm.weight',
        'attn_res_query':'attention_input.query','ffn_res_query':'mlp_input.query','ffn_gate_inp':'mlp.gate_weight',
        'exp_probs_b':'mlp.e_score_correction_bias','attn_post_conv':'attn_sconv.conv.weight','ffn_post_conv':'mlp_sconv.conv.weight',
        'attn_k_conv_proj':'self_attn.k_sconv.weight_proj.weight','attn_v_conv_proj':'self_attn.v_sconv.weight_proj.weight'}


def load_text(f,cfg,*,packed_head=True):
    text=cfg.text_config; loop=text.loop_config
    _need(cfg.model_type=='inkling2_loop' and loop and
          (text.num_hidden_layers,text.hidden_size,text.intermediate_size,text.n_routed_experts,text.num_experts_per_tok,
           text.route_scale,text.mlp_gate_softcap,text.mlp_up_softcap,loop.core_start,loop.core_end,loop.num_passes)==
          (24,2304,1152,128,8,8.,4.,25.,6,18,3),'expected the released Inkling-2-Mini configuration')
    for key,value in [('expert_count',128),('expert_used_count',8),('embedding_length',2304),('block_count',24),
                      ('loop.start',6),('loop.end',18),('loop.count',3),('vocab_size',text.vocab_size),
                      ('vocab_size_unpadded',text.unpadded_vocab_size)]:
        _need(f.meta.get('inkling2_loop.'+key)==value,'incompatible target GGUF: '+key)
    model=Model(cfg); del model['vision_tower']; lm=model.language_model
    weights={}; messages={}; used=set()
    for i,layer in enumerate(lm.model.layers):
        a,b=(f'blk.{i}.{n}_exps.weight' for n in ('ffn_gate_up','ffn_down'))
        _need(f.t[a][1]==(128,2304,2304) and f.t[b][1]==(128,2304,1152),'wrong expert dimensions')
        layer.mlp=PackedMoE(PackedMatrix(*f.t[a]),PackedMatrix(*f.t[b])); used.update((a,b))
    _need(f.t['output.weight'][:2]==(13,(text.vocab_size,text.hidden_size)),'expected the published Q5_K vocabulary head')
    if packed_head:
        h=lm.lm_head=AffineGGUF(*f.t['output.weight']); used.add('output.weight')
        weights.update({'lm_head.'+n:v for n,v in h.parameters().items()})
    for n in f.t:
        if n in used: continue
        a=f.dense(n)
        if n=='output.weight': key='lm_head.weight'
        elif n in _GLOBAL: key=_GLOBAL[n]
        else:
            prefix,idx,kind,leaf=n.split('.'); i=int(idx)
            _need(prefix=='blk' and 0<=i<24 and leaf==('bias' if kind=='exp_probs_b' else 'weight'),f'unexpected tensor: {n}')
            if kind=='loop_msg_query': messages[i]=a; continue
            if kind.startswith('loop_'):
                _,part,ctrl,what=kind.split('_'); _need(ctrl=='ctrl','unexpected loop tensor')
                dst=f"controllers.{ {'ffn':'mlp','q':'attn'}.get(part,part) }.{what}_weight"
            elif kind in ('attn_k_conv','attn_v_conv'):
                part=kind.split('_')[1]
                if lm.model.layers[i].is_sliding: dst=f'self_attn.{part}_sconv.conv.weight'; a=a[...,None]
                else: dst=f'self_attn.{part}_sconv.static_weight'; a=a.T[::-1]
            else:
                dst=_LAYER[kind]
                if kind in ('attn_post_conv','ffn_post_conv'): a=a[...,None]
                if kind=='attn_rel_bias': a=a.T
            key=f'model.layers.{i}.{dst}'
        _need(key not in weights,f'duplicate target parameter: {key}')
        dtype=mx.float32 if key.endswith(('.query','e_score_correction_bias')) else mx.bfloat16
        # The native router promotes its BF16 gate to FP32 on every call. Store that cast once.
        value=a.astype(dtype)
        weights[key]=mx.contiguous(value.astype(mx.float32) if key.endswith('mlp.gate_weight') else value)
        mx.eval(weights[key])
    _need(sorted(messages)==list(range(6,18)),'missing loop query weights')
    weights['model.message_queries']=mx.stack([messages[i] for i in sorted(messages)])
    lm.load_weights(list(weights.items()),strict=True); model.eval(); mx.eval(lm.parameters()); mx.clear_cache()
    return model


class PublishedFold(_RnnMarkovHead):
    """The GGUF ships a Q8_0 [real vocab, 256] fold, with one scale per 32."""
    def set_fold(self,proj,bias):
        self._fold_q=(proj.weight,proj.scales,proj.biases)
        self._fold_b=bias; self._fold_bits=8

    def greedy(self,latent,base_row,vocab_out):
        from mlx_dspark.inkling_kernels import fold_argmax
        if latent.shape[0]!=1: return None
        return fold_argmax(latent.reshape(-1),self._fold_q,self._fold_b,base_row,8,vocab_out,group_size=32)

    def bias(self,latent):
        w,s,b=self._fold_q
        corr=mx.quantized_matmul(latent.astype(mx.float32),w,s,b,group_size=32,bits=8)
        return mx.pad(corr,((0,0),(0,self._fold_b.size-w.shape[0])))+self._fold_b


class PublishedDraft(Inkling2DSparkDrafter):
    def bind_lm_head(self,project):
        # The GGUF contains the precomputed original unembedding x hidden_out fold.
        self._ext_lm_head=project; self._folded_for=project

    def bind_target(self,target):
        self._base_head=None  # shared raw target projection; do not fit a second quantizer

    def _mix(self,fused,row,norm):
        # Export already applied softmax to these four context mixing coefficients.
        b,t,_=fused.shape; h=fused.reshape(b,t,4,self.config.hidden_size).astype(mx.float32)
        a=self.fuse_weight[row].astype(fused.dtype).astype(mx.float32); mix=h[:,:,0]*a[0]
        for j in range(1,4): mix=mix+h[:,:,j]*a[j]
        return norm(mix).astype(fused.dtype)


_DLAY={'attn_q':'self_attn.q_proj','attn_k':'self_attn.k_proj','attn_v':'self_attn.v_proj','attn_output':'self_attn.o_proj',
       'attn_q_norm':'self_attn.q_norm','attn_k_norm':'self_attn.k_norm','attn_k_ctx_norm':'self_attn.k_norm_ctx',
       'attn_k_ctx':'self_attn.k_proj_ctx','attn_v_ctx':'self_attn.v_proj_ctx','ctx_norm':'dflare_norm','attn_norm':'input_layernorm',
       'ffn_norm':'post_attention_layernorm','ffn_gate':'mlp.gate_proj','ffn_up':'mlp.up_proj','ffn_down':'mlp.down_proj'}
_DROOT={'joint_proj.bias':'markov_head.rnn_proj.bias','joint_proj.weight':'markov_head.rnn_proj.weight',
        'markov_ctx_norm.weight':'markov_head.dflare_norm.weight','output_norm.weight':'norm.weight'}


def load_draft(f,config,model):
    cfg=draft_config(config); draft=PublishedDraft(cfg)
    draft.markov_head=PublishedFold(cfg); del draft.markov_head['hidden_out']
    _need(f.meta.get('dflash.has_markov_context') and f.meta.get('dflash.target_layers')==cfg.target_layer_ids
          and f.meta.get('dflash.block_size')==cfg.block_size and cfg.block_size==8,'expected the bundled DSpark GGUF, not DFlash')
    weights={}; alpha={}; fold={}
    for n,(kind,shape,raw) in f.t.items():
        if n=='markov_w2.weight':
            _need(kind==8 and shape==(draft.unpadded,cfg.markov_rank) and cfg.markov_rank==256,'incorrect Q8 Markov fold')
            fold['weight']=AffineGGUF(kind,shape,raw); continue
        if n.startswith('blk.') and kind==8:
            _,i,k,leaf=n.split('.')
            _need(leaf=='weight' and len(shape)==2,'incorrect packed draft projection')
            parent,attr=_DLAY[k].split('.'); scope=getattr(draft.layers[int(i)],parent)
            _need(getattr(scope,attr).weight.shape==shape,f'wrong dimensions: {n}')
            proj=AffineGGUF(kind,shape,raw); setattr(scope,attr,proj)
            weights.update({f'layers.{i}.{_DLAY[k]}.{field}':p for field,p in proj.parameters().items()}); continue
        a=f.dense(n)
        if n.startswith('blk.'):
            _,i,k,leaf=n.split('.'); _need(leaf=='weight',f'unexpected draft tensor {n}')
            if k=='ctx_mix': alpha[int(i)]=a; continue
            dst=f'layers.{i}.{_DLAY[k]}.weight'
        elif n=='token_embd_norm.weight':
            _need(mx.array_equal(a,model.language_model.model.embed_norm.weight.astype(a.dtype)).item(),'target and draft embedding norms differ'); continue
        elif n=='markov_ctx_mix.weight': alpha[3]=a; continue
        elif n.startswith('markov_w2.'): fold[n.split('.')[1]]=a; continue
        elif n=='markov_w1.weight':
            _need(a.shape==(draft.unpadded,cfg.markov_rank),'incorrect Markov embedding'); dst='markov_head.markov_w1.weight'
            a=mx.pad(a,((0,cfg.vocab_size-draft.unpadded),(0,0)))
        elif n=='mask_embd.weight':
            _need(a.shape==(7,cfg.hidden_size) and mx.all(a==a[:1]).item(),'incorrect draft mask rows'); dst='mask_embed'; a=a[0]
        else: dst=_DROOT[n]
        _need(dst not in weights,f'duplicate draft parameter: {dst}'); weights[dst]=a.astype(mx.bfloat16)
    _need(sorted(alpha)==list(range(4)) and set(fold)=={'weight','bias'},'missing DSpark fold or mixing weights')
    weights['fuse_weight']=mx.stack([alpha[i] for i in range(4)])
    _need(mx.allclose(weights['fuse_weight'].sum(-1),mx.ones(4)).item(),'unnormalized draft context mixing weights')
    draft.load_weights(list(weights.items()),strict=True); draft.markov_head.prepare(); pad=cfg.vocab_size-draft.unpadded
    _need(fold['bias'].shape==(draft.unpadded,),'incorrect folded Markov bias')
    draft.markov_head.set_fold(fold['weight'],mx.pad(fold['bias'],((0,pad),)))
    draft.eval(); mx.eval(draft.parameters(),draft.markov_head._fold_q,draft.markov_head._fold_b)
    draft.ctx_window=resolve_drafter_window(None,BASE)
    return draft


def open_gguf_pair(target_path=None,draft_path=None,config_dir=None,*,packed_head=True):
    from huggingface_hub import hf_hub_download, snapshot_download
    if not mx.metal.is_available() or mx.default_device()!=mx.gpu:
        raise ValueError('GGUF experts require MLX on an Apple Metal GPU')
    if target_path is None:
        target_path=hf_hub_download(REPO,TARGET_FILE,revision=REV,local_files_only=True)
    if draft_path is None:
        sibling=Path(target_path).expanduser().with_name(DRAFT_FILE)
        draft_path=sibling if sibling.is_file() else hf_hub_download(REPO,DRAFT_FILE,revision=REV,local_files_only=True)
    config_dir=Path(config_dir or snapshot_download(BASE,revision=BASE_REV,allow_patterns=['config.json','tokenizer*','chat_template*','special_tokens_map.json'],local_files_only=True)).expanduser()
    config=json.loads((config_dir/'config.json').read_text()); tok=AutoTokenizer.from_pretrained(config_dir,local_files_only=True,trust_remote_code=False)
    model=load_text(Weights(target_path,'inkling2_loop'),ModelConfig.from_dict(config),packed_head=packed_head)
    draft=load_draft(Weights(draft_path,'dflash'),config,model)
    return Target(model,tok),tok,draft


def main():
    from .generate import decode_session
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--target',type=Path); ap.add_argument('--draft',type=Path)
    ap.add_argument('--config',type=Path,help='local base config and tokenizer only'); ap.add_argument('--prompt',required=True,action='append')
    ap.add_argument('--tokens',type=int,default=96); ap.add_argument('--cap',type=int,choices=range(8),default=4)
    ap.add_argument('--no-kernel',action='store_true',help='use stock MLX attention; GGUF experts still execute on MLX')
    ap.add_argument('--greedy-control',action='store_true',help='also run the imported target without speculation and report full token parity')
    ap.add_argument('--warmup',type=int,default=0,help='untimed requests per prompt and arm')
    ap.add_argument('--repeats',type=int,default=1,help='measured requests per prompt and arm')
    a=ap.parse_args()
    if a.tokens<=0 or a.repeats<1 or a.warmup<0: ap.error('tokens/repeats must be positive and warmup nonnegative')
    target,tok,draft=open_gguf_pair(a.target,a.draft,a.config); refs={}
    for cap in dict.fromkeys([a.cap,0] if a.greedy_control else [a.cap]):
        with decode_session(target,tok,draft,cap=cap,kernel=not a.no_kernel,lookup=False) as (one,n):
            for i,p in enumerate(a.prompt):
                for _ in range(a.warmup): one(p,a.tokens)
                for trial in range(a.repeats):
                    r=one(p,a.tokens); sha=hashlib.sha256(json.dumps(r.token_ids).encode()).hexdigest()
                    if trial==0: print(r.text,flush=True)
                    same=r.token_ids==refs[i] if i in refs else None
                    print(json.dumps(dict(prompt_index=i,trial=trial,cap=cap,projections=n,tokens=r.num_tokens,rounds=r.num_rounds,
                        decode_tok_s=r.decode_tokens_per_sec,prefill_seconds=r.prefill_seconds,ids_sha256=sha,matched_first=same)),flush=True)
                    refs.setdefault(i,r.token_ids)


if __name__=='__main__': main()
