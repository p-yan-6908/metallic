"""Qwen4 DFlash2 metadata shared by the offline picker and the weight loader."""

DFLASH_REPO = "RadixArk/Qwen4-35B-A3B-Dflash2"
MIN_DFLASH_TOKENS = 24

_TARGET_TYPES = ("qwen4_exp", "qwen4_moe")
_TARGET_LAYERS = 40
_TARGET_HC = 4
_TAPS = (19, 23, 27, 31, 35)
_WIDTH = 2048
_VOCAB = 248320
_WINDOW = 2048
_MASK = 248077
_HEAD = 128
_Q_HEADS = 16
_KV_HEADS = 2
_RANK = 256
_TOP = 16
_MAX_BLOCK = 8
_EPS = 1e-6

_DRAFT_CONFIG = dict(hidden_size=_WIDTH, vocab_size=_VOCAB, intermediate_size=6144, num_hidden_layers=5,
                     num_attention_heads=_Q_HEADS, num_key_value_heads=_KV_HEADS, head_dim=_HEAD,
                     sliding_window=_WINDOW, is_causal=True, rope_theta=10000000, rms_norm_eps=_EPS,
                     rope_is_neox_style=True, has_embed_tokens=False, hidden_act="silu", attention_bias=False,
                     layer_types=["sliding_attention"] * 5, architectures=["DFlash2DraftModel"])
_DRAFT_EXTRA = dict(target_layer_ids=list(_TAPS), block_size=_MAX_BLOCK, mask_token_id=_MASK,
                    attention_mode="gqa", conv_kernel_size=2, conv_group_size=16,
                    selector_rank=_RANK, selector_top_k=_TOP, output_multiplier=1.0,
                    final_logit_softcapping=None, projector_type=None, attention_sink_bias=False,
                    attention_value_scale=None)


def validate_draft_config(config):
    if not isinstance(config, dict) or not isinstance(config.get("dflash_config"), dict):
        raise ValueError("unsupported RadixArk draft config: expected a dflash_config object")
    for actual, required in ((config, _DRAFT_CONFIG), (config["dflash_config"], _DRAFT_EXTRA)):
        for key, value in required.items():
            if actual.get(key) != value:
                raise ValueError(f"unsupported RadixArk draft config: {key} must be {value!r}")


def matches_target_config(config):
    """Check geometry only; callers must also check the checkpoint layout/backend."""
    text = config.get("text_config", config)
    return (config.get("model_type") in _TARGET_TYPES and isinstance(text, dict)
            and (text.get("hidden_size"), text.get("vocab_size"), text.get("num_hidden_layers"), text.get("hc_count"))
            == (_WIDTH, _VOCAB, _TARGET_LAYERS, _TARGET_HC))
