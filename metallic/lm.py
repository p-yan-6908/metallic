"""Stock MLX-LM text generation and training with an optional Metallic loss."""
import argparse
import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import mlx.core as mx

from .cce import extract_cce_head
from .dispatch import LOSS_BACKENDS
from .lm_prefix import PREFILL_STEP_SIZE, NativePrefixMemo, common_prefix_chunks
from .loss import cross_entropy
from .qsdpa import use_fused_qsdpa
from .swiglu import use_fused_swiglu

LM_LOSS_BACKENDS = (*LOSS_BACKENDS, "cce")


def resolve_training_backend(requested, *, quantized):
    """Return the training loss backend (both dense and quantized models support auto)."""
    del quantized
    return requested


def make_training_loss(backend="auto"):
    """Return an mlx_lm.tuner loss callback: (FP32 mean loss, supervised token count).

    Lengths are [first supervised token index, exclusive sequence length].
    Mask only targets, not the prompt context used by the model.
    backend='cce' fuses the verified dense or affine-quantized vocabulary projection
    with streaming cross-entropy so [batch, seq, vocab] logits/dlogits are never
    materialized.
    """
    if backend not in LM_LOSS_BACKENDS:
        raise ValueError(f"loss backend must be one of {', '.join(LM_LOSS_BACKENDS)}")

    def loss(model, batch, lengths):
        targets = batch[:, 1:].astype(mx.int32)
        positions = mx.arange(1, batch.shape[1])
        if backend == "cce":
            head = extract_cce_head(model)
            if head is None:
                raise ValueError("CCE loss requires a verified dense or affine-quantized MLX-LM output head (no bias)")
            hidden = head.backbone(batch[:, :-1])
            valid = ((positions >= lengths[:, :1]) & (positions < lengths[:, 1:2])
                     & (targets >= 0) & (targets < head.vocab_size))
            per_token = head.loss_fn(hidden, mx.where(valid, targets, -100))
        else:
            logits = model(batch[:, :-1])
            valid = ((positions >= lengths[:, :1]) & (positions < lengths[:, 1:2])
                     & (targets >= 0) & (targets < logits.shape[-1]))
            per_token = cross_entropy(logits, mx.where(valid, targets, -100), backend=backend)
        count = valid.sum()
        return per_token.sum() / mx.maximum(count, 1), count

    return loss


def _prepare_prompt(tokenizer, text, *, chat, token_ids):
    if chat:
        if not tokenizer.has_chat_template:
            raise ValueError("this model has no chat template; omit --chat for a raw prompt")
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], add_generation_prompt=True, return_dict=False,
        )
    elif token_ids:
        # Match stream_generate's raw-prompt BOS handling exactly.
        add_special = tokenizer.bos_token is None or not text.startswith(tokenizer.bos_token)
        prompt = tokenizer.encode(text, add_special_tokens=add_special)
    else:
        return text
    if not prompt:
        raise ValueError("the tokenizer produced no prompt tokens")
    return prompt


def _generate(args, lm):
    from mlx_lm.sample_utils import make_sampler

    if args.max_tokens < 1 or not math.isfinite(args.temperature) or args.temperature < 0:
        raise ValueError("--max-tokens must be positive and --temperature must be finite and nonnegative")
    if args.prefill_step_size < 1 or args.prefix_cache_mib < 0:
        raise ValueError("--prefill-step-size must be positive and --prefix-cache-mib nonnegative")
    if args.kv_bits is not None and args.kv_bits not in (2, 3, 4, 6, 8):
        raise ValueError("--kv-bits must be one of 2, 3, 4, 6, 8")
    if args.kv_group_size not in (32, 64, 128):
        raise ValueError("--kv-group-size must be one of 32, 64, 128")
    if args.quantized_kv_start is not None and args.quantized_kv_start < 0:
        raise ValueError("--quantized-kv-start must be nonnegative")
    if args.fused_kv_attn and args.kv_bits is None:
        raise ValueError("--fused-kv-attn requires --kv-bits")
    if any(not text.strip() for text in args.prompt):
        raise ValueError("--prompt must not be empty")
    preamble = args.preamble.expanduser().read_text(encoding="utf-8") + "\n\n" if args.preamble else ""
    model, tokenizer = lm.load(
        args.model, revision=args.revision,
        adapter_path=str(args.adapter.expanduser()) if args.adapter else None,
    )
    use_cache = args.prefix_cache_mib > 0 and len(args.prompt) > 1 and args.kv_bits is None
    need_ids = use_cache or (args.kv_bits is not None and args.quantized_kv_start is None)
    prompts = [_prepare_prompt(tokenizer, preamble + text, chat=args.chat, token_ids=need_ids) for text in args.prompt]
    shared = common_prefix_chunks(prompts, args.prefill_step_size) if use_cache else 0
    memo = NativePrefixMemo(model, tokens=shared, budget_bytes=args.prefix_cache_mib * 2**20,
                            step=args.prefill_step_size) if shared else None
    sampler = make_sampler(temp=args.temperature)
    with use_fused_qsdpa(enabled=args.fused_kv_attn):
        for prompt in prompts:
            started = time.perf_counter()
            tail, options, reused = memo.plan(prompt) if memo else (prompt, {"prefill_step_size": args.prefill_step_size}, 0)
            if args.kv_bits is not None:
                # Default to post-prefill quantization so long prefills keep MLX FlashAttention.
                start = len(tail) if args.quantized_kv_start is None else args.quantized_kv_start
                options.update(kv_bits=args.kv_bits, kv_group_size=args.kv_group_size, quantized_kv_start=start)
            response = first_ms = None
            for response in lm.stream_generate(model, tokenizer, tail, max_tokens=args.max_tokens, sampler=sampler, **options):
                if first_ms is None:
                    first_ms = (time.perf_counter() - started) * 1000
                print(response.text, end="", flush=True)
            print()
            if args.stats and response is not None:
                message = (f"TTFT: {first_ms:.1f} ms; prefill: {response.prompt_tps:.1f} tok/s "
                           f"({response.prompt_tokens} evaluated tokens); decode: {response.generation_tps:.1f} tok/s; "
                           f"peak MLX memory: {response.peak_memory:.2f} GB")
                if args.prefix_cache_mib:
                    message += f"; prefix: {reused} tokens reused; {(memo.nbytes if memo else 0) / 2**20:.1f} MiB retained"
                print(message, file=sys.stderr)


class _SupervisedDataset:
    """Check examples on first tokenization, before MLX-LM truncates/pads them."""
    def __init__(self, dataset, path, max_length):
        self.dataset, self.path, self.max_length = dataset, path, max_length

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]

    def process(self, record):
        try:
            tokens, offset = self.dataset.process(record)
        except KeyError as exc:
            raise ValueError(f"{self.path}: missing example field {exc}") from exc
        except IndexError as exc:
            raise ValueError(f"{self.path}: empty token sequence") from exc
        if min(len(tokens), self.max_length) <= max(offset, 1):
            raise ValueError(f"{self.path}: example has no supervised next-token target within --max-seq-length")
        return tokens, offset


def _load_split(path, tokenizer, args, *, required=False):
    from mlx_lm.tuner.datasets import CacheDataset, create_dataset

    if not required and not path.exists():
        return None
    with path.open(encoding="utf-8") as file:
        records = [json.loads(line) for line in file if line.strip()]
    if not records and not required:
        return None
    if len(records) < args.batch_size:
        raise ValueError(f"{path}: need at least --batch-size ({args.batch_size}) examples")
    if not all(isinstance(record, dict) for record in records):
        raise ValueError(f"{path}: each line must be a JSON object")
    dataset = create_dataset(records, tokenizer, SimpleNamespace(mask_prompt=args.mask_prompt))
    return CacheDataset(_SupervisedDataset(dataset, path, args.max_seq_length))


def _train(args, lm):
    from mlx.optimizers import Adam
    from mlx_lm.tuner.trainer import TrainingArgs, train
    from mlx_lm.tuner.utils import linear_to_lora_layers
    import numpy as np

    if min(args.steps, args.batch_size, args.rank) < 1 or args.max_seq_length < 2:
        raise ValueError("steps, batch size and rank must be positive; max sequence length must be at least 2")
    if args.num_layers != -1 and args.num_layers < 1:
        raise ValueError("--num-layers must be -1 (all) or a positive integer")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or not 0 <= args.seed < 2**32:
        raise ValueError("learning rate must be positive and finite; seed must be an unsigned 32-bit integer")
    if args.tune == "full" and args.num_layers != -1:
        raise ValueError("--num-layers is for LoRA; full training updates the whole dense model")
    output = args.output.expanduser()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}; choose a new --output directory")
    data = args.data.expanduser()
    if not (data / "train.jsonl").is_file():
        raise ValueError(f"expected a local training split at {data / 'train.jsonl'}")

    model, tokenizer, config = lm.load(args.model, revision=args.revision, return_config=True)
    mx.random.seed(args.seed)
    np.random.seed(args.seed)
    quantized = bool(config.get("quantization") or config.get("quantization_config"))
    backend = resolve_training_backend(args.loss_backend, quantized=quantized)
    metadata = {"fine_tune_type": args.tune, "num_layers": args.num_layers,
                "model": args.model, "revision": args.revision, "loss_backend": backend,
                "requested_loss_backend": args.loss_backend}
    if args.tune == "lora":
        if not hasattr(model, "layers") or not model.layers:
            raise ValueError("LoRA requires an MLX-LM model with adapter-compatible layers")
        if args.num_layers > len(model.layers):
            raise ValueError(f"--num-layers exceeds the model's {len(model.layers)} layers")
        model.freeze()
        lora = {"rank": args.rank, "scale": 20.0, "dropout": 0.0}
        linear_to_lora_layers(model, args.num_layers, lora)
        metadata["lora_parameters"] = lora
    elif quantized:
        raise ValueError("full training requires a dense checkpoint; use --tune lora for QLoRA")
    if not model.trainable_parameters():
        raise ValueError("no trainable model parameters found")
    if backend == "cce":
        if mx.default_device() != mx.Device(mx.gpu) or not mx.metal.is_available():
            raise RuntimeError("the CCE loss backend requires an active MLX Metal GPU")
        if extract_cce_head(model) is None:
            raise ValueError("CCE loss requires a verified dense or affine-quantized MLX-LM output head (no bias)")
    train_set = _load_split(data / "train.jsonl", tokenizer, args, required=True)
    valid_set = _load_split(data / "valid.jsonl", tokenizer, args)

    # Both output types are stock MLX-LM artifacts; full includes all trainable weights.
    output.mkdir(parents=True, exist_ok=False)
    weights = output / "adapters.safetensors"
    with use_fused_swiglu(model, enabled=args.fused_swiglu):
        train(
            model=model, optimizer=Adam(learning_rate=args.learning_rate),
            train_dataset=train_set, val_dataset=valid_set,
            args=TrainingArgs(
                iters=args.steps, batch_size=args.batch_size, max_seq_length=args.max_seq_length,
                steps_per_report=min(10, args.steps), steps_per_save=args.steps + 1,
                adapter_file=str(weights),
            ),
            loss=make_training_loss(backend),
        )
    if not weights.is_file():
        raise RuntimeError(f"training did not save {weights}")
    (output / "adapter_config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.tune} weights to {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="stock MLX-LM generation (no DSpark)")
    train = commands.add_parser("train", help="MLX-LM LoRA/QLoRA or full-model training")
    for sub in (generate, train):
        sub.add_argument("--model", required=True, help="local MLX-LM checkpoint or Hugging Face repo")
        sub.add_argument("--revision", help="optional Hugging Face checkpoint revision")
    generate.add_argument("--adapter", type=Path, help="MLX-LM adapter or full weights from train")
    generate.add_argument("--prompt", action="append", required=True, help="repeat for independent requests on one loaded model")
    generate.add_argument("--preamble", type=Path, help="UTF-8 document to prepend to each prompt")
    generate.add_argument("--prefix-cache-mib", type=int, default=0, help="retain one shared native prefill snapshot (default off)")
    generate.add_argument("--prefill-step-size", type=int, default=PREFILL_STEP_SIZE, help="MLX-LM prefill chunk size")
    generate.add_argument("--kv-bits", type=int, help="quantize KV cache to N bits (2,3,4,6,8; default off)")
    generate.add_argument("--kv-group-size", type=int, default=64, help="KV quantization group size (32, 64, 128)")
    generate.add_argument("--quantized-kv-start", type=int, help="token offset to quantize KV (default: after prefill)")
    generate.add_argument("--fused-kv-attn", action="store_true", help="use Metallic fused Metal attention on quantized KV caches")
    generate.add_argument("--chat", action="store_true", help="apply the model's chat template")
    generate.add_argument("--max-tokens", type=int, default=128)
    generate.add_argument("--temperature", type=float, default=0.0)
    generate.add_argument("--stats", action="store_true", help="report time to first token, decode, memory and reuse to stderr")
    generate.set_defaults(run=_generate)
    train.add_argument("--data", type=Path, required=True, help="directory with train.jsonl and optional valid.jsonl")
    train.add_argument("--output", type=Path, required=True, help="new directory for MLX-LM weights and config")
    train.add_argument("--tune", choices=("lora", "full"), default="lora", help="LoRA on a quantized base is QLoRA")
    train.add_argument("--loss-backend", choices=LM_LOSS_BACKENDS, default="auto")
    train.add_argument("--fused-swiglu", action="store_true", help="use Metallic fused Metal SwiGLU to save MLP activation memory")
    train.add_argument("--mask-prompt", action="store_true", help="train only on completions in chat/prompt data")
    train.add_argument("--num-layers", type=int, default=-1, help="last N layers for LoRA (-1 = all)")
    train.add_argument("--rank", type=int, default=8, help="LoRA rank")
    train.add_argument("--steps", type=int, default=100)
    train.add_argument("--batch-size", type=int, default=1)
    train.add_argument("--max-seq-length", type=int, default=1024)
    train.add_argument("--learning-rate", type=float, default=1e-5)
    train.add_argument("--seed", type=int, default=0)
    train.set_defaults(run=_train)
    args = parser.parse_args(argv)
    try:
        import mlx_lm
    except ModuleNotFoundError as exc:
        if exc.name != "mlx_lm":
            raise
        parser.error("MLX-LM is optional; install it with pip install '.[lm]'")
    try:
        if args.model.startswith("~"):
            args.model = str(Path(args.model).expanduser())
        args.run(args, mlx_lm)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
