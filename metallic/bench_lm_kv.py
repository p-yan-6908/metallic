"""Benchmark native MLX-LM BF16 vs quantized (8-bit, 4-bit, optional 2-bit) KV cache on long contexts."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import random
from statistics import median
import time

import mlx.core as mx
from mlx.utils import tree_flatten

from .qsdpa import use_fused_qsdpa
from .timing import device_info


def _cache_nbytes(cache):
    total = 0
    for entry in cache:
        if hasattr(entry, "nbytes"):
            total += entry.nbytes
        else:
            for arr in entry.state:
                if isinstance(arr, mx.array):
                    total += arr.nbytes
                elif isinstance(arr, (tuple, list)):
                    total += sum(x.nbytes for x in arr if isinstance(x, mx.array))
    return total


def _sample(model, prompt_ids, gen_tokens, *, kv_bits, kv_group_size, prefill_step_size, quantized_kv_start=0, fused_kv_attn=False):
    from mlx_lm.generate import generate_step, generation_stream
    from mlx_lm.models.cache import make_prompt_cache

    mx.synchronize(generation_stream)
    mx.reset_peak_memory()
    cache = make_prompt_cache(model)
    opts = {"prompt_cache": cache, "prefill_step_size": prefill_step_size}
    if kv_bits is not None:
        opts.update(kv_bits=kv_bits, kv_group_size=kv_group_size, quantized_kv_start=quantized_kv_start)

    t0 = time.perf_counter()
    first = None
    first_logprobs = None
    last_logprobs = None
    generated = []
    request = mx.array(prompt_ids, mx.int32)
    with use_fused_qsdpa(enabled=fused_kv_attn):
        for token, logprobs in generate_step(request, model, max_tokens=gen_tokens, stream=generation_stream, **opts):
            if first is None:
                first = time.perf_counter()
                first_logprobs = mx.array(logprobs)
            last_logprobs = mx.array(logprobs)
            generated.append(int(token))
        mx.synchronize(generation_stream)
    t1 = time.perf_counter()
    if len(generated) != gen_tokens:
        raise RuntimeError(f"expected {gen_tokens} generated tokens, got {len(generated)}")
    ttft_ms = 1000.0 * (first - t0)
    decode_s = max(t1 - first, 1e-9)
    decode_tps = (gen_tokens - 1) / decode_s if gen_tokens > 1 else 0.0
    kv_mib = _cache_nbytes(cache) / 2**20
    peak_mib = mx.get_peak_memory() / 2**20
    del cache
    return {
        "ttft_ms": ttft_ms,
        "decode_tps": decode_tps,
        "wall_ms": 1000.0 * (t1 - t0),
        "kv_mib": kv_mib,
        "peak_mlx_mib": peak_mib,
        "generated_ids": generated,
    }, first_logprobs, last_logprobs


def _kl_and_lmax(ref_lp, cand_lp):
    r = ref_lp.astype(mx.float32)
    c = cand_lp.astype(mx.float32)
    p = mx.exp(r)
    kl = mx.sum(p * (r - c)).item()
    lmax = mx.max(mx.abs(r - c)).item()
    return max(0.0, kl), lmax


def run(args):
    from mlx_lm.models.llama import Model, ModelArgs

    if args.model:
        from mlx_lm import load
        model, _, config = load(str(args.model.expanduser()), return_config=True)
        vocab = config["vocab_size"]
        model_info = {"local_model": True, "vocab_size": vocab, "model_type": config.get("model_type")}
    else:
        mx.random.seed(args.seed)
        config = dict(
            model_type="llama", hidden_size=args.dim, intermediate_size=args.dim * 2,
            num_hidden_layers=args.layers, num_attention_heads=args.dim // 64,
            num_key_value_heads=args.kv_heads, vocab_size=8192, rms_norm_eps=1e-5,
        )
        model = Model(ModelArgs(**config))
        model.set_dtype(mx.bfloat16)
        vocab = config["vocab_size"]
        model_info = {"random_weights": True, **config}
    model.eval()
    mx.eval(model.parameters())

    rng = random.Random(args.seed)
    # Compare BF16 control against prefill-quantized (start=0) and post-prefill-quantized (start=ctx),
    # optionally with Metallic fused quantized SDPA (--include-fused).
    arms = [("bf16", None, "none", False)]
    for b in args.bits:
        arms.append((f"q{b}_prefill", b, "zero", False))
        arms.append((f"q{b}_post", b, "post", False))
        if args.include_fused:
            arms.append((f"q{b}_pre_fus", b, "zero", True))
            arms.append((f"q{b}_post_fus", b, "post", True))
    report = {
        "environment": {**device_info(), "mlx_lm": version("mlx-lm")},
        "model": model_info,
        "parameters": sum(x.size for _, x in tree_flatten(model.parameters())),
        "settings": {k: v for k, v in vars(args).items() if k not in ("model", "json")},
        "results": [],
    }

    for ctx in args.contexts:
        prompt = [rng.randrange(1, vocab) for _ in range(ctx)]
        samples = {name: [] for name, _, _, _ in arms}
        fidelity = {name: {"kl": [], "logprob_lmax": [], "last_kl": [], "top1_match": 0, "seq_match": 0} for name, _, _, _ in arms}

        for trial in range(-1, args.trials):
            order = list(arms)
            rng.shuffle(order)
            trial_out = {}
            trial_lp = {}
            trial_last_lp = {}
            for name, bits, mode, fused in order:
                start_at = ctx if mode == "post" else 0
                row, lp, last_lp = _sample(
                    model, prompt, args.tokens, kv_bits=bits,
                    kv_group_size=args.kv_group_size, prefill_step_size=args.prefill_step_size,
                    quantized_kv_start=start_at, fused_kv_attn=fused,
                )
                trial_out[name] = row
                trial_lp[name] = lp
                trial_last_lp[name] = last_lp
            if trial >= 0:
                ref_lp = trial_lp["bf16"]
                ref_last_lp = trial_last_lp["bf16"]
                ref_ids = trial_out["bf16"]["generated_ids"]
                for name, _, _, _ in arms:
                    row = trial_out[name]
                    kl, lmax = _kl_and_lmax(ref_lp, trial_lp[name])
                    last_kl, _ = _kl_and_lmax(ref_last_lp, trial_last_lp[name])
                    row["first_token_kl"] = kl
                    row["first_token_logprob_lmax"] = lmax
                    row["last_token_kl"] = last_kl
                    row["top1_match"] = row["generated_ids"][0] == ref_ids[0]
                    row["seq_match"] = row["generated_ids"] == ref_ids
                    samples[name].append(row)
                    fidelity[name]["kl"].append(kl)
                    fidelity[name]["logprob_lmax"].append(lmax)
                    fidelity[name]["last_kl"].append(last_kl)
                    fidelity[name]["top1_match"] += int(row["top1_match"])
                    fidelity[name]["seq_match"] += int(row["seq_match"])
            del trial_lp, trial_last_lp

        summary = {}
        for name, _, _, _ in arms:
            rows = samples[name]
            summary[name] = {
                "ttft_ms": median(r["ttft_ms"] for r in rows),
                "decode_tps": median(r["decode_tps"] for r in rows),
                "kv_mib": median(r["kv_mib"] for r in rows),
                "peak_mlx_mib": median(r["peak_mlx_mib"] for r in rows),
                "first_token_kl": median(fidelity[name]["kl"]),
                "first_token_logprob_lmax": median(fidelity[name]["logprob_lmax"]),
                "last_token_kl": median(fidelity[name]["last_kl"]),
                "top1_match_rate": fidelity[name]["top1_match"] / args.trials,
                "seq_match_rate": fidelity[name]["seq_match"] / args.trials,
            }
        report["results"].append({"context": ctx, "summary": summary, "samples": samples})
        print(f"=== context={ctx} (gen={args.tokens}, group={args.kv_group_size}) ===", flush=True)
        base_kv = summary["bf16"]["kv_mib"]
        base_tps = summary["bf16"]["decode_tps"]
        for name, _, _, _ in arms:
            s = summary[name]
            print(
                f"  {name:11s}: TTFT {s['ttft_ms']:7.1f} ms | decode {s['decode_tps']:6.1f} tok/s ({s['decode_tps']/base_tps:.2f}x) | "
                f"KV {s['kv_mib']:6.1f} MiB ({base_kv/max(s['kv_mib'],1e-6):.2f}x) | "
                f"peak {s['peak_mlx_mib']:6.1f} MiB | KL0 {s['first_token_kl']:.2e} | KLn {s['last_token_kl']:.2e} | "
                f"seq {s['seq_match_rate']*100:3.0f}%",
                flush=True,
            )

    if args.json:
        with args.json.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, help="optional local MLX-LM checkpoint")
    ap.add_argument("--contexts", type=int, nargs="+", default=[4096, 8192, 16384])
    ap.add_argument("--bits", type=int, nargs="+", default=[8, 4])
    ap.add_argument("--kv-group-size", type=int, default=64)
    ap.add_argument("--prefill-step-size", type=int, default=2048)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--include-fused", action="store_true", help="also benchmark Metallic fused quantized SDPA arms")
    ap.add_argument("--seed", type=int, default=91)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    if args.json and args.json.exists():
        ap.error("--json must not exist")
    run(args)


if __name__ == "__main__":
    main()
