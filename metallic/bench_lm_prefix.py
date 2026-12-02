"""Benchmark native MLX-LM prefix reuse on an offline BF16 Llama fixture."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import random
from statistics import median
import time

import mlx.core as mx
from mlx.utils import tree_flatten

from .lm_prefix import PREFILL_STEP_SIZE, NativePrefixMemo
from .timing import device_info


def _sample(model, ids, tokens, step, memo):
    from mlx_lm.generate import generate_step, generation_stream

    mx.synchronize(generation_stream)
    mx.reset_peak_memory()
    start = time.perf_counter()
    tail, opts, reused = memo.plan(ids) if memo else (ids, {"prefill_step_size": step}, 0)
    generated, first = [], None
    request = mx.array(tail, mx.int32)
    for token, _ in generate_step(request, model, max_tokens=tokens, stream=generation_stream, **opts):
        if first is None:
            first = time.perf_counter()
        generated.append(token)
    mx.synchronize(generation_stream)
    if len(generated) != tokens:
        raise RuntimeError("stock decoder did not produce the requested token count")
    return {
        "ttft_ms": 1000 * (first - start), "wall_ms": 1000 * (time.perf_counter() - start),
        "retained_mib": (memo.nbytes if memo else 0) / 2**20,
        "peak_mlx_mib": mx.get_peak_memory() / 2**20, "reused_tokens": reused, "generated_ids": generated,
    }


def run(args):
    from mlx_lm.models.llama import Model, ModelArgs

    step, shared = args.prefill_step_size, args.shared_tokens
    if min(step, shared, args.trials, args.tokens, args.budget_mib) < 1 or shared % step:
        raise ValueError("positive counts and budget required, and shared tokens must be a whole number of chunks")
    mx.random.seed(91)
    config = dict(model_type="llama", hidden_size=512, intermediate_size=1536, num_hidden_layers=8,
                  num_attention_heads=8, num_key_value_heads=2, vocab_size=8192, rms_norm_eps=1e-5)
    model = Model(ModelArgs(**config))
    model.set_dtype(mx.bfloat16)
    model.eval()
    mx.eval(model.parameters())
    rng = random.Random(91)
    document = [rng.randrange(1, config["vocab_size"]) for _ in range(shared)]
    prompts = [document + [rng.randrange(1, config["vocab_size"]) for _ in range(32)] for _ in range(3)]
    samples = {"stock": [], "fill": [], "hit": []}
    for trial in range(-1, args.trials):  # warm compilation of both arms on the same resident model
        order = ["stock", "reuse"]
        rng.shuffle(order)
        paired = {}
        for arm in order:
            memo = NativePrefixMemo(model, tokens=shared, budget_bytes=args.budget_mib * 2**20,
                                    step=step) if arm == "reuse" else None
            paired[arm] = []
            for i, prompt in enumerate(prompts):
                row = _sample(model, prompt, args.tokens, step, memo)
                row.update(trial=trial, prompt=i)
                paired[arm].append(row["generated_ids"])
                label = "stock" if arm == "stock" else "fill" if i == 0 else "hit"
                expected_reuse = shared if label == "hit" else 0
                if row["reused_tokens"] != expected_reuse:
                    raise RuntimeError("missing expected cache reuse; check KV type and --budget-mib")
                if trial >= 0:
                    samples[label].append(row)
            if memo:
                memo.clear()
        if paired["stock"] != paired["reuse"]:
            raise ArithmeticError(f"generation token IDs differ against stock in trial {trial}")

    def summary(rows):
        return {k: median(row[k] for row in rows) for k in ("ttft_ms", "wall_ms", "retained_mib", "peak_mlx_mib")}

    summaries = {
        "stock_first": summary([r for r in samples["stock"] if r["prompt"] == 0]),
        "stock_matching_hits": summary([r for r in samples["stock"] if r["prompt"] != 0]),
        "fill": summary(samples["fill"]), "hit": summary(samples["hit"]),
    }
    for label, med in summaries.items():
        print(f'{label:>20}: TTFT {med["ttft_ms"]:.1f} ms, total {med["wall_ms"]:.1f} ms, '
              f'retained {med["retained_mib"]:.1f} MiB, peak MLX {med["peak_mlx_mib"]:.1f} MiB')
    print(f"Matched stock token IDs on {3 * args.trials}/{3 * args.trials} measured requests")
    out = dict(env=device_info(), mlx_lm=version("mlx-lm"), model=config, dtype="bfloat16", seed=91,
               random_weights=True, parameters=sum(x.size for _, x in tree_flatten(model.parameters())),
               prefill_step_size=step, shared_tokens=shared, suffix_tokens=32, generation_tokens=args.tokens,
               trials=args.trials, budget_mib=args.budget_mib, summary=summaries, samples=samples)
    if args.json:
        args.json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefill-step-size", type=int, default=PREFILL_STEP_SIZE)
    parser.add_argument("--shared-tokens", type=int, default=4096)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--budget-mib", type=int, default=128)
    parser.add_argument("--json", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
