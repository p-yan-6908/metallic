"""Benchmark fused Cut Cross-Entropy (projection + loss + backward) vs stock MLX and Metal CE."""
import argparse
from functools import partial
from importlib.metadata import version
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import mlx.core as mx
import mlx.nn as nn
from mlx.optimizers import Adam
from mlx.utils import tree_flatten

from .cce import linear_cross_entropy, quantized_linear_cross_entropy, quantized_reference
from .lm import make_training_loss
from .loss import cross_entropy
from .timing import device_info


def _time_arm(fn, *args, record=False):
    mx.synchronize()
    base_bytes = mx.get_active_memory() if record else 0
    if record:
        mx.reset_peak_memory()
    start = perf_counter_ns()
    out = fn(*args)
    mx.eval(out)
    mx.synchronize()
    elapsed = (perf_counter_ns() - start) / 1e6
    sample = {"ms": elapsed}
    if record:
        peak_bytes = mx.get_peak_memory()
        sample["peak_active_mib"] = peak_bytes / 2**20
        sample["delta_active_mib"] = (peak_bytes - base_bytes) / 2**20
    return out, sample


def run_head(args):
    """Compare compiled projection + loss + backward for native, metal CE, and fused CCE."""
    dtype = getattr(mx, args.dtype)
    mx.random.seed(args.seed)
    h = mx.random.normal((args.rows, args.dim), dtype=dtype) * 0.1
    w = mx.random.normal((args.vocab, args.dim), dtype=dtype) * 0.1
    valid_rows = max(1, int(round(args.rows * args.supervised_fraction)))
    y_all = mx.random.randint(0, args.vocab, (args.rows,)).astype(mx.int32)
    if valid_rows < args.rows:
        y = mx.concatenate([mx.full((args.rows - valid_rows,), -100, mx.int32), y_all[args.rows - valid_rows:]])
    else:
        y = y_all

    quant_bits = None if args.base == "dense" else int(args.base.replace("bit", ""))
    if quant_bits is not None:
        qw, qs, qb = mx.quantize(w, group_size=args.group_size, bits=quant_bits)
        mx.eval(h, qw, qs, qb, y)
        modes = [("qlora", (0,))]
    else:
        qw = qs = qb = None
        mx.eval(h, w, y)
        modes = [("lora", (0,)), ("full", (0, 1))] if args.tune == "both" else [(args.tune, (0,) if args.tune == "lora" else (0, 1))]

    results = []
    for mode_name, argnums in modes:
        if quant_bits is not None:
            def make_qfn(kind):
                if kind == "cce":
                    obj = lambda x: quantized_linear_cross_entropy(
                        x, qw, qs, qb, y, group_size=args.group_size, bits=quant_bits,
                        softcap=args.softcap, filter_eps=args.filter_eps,
                    ).sum() / valid_rows
                else:
                    obj = lambda x: cross_entropy(
                        mx.quantized_matmul(x, qw, qs, qb, transpose=True, group_size=args.group_size, bits=quant_bits),
                        y, args.softcap, backend=kind,
                    ).sum() / valid_rows
                return mx.compile(mx.value_and_grad(obj))

            arms = {k: make_qfn(k) for k in ("native", "metal", "cce")}
            ref_fn = mx.value_and_grad(
                lambda x: quantized_reference(
                    x, qw, qs, qb, y, group_size=args.group_size, bits=quant_bits, softcap=args.softcap,
                ).sum() / valid_rows,
            )
            l_ref, g_ref_single = ref_fn(h)
            l_cce, g_cce_single = arms["cce"](h)
            g_ref, g_cce = (g_ref_single,), (g_cce_single,)
            call_args = (h,)
        else:
            def make_fn(kind):
                if kind == "cce":
                    obj = lambda x, wt: linear_cross_entropy(
                        x, wt, y, args.softcap, filter_eps=args.filter_eps,
                    ).sum() / valid_rows
                else:
                    obj = lambda x, wt: cross_entropy(x @ wt.T, y, args.softcap, backend=kind).sum() / valid_rows
                return mx.compile(mx.value_and_grad(obj, argnums=argnums))

            arms = {k: make_fn(k) for k in ("native", "metal", "cce")}
            ref_fn = mx.value_and_grad(
                lambda x, wt: cross_entropy(
                    x.astype(mx.float32) @ wt.astype(mx.float32).T, y, args.softcap, backend="native",
                ).sum() / valid_rows,
                argnums=argnums,
            )
            l_ref, g_ref = ref_fn(h, w)
            l_cce, g_cce = arms["cce"](h, w)
            call_args = (h, w)

        mx.eval(l_ref, g_ref, l_cce, g_cce)
        loss_diff = abs(l_ref.item() - l_cce.item())
        grad_rel = {}
        names = ("dh", "dw")[:len(argnums)]
        for gname, gr, gc in zip(names, g_ref, g_cce):
            num = mx.sqrt(mx.sum((gr.astype(mx.float32) - gc.astype(mx.float32)) ** 2)).item()
            den = max(mx.sqrt(mx.sum(gr.astype(mx.float32) ** 2)).item(), 1e-12)
            grad_rel[gname] = num / den
        tol_g = 0.05 if args.filter_eps > 0 else 0.015
        if loss_diff > 1e-3 or any(v > tol_g for v in grad_rel.values()):
            raise ArithmeticError(f"CCE parity check failed: loss_diff={loss_diff}, grad_rel={grad_rel}")
        del l_ref, g_ref, l_cce, g_cce

        order = ["native", "metal", "cce"]
        samples = {k: [] for k in order}
        rng = random.Random(args.seed)
        for i in range(args.warmup + args.repeats):
            rng.shuffle(order)
            measured = i >= args.warmup
            for name in order:
                out, sample = _time_arm(arms[name], *call_args, record=measured)
                del out
                if measured:
                    samples[name].append(sample)

        med_ms = {k: median(s["ms"] for s in v) for k, v in samples.items()}
        med_mib = {k: median(s["peak_active_mib"] for s in v) for k, v in samples.items()}
        med_delta = {k: median(s["delta_active_mib"] for s in v) for k, v in samples.items()}
        row = {
            "mode": mode_name, "base": args.base, "rows": args.rows, "supervised_rows": valid_rows,
            "dim": args.dim, "vocab": args.vocab, "softcap": args.softcap, "filter_eps": args.filter_eps,
            "dtype": args.dtype,
            "loss_diff_vs_fp32": loss_diff, "grad_rel_l2_vs_fp32": grad_rel,
            "median_ms": med_ms, "median_peak_mib": med_mib, "median_delta_mib": med_delta,
            "speedup_vs_native": med_ms["native"] / med_ms["cce"],
            "delta_memory_ratio_vs_native": med_delta["native"] / max(med_delta["cce"], 1e-6),
            "samples": samples,
        }
        results.append(row)
        print(
            f"[head/{mode_name}] T={args.rows} (sup={valid_rows}) D={args.dim} V={args.vocab}: "
            f"native {med_ms['native']:.2f} ms (+{med_delta['native']:.1f} MiB) | "
            f"metal {med_ms['metal']:.2f} ms (+{med_delta['metal']:.1f} MiB) | "
            f"cce {med_ms['cce']:.2f} ms (+{med_delta['cce']:.1f} MiB) | "
            f"{row['speedup_vs_native']:.2f}x speed, {row['delta_memory_ratio_vs_native']:.1f}x less step MiB",
            flush=True,
        )
    return results


def run_step(args):
    """Compare complete dense BF16 or quantized QLoRA MLX-LM optimizer steps."""
    from mlx_lm.models.llama import Model, ModelArgs
    from mlx_lm.tuner.utils import linear_to_lora_layers

    rng = random.Random(args.seed)
    tokens = mx.array([[rng.randrange(args.vocab) for _ in range(args.rows + 1)]], mx.int32)
    valid_rows = max(1, int(round(args.rows * args.supervised_fraction)))
    start_pos = max(1, args.rows - valid_rows + 1) if valid_rows < args.rows else 1
    lengths = mx.array([[start_pos, args.rows + 1]], mx.int32)
    mx.eval(tokens, lengths)

    quant_bits = None if args.base == "dense" else int(args.base.replace("bit", ""))
    modes = ["qlora"] if quant_bits is not None else (["lora", "full"] if args.tune == "both" else [args.tune])
    results = []
    for tune in modes:
        def build_arm(backend):
            mx.random.seed(args.seed)
            model = Model(ModelArgs(
                model_type="llama", hidden_size=args.dim, intermediate_size=args.dim * 2,
                num_hidden_layers=2, num_attention_heads=max(4, args.dim // 64),
                num_key_value_heads=max(2, args.dim // 128), vocab_size=args.vocab,
                rms_norm_eps=1e-5, tie_word_embeddings=True,
            ))
            model.set_dtype(mx.bfloat16)
            if quant_bits is not None:
                nn.quantize(model, group_size=args.group_size, bits=quant_bits)
            if tune in ("lora", "qlora"):
                model.freeze()
                linear_to_lora_layers(model, 2, {"rank": 8, "scale": 1.0, "dropout": 0.0})
            model.train()
            opt = Adam(learning_rate=1e-4)
            vg = nn.value_and_grad(model, make_training_loss(backend))
            state = [model.state, opt.state]

            @partial(mx.compile, inputs=state, outputs=state)
            def step(x, lens):
                (loss, count), grad = vg(model, x, lens)
                opt.update(model, grad)
                return loss, count

            mx.eval(state)
            return step, state, model

        arms = {k: build_arm(k) for k in ("native", "metal", "cce")}
        # Check step-1 loss parity before running optimizer steps
        order = ["native", "metal", "cce"]
        samples = {k: [] for k in order}
        for i in range(args.warmup + args.repeats):
            rng.shuffle(order)
            measured = i >= args.warmup
            step_losses = {}
            for name in order:
                step, state, _ = arms[name]
                mx.synchronize()
                base_bytes = mx.get_active_memory() if measured else 0
                if measured:
                    mx.reset_peak_memory()
                t0 = perf_counter_ns()
                loss, count = step(tokens, lengths)
                mx.eval(state, loss, count)
                mx.synchronize()
                ms = (perf_counter_ns() - t0) / 1e6
                step_losses[name] = loss.item()
                if measured:
                    peak_bytes = mx.get_peak_memory()
                    samples[name].append({
                        "ms": ms, "loss": loss.item(), "tokens": count.item(),
                        "peak_active_mib": peak_bytes / 2**20,
                        "delta_active_mib": (peak_bytes - base_bytes) / 2**20,
                    })
            if abs(step_losses["native"] - step_losses["cce"]) > 0.02:
                raise ArithmeticError(f"step {i} loss mismatch: {step_losses}")

        med_ms = {k: median(s["ms"] for s in v) for k, v in samples.items()}
        med_mib = {k: median(s["peak_active_mib"] for s in v) for k, v in samples.items()}
        med_delta = {k: median(s["delta_active_mib"] for s in v) for k, v in samples.items()}
        row = {
            "mode": tune, "seq": args.rows, "supervised_tokens": samples["native"][0]["tokens"],
            "dim": args.dim, "vocab": args.vocab,
            "median_ms": med_ms, "median_peak_mib": med_mib, "median_delta_mib": med_delta,
            "speedup_vs_native": med_ms["native"] / med_ms["cce"],
            "delta_memory_ratio_vs_native": med_delta["native"] / max(med_delta["cce"], 1e-6),
            "samples": samples,
        }
        results.append(row)
        print(
            f"[step/{tune}] seq={args.rows} (sup={row['supervised_tokens']}) D={args.dim} V={args.vocab}: "
            f"native {med_ms['native']:.2f} ms (+{med_delta['native']:.1f} MiB) | "
            f"metal {med_ms['metal']:.2f} ms (+{med_delta['metal']:.1f} MiB) | "
            f"cce {med_ms['cce']:.2f} ms (+{med_delta['cce']:.1f} MiB) | "
            f"{row['speedup_vs_native']:.2f}x speed, {row['delta_memory_ratio_vs_native']:.1f}x less step MiB",
            flush=True,
        )
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("head", "step", "both"), default="both")
    ap.add_argument("--tune", choices=("lora", "full", "both"), default="both")
    ap.add_argument("--base", choices=("dense", "4bit", "8bit"), default="dense")
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--vocab", type=int, default=151936)
    ap.add_argument("--softcap", type=float, default=0.0)
    ap.add_argument("--filter-eps", type=float, default=0.0)
    ap.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    ap.add_argument("--supervised-fraction", type=float, default=1.0)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--seed", type=int, default=91)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    if args.json and args.json.exists():
        ap.error("--json must not exist")
    if not mx.metal.is_available():
        ap.error("Metal GPU required")
    out = {
        "environment": {**device_info(), "mlx_lm": version("mlx-lm")},
        "settings": {k: v for k, v in vars(args).items() if k != "json"},
    }
    if args.mode in ("head", "both"):
        out["head"] = run_head(args)
    if args.mode in ("step", "both"):
        out["step"] = run_step(args)
    if args.json:
        with args.json.open("x", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
