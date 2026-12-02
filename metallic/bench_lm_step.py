"""Compare synchronized full MLX-LM optimizer steps, not just token loss."""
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

from .dispatch import loss_backend
from .lm import make_training_loss
from .timing import device_info


def load_model(a, quantized):
    if a.model:
        from mlx_lm import load
        model, _, config = load(str(a.model.expanduser()), return_config=True)
        if bool(config.get("quantization") or config.get("quantization_config")) != quantized:
            raise ValueError("local checkpoint quantization does not match --base")
        return model, config["vocab_size"]
    from mlx_lm.models.llama import Model, ModelArgs
    model = Model(ModelArgs(model_type="llama", hidden_size=256, intermediate_size=768,
                            num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2,
                            vocab_size=a.vocab, rms_norm_eps=1e-5, tie_word_embeddings=True))
    model.set_dtype(mx.bfloat16)
    if quantized:
        nn.quantize(model, group_size=64, bits=4)
    return model, a.vocab


def make_arm(a, quantized, backend, tokens):
    from mlx_lm.tuner.utils import linear_to_lora_layers
    mx.random.seed(a.seed)
    model, vocab = load_model(a, quantized)
    if a.tune == "lora":
        model.freeze()
        linear_to_lora_layers(model, 2, {"rank": a.rank, "scale": 1.0, "dropout": 0.0})
    model.train()
    if not model.trainable_parameters():
        raise ValueError("no trainable parameters")
    dtype = model(tokens[:, :1]).dtype
    opt = Adam(learning_rate=1e-4)
    with_grad = nn.value_and_grad(model, make_training_loss(backend))
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, lengths):
        (loss, count), grad = with_grad(model, x, lengths)
        opt.update(model, grad)
        return loss, count

    mx.eval(state)
    return step, state, model, vocab, dtype


def run(a, base):
    quantized = base == "4bit"
    if quantized and a.tune == "full":
        raise ValueError("full-weight training needs a dense checkpoint")
    if a.model:
        vocab = json.loads((a.model.expanduser() / "config.json").read_text())["vocab_size"]
    else:
        vocab = a.vocab
    rng = random.Random(a.seed)
    tokens = mx.array([[rng.randrange(vocab) for _ in range(a.seq + 1)] for _ in range(a.batch)], mx.int32)
    # Exercise completion masking and an unused suffix without changing the forward shape.
    lengths = mx.array([[max(1, a.seq // 4), a.seq] for _ in range(a.batch)], mx.int32)
    mx.eval(tokens, lengths)
    arms = {name: make_arm(a, quantized, name, tokens) for name in ("native", "metal")}
    ref, other = (dict(tree_flatten(v[2].trainable_parameters())) for v in arms.values())
    if ref.keys() != other.keys() or not all(mx.array_equal(ref[k], other[k]).item() for k in ref):
        raise ArithmeticError("initial trainable states differ")
    if any(x[3] != vocab or x[4] != arms["native"][4] for x in arms.values()):
        raise ArithmeticError("logit shape or dtype differs")
    dtype = arms["native"][4]

    # Check step-1 exact gradient parity before any optimizer step (catches gradient bugs directly
    # without Adam's sign-flip amplification on near-zero coordinates).
    ref_model = arms["native"][2]
    (_, _), g_nat = nn.value_and_grad(ref_model, make_training_loss("native"))(ref_model, tokens, lengths)
    (_, _), g_met = nn.value_and_grad(ref_model, make_training_loss("metal"))(ref_model, tokens, lengths)
    mx.eval(g_nat, g_met)
    fg0, fg1 = dict(tree_flatten(g_nat)), dict(tree_flatten(g_met))
    grad_l2_diff = sum(mx.sum((fg0[k].astype(mx.float32) - fg1[k].astype(mx.float32)) ** 2).item() for k in fg0) ** 0.5
    grad_l2_ref = sum(mx.sum(fg0[k].astype(mx.float32) ** 2).item() for k in fg0) ** 0.5
    step1_grad_rel_l2 = grad_l2_diff / max(grad_l2_ref, 1e-12)
    del g_nat, g_met, fg0, fg1

    def one(name, record):
        step, state, _, _, _ = arms[name]
        mx.synchronize()
        if record:
            mx.reset_peak_memory()
        start = perf_counter_ns()
        loss, count = step(tokens, lengths)
        mx.eval(state, loss, count)
        mx.synchronize()
        elapsed = (perf_counter_ns() - start) / 1e6
        result = {"ms": elapsed, "loss": loss.item(), "tokens": count.item()}
        if record:
            result["peak_active_mib"] = mx.get_peak_memory() / 2**20
        return result

    def compare(p):
        x, y = p["native"], p["metal"]
        if x["tokens"] != y["tokens"] or x["tokens"] != a.batch * (a.seq - max(1, a.seq // 4)):
            raise ArithmeticError("supervised token counts disagree")
        if not abs(x["loss"] - y["loss"]) <= a.loss_atol:
            raise ArithmeticError(f"step losses differ: {x['loss']} vs {y['loss']}")

    wire = {"native": [], "metal": []}
    order = ["native", "metal"]
    for i in range(a.warmup + a.repeats):
        order = order[::-1] if i else order
        measured = i >= a.warmup
        reads = {name: one(name, measured) for name in order}
        compare(reads)
        if measured:
            for name in order:
                wire[name].append(reads[name])
    p, q = (dict(tree_flatten(v[2].trainable_parameters())) for v in arms.values())
    peak_delta = max(mx.max(mx.abs(p[k].astype(mx.float32)-q[k].astype(mx.float32))).item() for k in p)
    update_l2_diff = sum(mx.sum((p[k].astype(mx.float32) - q[k].astype(mx.float32)) ** 2).item() for k in p) ** 0.5
    update_l2_ref = sum(mx.sum((p[k].astype(mx.float32) - ref[k].astype(mx.float32)) ** 2).item() for k in p) ** 0.5
    update_rel_l2 = update_l2_diff / max(update_l2_ref, 1e-12)
    # Verify step-1 gradients and multi-step parameter displacement; never report a speedup on parity failure.
    movements = {name: max(mx.max(mx.abs(final[k].astype(mx.float32) - ref[k].astype(mx.float32))).item()
                           for k in ref) for name, final in (("native", p), ("metal", q))}
    if not all(v > 0 for v in movements.values()):
        raise ArithmeticError("one or both optimizers never changed a trainable parameter")
    parity = (step1_grad_rel_l2 <= a.grad_rtol) and (update_rel_l2 <= a.update_rtol)
    med = {k: median(x["ms"] for x in rows) for k, rows in wire.items()}
    auto = loss_backend((a.batch * a.seq, vocab), dtype, 0, backend="auto")
    return {"base": base, "vocab": vocab, "logit_dtype": str(dtype), "auto": auto, "median_ms": med,
            "step1_grad_rel_l2": step1_grad_rel_l2, "update_rel_l2": update_rel_l2,
            "peak_trainable_abs_difference": peak_delta, "max_parameter_movement": movements,
            "update_check_passed": parity, "speedup": med["native"]/med["metal"] if parity else None,
            "samples": wire}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, help="optional cached local MLX-LM checkpoint (no downloads)")
    p.add_argument("--base", nargs="+", choices=("dense", "4bit"), default=["dense", "4bit"])
    p.add_argument("--tune", choices=("lora", "full"), default="lora")
    p.add_argument("--seq", type=int, default=128, help="input tokens excluding the shifted target")
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--vocab", type=int, default=151936, help="random-fixture vocabulary")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=6)
    p.add_argument("--seed", type=int, default=91)
    p.add_argument("--loss-atol", type=float, default=.005)
    p.add_argument("--grad-rtol", type=float, default=.005)
    p.add_argument("--update-rtol", type=float, default=.05)
    p.add_argument("--json", type=Path, help="new output file; existing files are not overwritten")
    a = p.parse_args(argv)
    if a.seq < 2 or min(a.batch, a.vocab, a.rank, a.repeats, a.warmup) < 1:
        p.error("positive sizes, warmups and repeats are required, and --seq must be at least two")
    if a.model and (len(a.base) != 1 or not a.model.expanduser().is_dir()):
        p.error("--model requires a local checkpoint directory and one --base value")
    if a.tune == "full" and "4bit" in a.base:
        p.error("full fine-tuning requires --base dense")
    if a.json and a.json.exists():
        p.error("--json must not exist")
    if not mx.metal.is_available():
        p.error("this benchmark requires an active Metal GPU")
    out = {"environment": {**device_info(), "mlx_lm": version("mlx-lm")},
           "input": "local checkpoint" if a.model else "random-weight Llama fixture",
           "settings": {k: v for k, v in vars(a).items() if k not in ("model", "json")}, "results": []}
    for base in a.base:
        row = run(a, base)
        out["results"].append(row)
        comparison = f"{row['speedup']:.3f}x" if row["update_check_passed"] else "REJECTED: optimizer-state comparison failed"
        print(f"{base}: native {row['median_ms']['native']:.3f} ms; Metal {row['median_ms']['metal']:.3f} ms; "
              f"{comparison} (auto: {row['auto']}; step1 grad relL2: {row['step1_grad_rel_l2']:.3g}; "
              f"update relL2: {row['update_rel_l2']:.3g}; peak abs diff: {row['peak_trainable_abs_difference']:.4g})",
              flush=True)
    if a.json:
        with a.json.open("x") as f:
            json.dump(out, f, indent=2)
            f.write("\n")
    if not all(row["update_check_passed"] for row in out["results"]):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
