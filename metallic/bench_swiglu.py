"""Benchmark fused Metal SwiGLU vs stock compiled MLX-LM SwiGLU (isolated + 12L LoRA step)."""
import argparse
from functools import partial
from importlib.metadata import version
import json
from pathlib import Path
from statistics import median
import time

import mlx.core as mx
import mlx.nn as nn
from mlx.optimizers import Adam

from .lm import make_training_loss
from .swiglu import _mlx_lm_stock_swiglu, swiglu as fused_swiglu, use_fused_swiglu
from .timing import device_info


def run(args):
    from mlx_lm.models.llama import Model, ModelArgs
    from mlx_lm.tuner.utils import linear_to_lora_layers

    stock_swiglu = _mlx_lm_stock_swiglu()

    mx.random.seed(args.seed)
    report = {
        "environment": {**device_info(), "mlx_lm": version("mlx-lm")},
        "isolated": [],
        "step": None,
    }

    print("=== Isolated SwiGLU Fwd + VJP (interleaved warmed) ===", flush=True)
    for shape in ((512, 4096), (1024, 8192), (2048, 11008)):
        for dtype_name in ("bfloat16", "float16"):
            dtype = getattr(mx, dtype_name)
            a = mx.random.normal(shape, dtype=dtype)
            b = mx.random.normal(shape, dtype=dtype)
            dy = mx.random.normal(shape, dtype=dtype) * 0.01
            mx.eval(a, b, dy)

            c_stock = mx.compile(lambda x, y, g: (stock_swiglu(x, y), *mx.vjp(stock_swiglu, [x, y], [g])[1]))
            c_fused = mx.compile(lambda x, y, g: (fused_swiglu(x, y), *mx.vjp(fused_swiglu, [x, y], [g])[1]))

            y0, da0, db0 = c_stock(a, b, dy)
            y1, da1, db1 = c_fused(a, b, dy)
            mx.eval(y0, da0, db0, y1, da1, db1)
            da_err = mx.max(mx.abs(da0.astype(mx.float32) - da1.astype(mx.float32))).item()
            db_err = mx.max(mx.abs(db0.astype(mx.float32) - db1.astype(mx.float32))).item()

            samples = {"stock": [], "fused": []}
            for t in range(-2, args.trials):
                for name, fn in (("stock", c_stock), ("fused", c_fused)):
                    mx.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(10):
                        mx.eval(fn(a, b, dy))
                    mx.synchronize()
                    dt = (time.perf_counter() - t0) * 1000.0 / 10.0
                    if t >= 0:
                        samples[name].append(dt)
            ms_s = median(samples["stock"])
            ms_f = median(samples["fused"])
            bytes_io = a.nbytes * 8  # fwd(3) + bwd(5)
            row = {
                "shape": list(shape), "dtype": dtype_name,
                "stock_ms": ms_s, "fused_ms": ms_f, "speedup": ms_s / ms_f,
                "stock_gb_s": bytes_io / (ms_s * 1e-3) / 1e9,
                "fused_gb_s": bytes_io / (ms_f * 1e-3) / 1e9,
                "max_da_err": da_err, "max_db_err": db_err,
            }
            report["isolated"].append(row)
            print(
                f"  {str(shape):14s} {dtype_name:8s}: stock {ms_s:.3f} ms ({row['stock_gb_s']:5.1f} GB/s) | "
                f"fused {ms_f:.3f} ms ({row['fused_gb_s']:5.1f} GB/s) -> {row['speedup']:.2f}x | "
                f"err=({da_err:.5f}, {db_err:.5f})",
                flush=True,
            )

    print("\n=== 12-Layer Llama LoRA Step (dim=1536, inter=6144, seq=1024, V=32000, CCE) ===", flush=True)
    tokens = mx.random.randint(0, 32000, (1, 1025), dtype=mx.int32)
    lengths = mx.array([[1, 1025]], dtype=mx.int32)
    mx.eval(tokens, lengths)

    def run_step_arm(enabled):
        mx.random.seed(args.seed)
        m = Model(ModelArgs(
            model_type="llama", hidden_size=1536, intermediate_size=6144,
            num_hidden_layers=12, num_attention_heads=12, num_key_value_heads=4,
            vocab_size=32000, rms_norm_eps=1e-5, tie_word_embeddings=True,
        ))
        m.set_dtype(mx.bfloat16)
        m.freeze()
        linear_to_lora_layers(m, 12, {"rank": 8, "scale": 10.0, "dropout": 0.0})
        m.train()
        opt = Adam(learning_rate=1e-4)
        vg = nn.value_and_grad(m, make_training_loss("cce"))
        state = [m.state, opt.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def step(x, lens):
            (loss, count), grad = vg(m, x, lens)
            opt.update(m, grad)
            return loss, count

        mx.eval(state)
        times, deltas = [], []
        with use_fused_swiglu(m, enabled=enabled):
            for i in range(-1, 5):
                mx.synchronize()
                base = mx.get_active_memory()
                mx.reset_peak_memory()
                t0 = time.perf_counter()
                loss, count = step(tokens, lengths)
                mx.eval(state, loss, count)
                mx.synchronize()
                dt = (time.perf_counter() - t0) * 1000.0
                delta = (mx.get_peak_memory() - base) / 2**20
                if i >= 0:
                    times.append(dt)
                    deltas.append(delta)
        return median(times), median(deltas), loss.item()

    ms_st, mem_st, loss_st = run_step_arm(False)
    ms_fu, mem_fu, loss_fu = run_step_arm(True)
    report["step"] = {
        "layers": 12, "dim": 1536, "intermediate": 6144, "seq": 1024, "vocab": 32000,
        "stock_ms": ms_st, "fused_ms": ms_fu, "speedup": ms_st / ms_fu,
        "stock_delta_mib": mem_st, "fused_delta_mib": mem_fu,
        "saved_mib": mem_st - mem_fu,
        "stock_loss": loss_st, "fused_loss": loss_fu,
    }
    print(
        f"  stock: {ms_st:.2f} ms (+{mem_st:.1f} MiB, loss={loss_st:.4f}) | "
        f"fused: {ms_fu:.2f} ms (+{mem_fu:.1f} MiB, loss={loss_fu:.4f}) | "
        f"{ms_st/ms_fu:.3f}x speed, saves {mem_st - mem_fu:.1f} MiB activation memory",
        flush=True,
    )

    if args.json:
        with args.json.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--seed", type=int, default=91)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    if args.json and args.json.exists():
        ap.error("--json must not exist")
    run(args)


if __name__ == "__main__":
    main()
