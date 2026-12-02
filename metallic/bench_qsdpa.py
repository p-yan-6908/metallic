"""Benchmark fused compressed-domain quantized SDPA vs stock MLX Q-SDPA and BF16 FlashAttention."""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import mlx.core as mx

from .qsdpa import _reference_qsdpa, quantized_scaled_dot_product_attention
from .timing import device_info


def _time_cold_decode(layers_q, layers_kq, layers_vq, layers_k_bf, layers_v_bf, *, scale, bits, group_size, trials):
    n_layers = len(layers_q)

    def run_fused():
        outs = [
            quantized_scaled_dot_product_attention(q, kq, vq, scale=scale, mask=None, group_size=group_size, bits=bits)
            for q, kq, vq in zip(layers_q, layers_kq, layers_vq)
        ]
        mx.eval(*outs)
        return outs[0]

    def run_stock():
        outs = [
            _reference_qsdpa(q, kq, vq, scale=scale, mask=None, group_size=group_size, bits=bits)
            for q, kq, vq in zip(layers_q, layers_kq, layers_vq)
        ]
        mx.eval(*outs)
        return outs[0]

    def run_bf16():
        outs = [
            mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=None)
            for q, k, v in zip(layers_q, layers_k_bf, layers_v_bf)
        ]
        mx.eval(*outs)
        return outs[0]

    # Verify parity once before timing
    o_f = run_fused()
    o_s = run_stock()
    o_b = run_bf16()
    max_err = mx.max(mx.abs(o_f.astype(mx.float32) - o_s.astype(mx.float32))).item()
    del o_f, o_s, o_b

    # Interleaved warmed timing (one cold pass over all layers per sample -> per-layer ms)
    times = {"fused": [], "stock_q": [], "bf16_flash": []}
    for t in range(-2, trials):
        for name, fn in (("fused", run_fused), ("stock_q", run_stock), ("bf16_flash", run_bf16)):
            mx.synchronize()
            t0 = time.perf_counter()
            fn()
            mx.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0 / n_layers
            if t >= 0:
                times[name].append(dt)
    return {k: median(v) for k, v in times.items()}, max_err


def _time_prefill(q, kq, vq, k_bf, v_bf, *, scale, bits, group_size, trials):
    def run_fused():
        out = quantized_scaled_dot_product_attention(q, kq, vq, scale=scale, mask="causal", group_size=group_size, bits=bits)
        mx.eval(out)
        return out

    def run_stock():
        out = _reference_qsdpa(q, kq, vq, scale=scale, mask="causal", group_size=group_size, bits=bits)
        mx.eval(out)
        return out

    def run_bf16():
        out = mx.fast.scaled_dot_product_attention(q, k_bf, v_bf, scale=scale, mask="causal")
        mx.eval(out)
        return out

    o_f = run_fused()
    o_s = run_stock()
    run_bf16()
    max_err = mx.max(mx.abs(o_f.astype(mx.float32) - o_s.astype(mx.float32))).item()
    del o_f, o_s

    base_mem = mx.get_active_memory()
    times = {"fused": [], "stock_q": [], "bf16_flash": []}
    extra_mib = {}
    for t in range(-1, trials):
        for name, fn in (("fused", run_fused), ("stock_q", run_stock), ("bf16_flash", run_bf16)):
            mx.synchronize()
            mx.reset_peak_memory()
            t0 = time.perf_counter()
            fn()
            mx.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            peak_extra = max(0.0, (mx.get_peak_memory() - base_mem) / 2**20)
            if t >= 0:
                times[name].append(dt)
                extra_mib[name] = max(extra_mib.get(name, 0.0), peak_extra)
    return {k: median(v) for k, v in times.items()}, extra_mib, max_err


def run(args):
    mx.random.seed(args.seed)
    report = {
        "environment": device_info(),
        "settings": {k: v for k, v in vars(args).items() if k != "json"},
        "decode": [],
        "prefill": [],
    }

    print("=== Cold Multi-Layer Quantized Flash-Decoding (L=1, non-contiguous sliced KV) ===", flush=True)
    decode_configs = [
        # (label, Hq, Hkv, D, bits, gs, seqs, n_layers)
        ("llama3_8b_q4", 32, 8, 128, 4, 64, [4096, 16384, 32768], 6),
        ("llama3_8b_q8", 32, 8, 128, 8, 64, [4096, 16384, 32768], 6),
        ("llama3_8b_q2", 32, 8, 128, 2, 64, [16384, 32768], 6),
        ("qwen_g8_q4", 32, 4, 128, 4, 64, [4096, 16384, 32768], 6),
        ("d64_g4_q4", 16, 4, 64, 4, 64, [4096, 16384, 32768], 8),
    ]
    for label, hq, hkv, d, bits, gs, seqs, n_layers in decode_configs:
        scale = d ** -0.5
        for s in seqs:
            cap_s = ((s + 255) // 256) * 256 + 128  # force non-contiguous sliced KV cache
            layers_q, layers_kq, layers_vq, layers_k_bf, layers_v_bf = [], [], [], [], []
            for _ in range(n_layers):
                q = mx.random.normal((1, hq, 1, d), dtype=mx.bfloat16)
                k_cap = mx.random.normal((1, hkv, cap_s, d), dtype=mx.bfloat16)
                v_cap = mx.random.normal((1, hkv, cap_s, d), dtype=mx.bfloat16)
                kq_cap = mx.quantize(k_cap, group_size=gs, bits=bits)
                vq_cap = mx.quantize(v_cap, group_size=gs, bits=bits)
                layers_q.append(q)
                layers_kq.append(tuple(x[..., :s, :] for x in kq_cap))
                layers_vq.append(tuple(x[..., :s, :] for x in vq_cap))
                layers_k_bf.append(k_cap[..., :s, :])
                layers_v_bf.append(v_cap[..., :s, :])
            mx.eval(*layers_q, *layers_k_bf, *layers_v_bf, *[x for t in layers_kq for x in t], *[x for t in layers_vq for x in t])
            med, max_err = _time_cold_decode(
                layers_q, layers_kq, layers_vq, layers_k_bf, layers_v_bf,
                scale=scale, bits=bits, group_size=gs, trials=args.trials,
            )
            sp_q = med["stock_q"] / med["fused"]
            sp_bf = med["bf16_flash"] / med["fused"]
            row = {
                "label": label, "Hq": hq, "Hkv": hkv, "D": d, "bits": bits, "group_size": gs,
                "S": s, "n_layers": n_layers, "max_err": max_err,
                "fused_ms": med["fused"], "stock_q_ms": med["stock_q"], "bf16_flash_ms": med["bf16_flash"],
                "speedup_vs_stock_q": sp_q, "speedup_vs_bf16": sp_bf,
            }
            report["decode"].append(row)
            print(
                f"  {label:14s} S={s:5d}: fused {med['fused']:.3f} ms | stock_q {med['stock_q']:.3f} ms ({sp_q:.2f}x) | "
                f"bf16 {med['bf16_flash']:.3f} ms ({sp_bf:.2f}x) | err {max_err:.5f}",
                flush=True,
            )
            del layers_q, layers_kq, layers_vq, layers_k_bf, layers_v_bf

    print("\n=== Fused Quantized FlashAttention Prefill (causal, B=1, Hq=32, Hkv=8, D=128) ===", flush=True)
    for bits in (4, 8):
        for l, s in ((2048, 2048), (512, 16384), (2048, 16384)):
            scale = 128 ** -0.5
            q = mx.random.normal((1, l, 32, 128), dtype=mx.bfloat16).transpose(0, 2, 1, 3)
            k_bf = mx.random.normal((1, 8, s, 128), dtype=mx.bfloat16)
            v_bf = mx.random.normal((1, 8, s, 128), dtype=mx.bfloat16)
            kq = mx.quantize(k_bf, group_size=64, bits=bits)
            vq = mx.quantize(v_bf, group_size=64, bits=bits)
            mx.eval(q, k_bf, v_bf, kq, vq)
            med, extra, max_err = _time_prefill(q, kq, vq, k_bf, v_bf, scale=scale, bits=bits, group_size=64, trials=args.prefill_trials)
            sp_q = med["stock_q"] / med["fused"]
            row = {
                "bits": bits, "L": l, "S": s, "Hq": 32, "Hkv": 8, "D": 128, "max_err": max_err,
                "fused_ms": med["fused"], "stock_q_ms": med["stock_q"], "bf16_flash_ms": med["bf16_flash"],
                "speedup_vs_stock_q": sp_q,
                "fused_extra_mib": extra["fused"], "stock_q_extra_mib": extra["stock_q"],
                "bf16_extra_mib": extra["bf16_flash"],
            }
            report["prefill"].append(row)
            print(
                f"  q{bits} L={l:4d} S={s:5d}: fused {med['fused']:6.2f} ms (+{extra['fused']:5.1f} MiB) | "
                f"stock_q {med['stock_q']:6.2f} ms (+{extra['stock_q']:6.1f} MiB) -> {sp_q:.2f}x | "
                f"bf16 {med['bf16_flash']:6.2f} ms | err {max_err:.5f}",
                flush=True,
            )
            del q, k_bf, v_bf, kq, vq

    if args.json:
        with args.json.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--prefill-trials", type=int, default=4)
    ap.add_argument("--seed", type=int, default=91)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    if args.json and args.json.exists():
        ap.error("--json must not exist")
    run(args)


if __name__ == "__main__":
    main()
