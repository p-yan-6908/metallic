"""Paired, subprocess-isolated benchmark for SyzygyResearch/Majorana-1 on MLX/Metal.

Compares exact in-memory decode.py reference (spatial MXFP8 + BF16) against
Metallic's native compressed-domain modes (compact, core, fast-v4, fast) with
and without the cached Q8_0 DSpark speculative drafter. Records load time,
active/peak MLX memory, prefill latency, per-trial interleaved decode tok/s,
full token-ID SHA-256 hashes, and next-token logit parity against reference.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

import mlx.core as mx
import numpy as np

from .majorana import FORMAT, REPO, REV, majorana_verify_costs, open_majorana_pair
from .timing import device_info

DEFAULT_PROMPTS = [
    ("paris", "What is the capital of France? Reply with just the city name."),
    ("9x7", "What is 9 times 7? Reply with just the number."),
    ("salt", "What happens to ice when salt is sprinkled on it? Give a short everyday explanation and one practical example."),
    ("code", "Write a Python function to merge two sorted lists without sorting the result again. Include a short test."),
]

PREFILL_TEXT = (
    "In numerical linear algebra, structured orthogonal rotations such as the fast Walsh-Hadamard "
    "transform spread outlier activation energy evenly across coordinates so that low-rate vector "
    "and trellis quantizers operate on near-isotropic Gaussian distributions. "
) * 18 + "Summarize the main idea in one sentence."


def _sha256(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids).encode("utf-8")).hexdigest()


def _first_diff(a: list[int], b: list[int]) -> int | None:
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def _run_worker(args) -> dict:
    import mlx_dspark.inkling_fused as inf
    from mlx_dspark.generate import encode_prompt

    from .generate import decode_session

    mode_spec = args.worker_mode
    budget_gib = 12.0
    if "@" in mode_spec:
        mode, bg_s = mode_spec.split("@", 1)
        budget_gib = float(bg_s)
    else:
        mode = mode_spec
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    target, tok, draft, resolved, root = open_majorana_pair(args.model, mode=mode, budget_gib=budget_gib)
    load_s = time.perf_counter() - t0
    active_load = mx.get_active_memory() / (1024 ** 3)
    peak_load = mx.get_peak_memory() / (1024 ** 3)
    ac = target.model.__dict__.get("_adaptive_cache")

    # Capture next-token FP32 logits on the held-out prompt for exact parity comparison.
    lm = target.model.language_model
    probe_ids = encode_prompt(tok, DEFAULT_PROMPTS[2][1], use_chat=True)
    probe_arr = mx.array([probe_ids], dtype=mx.int32)
    cache = target.make_cache()
    logits = lm(probe_arr, cache=cache).logits[0, -1].astype(mx.float32)
    mx.eval(logits)
    logits_np = np.asarray(logits)
    if args.logits_out:
        np.save(args.logits_out, logits_np)
    top5 = np.argsort(logits_np)[-5:][::-1].tolist()
    del cache, logits
    mx.clear_cache()

    # Medium-context (~512-token) prefill timing (1 warmup + 2 measured).
    pf_ids = encode_prompt(tok, PREFILL_TEXT, use_chat=True)
    pf_arr = mx.array([pf_ids], dtype=mx.int32)
    pf_times = []
    for rep in range(3):
        c = target.make_cache()
        t_p0 = time.perf_counter()
        out = lm(pf_arr, cache=c).logits[:, -1:]
        mx.eval(out)
        dt = time.perf_counter() - t_p0
        if rep > 0:
            pf_times.append(dt)
        del c, out
        mx.clear_cache()

    if mode == "reference":
        arms = [
            ("unfused_greedy", 0, False, False, False),
            ("fused_greedy", 0, False, True, False),
            ("stock_dspark", args.cap, False, True, False),
            ("metallic_dspark", args.cap, True, True, False),
        ]
    else:
        arms = [("greedy", 0, False, True, False)]
        if draft is not None and args.cap > 0:
            arms.append(("dspark", args.cap, False, True, False))
            if args.include_adaptive_cap:
                arms.append(("dspark_prefixcap", args.cap, False, True, True))

    # Warmup every arm (on adaptive mode also warm briefly across prompts so cache starts populated like a warm session).
    for _, cap, use_k, fused_on, use_pc in arms:
        inf.set_enabled(lm, fused_on)
        costs = majorana_verify_costs(resolved, budget_gib=budget_gib) if use_pc else None
        with decode_session(target, tok, draft, cap=cap, kernel=use_k, lookup=False, costs=costs, allow_native_costs=use_pc) as (one, _):
            warm_list = DEFAULT_PROMPTS if (ac is not None and cap == 0) else DEFAULT_PROMPTS[:1]
            for _, p in warm_list:
                for _ in range(args.warmup):
                    one(p, min(32, args.tokens))
    if ac is not None:
        ac.reset_stats()

    records: dict[tuple[str, str], list[dict]] = {}
    token_lists: dict[tuple[str, str], list[int]] = {}
    for trial in range(args.repeats):
        order = arms if trial % 2 == 0 else list(reversed(arms))
        for arm_name, cap, use_k, fused_on, use_pc in order:
            inf.set_enabled(lm, fused_on)
            costs = majorana_verify_costs(resolved, budget_gib=budget_gib) if use_pc else None
            with decode_session(target, tok, draft, cap=cap, kernel=use_k, lookup=False, costs=costs, allow_native_costs=use_pc) as (one, n_wrap):
                for pname, prompt in DEFAULT_PROMPTS:
                    t_w0 = time.perf_counter()
                    r = one(prompt, args.tokens)
                    wall = time.perf_counter() - t_w0
                    rec = {
                        "trial": trial,
                        "decode_tok_s": float(r.decode_tokens_per_sec),
                        "prefill_s": float(r.prefill_seconds),
                        "wall_s": float(wall),
                        "tokens": int(r.num_tokens),
                        "rounds": int(r.num_rounds),
                        "mean_accept": float(getattr(r, "mean_accept_len", 1.0)),
                        "wrapped_attn": int(n_wrap),
                        "sha256": _sha256(r.token_ids),
                    }
                    records.setdefault((arm_name, pname), []).append(rec)
                    token_lists.setdefault((arm_name, pname), list(r.token_ids))

    peak_after = mx.get_peak_memory() / (1024 ** 3)
    active_after = mx.get_active_memory() / (1024 ** 3)

    summary = []
    for arm_name, cap, use_k, fused_on, use_pc in arms:
        greedy_key = "fused_greedy" if mode == "reference" else "greedy"
        for pname, _ in DEFAULT_PROMPTS:
            recs = records[(arm_name, pname)]
            ids = token_lists[(arm_name, pname)]
            g_ids = token_lists[(greedy_key, pname)]
            shas = {r["sha256"] for r in recs}
            summary.append({
                "mode": mode_spec,
                "arm": arm_name,
                "cap": cap,
                "adaptive_cap": use_pc,
                "metallic_bf16_attn": use_k,
                "inkling_fused": fused_on,
                "prompt": pname,
                "median_decode_tok_s": round(statistics.median(r["decode_tok_s"] for r in recs), 3),
                "median_prefill_s": round(statistics.median(r["prefill_s"] for r in recs), 4),
                "median_wall_s": round(statistics.median(r["wall_s"] for r in recs), 4),
                "tokens": recs[0]["tokens"],
                "rounds": recs[0]["rounds"],
                "mean_accept": round(recs[0]["mean_accept"], 3),
                "deterministic_across_trials": len(shas) == 1,
                "matches_own_greedy": ids == g_ids,
                "first_diff_vs_own_greedy": _first_diff(ids, g_ids),
                "token_ids_sha256": recs[0]["sha256"],
                "trials": recs,
            })

    return {
        "mode": mode_spec,
        "resolved_mode": resolved,
        "budget_gib": budget_gib if resolved == "adaptive" else None,
        "adaptive_cache_stats": ac.stats() if ac is not None else None,
        "snapshot": root.name,
        "load_s": round(load_s, 3),
        "active_GiB_after_load": round(active_load, 3),
        "peak_GiB_after_load": round(peak_load, 3),
        "active_GiB_after_bench": round(active_after, 3),
        "peak_GiB_after_bench": round(peak_after, 3),
        "draft_loaded": draft is not None,
        "probe_prompt_tokens": len(probe_ids),
        "probe_top5": top5,
        "prefill_bench": {
            "prompt_tokens": len(pf_ids),
            "median_s": round(statistics.median(pf_times), 4),
            "tok_s": round(len(pf_ids) / statistics.median(pf_times), 1),
            "samples_s": [round(t, 4) for t in pf_times],
        },
        "measured": summary,
    }


def _logit_metrics(ref: np.ndarray, cand: np.ndarray) -> dict:
    ref64 = ref.astype(np.float64)
    cand64 = cand.astype(np.float64)
    diff = cand64 - ref64
    rel_l2 = float(np.linalg.norm(diff) / np.linalg.norm(ref64))
    cos = float(np.dot(ref64, cand64) / (np.linalg.norm(ref64) * np.linalg.norm(cand64)))
    max_abs = float(np.max(np.abs(diff)))
    # Softmax KL(ref || cand)
    lr = ref64 - ref64.max()
    lc = cand64 - cand64.max()
    pr = np.exp(lr); pr /= pr.sum()
    pc = np.exp(lc); pc /= pc.sum()
    kl = float(np.sum(pr * (np.log(pr + 1e-30) - np.log(pc + 1e-30))))
    top1_ref, top1_c = int(np.argmax(ref64)), int(np.argmax(cand64))
    top5_ref = set(np.argsort(ref64)[-5:].tolist())
    top5_c = set(np.argsort(cand64)[-5:].tolist())
    return {
        "rel_L2": round(rel_l2, 6),
        "cosine": round(cos, 7),
        "max_abs": round(max_abs, 5),
        "kl_div": round(kl, 6),
        "top1_match": top1_ref == top1_c,
        "top1_ref": top1_ref,
        "top1_cand": top1_c,
        "top5_overlap": len(top5_ref & top5_c),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=REPO)
    ap.add_argument("--modes", nargs="+", default=["compact", "slim", "adaptive@8", "adaptive@12", "adaptive@14", "core", "fast-v4", "fast", "reference"])
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--cap", type=int, default=4)
    ap.add_argument("--include-adaptive-cap", action="store_true",
                    help="also run PrefixCap dynamic draft width arm on native modes")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--json", type=Path, default=Path("results/majorana1-m1max.json"))
    ap.add_argument("--worker-mode", help=argparse.SUPPRESS)
    ap.add_argument("--logits-out", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker_mode:
        print(json.dumps(_run_worker(args)), flush=True)
        return

    report = {
        "checkpoint": {"repo": REPO, "revision": REV, "format": FORMAT},
        "env": device_info(),
        "versions": {
            "mlx": version("mlx"),
            "mlx-dspark": version("mlx-dspark"),
            "mlx-vlm": version("mlx-vlm"),
        },
        "method": {
            "tokens": args.tokens,
            "cap": args.cap,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "temperature": 0,
            "interleaved_arm_order": True,
            "isolated_subprocess_per_mode": True,
        },
        "prompts": dict(DEFAULT_PROMPTS),
        "modes": {},
        "logit_parity_vs_compact": {},
        "logit_parity_vs_reference": {},
    }

    with tempfile.TemporaryDirectory() as tmp:
        logits_by_mode: dict[str, np.ndarray] = {}
        for mode in args.modes:
            print(f"=== Benchmarking mode={mode} (subprocess) ===", flush=True)
            lp = Path(tmp) / f"{mode}.npy"
            cmd = [
                sys.executable, "-m", "metallic.bench_majorana",
                "--model", str(args.model),
                "--tokens", str(args.tokens),
                "--cap", str(args.cap),
                "--warmup", str(args.warmup),
                "--repeats", str(args.repeats),
                "--worker-mode", mode,
                "--logits-out", str(lp),
            ]
            if args.include_adaptive_cap:
                cmd.append("--include-adaptive-cap")
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            # Last non-empty stdout line is the JSON payload.
            line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
            res = json.loads(line)
            report["modes"][mode] = res
            if lp.is_file():
                logits_by_mode[mode] = np.load(lp)
            print(
                f"  load={res['load_s']:.2f}s  active={res['active_GiB_after_load']:.2f} GiB  "
                f"peak={res['peak_GiB_after_bench']:.2f} GiB  "
                f"prefill({res['prefill_bench']['prompt_tokens']}t)={res['prefill_bench']['tok_s']:.1f} tok/s",
                flush=True,
            )
            by_arm: dict[str, list[dict]] = {}
            for row in res["measured"]:
                by_arm.setdefault(row["arm"], []).append(row)
            for arm, rows in by_arm.items():
                mean_tps = statistics.mean(r["median_decode_tok_s"] for r in rows)
                detail = "  ".join(f"{r['prompt']}:{r['median_decode_tok_s']:.1f}({r['mean_accept']:.2f}x)" for r in rows)
                parity = "all-match" if all(r["matches_own_greedy"] for r in rows) else "diff"
                print(f"    {arm:16s}: mean={mean_tps:5.1f} tok/s  [{parity}]  {detail}", flush=True)

        if "compact" in logits_by_mode:
            ref_c = logits_by_mode["compact"]
            for m, arr in logits_by_mode.items():
                if m != "compact":
                    report["logit_parity_vs_compact"][m] = _logit_metrics(ref_c, arr)
        if "reference" in logits_by_mode:
            ref_r = logits_by_mode["reference"]
            for m, arr in logits_by_mode.items():
                if m != "reference":
                    report["logit_parity_vs_reference"][m] = _logit_metrics(ref_r, arr)

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved raw benchmark report to {args.json}", flush=True)
    if report["logit_parity_vs_compact"]:
        print("Logit parity vs exact pre-MXFP8 compact trellis:")
        for m, met in report["logit_parity_vs_compact"].items():
            print(f"  {m:10s}: {met}")
    if report["logit_parity_vs_reference"]:
        print("Logit parity vs decode.py reference (MXFP8 + BF16):")
        for m, met in report["logit_parity_vs_reference"].items():
            print(f"  {m:10s}: {met}")


if __name__ == "__main__":
    main()
