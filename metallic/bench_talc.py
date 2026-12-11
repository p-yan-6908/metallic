"""Reproducible Phase 5 & 6 Talc / HyperLoRA benchmark and ablation runner on Majorana-1.

Runs strictly offline on the cached ``SyzygyResearch/Majorana-1`` checkpoint:
1. ``vjp-bench``: step-0 exact identity verification + real 26B gradient-checkpointed
   forward/backward/AdamW step latency and active/peak memory (e.g. ``compact`` 5.74 GiB).
2. ``loop-eval``: zero-shot loop scaling (``k = 1, 2, 3, 4``) across a held-out
   multi-domain corpus (math, Python code, science, logic) plus greedy decode speed
   and oracle / confidence early-exit curve.
3. ``distill-k2``: parameter-matched compute-aware loop distillation (``k=3 -> k=2``)
   comparing frozen ``base_k2``, ``static`` LoRA, ``loop``-specific LoRA,
   ``hyper_coeff`` HyperLoRA, ``hyper_shared`` (cross-layer shared basis),
   ``hyper_expert`` (expert-conditioned MoE HyperLoRA), and ``hyper_talc``
   (HyperLoRA + dynamic router + recurrent memory + dynamic messages).
4. ``adapt-k3``: parameter-matched 3-pass (``k=3``) adaptation ablation controlling
   for 1.716-bit quantization recovery (``static`` vs ``loop`` vs ``hyper_coeff``).
5. ``exit-gate``: train & evaluate lightweight ``ExitController`` predicting when
   ``k=1`` or ``k=2`` agrees with full ``k=3`` top-1 token on held-out sequences.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
import numpy as np

from .majorana import HIDDEN, NLAYERS, REV, load_majorana_text, resolve_snapshot
from .majorana_train import (
    extract_teacher_topk,
    majorana_diff_mode,
    majorana_head_loss,
    majorana_hidden_forward,
)
from .talc import (
    ExitController,
    TalcConfig,
    TalcSystem,
    save_talc,
    talc_inference_context,
)

# ---------------------------------------------------------------------------
# Strictly disjoint multi-domain train / held-out validation corpora
# ---------------------------------------------------------------------------

def _build_corpora() -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return disjoint ``(train_items, val_items)`` of ``(domain, text)`` pairs."""
    train: list[tuple[str, str]] = [
        # Math / multi-step arithmetic (train set)
        ("math", "Question: A cyclist rides 120 km at 30 km/h and returns along the same route at 20 km/h. What is the average speed?\n"
                 "Solution: Total distance is 120 + 120 = 240 km. Outbound time is 120 / 30 = 4 hours. Return time is 120 / 20 = 6 hours. "
                 "Total time is 4 + 6 = 10 hours. Average speed is 240 / 10 = 24 km/h. Final answer: 24 km/h."),
        ("math", "Question: Solve the linear system 2x + 3y = 19 and 4x - y = 3.\n"
                 "Solution: From the second equation, y = 4x - 3. Substitute into the first: 2x + 3(4x - 3) = 19, giving 14x - 9 = 19, "
                 "so 14x = 28 and x = 2. Then y = 4(2) - 3 = 5. Check: 2(2) + 3(5) = 19 and 4(2) - 5 = 3. Final answer: x = 2, y = 5."),
        ("math", "Question: Compute the sum of all multiples of 4 from 4 to 200 inclusive.\n"
                 "Solution: Write the sum as 4 * (1 + 2 + ... + 50). Using n(n + 1)/2 with n = 50 gives 50 * 51 / 2 = 1275. "
                 "Multiply by 4: 4 * 1275 = 5100. Final answer: 5100."),
        ("math", "Question: What is the remainder when 3^10 is divided by 7?\n"
                 "Solution: Compute powers of 3 modulo 7: 3^1 = 3, 3^2 = 2, 3^3 = 6 = -1, so 3^6 = 1 (mod 7). "
                 "Write 10 = 6 + 4, so 3^10 = 3^4 = 81 (mod 7). Since 7 * 11 = 77, 81 - 77 = 4. Final answer: 4."),
        ("math", "Question: A jacket priced at $160 is discounted by 25%, and then an 8% sales tax is applied. What is the final price?\n"
                 "Solution: After a 25% discount, the price is 160 * 0.75 = $120. Adding 8% tax gives 120 * 1.08 = $129.60. "
                 "Final answer: $129.60."),
        ("math", "Question: Find the greatest common divisor and least common multiple of 84 and 126.\n"
                 "Solution: Use the Euclidean algorithm: 126 = 1 * 84 + 42, and 84 = 2 * 42 + 0, so gcd(84, 126) = 42. "
                 "Then lcm(84, 126) = (84 * 126) / 42 = 2 * 126 = 252. Final answer: gcd = 42, lcm = 252."),
        ("math", "Question: How many ways can a committee of 3 people be chosen from 8 candidates?\n"
                 "Solution: The binomial coefficient C(8, 3) = (8 * 7 * 6) / (3 * 2 * 1) = 336 / 6 = 56. Final answer: 56."),
        ("math", "Question: Solve x^2 - 7x + 12 = 0.\n"
                 "Solution: Factor the quadratic as (x - 3)(x - 4) = 0 because (-3) + (-4) = -7 and (-3)(-4) = 12. "
                 "Therefore the roots are x = 3 and x = 4. Final answer: 3, 4."),

        # Python code (train set)
        ("code", "```python\ndef binary_search(nums: list[int], target: int) -> int:\n"
                 "    lo, hi = 0, len(nums) - 1\n"
                 "    while lo <= hi:\n"
                 "        mid = lo + (hi - lo) // 2\n"
                 "        if nums[mid] == target:\n"
                 "            return mid\n"
                 "        if nums[mid] < target:\n"
                 "            lo = mid + 1\n"
                 "        else:\n"
                 "            hi = mid - 1\n"
                 "    return -1\n```"),
        ("code", "```python\nfrom collections import deque\n\ndef bfs_shortest_path(graph: dict[int, list[int]], start: int, goal: int) -> int:\n"
                 "    if start == goal:\n"
                 "        return 0\n"
                 "    seen = {start}\n"
                 "    q = deque([(start, 0)])\n"
                 "    while q:\n"
                 "        node, dist = q.popleft()\n"
                 "        for nxt in graph.get(node, ()):\n"
                 "            if nxt == goal:\n"
                 "                return dist + 1\n"
                 "            if nxt not in seen:\n"
                 "                seen.add(nxt)\n"
                 "                q.append((nxt, dist + 1))\n"
                 "    return -1\n```"),
        ("code", "```python\ndef quick_select(nums: list[int], k: int) -> int:\n"
                 "    pivot = nums[len(nums) // 2]\n"
                 "    low = [x for x in nums if x < pivot]\n"
                 "    mid = [x for x in nums if x == pivot]\n"
                 "    high = [x for x in nums if x > pivot]\n"
                 "    if k < len(low):\n"
                 "        return quick_select(low, k)\n"
                 "    if k < len(low) + len(mid):\n"
                 "        return pivot\n"
                 "    return quick_select(high, k - len(low) - len(mid))\n```"),
        ("code", "```python\nclass UnionFind:\n"
                 "    def __init__(self, n: int) -> None:\n"
                 "        self.parent = list(range(n))\n"
                 "        self.rank = [0] * n\n"
                 "    def find(self, x: int) -> int:\n"
                 "        while self.parent[x] != x:\n"
                 "            self.parent[x] = self.parent[self.parent[x]]\n"
                 "            x = self.parent[x]\n"
                 "        return x\n"
                 "    def union(self, a: int, b: int) -> bool:\n"
                 "        ra, rb = self.find(a), self.find(b)\n"
                 "        if ra == rb:\n"
                 "            return False\n"
                 "        if self.rank[ra] < self.rank[rb]:\n"
                 "            ra, rb = rb, ra\n"
                 "        self.parent[rb] = ra\n"
                 "        if self.rank[ra] == self.rank[rb]:\n"
                 "            self.rank[ra] += 1\n"
                 "        return True\n```"),
        ("code", "```python\ndef max_subarray_sum(nums: list[int]) -> int:\n"
                 "    best = cur = nums[0]\n"
                 "    for x in nums[1:]:\n"
                 "        cur = max(x, cur + x)\n"
                 "        best = max(best, cur)\n"
                 "    return best\n\n"
                 "assert max_subarray_sum([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6\n```"),
        ("code", "```python\ndef is_valid_parens(s: str) -> bool:\n"
                 "    pairs = {')': '(', ']': '[', '}': '{'}\n"
                 "    stack: list[str] = []\n"
                 "    for ch in s:\n"
                 "        if ch in pairs.values():\n"
                 "            stack.append(ch)\n"
                 "        elif ch in pairs:\n"
                 "            if not stack or stack.pop() != pairs[ch]:\n"
                 "                return False\n"
                 "    return not stack\n```"),

        # Science / systems explanations (train set)
        ("science", "Why does ice float on liquid water? Water molecules form directional hydrogen bonds. "
                    "When liquid water freezes into hexagonal ice, those hydrogen bonds lock the molecules into an open crystalline lattice "
                    "with more empty space than the closely packed transient clusters in liquid water. "
                    "Because a given mass occupies about 9% more volume as ice, its density drops from 1.00 to 0.917 g/cm^3, causing it to float."),
        ("science", "Why is the sky blue at noon and red at sunset? Sunlight contains all visible wavelengths. "
                    "Gas molecules in Earth's atmosphere scatter short-wavelength blue light far more strongly than long-wavelength red light "
                    "via Rayleigh scattering, which scales inversely with the fourth power of wavelength. At sunset, sunlight crosses a much thicker "
                    "atmospheric path, scattering away most blue light before the remaining red and orange rays reach the observer."),
        ("science", "In computer architecture, unified memory lets the CPU and GPU share a single physical address space. "
                    "Instead of copying large weight matrices over a PCIe bus, compute kernels read weights directly from high-bandwidth DRAM "
                    "through on-chip L1, L2, and system-level caches. Single-token LLM decode is typically memory-bandwidth bound, "
                    "whereas large-batch prefill is matrix-multiply compute bound."),
        ("science", "TCP provides a reliable, ordered byte stream using sequence numbers, acknowledgments, retransmissions, "
                    "and congestion control, making it ideal for HTTP, SSH, and file transfer. UDP sends independent datagrams with minimal header overhead "
                    "and no retransmission guarantee, making it suited to DNS lookups, live voice calls, and real-time multiplayer games."),
        ("science", "Photosynthesis converts solar energy into chemical energy inside chloroplasts. During the light-dependent reactions, "
                    "chlorophyll absorbs photons to split water, releasing oxygen while generating ATP and NADPH. "
                    "In the Calvin cycle, enzymes use that ATP and NADPH to fix atmospheric carbon dioxide into three-carbon sugars."),

        # Logic / reasoning (train set)
        ("logic", "Puzzle: All roses are flowers. Some flowers fade quickly. Can we conclude that some roses fade quickly?\n"
                  "Analysis: No. The subset of flowers that fade quickly could be completely disjoint from the subset of roses. "
                  "Therefore the conclusion does not logically follow from the two premises."),
        ("logic", "Puzzle: A bat and a ball together cost $1.10. The bat costs $1.00 more than the ball. How much does the ball cost?\n"
                  "Analysis: Let b be the ball's price. Then the bat costs b + 1.00, so b + (b + 1.00) = 1.10, meaning 2b = 0.10 and b = $0.05. "
                  "Check: $0.05 + $1.05 = $1.10. Final answer: $0.05."),
        ("logic", "Puzzle: If it takes 5 machines 5 minutes to make 5 widgets, how long does it take 100 machines to make 100 widgets?\n"
                  "Analysis: Each individual machine makes 1 widget every 5 minutes. Working in parallel, 100 machines make 100 widgets "
                  "in 5 minutes. Final answer: 5 minutes."),
        ("logic", "Puzzle: You have an 8-minute hourglass and a 5-minute hourglass. How can you measure exactly 3 minutes?\n"
                  "Analysis: Start both hourglasses together. When the 5-minute hourglass runs out, exactly 3 minutes of sand remain "
                  "in the 8-minute hourglass. Start timing at that moment until the 8-minute hourglass finishes."),
        ("logic", "Puzzle: In a race, if you overtake the runner in second place, what place are you in?\n"
                  "Analysis: You take the position of the runner you passed, leaving them in third place. "
                  "The runner in first place is still ahead of you, so you are in second place."),
    ]

    val: list[tuple[str, str]] = [
        # Held-out Math (strictly unseen problems & numbers)
        ("math", "Question: A train travels 180 km at 60 km/h and returns along the same track at 90 km/h. What is the average speed?\n"
                 "Solution: Total distance is 180 + 180 = 360 km. Outbound time is 180 / 60 = 3 hours. Return time is 180 / 90 = 2 hours. "
                 "Total time is 3 + 2 = 5 hours. Average speed is 360 / 5 = 72 km/h. Final answer: 72 km/h."),
        ("math", "Question: Compute the sum of all multiples of 3 from 3 to 300 inclusive.\n"
                 "Solution: Factor out 3 to get 3 * (1 + 2 + ... + 100). Since 100 * 101 / 2 = 5050, "
                 "multiplying by 3 gives 3 * 5050 = 15150. Final answer: 15150."),
        ("math", "Question: Solve the system 3x + 2y = 16 and x - y = 2.\n"
                 "Solution: From the second equation, x = y + 2. Substitute into the first: 3(y + 2) + 2y = 16, giving 5y = 10, so y = 2 "
                 "and x = 4. Check: 3(4) + 2(2) = 16 and 4 - 2 = 2. Final answer: x = 4, y = 2."),

        # Held-out Python code (strictly unseen algorithms)
        ("code", "```python\ndef merge_sorted(a: list[int], b: list[int]) -> list[int]:\n"
                 "    out: list[int] = []\n"
                 "    i = j = 0\n"
                 "    while i < len(a) and j < len(b):\n"
                 "        if a[i] <= b[j]:\n"
                 "            out.append(a[i]); i += 1\n"
                 "        else:\n"
                 "            out.append(b[j]); j += 1\n"
                 "    out.extend(a[i:])\n"
                 "    out.extend(b[j:])\n"
                 "    return out\n```"),
        ("code", "```python\nimport heapq\n\ndef dijkstra(graph: dict[int, list[tuple[int, int]]], src: int) -> dict[int, int]:\n"
                 "    dist = {src: 0}\n"
                 "    heap = [(0, src)]\n"
                 "    while heap:\n"
                 "        d, u = heapq.heappop(heap)\n"
                 "        if d > dist.get(u, 10**18):\n"
                 "            continue\n"
                 "        for v, w in graph.get(u, ()):\n"
                 "            nd = d + w\n"
                 "            if nd < dist.get(v, 10**18):\n"
                 "                dist[v] = nd\n"
                 "                heapq.heappush(heap, (nd, v))\n"
                 "    return dist\n```"),
        ("code", "```python\ndef longest_unique_substring(s: str) -> int:\n"
                 "    last: dict[str, int] = {}\n"
                 "    left = best = 0\n"
                 "    for right, ch in enumerate(s):\n"
                 "        if ch in last and last[ch] >= left:\n"
                 "            left = last[ch] + 1\n"
                 "        last[ch] = right\n"
                 "        best = max(best, right - left + 1)\n"
                 "    return best\n```"),

        # Held-out Science
        ("science", "What happens when salt is sprinkled on ice? Dissolved sodium and chloride ions interfere with water molecules "
                    "forming a solid crystal lattice, lowering the freezing point of water below 0 degrees Celsius (freezing-point depression). "
                    "Ice melts into brine whenever the ambient temperature exceeds the depressed freezing point, which is why road crews salt icy highways."),
        ("science", "How does Hadamard rotation improve neural network quantization? Multiplying a weight matrix by an orthogonal "
                    "Walsh-Hadamard transform with random +/-1 signs spreads rare outlier coordinates evenly across all dimensions. "
                    "The resulting coordinates follow a nearly isotropic Gaussian distribution, reducing clipping and rounding error without changing exact matrix products."),
        ("science", "Speculative decoding accelerates autoregressive generation without changing the target distribution. "
                    "A small draft model guesses K candidate tokens sequentially, and the large target model verifies all K + 1 positions "
                    "in a single batched forward pass, accepting the matching prefix plus one bonus token from the target model."),

        # Held-out Logic
        ("logic", "Puzzle: Three closed boxes are labeled Apples, Oranges, and Mixed. Every single label is wrong. "
                  "You may draw one fruit from one box. How do you relabel all three?\n"
                  "Analysis: Draw from the box labeled Mixed. Because its label is wrong, it contains purely one fruit—say apples. "
                  "Label it Apples. The box labeled Oranges cannot be Oranges or Apples, so it must be Mixed, leaving the third box as Oranges."),
        ("logic", "Puzzle: A lily pad patch doubles in size every day. If it takes 48 days to cover the entire lake, "
                  "how many days does it take to cover half of the lake?\n"
                  "Analysis: Because the patch doubles each day, it was half the full size exactly one day before day 48. "
                  "Final answer: 47 days."),
        ("logic", "Puzzle: No reptiles are mammals. All snakes are reptiles. What follows about snakes and mammals?\n"
                  "Analysis: Since every snake belongs to the set of reptiles and reptiles are disjoint from mammals, "
                  "no snakes are mammals."),
    ]
    return train, val


def _build_ood_corpus() -> list[tuple[str, str]]:
    """Completely out-of-distribution prose/non-template texts (zero style overlap with train)."""
    return [
        ("history", "The printing press with movable metal type introduced by Johannes Gutenberg around 1440 sharply lowered the cost of reproducing manuscripts across Europe. Within fifty years, workshops operated in more than two hundred cities, accelerating literacy, vernacular literature, and the spread of scientific correspondence."),
        ("music", "In Western tonal harmony, a plagal cadence moves from the subdominant chord to the tonic, creating a gentler sense of resolution than an authentic dominant-to-tonic cadence because it lacks the upward pull of the leading tone resolving by a semitone."),
        ("astronomy", "Neutron stars form when massive stars exhaust nuclear fusion fuel and undergo core-collapse supernovae, compressing roughly one and a half solar masses into a sphere about twenty kilometers across where electrons and protons merge into degenerate neutron matter."),
        ("economics", "Comparative advantage demonstrates that two countries can both benefit from trade even when one holds an absolute productivity advantage in every good, provided each specializes in goods with the lowest relative opportunity cost."),
        ("culinary", "The Maillard reaction occurs above roughly 140 degrees Celsius when reducing sugars react with amino acids, producing hundreds of volatile aromatic compounds and golden-brown melanoidin pigments responsible for the crust on seared steak and freshly baked bread."),
        ("linguistics", "Agglutinative languages such as Turkish, Finnish, and Japanese build complex words by chaining distinct morphemes in sequence, each typically encoding a single grammatical category like case, number, tense, or possession with minimal fusion across boundaries."),
    ]


def _encode_split(tok, items: list[tuple[str, str]], max_len: int) -> list[dict[str, Any]]:
    out = []
    for dom, text in items:
        ids = tok.encode(text)
        if len(ids) > max_len:
            ids = ids[:max_len]
        if len(ids) < 8:
            continue
        out.append({"domain": dom, "ids": ids, "x": mx.array([ids[:-1]], dtype=mx.int32), "y": mx.array(ids[1:], dtype=mx.int32)})
    return out


def _eval_split(
    lm,
    split: list[dict[str, Any]],
    *,
    num_passes: int,
    talc: TalcSystem | None = None,
    teacher_cache: list[tuple[mx.array, mx.array]] | None = None,
    chunk_size: int = 8192,
) -> dict[str, Any]:
    """Evaluate exact CE NLL/PPL, sparse top-K KL vs teacher, and top-1 agreement vs teacher."""
    from contextlib import nullcontext

    head = lm.lm_head
    softcap = float(lm.config.final_logit_softcapping or 30.0)
    ce_sum = 0.0
    kl_sum = 0.0
    agree_sum = 0
    tok_sum = 0
    dom_ce: dict[str, list[float]] = {}

    # Always enter majorana_diff_mode when evaluating a Talc adapter so rotated-domain
    # _talc_hook / _talc_gu_hook / _talc_out_hook / _talc_router_hook are active!
    ctx = majorana_diff_mode(lm) if talc is not None else nullcontext()
    with ctx:
        for i, item in enumerate(split):
            n_t = int(item["y"].size)
            h = majorana_hidden_forward(lm, item["x"], num_passes=num_passes, checkpoint=False, talc=talc)
            ce = float(majorana_head_loss(h, head, targets=item["y"], ce_weight=1.0, kl_weight=0.0, softcap=softcap, chunk_size=chunk_size).item())
            ce_sum += ce * n_t
            tok_sum += n_t
            dom_ce.setdefault(item["domain"], []).append(ce)
            if teacher_cache is not None:
                t_ids, t_pr = teacher_cache[i]
                kl = float(majorana_head_loss(
                    h, head, teacher_ids=t_ids, teacher_probs=t_pr,
                    ce_weight=0.0, kl_weight=1.0, temperature=1.0, softcap=softcap, chunk_size=chunk_size,
                ).item())
                kl_sum += max(0.0, kl) * n_t
                s_top1, _ = extract_teacher_topk(h, head, k_top=1, softcap=softcap, chunk_size=chunk_size)
                t_top1 = t_ids[mx.arange(n_t), mx.argmax(t_pr, axis=-1)]
                agree_sum += int(mx.sum(s_top1[:, 0] == t_top1).item())

    mean_ce = ce_sum / max(1, tok_sum)
    res = {
        "tokens": tok_sum,
        "mean_ce": round(mean_ce, 5),
        "ppl": round(math.exp(min(mean_ce, 20.0)), 4),
        "by_domain_ce": {k: round(float(np.mean(v)), 4) for k, v in sorted(dom_ce.items())},
    }
    if teacher_cache is not None:
        res["mean_kl_vs_k3"] = round(kl_sum / max(1, tok_sum), 5)
        res["top1_agree_vs_k3"] = round(agree_sum / max(1, tok_sum), 4)
    return res


def _clip_grad_norm(grads, max_norm: float):
    flat = [v for _, v in tree_flatten(grads)]
    sq = sum(mx.sum(v.astype(mx.float32) ** 2) for v in flat)
    gn = mx.sqrt(sq + 1e-12)
    scale = mx.minimum(mx.array(1.0, dtype=mx.float32), mx.array(max_norm, dtype=mx.float32) / gn)
    return tree_map(lambda v: (v * scale).astype(v.dtype), grads), gn


def _measure_greedy_speed(lm, tok, *, num_passes: int, talc: TalcSystem | None = None, max_tokens: int = 48) -> dict[str, Any]:
    prompts = [
        ("paris", "What is the capital of France? Reply with just the city name."),
        ("9x7", "What is 9 times 7? Reply with just the number."),
        ("math", "A train travels 180 km at 60 km/h and returns at 90 km/h. What is the average speed in km/h? Reply concisely."),
    ]
    orig_idx = list(lm.model.layer_indices)
    loop = lm.model.loop
    from contextlib import nullcontext

    ctx = talc_inference_context(lm, talc, num_passes=num_passes) if talc is not None else nullcontext()
    speeds = []
    answers = {}
    with ctx:
        if talc is None:
            lm.model.layer_indices = (
                list(range(0, loop.core_start))
                + list(range(loop.core_start, loop.core_end)) * num_passes
                + list(range(loop.core_end, NLAYERS))
            )
        try:
            for name, p in prompts:
                pids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True)
                if not isinstance(pids, list):
                    pids = list(pids["input_ids"])
                cache = lm.make_cache()
                lg = lm(mx.array([pids], dtype=mx.int32), cache=cache).logits
                nxt = int(mx.argmax(lg[0, -1]).item())
                gen = [nxt]
                # Warm 1st decode token outside timer only on first prompt
                t0 = time.perf_counter()
                for _ in range(max_tokens - 1):
                    if nxt in (tok.eos_token_id, 200002):
                        break
                    lg = lm(mx.array([[nxt]], dtype=mx.int32), cache=cache).logits
                    nxt = int(mx.argmax(lg[0, -1]).item())
                    gen.append(nxt)
                dt = time.perf_counter() - t0
                if len(gen) > 2:
                    speeds.append((len(gen) - 1) / max(dt, 1e-9))
                answers[name] = tok.decode(gen, skip_special_tokens=True).strip()[:160]
        finally:
            if talc is None:
                lm.model.layer_indices = orig_idx
    return {"mean_greedy_tok_s": round(float(np.mean(speeds)), 2), "answers": answers}


def _train_arm(
    lm,
    tok,
    arm_name: str,
    cfg: TalcConfig,
    train_split: list[dict[str, Any]],
    val_split: list[dict[str, Any]],
    *,
    ood_split: list[dict[str, Any]] | None = None,
    teacher_ood: list[tuple[mx.array, mx.array]] | None = None,
    num_passes: int,
    steps: int,
    lr: float,
    ce_weight: float,
    kl_weight: float,
    temperature: float,
    teacher_train: list[tuple[mx.array, mx.array]] | None,
    teacher_val: list[tuple[mx.array, mx.array]] | None,
    grad_accum: int = 2,
    save_dir: Path | None = None,
    measure_speed: bool = False,
) -> dict[str, Any]:
    softcap = float(lm.config.final_logit_softcapping or 30.0)
    talc = TalcSystem(cfg)
    mx.eval(talc.parameters())
    ps = talc.param_summary()

    # Exact step-0 identity check on val[0] WITH all Talc hooks actively dispatched!
    with majorana_diff_mode(lm):
        h_base = majorana_hidden_forward(lm, val_split[0]["x"], num_passes=num_passes, checkpoint=False, talc=None)
        h_init = majorana_hidden_forward(lm, val_split[0]["x"], num_passes=num_passes, checkpoint=False, talc=talc)
        mx.eval(h_base, h_init)
    step0_diff = float(mx.max(mx.abs(h_init.astype(mx.float32) - h_base.astype(mx.float32))).item())

    # Warmup + cosine decay LR schedule
    warm = max(2, steps // 10)
    sched = optim.join_schedules(
        [optim.linear_schedule(lr * 0.1, lr, warm), optim.cosine_decay(lr, max(1, steps - warm), end=lr * 0.05)],
        [warm],
    )
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.01)

    def _loss_single(mod: TalcSystem, item: dict[str, Any], teach):
        h = majorana_hidden_forward(lm, item["x"], num_passes=num_passes, checkpoint=True, talc=mod)
        kw = dict(ce_weight=ce_weight, kl_weight=kl_weight, temperature=temperature, softcap=softcap, chunk_size=8192)
        if ce_weight > 0.0:
            kw["targets"] = item["y"]
        if kl_weight > 0.0 and teach is not None:
            kw["teacher_ids"], kw["teacher_probs"] = teach
        return majorana_head_loss(h, lm.lm_head, **kw)

    vg = nn.value_and_grad(talc, _loss_single)

    mx.reset_peak_memory()
    step_ms_list: list[float] = []
    loss_curve: list[dict[str, float]] = []
    rng = np.random.default_rng(cfg.seed + 100)
    n_tr = len(train_split)
    order = rng.permutation(n_tr).tolist()
    cursor = 0

    with majorana_diff_mode(lm):
        for step in range(1, steps + 1):
            t0 = time.perf_counter()
            acc_loss = 0.0
            acc_grads = None
            for _ in range(grad_accum):
                if cursor >= len(order):
                    order = rng.permutation(n_tr).tolist()
                    cursor = 0
                idx = order[cursor]
                cursor += 1
                item = train_split[idx]
                teach = teacher_train[idx] if teacher_train is not None else None
                lv, gr = vg(talc, item, teach)
                mx.eval(lv, gr)
                acc_loss += float(lv.item()) / grad_accum
                if acc_grads is None:
                    acc_grads = tree_map(lambda v: v / float(grad_accum), gr)
                else:
                    acc_grads = tree_map(lambda a, b: a + b / float(grad_accum), acc_grads, gr)
            acc_grads, gnorm = _clip_grad_norm(acc_grads, 1.0)
            opt.update(talc, acc_grads)
            mx.eval(talc.parameters(), opt.state, gnorm)
            dt_ms = (time.perf_counter() - t0) * 1e3
            step_ms_list.append(dt_ms)
            if step in (1, 5, 10, steps // 2, steps) or step % max(1, steps // 6) == 0:
                loss_curve.append({"step": step, "loss": round(acc_loss, 5), "grad_norm": round(float(gnorm.item()), 4), "ms": round(dt_ms, 1)})
                print(f"  [{arm_name}] step {step:3d}/{steps}  loss={acc_loss:.4f}  gnorm={float(gnorm.item()):.3f}  {dt_ms:.0f} ms", flush=True)

    peak_train_gib = round(mx.get_peak_memory() / (1024 ** 3), 3)
    active_after_gib = round(mx.get_active_memory() / (1024 ** 3), 3)

    val_metrics = _eval_split(lm, val_split, num_passes=num_passes, talc=talc, teacher_cache=teacher_val)
    ood_metrics = (
        _eval_split(lm, ood_split, num_passes=num_passes, talc=talc, teacher_cache=teacher_ood)
        if ood_split is not None
        else None
    )
    inf_info = _measure_greedy_speed(lm, tok, num_passes=num_passes, talc=talc) if measure_speed else None
    if save_dir is not None:
        save_talc(save_dir, talc, metadata={"arm": arm_name, "num_passes": num_passes, "val": val_metrics, "ood": ood_metrics})

    del opt, talc
    mx.clear_cache()
    return {
        "arm": arm_name,
        "config": cfg.to_dict(),
        "params": ps,
        "step0_max_abs_diff": step0_diff,
        "steps": steps,
        "grad_accum": grad_accum,
        "median_step_ms": round(float(np.median(step_ms_list[1:] if len(step_ms_list) > 1 else step_ms_list)), 1),
        "peak_train_gib": peak_train_gib,
        "active_after_gib": active_after_gib,
        "loss_curve": loss_curve,
        "val": val_metrics,
        "ood": ood_metrics,
        "inference": inf_info,
    }


def _run_exit_gate(lm, train_split, val_split, teacher_train, teacher_val) -> dict[str, Any]:
    """Train & evaluate lightweight ExitController for k=1 and k=2 early exit (Items 48, 51)."""
    head = lm.lm_head
    softcap = float(lm.config.final_logit_softcapping or 30.0)

    def _collect(split, teach_list):
        feats = {1: [], 2: []}
        labels = {1: [], 2: []}
        for i, item in enumerate(split):
            t_ids, t_pr = teach_list[i]
            n_t = int(item["y"].size)
            t_top1 = t_ids[mx.arange(n_t), mx.argmax(t_pr, axis=-1)]
            for k in (1, 2):
                hk = majorana_hidden_forward(lm, item["x"], num_passes=k, checkpoint=False)
                s_top1, _ = extract_teacher_topk(hk, head, k_top=1, softcap=softcap)
                lbl = (s_top1[:, 0] == t_top1).astype(mx.float32)
                mx.eval(hk, lbl)
                feats[k].append(hk[0].astype(mx.float32))
                labels[k].append(lbl)
        return (
            {k: mx.concatenate(feats[k], axis=0) for k in (1, 2)},
            {k: mx.concatenate(labels[k], axis=0) for k in (1, 2)},
        )

    tr_x, tr_y = _collect(train_split, teacher_train)
    va_x, va_y = _collect(val_split, teacher_val)

    ec = ExitController(n_passes=2, hidden_dim=HIDDEN, proj_dim=32, seed=42)
    opt = optim.AdamW(learning_rate=3e-3, weight_decay=1e-2)

    def _bce(mod):
        loss = mx.array(0.0, dtype=mx.float32)
        for pi, k in enumerate((1, 2)):
            lg = mod(tr_x[k], pi)
            y = tr_y[k]
            loss = loss + mx.mean(mx.maximum(lg, 0.0) - lg * y + mx.log1p(mx.exp(-mx.abs(lg))))
        return loss * 0.5

    vg = nn.value_and_grad(ec, _bce)
    for _ in range(120):
        lv, gr = vg(ec)
        opt.update(ec, gr)
        mx.eval(ec.parameters(), opt.state)

    out = {"params": sum(int(v.size) for _, v in tree_flatten(ec.parameters())), "passes": {}}
    # Evaluate cascade policy across probability thresholds tau
    p1_va = np.asarray(mx.sigmoid(ec(va_x[1], 0)))
    p2_va = np.asarray(mx.sigmoid(ec(va_x[2], 1)))
    y1_va = np.asarray(va_y[1])
    y2_va = np.asarray(va_y[2])
    out["passes"]["k1_base_agree"] = round(float(np.mean(y1_va)), 4)
    out["passes"]["k2_base_agree"] = round(float(np.mean(y2_va)), 4)

    curve = []
    for tau in (0.60, 0.70, 0.80, 0.85, 0.90, 0.95):
        exit1 = p1_va >= tau
        exit2 = (~exit1) & (p2_va >= tau)
        stay3 = (~exit1) & (~exit2)
        avg_k = float(np.mean(exit1 * 1.0 + exit2 * 2.0 + stay3 * 3.0))
        avg_visits = 12.0 + 12.0 * avg_k
        agree = float(np.mean(np.where(exit1, y1_va, np.where(exit2, y2_va, 1.0))))
        curve.append({
            "tau": tau,
            "frac_k1": round(float(np.mean(exit1)), 3),
            "frac_k2": round(float(np.mean(exit2)), 3),
            "frac_k3": round(float(np.mean(stay3)), 3),
            "mean_passes": round(avg_k, 3),
            "mean_visits": round(avg_visits, 1),
            "est_visit_speedup": round(48.0 / avg_visits, 3),
            "top1_agree_vs_k3": round(agree, 4),
        })
    out["cascade_curve"] = curve
    return out


def main():
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default="core", help="Majorana weight layout mode (default: core)")
    ap.add_argument("--budget-gib", type=float, default=12.0)
    ap.add_argument("--tasks", nargs="+",
                    default=["vjp-bench", "loop-eval", "distill-k2", "adapt-k3", "exit-gate"],
                    choices=["vjp-bench", "loop-eval", "distill-k2", "adapt-k3", "exit-gate"])
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--steps-k2", type=int, default=36)
    ap.add_argument("--steps-k3", type=int, default=24)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--k-top", type=int, default=64)
    ap.add_argument("--save-best-k2", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()

    snap = resolve_snapshot()
    tok = AutoTokenizer.from_pretrained(snap, local_files_only=True, trust_remote_code=False)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    model, _, resolved = load_majorana_text(snap, mode=a.mode, budget_gib=a.budget_gib)
    load_s = round(time.perf_counter() - t0, 2)
    lm = model.language_model
    active_load_gib = round(mx.get_active_memory() / (1024 ** 3), 3)
    print(f"[bench_talc] loaded mode={resolved} in {load_s}s, active={active_load_gib} GiB", flush=True)

    train_raw, val_raw = _build_corpora()
    ood_raw = _build_ood_corpus()
    train_split = _encode_split(tok, train_raw, a.max_len)
    val_split = _encode_split(tok, val_raw, a.max_len)
    ood_split = _encode_split(tok, ood_raw, a.max_len)

    report: dict[str, Any] = {
        "checkpoint": {"repo": "SyzygyResearch/Majorana-1", "revision": REV},
        "mode": resolved,
        "load_s": load_s,
        "active_load_gib": active_load_gib,
        "env": {
            "device": mx.device_info().get("device_name", "unknown"),
            "mlx": mx.__version__,
        },
        "data": {
            "train_seqs": len(train_split),
            "train_tokens": sum(int(x["y"].size) for x in train_split),
            "val_seqs": len(val_split),
            "val_tokens": sum(int(x["y"].size) for x in val_split),
            "ood_seqs": len(ood_split),
            "ood_tokens": sum(int(x["y"].size) for x in ood_split),
            "max_len": a.max_len,
        },
    }

    def _save():
        if a.json is not None:
            a.json.parent.mkdir(parents=True, exist_ok=True)
            a.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    # Precompute frozen k=3 teacher top-K probabilities when needed
    need_teach = any(t in a.tasks for t in ("loop-eval", "distill-k2", "exit-gate"))
    teacher_train = teacher_val = teacher_ood = None
    if need_teach:
        print(f"[bench_talc] extracting frozen k=3 top-{a.k_top} teacher distributions...", flush=True)
        softcap = float(lm.config.final_logit_softcapping or 30.0)
        tt0 = time.perf_counter()
        teacher_val = []
        for item in val_split:
            h = majorana_hidden_forward(lm, item["x"], num_passes=3, checkpoint=False)
            teacher_val.append(extract_teacher_topk(h, lm.lm_head, k_top=a.k_top, temperature=1.0, softcap=softcap))
        teacher_ood = []
        for item in ood_split:
            h = majorana_hidden_forward(lm, item["x"], num_passes=3, checkpoint=False)
            teacher_ood.append(extract_teacher_topk(h, lm.lm_head, k_top=a.k_top, temperature=1.0, softcap=softcap))
        if any(t in a.tasks for t in ("distill-k2", "exit-gate")):
            teacher_train = []
            for item in train_split:
                h = majorana_hidden_forward(lm, item["x"], num_passes=3, checkpoint=False)
                teacher_train.append(extract_teacher_topk(h, lm.lm_head, k_top=a.k_top, temperature=1.0, softcap=softcap))
        print(f"  done in {time.perf_counter() - tt0:.1f}s", flush=True)

    if "vjp-bench" in a.tasks:
        print("[bench_talc] running vjp-bench (real 26B step-0 identity + gradient-checkpointed step)...", flush=True)
        cfg_v = TalcConfig(adapter_type="hyper_coeff", rank=11, alpha=11.0, hyper_hidden=64, hyper_emb_dim=32, dynamic_router=True, mem_dim=32)
        talc_v = TalcSystem(cfg_v)
        mx.eval(talc_v.parameters())
        item0 = val_split[0]
        with majorana_diff_mode(lm):
            h0 = majorana_hidden_forward(lm, item0["x"], num_passes=3, checkpoint=False, talc=None)
            h1 = majorana_hidden_forward(lm, item0["x"], num_passes=3, checkpoint=False, talc=talc_v)
            mx.eval(h0, h1)
        id_diff = float(mx.max(mx.abs(h1.astype(mx.float32) - h0.astype(mx.float32))).item())

        opt_v = optim.AdamW(learning_rate=1e-3)
        softcap = float(lm.config.final_logit_softcapping or 30.0)
        def _lf(mod):
            h = majorana_hidden_forward(lm, item0["x"], num_passes=3, checkpoint=True, talc=mod)
            return majorana_head_loss(h, lm.lm_head, targets=item0["y"], softcap=softcap, chunk_size=8192)
        vg = nn.value_and_grad(talc_v, _lf)
        mx.reset_peak_memory()
        step_times = []
        losses = []
        gnorms = []
        with majorana_diff_mode(lm):
            for _ in range(3):
                ts = time.perf_counter()
                lv, gr = vg(talc_v)
                gr, gn = _clip_grad_norm(gr, 1.0)
                opt_v.update(talc_v, gr)
                mx.eval(lv, gn, talc_v.parameters(), opt_v.state)
                step_times.append(round((time.perf_counter() - ts) * 1e3, 1))
                losses.append(round(float(lv.item()), 5))
                gnorms.append(round(float(gn.item()), 4))
        report["vjp_bench"] = {
            "seq_len": int(item0["y"].size),
            "params": talc_v.param_summary(),
            "step0_max_abs_diff": id_diff,
            "step_ms": step_times,
            "losses_3_steps": losses,
            "grad_norms": gnorms,
            "active_gib": round(mx.get_active_memory() / (1024 ** 3), 3),
            "peak_gib": round(mx.get_peak_memory() / (1024 ** 3), 3),
        }
        del opt_v, talc_v
        mx.clear_cache()
        print("  vjp_bench:", json.dumps(report["vjp_bench"]), flush=True)
        _save()

    if "loop-eval" in a.tasks:
        print("[bench_talc] running zero-shot loop scaling k=1..4 on full held-out val set...", flush=True)
        ls = {}
        for k in (1, 2, 3, 4):
            ev = _eval_split(lm, val_split, num_passes=k, teacher_cache=teacher_val)
            sp = _measure_greedy_speed(lm, tok, num_passes=k, max_tokens=48)
            ls[f"k={k}"] = {"visits": 12 + 12 * k, **ev, **sp}
            print(f"  k={k}: ppl={ev['ppl']:.3f}  ce={ev['mean_ce']:.4f}  kl={ev.get('mean_kl_vs_k3', 0):.4f}  "
                  f"top1={ev.get('top1_agree_vs_k3', 1):.3f}  greedy={sp['mean_greedy_tok_s']:.1f} tok/s", flush=True)
        report["loop_eval"] = ls
        _save()

    if "distill-k2" in a.tasks:
        print("[bench_talc] running parameter-matched compute-aware loop distillation (k=3 -> k=2)...", flush=True)
        base_k2 = _eval_split(lm, val_split, num_passes=2, teacher_cache=teacher_val)
        base_k3 = _eval_split(lm, val_split, num_passes=3, teacher_cache=teacher_val)
        base_k2_ood = _eval_split(lm, ood_split, num_passes=2, teacher_cache=teacher_ood)
        base_k3_ood = _eval_split(lm, ood_split, num_passes=3, teacher_cache=teacher_ood)
        base_k2_sp = _measure_greedy_speed(lm, tok, num_passes=2, max_tokens=48)
        # All core arms matched tightly around ~1.96M-2.03M params (except hyper_shared compact 1.15M basis!)
        arms_k2 = [
            ("static_lora_r12", TalcConfig(adapter_type="static", rank=12, alpha=12.0, max_passes=2, seed=7)),
            ("loop_lora_r6x2", TalcConfig(adapter_type="loop", rank=6, alpha=6.0, max_passes=2, seed=7)),
            ("hyper_coeff_r11", TalcConfig(adapter_type="hyper_coeff", rank=11, alpha=11.0, max_passes=2, hyper_hidden=64, hyper_emb_dim=32, seed=7)),
            ("hyper_shared_r64", TalcConfig(adapter_type="hyper_coeff", rank=64, alpha=32.0, max_passes=2, share_basis=True, hyper_hidden=96, hyper_emb_dim=32, seed=7)),
            ("hyper_expert", TalcConfig(adapter_type="hyper_expert", rank=7, alpha=7.0, max_passes=2, hyper_hidden=64, hyper_emb_dim=32, expert_rank=8, expert_emb_dim=16, share_basis=False, seed=7)),
            ("hyper_talc_full", TalcConfig(adapter_type="hyper_coeff", rank=7, alpha=7.0, max_passes=2, hyper_hidden=64, hyper_emb_dim=32, dynamic_router=True, mem_dim=24, dynamic_messages=True, msg_rank=4, seed=7)),
        ]
        k2_results = {
            "base_k3": base_k3, "base_k3_ood": base_k3_ood,
            "base_k2": {**base_k2, "ood": base_k2_ood, "inference": base_k2_sp},
            "arms": [],
        }
        best_kl = 1e9
        for name, cfg in arms_k2:
            print(f"--- Training {name} (k=2) ---", flush=True)
            cand_dir = (a.save_best_k2.parent / f"_cand_{name}") if a.save_best_k2 is not None else None
            r = _train_arm(
                lm, tok, name, cfg, train_split, val_split,
                ood_split=ood_split, teacher_ood=teacher_ood,
                num_passes=2, steps=a.steps_k2, lr=a.lr,
                ce_weight=0.0, kl_weight=1.0, temperature=1.0,
                teacher_train=teacher_train, teacher_val=teacher_val,
                grad_accum=a.grad_accum,
                save_dir=cand_dir,
                measure_speed=True,
            )
            k2_results["arms"].append(r)
            v = r["val"]
            o = r["ood"]
            print(f"  => {name}: params={r['params']['total_params']:,}  "
                  f"val_ppl={v['ppl']:.3f} kl={v['mean_kl_vs_k3']:.4f} top1={v['top1_agree_vs_k3']:.3f}  |  "
                  f"OOD_ppl={o['ppl']:.3f} kl={o['mean_kl_vs_k3']:.4f} top1={o['top1_agree_vs_k3']:.3f}", flush=True)
            if v["mean_kl_vs_k3"] < best_kl:
                best_kl = v["mean_kl_vs_k3"]
                k2_results["best_arm_by_kl"] = name
                if cand_dir is not None and a.save_best_k2 is not None:
                    import shutil
                    if a.save_best_k2.exists():
                        shutil.rmtree(a.save_best_k2)
                    shutil.copytree(cand_dir, a.save_best_k2)
            if cand_dir is not None and cand_dir.exists():
                import shutil
                shutil.rmtree(cand_dir)
            report["distill_k2"] = k2_results
            _save()

    if "adapt-k3" in a.tasks:
        print("[bench_talc] running parameter-matched k=3 adaptation ablation (quantization-recovery control)...", flush=True)
        base_k3_ce = _eval_split(lm, val_split, num_passes=3)
        base_k3_ood_ce = _eval_split(lm, ood_split, num_passes=3)
        arms_k3 = [
            ("static_lora_r12", TalcConfig(adapter_type="static", rank=12, alpha=12.0, max_passes=3, seed=11)),
            ("loop_lora_r4x3", TalcConfig(adapter_type="loop", rank=4, alpha=4.0, max_passes=3, seed=11)),
            ("hyper_coeff_r11", TalcConfig(adapter_type="hyper_coeff", rank=11, alpha=11.0, max_passes=3, hyper_hidden=64, hyper_emb_dim=32, seed=11)),
            ("hyper_moe_shared", TalcConfig(adapter_type="hyper_coeff", rank=8, alpha=8.0, max_passes=3, hyper_hidden=64, hyper_emb_dim=32, adapt_moe_shared=True, moe_rank=9, seed=11)),
        ]
        k3_res = {"base_k3": base_k3_ce, "base_k3_ood": base_k3_ood_ce, "arms": []}
        for name, cfg in arms_k3:
            print(f"--- Training {name} (k=3) ---", flush=True)
            r = _train_arm(
                lm, tok, name, cfg, train_split, val_split,
                ood_split=ood_split, teacher_ood=None,
                num_passes=3, steps=a.steps_k3, lr=a.lr * 0.7,
                ce_weight=1.0, kl_weight=0.0, temperature=1.0,
                teacher_train=None, teacher_val=None,
                grad_accum=a.grad_accum, measure_speed=False,
            )
            k3_res["arms"].append(r)
            v = r["val"]
            o = r["ood"]
            print(f"  => {name}: params={r['params']['total_params']:,}  val_ppl={v['ppl']:.3f} ce={v['mean_ce']:.4f}  |  OOD_ppl={o['ppl']:.3f}", flush=True)
            report["adapt_k3"] = k3_res
            _save()

    if "exit-gate" in a.tasks and teacher_train is not None and teacher_val is not None:
        print("[bench_talc] training & evaluating ExitController (Items 48, 51)...", flush=True)
        report["exit_gate"] = _run_exit_gate(lm, train_split, val_split, teacher_train, teacher_val)
        print("  exit_gate:", json.dumps(report["exit_gate"]), flush=True)
        _save()

    print(f"[bench_talc] COMPLETE -> {a.json}", flush=True)


if __name__ == "__main__":
    main()
