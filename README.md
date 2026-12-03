# Metallic

Metallic is an M1 Max–tuned collection of Metal compute kernels for MLX. It has a model-neutral **MLX-LM** runner for text models and a separate **Inkling 2 Mini + DSpark** integration. It doesn't replace MLX or the Metal driver, patch installed packages, or change checkpoint files. See [Inkling optimizations and benchmarks](OPTIMIZATIONS.md) for the shared-document and output-head experiments.

## MLX-LM inference and training (no Inkling required)

Install with `python -m pip install '.[lm]'`, or on the development Mac use `P="$HOME/.venvs/mlx/bin/python"` from this checkout. `--model` accepts a local MLX-LM checkpoint or a Hugging Face repo; set `HF_HUB_OFFLINE=1` for local/cached-only runs.

```sh
P=python  # or the MLX environment above
MODEL=/path/to/mlx-checkpoint

# Stock MLX-LM generation, with no custom projections or drafter.
"$P" -m metallic.lm generate --model "$MODEL" --prompt 'Why does ice float?' --stats

# LoRA on a dense base; the same command is QLoRA on a supported quantized base.
"$P" -m metallic.lm train --model "$MODEL" --data ./data --output ./my-adapter --steps 10
"$P" -m metallic.lm generate --model "$MODEL" --adapter ./my-adapter --prompt 'Why does ice float?'

# Update the whole model. Start with a small dense checkpoint.
"$P" -m metallic.lm train --model "$MODEL" --data ./data --output ./full-weights --tune full --steps 10
```

Use `--chat` for models with a chat template. Training expects `train.jsonl` and optionally `valid.jsonl` in `--data`: records are `{"text":"…"}`, `{"prompt":"…","completion":"…"}`, or `{"messages":[…]}`. For chat or prompt/completion records, `--mask-prompt` supervises the completion without removing the prompt from context. Padding is excluded from the loss. MLX-LM batches/truncates sequences; use `--max-seq-length` and `--batch-size` to manage memory.

Both training modes require a new output directory and write stock MLX-LM `adapter_config.json` and `adapters.safetensors`. In full mode the latter contains **all trained weights**, not a low-rank delta. Reload either with `generate --model "$MODEL" --adapter <output>` using the same base checkpoint. The artifact does not contain a tokenizer or optimizer state. For an existing `mlx_lm.tuner.train` call, pass `loss=metallic.lm.make_training_loss("auto")`.

### Reuse a shared document

Repeat `--prompt` to keep the model resident across independent requests. For long shared documents, opt into prefix reuse:

```sh
"$P" -m metallic.lm generate --model "$MODEL" --preamble document.txt \
  --prompt 'Summarize the key findings.' --prompt 'What limitations are reported?' \
  --prefix-cache-mib 512 --stats
```

The first request can save one snapshot of **complete stock prefill chunks** (default 2,048 tokens) shared by all rendered token sequences. Later requests verify the exact token IDs and prefill only the remaining suffix. Short prefixes, caches over budget, and rotating, quantized or mixed cache types use ordinary generation. The budget covers retained KV tensors, not total MLX memory. This is in-process only; no state is persisted or passed between models. Keep `--prefill-step-size` the same when comparing outputs or performance.

On this M1 Max, a warmed 4,096-token prefix cut time to first token from **70.6 to 10.3 ms** on a random-weight BF16 Llama fixture, with identical generated IDs in all 21 paired requests. See [method and raw samples](RESEARCH.md#shared-prefix-inference). This skips repeated prefill, not the generation of new tokens.

For long contexts, `generate --kv-bits 4 --fused-kv-attn` keeps native attention during prefill, then uses a compressed KV cache for decode (`--kv-group-size` defaults to 64). Add `--quantized-kv-start 0` to save memory **during** prefill too. On a 16K-token, 16-layer Llama fixture on M1 Max, that memory-bounded mode cut time to first token from **3.92 s to 1.94 s** (faster than BF16's **1.99 s**) and peak memory from **3,653 to 1,095 MiB** (below BF16's **1,251 MiB**) while decoding **1.13× faster than BF16**. Across isolated 16K attention workloads, the FOSCAR affine-folded wide-load decode, 1-SG MMA decode, and unified FlashInfer `(tok, g_head)` Sliced-Q + FlashAttention-4 conditional-rescaling kernels outperform native BF16 FlashAttention across all tested decode, cached-chunk (`L = 8–96`), and long-prefill (`L = 512–2048`) shapes by **1.04–3.72×** with `+0 MiB` score allocation. [Method, raw samples and reproduction commands](RESEARCH.md#paper-driven-v3-schedules-foscar-affine-folding-token-first-gqa-sliced-q-and-flashattention-4-conditional-rescaling).

### Choose or benchmark the loss backend

`train --loss-backend auto` (default) selects the Metal cross-entropy kernel on M1 Max / MLX 0.32.5 for BF16 and FP16 logits in the measured winning region (`rows >= 256` with `vocab >= 65,536`, or `rows >= 128` with `vocab >= 128,000`, covering MLX-LM's `32k` and `max_seq_length - 1` shifted batch lengths) for both dense and quantized checkpoints, and uses native MLX otherwise. `native` is the stock-operator control with the same FP32 loss and masking contract. `metal` requires a Metal GPU and explicitly enables the custom first-order backward even on unprofiled shapes. `cce` enables **Cut Cross-Entropy** ([`metallic/cce.py`](metallic/cce.py)), fusing verified dense or affine-quantized (2/4/8-bit QLoRA) output-head projections (`H @ W^T`) with streaming log-sum-exp so `[batch, seq, vocab]` logits and `dlogits` are never materialized. Add `--fused-swiglu` ([`metallic/swiglu.py`](metallic/swiglu.py)) to recompute `sigmoid(gate)` in registers during MLP backward, saving 11% total activation memory (`248 MiB` on a 12-layer Llama LoRA step). These training flags do not affect inference.

```sh
"$P" -m metallic.bench_loss --rows 512 --vocab 128256 151936 200058 --softcap 0
"$P" -m metallic.bench_cce --mode both --tune both --rows 512 --dim 1024 --vocab 151936 --supervised-fraction 0.25
"$P" -m metallic.bench_cce --base 4bit --rows 512 --dim 1024 --vocab 151936 --supervised-fraction 0.25
"$P" -m metallic.bench_qsdpa --schedules
"$P" -m metallic.bench_swiglu
```

`bench_loss` compares compiled loss + backward, not an end-to-end step, and prints the auto selection. With 4-wide vectorized gradients and early-exit masked rows, this Mac measured **1.95–2.21×** across 256–1,024 BF16 rows (including `511` and `1,023`) for wide vocabularies at 100% valid targets, and **2.55–3.80×** with 50% masked rows. For `--loss-backend cce` at `T=512, D=1024, V=151,936`, head step memory dropped **25.6×** dense (`+955 → +37.3 MiB`) and **23.9×** 4-bit QLoRA (`+891 → +37.3 MiB`); with 25% supervised tokens (`--mask-prompt`), complete Adam steps ran **1.37× faster** dense LoRA (`62.2 → 45.3 ms`, 3.4× less step memory), **1.30× faster** dense full fine-tuning (`94.0 → 72.4 ms`, 770 MiB less), and **1.53× faster** 4-bit QLoRA (`76.1 → 49.7 ms`, 3.6× less step memory), while FP16 CCE uses row/column-scaled `half` MMA (**2.69–3.19×** faster than the prior FP32-MMA fallback). 100%-supervised batches trade wall time for the memory savings. See [the measurements and notes](RESEARCH.md#cce-v2-register-direct-online-lsedp-rowcolumn-scaled-fp16-mma-vectorized-qlora-and-dw-scheduling). The offline tests use tiny local Llama, Qwen2, and Gemma2 checkpoints, including a 4-bit QLoRA fixture; they do not require downloading weights.

### Benchmark a complete optimizer step

```sh
"$P" -m metallic.bench_lm_step --seq 128 --warmup 3 --repeats 8
"$P" -m metallic.bench_lm_step --seq 512 --warmup 3 --repeats 8
```

This A/B covers forward, loss, backward and an Adam update, using identical initialized models, inputs and optimizer settings and alternating run order, while verifying step-1 gradient parity (`rel_L2 <= 5e-3`), per-step loss parity, and multi-step parameter displacement (`rel_L2 <= 5e-2`). It excludes checkpoint loading, tokenization, warm-up and saving. The default offline workloads are random-weight Llama fixtures (dense BF16 and 4-bit base), with synthetic tokens and LoRA on two layers. A compatible cached MLX-LM checkpoint can be passed with `--model /path/to/checkpoint --base dense` (or `--base 4bit`).

On this M1 Max, both dense LoRA and 4-bit QLoRA pass all gradient, loss, and update parity checks: **1.154×** dense (`6.76 → 5.86 ms`) and **1.075×** 4-bit QLoRA (`11.75 → 10.92 ms`) at `seq=128` ([report](results/m1max-lm-step.json)), and **1.187×** dense (`20.57 → 17.33 ms`) and **1.150×** 4-bit QLoRA (`25.87 → 22.49 ms`) at `seq=512` ([report](results/m1max-lm-step-512.json)). See [the Adam zero-crossing parity analysis](RESEARCH.md#4-bit-qlora-and-adam-zero-crossing-parity-diagnosis). These fixture measurements do not establish convergence on a pretrained checkpoint.

## Try Inkling on this Mac

```sh
cd ~/metallic
P="$HOME/.venvs/dspark/bin/python"

# Use the faster arm that matched unmodified DSpark on held-out prompts.
"$P" -m metallic.generate --profile results/inkling-heldout.json --match stock-dspark \
  --prompt 'Write a Python function to merge two sorted lists.' --tokens 128

# Manual A/B. Drop --kernel to use the installed verifier at the same cap.
"$P" -m metallic.generate --cap 4 --kernel --prompt 'Why does ice float?' --tokens 128

# Fused training loss inside a complete frozen-head LoRA SGD step (synthetic features).
"$P" -m metallic.train --benchmark
"$P" -m unittest discover -s tests -v
```

Generation explicitly loads the **bundled DSpark**, not the alternative DFlash 2 head. It runs offline with the existing complete HF snapshot. Use `--model /path/to/snapshot` for a specific release. The mixed-expert `hf_quant_config.json` is required along with the target weights and `mtp.safetensors`. On this machine the default offline snapshot lacked that file; another cached revision was complete. No re-download or checkpoint edit was needed. Allow sufficient free unified memory for the ~20 GB checkpoint and runtime buffers; the launcher does not wire pages.

## Original v1 measurements

Apple M1 Max (32 GPU cores, 64 GiB), MLX 0.32.5, `mlx-dspark` 0.21.4, `mlx-vlm` 0.8.1. Target snapshot `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`. One stream, temperature 0. The inference numbers are **actual generated tokens/s**, not draft guesses/s. Each number is the mean of per-prompt median decode rates across 3 interleaved trials, excluding load and prefill. End-to-end rates including prefill, tokens per round and token-sequence hashes are in the JSON.

| Three tuning prompts, up to 64 generated tokens each | Decode tok/s | Matched plain greedy on all three? |
|---|---:|:---:|
| Plain Inkling (no speculation) | 32.8 | yes |
| Installed DSpark, calibrated cap 3 | 27.9 | yes |
| Installed DSpark, cap 4 | 21.7 | yes |
| **Metallic attention + DSpark, cap 4** | **41.0** | **yes** |
| Metallic attention + DSpark, cap 3 | 45.6 | **no** |

Cap 4 was **1.89×** the same-cap stock DSpark, **1.47×** the installed DSpark's default cap, and **1.25×** plain greedy in this sweep. This is **not** a comparison to DFlash 2 (`mlx-dspark`'s auto mode for Inkling). Do not generalize these three prompts to long context, other models or batched serving. See [all runs](results/inkling-dspark.json), including the slower configurations.

**Held out, without retuning:** On [three different prompts](tests/holdout-prompts.json), 96 generated tokens each, 3 trials, fixed cap 4: **43.1 tok/s Metallic vs 22.2 stock DSpark (1.94×) vs 33.2 plain greedy (1.30×)**. Metallic and stock DSpark at cap 4 produced the same token IDs in **18/18 paired runs across both sets**. On two held-out prompts *both* diverged from plain greedy (first difference at zero-based position 11 or 69). That is not evidence of bit-identical verification on arbitrary inputs. See the [held-out raw samples](results/inkling-heldout.json). Using that report with `--match stock-dspark` selects cap 4 + Metallic; leaving off `--match` applies the stricter greedy parity gate and selects plain greedy.

Training, **128 token rows, BF16**. Raw token-loss benchmark returns the value and gradients; baseline is `mx.compile(mx.value_and_grad(...))` over `mlx.nn.losses.cross_entropy`, not uncompiled Python. Warmups are excluded, GPU work is forced, variants interleaved, raw samples saved:

| Workload | Compiled MLX | Metallic | Throughput ratio |
|---|---:|---:|---:|
| 200,058 classes, no logit cap, loss + backward | 2.05 ms | 1.27 ms | 1.61× |
| 200,058 classes, cap 30, loss + backward | 2.90 ms | 1.90 ms | 1.52× |
| Entire head-only LoRA SGD step: 32,768 classes, K=256, rank 8, cap 30 | 1.279 ms | 1.198 ms | 1.07× |
| Same complete SGD step, 200,058 classes | 6.455 ms | 5.660 ms | 1.14× |

The LoRA experiment includes frozen base projection, adapter forward/backward and **both parameter updates**. It uses synthetic hidden states, not a training run of the 26B model or a claim about convergence. See [loss samples](results/loss.json) and SGD samples at [32k](results/train-lora.json) and [200k](results/train-lora-wide.json) classes.

## What the code does

- [`metallic/matmul.py`](metallic/matmul.py): split-K, SIMD-group 8×8 multiply-accumulate for skinny BF16 matrix products. It unpacks BF16 bits into FP32 on the M1 GPU and reuses each weight tile across up to eight verify rows. No persistent repacking, activation quantization, or FP16-range assumption. Generic loads support unaligned views; the model integration uses the aligned specialization on full tensors.
- [`metallic/inkling.py`](metallic/inkling.py): a context manager replaces only supported dense Q/K/V/gate/output projections **on one eval-mode model**. Run it only on a privately owned model. Shapes `[3072,2304]`, `[1024,2304]` and `[2304,3072]`, batch 1, widths 2–8. Single-row decode, quantized modules, other shapes and training retain the stock path. Exiting restores the original modules, including after exceptions. The target verifier still checks the drafts, but **FP32 addition order differs**, so target logits and even greedy text can change. A finite parity test is not a guarantee.
- [`metallic/spec.py`](metallic/spec.py) / [`metallic/policy.py`](metallic/policy.py): run plain greedy and stock/custom DSpark on identical prompts with fresh request caches. Record token-ID parity, not just elapsed time. A profile will not promote an arm with a mismatch against the selected control, or one that lacks three complete repeats. Control is plain greedy by default; `--match stock-dspark` compares the full token-sequence hashes to unmodified DSpark at the same cap. Under a 3% difference it prefers unmodified target arithmetic. It refuses profiles from a different recorded device, OS, MLX/runner version or checkpoint. A profile is opt-in and applies only to the tested workload family.
- [`metallic/loss.py`](metallic/loss.py): tiled stable log-sum-exp (one max/sum pair per 256 classes, early-exiting masked rows), followed by a row reduction and a 4-wide vectorized custom first-order VJP. No full-size FP32 probability or capped-logit buffer. The backward computes `p - one_hot(target)` and the softcap derivative directly into the logits gradient. FP16, BF16 and FP32 finite logits, int32 class IDs; out-of-range labels are masked. CPU uses native MLX.
- [`metallic/cce.py`](metallic/cce.py): fused linear projection + streaming cross-entropy (Cut Cross-Entropy) for verified dense and affine-quantized (2/4/8-bit QLoRA) heads (Llama, Qwen2/3, Gemma 2/3, Phi-3). Tiles `H @ W^T` in threadgroup memory with hoisted `simdgroup_matrix` MMA (native `bfloat` and row/column-scaled `half` MMA for FP16), register-direct online LSE/DP, vectorized `BK=32` 16-weight/thread quantized dequantization, skips all-masked 64-row tiles, supports opt-in backward gradient filtering (`filter_eps`), and recomputes tile probabilities in atomic-free `dH` / `dW` kernels without allocating `[T, V]` logits or `dlogits`. Opt-in via `train --loss-backend cce`, `linear_cross_entropy(...)`, or `quantized_linear_cross_entropy(...)`.
- [`metallic/qsdpa.py`](metallic/qsdpa.py): fused compressed-domain quantized scaled dot-product attention for 2/4/8-bit affine `QuantizedKVCache` tensors (group sizes 32/64/128, head dims 64/128/256, zero-copy strided reads). Combines FOSCAR affine-folded wide-load zero-TG decode (`G <= 2`, `D=256 Q2/Q4`), 1-SG register-resident MMA Split-KV decode (`G >= 3`, `D <= 128`), and unified FlashInfer `(tok, g_head)` GQA-packed Sliced-Q + Split-KV + FlashAttention-4 conditional rescaling (`L >= 2`) so `[B, H, L, S]` score matrices are never materialized. Opt-in via `generate --kv-bits N --fused-kv-attn` or the exception-safe `use_fused_qsdpa()` context manager.
- [`metallic/swiglu.py`](metallic/swiglu.py): 4-wide fused Metal SwiGLU (`silu(gate) * up`) with a single-pass backward kernel that recomputes `sigmoid(gate)` in registers to avoid saving intermediate MLP activations during training. Opt-in via `train --fused-swiglu` or `use_fused_swiglu(model)`.
- [`metallic/projection.py`](metallic/projection.py): separate exact-order vocabulary-head experiment. It didn't beat the already fast installed BF16 head across verify widths; **not enabled**. [Head sweep](results/head-sweep.json) and [attention shape sweep](results/matmul-sweep.json).

## Use in a training loop

```python
import mlx.core as mx
from metallic.loss import cross_entropy

# raw_logits: [batch, sequence, vocab], labels: int32 [batch, sequence]
per_token = cross_entropy(raw_logits, labels, softcap=30.0)
valid = (labels >= 0) & (labels < raw_logits.shape[-1])
loss = per_token.sum() / mx.maximum(valid.sum(), 1)
```

**If your model already returns softcapped logits, use `softcap=0`; do not apply the cap twice.** `metallic.train` can train and optionally save a real low-rank adapter from an NPZ containing a frozen `weight[V,K]`, precomputed `hidden[T,K]`, and `targets[T]`. It never saves the base model. Example: `"$P" -m metallic.train --data features.npz --steps 100 --save adapter.npz`. This is output-head adaptation, not transformer-wide QLoRA.

## Reproduce or tune on your prompts

```sh
P="$HOME/.venvs/dspark/bin/python"
"$P" -m metallic.spec --with-kernel --caps 3 4 6 --tokens 64 --trials 3 --json results/my-sweep.json
"$P" -m metallic.spec --with-kernel --caps 4 --no-include-default --tokens 96 --trials 3 \
  --prompts tests/holdout-prompts.json --json results/my-heldout.json
"$P" -m metallic.bench_matmul     # rotate at least 96 MiB of weights for each shape
"$P" -m metallic.bench_loss
"$P" -m metallic.train --benchmark --vocab 200058
```

`--prompts` accepts a JSON object of names to prompt strings. Calibrate on representative prompts, then test on separate ones. Close other GPU-heavy programs and compare wall-clock time for your real requests as well as decode-only rate. This project needs no dependency install on the benchmark Mac. On a different setup, the optional `inkling` dependencies in `pyproject.toml` document the versions; the custom attention integration deliberately refuses non-M1-Max hardware. The standalone kernels require MLX/Metal.
