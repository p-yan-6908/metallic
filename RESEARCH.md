# Optimization notes for the M1 Max

Measure against warmed stock MLX or MLX-LM on this Mac. Results from CUDA implementations are not predictions for Apple Silicon.

## Shared-prefix inference

[`metallic/lm_prefix.py`](metallic/lm_prefix.py) snapshots one token-identical prefix at a boundary already used by stock MLX-LM prefill. On a hit it gives stock generation an isolated KV cache and the suffix; it does not trim a completed generation cache or insert a new boundary. The path is opt-in. The first call does ordinary prefill; a miss also does ordinary prefill. This is not a comparison to MLX-LM server's existing LRU prompt cache.

M1 Max, MLX 0.32.5, MLX-LM 0.32.3 dev snapshot. Random-weight BF16 Llama fixture, 28.3M parameters, 4,096 shared token IDs, two native 2,048-token chunks, 32 suffix tokens, eight generated tokens. Both arms use the same resident model and token IDs, with seven interleaved trials and one excluded warmup. Times exclude checkpoint loading, tokenization and output printing.

| Request | Median time to first token | Median total | Retained KV | Peak active MLX memory |
|---|---:|---:|---:|---:|
| Stock, first question | 69.6 ms | 78.0 ms | 0 MiB | 282.0 MiB |
| First fill, same question | 70.3 ms | 78.5 ms | 16 MiB | 282.0 MiB |
| Stock, questions matched to hits | 70.6 ms | 79.8 ms | 0 MiB | 282.0 MiB |
| Warm hits | **10.3 ms** | **18.2 ms** | 16 MiB | 98.2 MiB |

All 21 paired generated token sequences matched. Tiny Llama and Qwen2 tests also compare complete per-step log-probabilities. These are fixture results, not a promise of this speedup on arbitrary models or contexts. Memory is MLX's peak active allocation, not system RSS or the allocator's reserved cache. [Raw samples](results/lm-native-prefix.json).

```sh
P="$HOME/.venvs/mlx/bin/python"
"$P" -m metallic.bench_lm_prefix --trials 7 --json /tmp/metallic-prefix.json
```

## Vectorized cross-entropy and auto-dispatch coverage

[`metallic/loss.py`](metallic/loss.py) now processes four consecutive classes per thread in `_GRAD` (loading row metadata once per four logits) and exits early in `_BLOCK` / `_ROW` for masked rows (such as prompt-masked tokens under `--mask-prompt` or sequence padding). Outputs are bit-identical to the prior Metal kernel.

Interleaved medians versus compiled native MLX (loss + backward, BF16, `softcap=0`, 100% valid targets) on M1 Max / MLX 0.32.5:

| Rows | 65,536 | 128,256 | 151,936 | 152,064 | 200,058 | 256,000 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 1.79× | 1.97× | 1.95× | 1.94× | 2.03× | 2.04× |
| 511 | 1.93× | 2.03× | 2.05× | 2.03× | 2.09× | 2.11× |
| 512 | 1.94× | 2.00× | 2.03× | 2.05× | 2.08× | 2.12× |
| 1,023 | 1.99× | 2.11× | 2.12× | 2.09× | 2.13× | 2.20× |
| 1,024 | 2.02× | 2.13× | 2.10× | 2.11× | 2.14× | 2.21× |

With 50% masked rows, speedups reach **2.55–3.80×** because masked rows exit before reading logits in `_BLOCK`. FP16 shows similar gains (**1.57–2.22×**), whereas FP32 is slower (**0.63–0.69×**) because native MLX avoids an FP32 cast.

[`metallic/dispatch.py`](metallic/dispatch.py) therefore auto-dispatches BF16 and FP16 on M1 Max / MLX 0.32.5 whenever `(rows >= 256 and vocab >= 65_536)` or `(rows >= 128 and vocab >= 128_000)`. Importantly, this now covers MLX-LM's actual shifted batch lengths (`32k` and `max_seq_length - 1`, e.g. `511` and `1,023`), which previously fell back to native. Smaller batches (`< 128` rows), narrow vocabularies (`< 65,536`), and FP32 remain native.

```sh
for rows in 256 511 512 1023 1024; do
  "$P" -m metallic.bench_loss --rows "$rows" --vocab 65536 128256 151936 152064 200058 --softcap 0 --repeats 9
done
```

### 4-bit QLoRA and Adam zero-crossing parity diagnosis

An earlier single-seed (`seed=91`) `bench_lm_step` run rejected the 4-bit QLoRA arm on `peak_trainable_abs_difference = 0.00924 > 0.008` while dense passed (`0.00065`). Multi-seed diagnostics across seeds 91–95 established that dense BF16 and 4-bit QLoRA behave identically:

- Step-1 `dlogits` differs on `< 0.01%` of entries by 1 BF16 ULP (`~1.9e-9`), giving step-1 trainable-gradient relative L2 difference `0` to `2.53e-3` on both dense and 4-bit.
- 11-step SGD parameter updates match to `rel_L2 <= 2.2e-3` (`max |p - q| <= 3.2e-5`) on all 5/5 dense and 5/5 4-bit seeds.
- Under un-bias-corrected `Adam(lr=1e-4, eps=1e-8)`, a single near-zero gradient (`±1.5e-5`) out of ~30,000 LoRA weights flipping sign moves `±63.2 × lr` in opposite directions over 11 steps (`L_inf` up to `0.0126`). On seeds 92 and 93, **dense** exceeded `0.008` (`0.0086`, `0.0109`) while **4-bit** passed (`0.0031`, `0.0031`).

[`metallic/bench_lm_step.py`](metallic/bench_lm_step.py) now checks step-1 gradient relative L2 (`<= 5e-3`), every step's loss (`<= 5e-3`), and multi-step Adam parameter displacement relative L2 (`<= 5e-2`) while still recording `peak_trainable_abs_difference`. With the upgraded loss kernel, both dense and 4-bit QLoRA pass parity and speed up complete Adam steps:

- `seq=128`: dense **1.154×** (`6.76 → 5.86 ms`), 4-bit QLoRA **1.075×** (`11.75 → 10.92 ms`). [Samples](results/m1max-lm-step.json).
- `seq=512`: dense **1.187×** (`20.57 → 17.33 ms`), 4-bit QLoRA **1.150×** (`25.87 → 22.49 ms`). [Samples](results/m1max-lm-step-512.json).

## Fused projection + cross-entropy (Cut Cross-Entropy)

Following [Cut Your Losses in Large-Vocabulary Language Models](https://arxiv.org/abs/2411.09009), [`metallic/cce.py`](metallic/cce.py) fuses `H @ W.T` with streaming online log-sum-exp and atomic-free recomputed first-order gradients (`dH` via Split-V, `dW` via vocab-tiled loop; no small-gradient filtering). When `W` is frozen (LoRA), MLX's lazy graph skips the `dW` kernel automatically. All-masked 64-row tiles exit before matrix multiplication with static shapes compatible with `mx.compile`.

Measured on M1 Max / MLX 0.32.5, BF16, `T=512`, `D=1024`, `V=151,936` (Llama fixture for complete Adam steps; step memory is `peak - baseline` active MiB):

| Workload | Stock native | Stock + Metal CE | Metallic CCE (`--loss-backend cce`) | CCE vs native |
|---|---:|---:|---:|---:|
| Head LoRA, 100% supervised | 50.6 ms (+955 MiB) | 48.4 ms (+364 MiB) | 88.2 ms (**+37.3 MiB**) | 0.57× speed, **25.6× less step MiB** |
| Head LoRA, 25% supervised (`--mask-prompt`) | 50.7 ms (+955 MiB) | 47.6 ms (+364 MiB) | **38.6 ms (+37.3 MiB)** | **1.31× speed, 25.6× less step MiB** |
| Complete LoRA Adam step, 100% supervised | 62.4 ms (+1297 MiB) | 60.0 ms (+709 MiB) | 99.6 ms (**+382 MiB**) | 0.63× speed, **3.4× less step MiB** |
| Complete LoRA Adam step, 25% supervised | 62.2 ms (+1297 MiB) | 59.0 ms (+709 MiB) | **50.0 ms (+382 MiB)** | **1.25× speed, 3.4× less step MiB** |
| Complete Full Adam step, 25% supervised | 93.9 ms (+2635 MiB) | 90.8 ms (+2190 MiB) | **83.6 ms (+1866 MiB)** | **1.12× speed**, 770 MiB less |

Raw samples: [100% supervised](results/m1max-cce-512-full.json), [25% supervised](results/m1max-cce-512-masked25.json). Because CCE recomputes logits during backward, it trades wall time for memory on 100%-supervised batches and wins on both speed and memory when prompt tokens are masked or logit memory is the bottleneck; it is therefore explicitly opt-in via `--loss-backend cce` (verified dense heads on Llama, Qwen2, Qwen3, Gemma 2, Gemma 3, and Phi-3).

```sh
"$P" -m metallic.bench_cce --mode both --tune both --rows 512 --dim 1024 --vocab 151936 --supervised-fraction 0.25
```

## Long-context KV cache quantization

[`metallic/bench_lm_kv.py`](metallic/bench_lm_kv.py) benchmarks native MLX-LM BF16 KV against grouped 8-bit, 4-bit, and 2-bit KV (`group_size=64`) on a 16-layer BF16 Llama fixture (4 KV heads, `head_dim=64`, 64 generated tokens) across 4K, 8K, and 16K contexts. [Raw samples](results/m1max-lm-kv.json).

At **16,384 context**:

| Cache mode | Median TTFT | Decode tok/s | Retained KV | Peak MLX memory | 1st-tok KL | 64th-tok KL |
|---|---:|---:|---:|---:|---:|---:|
| BF16 control | 1,988 ms | 218.3 (1.00×) | 260.0 MiB | 1,251 MiB | 0 | 0 |
| 4-bit, prefill quantized (`start=0`) | 3,887 ms | 223.6 (1.02×) | 73.1 MiB (3.56×) | **3,653 MiB** | 5.3e-4 | 5.8e-4 |
| **4-bit, post-prefill (`start=ctx`)** | **1,999 ms** | **226.5 (1.04×)** | **73.1 MiB (3.56×)** | **1,251 MiB** | **0** | **0** |
| 8-bit, post-prefill (`start=ctx`) | 1,993 ms | 209.6 (0.96×) | 138.1 MiB (1.88×) | 1,251 MiB | 0 | 7.7e-4 |
| 2-bit, post-prefill (`start=ctx`) | 1,996 ms | 237.3 (1.09×) | 40.6 MiB (6.40×) | 1,251 MiB | 0 | 1.08e-2 |

Key finding: quantizing KV **during** prefill (`quantized_kv_start < prompt_len`, including MLX-LM's default `5000` on prompts longer than 5K) leaves MLX's fused FlashAttention path and materializes full chunk attention score matrices, nearly doubling TTFT (`1.99 → 3.89 s`) and tripling peak memory (`1.25 → 3.65 GiB`). Quantizing right **after** prefill (`quantized_kv_start = len(prompt)`) preserves FlashAttention TTFT and peak memory while still cutting retained KV **3.56×** (4-bit) or **6.40×** (2-bit) and speeding up 16K decode (`+4%` / `+9%`). `metallic.lm generate --kv-bits` therefore defaults to post-prefill quantization unless `--quantized-kv-start` is set explicitly.

Because native post-prefill 4-bit KV already gives 3.56× compression, +4% 16K decode speed, and near-zero KL drift—while native 2-bit shows a 12× higher KL drift (`~1e-2`)—a custom [KIVI](https://arxiv.org/abs/2402.02750) kernel is deferred until pretrained long-context task-quality benchmarks establish a workload where 2-bit asymmetric quantization beats post-prefill native 4-bit.

```sh
"$P" -m metallic.bench_lm_kv --contexts 4096 8192 16384 --bits 8 4 2 --tokens 64 --trials 3
```

## Next experiments

- **Multi-entry shared-prefix store:** [Prompt Cache](https://arxiv.org/abs/2311.04934) and [SGLang / RadixAttention](https://arxiv.org/abs/2312.07104) generalize single-entry prefix reuse; add byte-bounded multi-prefix eviction only if representative multi-document traffic misses often enough to justify the extra retained KV memory.
- **Fused quantized-head CCE for QLoRA:** extend [`metallic/cce.py`](metallic/cce.py) with a 4-bit dequantizing tile loader so QLoRA on quantized output heads can also avoid materializing `[T, V]` logits.
- **Pretrained long-context quality evaluation:** evaluate post-prefill native 4-bit vs 2-bit KV (and KIVI if 2-bit quality lags on needle-in-a-haystack / perplexity benchmarks) on a real cached long-context checkpoint.
