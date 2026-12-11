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

Following [Cut Your Losses in Large-Vocabulary Language Models](https://arxiv.org/abs/2411.09009), [`metallic/cce.py`](metallic/cce.py) fuses `H @ W.T` with streaming online log-sum-exp and atomic-free recomputed first-order gradients (`dH` via Split-V, `dW` via vocab-tiled loop). When `W` is frozen (LoRA/QLoRA), MLX's lazy graph skips the `dW` kernel automatically. All-masked 64-row tiles exit before matrix multiplication with static shapes compatible with `mx.compile`. Both verified dense heads (`nn.Embedding` / bias-free `nn.Linear`) and verified affine-quantized heads (`nn.QuantizedEmbedding` / bias-free `nn.QuantizedLinear`, 2/4/8-bit, group size 32/64/128) are supported via `extract_cce_head` and `quantized_linear_cross_entropy`.

Measured on M1 Max / MLX 0.32.5, BF16, `T=512`, `D=1024`, `V=151,936` (Llama fixture for complete Adam steps; step memory is `peak - baseline` active MiB):

| Workload | Stock native | Stock + Metal CE | Metallic CCE (`--loss-backend cce`) | CCE vs native |
|---|---:|---:|---:|---:|
| Dense Head LoRA, 100% supervised | 50.6 ms (+955 MiB) | 48.4 ms (+364 MiB) | 88.2 ms (**+37.3 MiB**) | 0.57× speed, **25.6× less step MiB** |
| Dense Head LoRA, 25% supervised (`--mask-prompt`) | 50.7 ms (+955 MiB) | 47.6 ms (+364 MiB) | **38.6 ms (+37.3 MiB)** | **1.31× speed, 25.6× less step MiB** |
| Dense LoRA Adam step, 100% supervised | 62.4 ms (+1297 MiB) | 60.0 ms (+709 MiB) | 99.6 ms (**+382 MiB**) | 0.63× speed, **3.4× less step MiB** |
| Dense LoRA Adam step, 25% supervised | 62.2 ms (+1297 MiB) | 59.0 ms (+709 MiB) | **50.0 ms (+382 MiB)** | **1.25× speed, 3.4× less step MiB** |
| Dense Full Adam step, 25% supervised | 93.9 ms (+2635 MiB) | 90.8 ms (+2190 MiB) | **83.6 ms (+1866 MiB)** | **1.12× speed**, 770 MiB less |
| 4-bit QLoRA Head, 100% supervised | 65.1 ms (+891 MiB) | 62.5 ms (+300 MiB) | 101.5 ms (**+37.3 MiB**) | 0.64× speed, **23.9× less step MiB** |
| 4-bit QLoRA Head, 25% supervised (`--mask-prompt`) | 66.1 ms (+891 MiB) | 60.9 ms (+300 MiB) | **44.1 ms (+37.3 MiB)** | **1.50× speed, 23.9× less step MiB** |
| 4-bit QLoRA Adam step, 100% supervised | 77.3 ms (+1182 MiB) | 75.1 ms (+593 MiB) | 120.0 ms (**+331 MiB**) | 0.64× speed, **3.6× less step MiB** |
| 4-bit QLoRA Adam step, 25% supervised | 78.5 ms (+1182 MiB) | 73.7 ms (+593 MiB) | **60.9 ms (+331 MiB)** | **1.29× speed, 3.6× less step MiB** |

Raw samples: dense [100% supervised](results/m1max-cce-512-full.json) / [25% supervised](results/m1max-cce-512-masked25.json); 4-bit QLoRA [100% supervised](results/m1max-cce-qlora-full.json) / [25% supervised](results/m1max-cce-qlora-masked25.json). Because exact CCE recomputes logits during backward, it trades wall time for memory on 100%-supervised batches and wins on both speed and memory when prompt tokens are masked or logit memory is the bottleneck; it is therefore explicitly opt-in via `--loss-backend cce` (verified dense and affine-quantized heads on Llama, Qwen2, Qwen3, Gemma 2, Gemma 3, and Phi-3).

### Optional backward gradient filtering (`filter_eps`)

Per [arXiv:2411.09009 §3.2](https://arxiv.org/abs/2411.09009), skipping the `DP @ W` / `DP^T @ H` backward tile multiply whenever every entry in a 64×64 tile has `|p - one_hot| < filter_eps` is compiled out at zero cost by default (`filter_eps=0.0`, exact) and exposed as an opt-in keyword argument on `linear_cross_entropy` and `quantized_linear_cross_entropy`. On `T=512, D=1024, V=151,936` BF16 with a peaked distribution (`PPL = 20.3`), `filter_eps=1e-4` speeds up dense `dH` **1.77×** (`63.1 → 35.7 ms`, `rel_L2 = 0.017`) and `dW` **2.39×** (`91.0 → 38.1 ms`, `rel_L2 = 0.0040`), and brings 100%-supervised 4-bit QLoRA head time from `101.5 ms` down to `69.5 ms` (within 5% of native `65.9 ms` while keeping 23.9× lower memory). Because filtering introduces ~1–2% gradient approximation error, it stays off by default.

```sh
"$P" -m metallic.bench_cce --mode both --tune both --rows 512 --dim 1024 --vocab 151936 --supervised-fraction 0.25
"$P" -m metallic.bench_cce --base 4bit --rows 512 --dim 1024 --vocab 151936 --supervised-fraction 0.25
```

### CCE v2: register-direct online LSE/DP, row/column-scaled FP16 MMA, vectorized QLoRA, and dW scheduling

Profiling the v1 CCE kernels above on M1 Max (`T=512, D=1024, V=151,936`) exposed five large overheads: (1) per-K-step 64-bit row-offset multiplies inside `d0` loops capped GEMM throughput at `6.50 TFLOPS` vs native MLX's `7.79 TFLOPS`; (2) `sh.Cs` round-trips added `32` barriers per forward chunk and `8` barriers + scalar BF16 RMWs per `bwd_dw` `d0` tile (`bwd_dw` took `91.5 ms`, with `63.7 ms` in Phase 2 alone); (3) all FP16 inputs fell back to `BM=32` FP32 MMA (`57 / 148 / 198 ms`) to avoid small-probability FP16 underflow; (4) quantized weight loaders issued scalar `uint32_t` loads and scalar threadgroup stores while reloading `scales`/`biases` 2–4× per group; and (5) launching `bwd_dh` and `bwd_dw` with no graph dependency allowed Metal to overlap them on the same 32 GPU cores during full fine-tuning steps, adding `+30–40 ms` spikes.

[`metallic/cce.py`](metallic/cce.py) addresses all five while preserving full `metal::precise::exp` multi-step parity and `constant`/`device` address-space safety down to `1×1×1` inputs:

1. **Hoisted K-loop pointers & `4 KiB` `As[64][16]` / `Bs[64][16]`:** removes 64-bit multiplies from the inner `BK=16` loop (`6.50 → 7.40 TFLOPS` BF16, `7.07 → 8.09 TFLOPS` FP16).
2. **Register-direct online LSE & `DP` / pre-transposed `DPT`:** computes online `(m, z)` via 2-shuffle row reductions (`simd_shuffle_xor` masks `1, 8`) and writes `DP`/`DPT` directly from `acc[i][j].thread_elements()`, eliminating `sh.Cs` (`32 → 1` forward barrier, `8 → 1` backward Phase-1 barrier).
3. **Batched `bfloat2`/`half2` `bwd_dw` epilogue + lazy `first_write`:** eliminates all `8` epilogue barriers per `d0` tile and skips upfront `311 MiB` `dw` / `32 MiB` `dh_part` zeroing on active tiles (`bwd_dw` BF16 `91.5 → 53.1 ms`, **1.72×**).
4. **Row/column-scaled `half` MMA for FP16 (dense and quantized):** forward runs lossless `half` MMA with FP32 accumulators; `bwd_dh` scales each `DP` row by `512 / row_max` and `bwd_dw` scales each `DPT` row by `512 / col_max` (via 3-shuffle column reductions `xor 2, 4, 16`), preserving full 11-bit mantissa down to `1e-30` (`dh rel_L2 = 0.0` on `head/lora`, `2.7e-5` on `head/full`, `2.8e-4` on 4-bit QLoRA) while cutting FP16 time **2.69–3.19×** dense and **1.70×** QLoRA.
5. **Unified vectorized `BK=32` 16-weight/thread QLoRA loaders (2/4/8-bit, `gs ∈ {32, 64, 128}`):** each thread loads 16 packed weights (`uint32_t` / `uint2` / `uint4`) + one `scale`/`bias` pair and emits `4× bfloat4`/`half4` threadgroup stores, cutting scale/bias loads 2–4× and K-loop barriers 2× across `Bs` and `Ws`.
6. **Strict `dW`-after-`dH` ordering:** a zero-runtime-cost 1-element `dh[:1]` input on `bwd_dw` forces Metal to finish `bwd_dh` (and free `dh_part`) before launching `bwd_dw`, eliminating full-step contention spikes (`205.5 → 162.4 ms`) while keeping `dW` 100% pruned by MLX when `W` is frozen (LoRA).

**Negative M1 Max findings (tested and rejected):**
- **`metal::fast::exp2` (and Cody-Waite `fast::exp2`):** saved `~2 ms`/kernel (`127.4` vs `133.9 ms` `head/full`), but FP32 rounding of the `exp2` argument at `score - lse ≈ -20` accumulated `0.057` loss drift by step 5 of full BF16 Adam (failing `bench_cce`'s `0.02` gate). Keeping `metal::precise::exp` held 7-step drift to `<= 0.0072` (tighter than v1's `0.0095`).
- **Apple G13 64-register occupancy cliff:** hoisting 4 extra 64-bit pointers (`dw_rptr[4]` or `h00..h11`) alongside `acc[4][4]` crossed the register tier (`+6.3 to +10.7 ms`), and overlapping `bfloat2 c_buf[4][4]` loads with the `mm=32` MMA loop spilled (`+7.0 ms`).
- **Larger `DP` batching (`BN_BATCH / BM_BATCH = 2, 3`, `20–28 KiB` TG memory):** cut RMW traffic 2–3× but dropped occupancy from 2 → 1 TG/core (`bwd_dh` `55 → 70 ms`, `bwd_dw` `60 → 75 ms`).
- **Double-buffered `As[2], Bs[2]` and register-prefetched GEMM:** slower than single-buffered hoisted `64×64×16` (`24.65` vs `21.52 ms` BF16).

**Direct interleaved A/B vs v1 CCE (`eaa0baa`) and stock MLX** (M1 Max, MLX 0.32.5, `T=512, D=1024, V=151,936`, 7 shuffled trials for heads; official `bench_cce` reports in [dense 100%](results/m1max-cce-v2-512-full.json), [dense 25%](results/m1max-cce-v2-512-masked25.json), [dense FP16](results/m1max-cce-v2-512-fp16.json), [Q4 100%](results/m1max-cce-v2-qlora-full.json), [Q4 25%](results/m1max-cce-v2-qlora-masked25.json), and [Q4 FP16](results/m1max-cce-v2-qlora-fp16.json)):

| Workload (`T=512, D=1024, V=151,936`) | Native MLX | v1 CCE (`eaa0baa`) | **v2 CCE** | vs v1 | vs Native |
|---|---:|---:|---:|---:|---:|
| Dense BF16 Head LoRA, 100% sup | 50.8 ms (+955 MiB) | 88.2 ms | **81.0 ms (+37.3 MiB)** | **1.09×** | 0.63× (25.6× less MiB) |
| Dense BF16 Head LoRA, 25% sup | 50.8 ms (+955 MiB) | 38.6 ms | **33.9 ms (+37.3 MiB)** | **1.14×** | **1.50×** (25.6× less MiB) |
| Dense BF16 Head Full, 100% sup | 70.5 ms (+1252 MiB) | 176.7 ms | **133.9 ms (+334 MiB)** | **1.32×** | 0.53× (3.7× less MiB) |
| Dense BF16 Head Full, 25% sup | 70.7 ms (+1252 MiB) | 61.2 ms | **47.2 ms (+334 MiB)** | **1.30×** | **1.50×** (3.7× less MiB) |
| Dense BF16 LoRA Adam step, 100% / 25% | 62.0 / 62.2 ms | 99.6 / 50.0 ms | **92.3 / 45.3 ms** | **1.08× / 1.10×** | 0.67× / **1.37×** |
| Dense BF16 Full Adam step, 100% / 25% | 93.6 / 94.0 ms | 209.1 / 83.6 ms | **162.4 / 72.4 ms** | **1.29× / 1.15×** | 0.58× / **1.30×** |
| Dense FP16 Head LoRA, 100% sup | 51.5 ms (+955 MiB) | 204.0 ms | **75.7 ms (+37.3 MiB)** | **2.69×** | 0.68× (25.6× less MiB) |
| Dense FP16 Head Full, 100% sup | 68.3 ms (+1252 MiB) | 395.8 ms | **123.8 ms (+334 MiB)** | **3.19×** | 0.55× (3.7× less MiB) |
| 4-bit QLoRA BF16 Head, 100% / 25% | 64.2 / 64.3 ms | 101.5 / 44.1 ms | **88.8 / 37.8 ms** | **1.14× / 1.16×** | 0.72× / **1.70×** |
| 4-bit QLoRA BF16 Adam step, 100% / 25% | 76.0 / 76.1 ms | 120.0 / 60.9 ms | **100.6 / 49.7 ms** | **1.19× / 1.23×** | 0.76× / **1.53×** |
| 8-bit / 2-bit QLoRA BF16 Head, 100% | 63.9 / 64.1 ms | 109.0 / 98.6 ms | **88.5 / 88.2 ms** | **1.23× / 1.12×** | 0.72× / 0.73× |
| 4-bit QLoRA FP16 Head, 100% sup | 58.1 ms (+891 MiB) | 135.2 ms | **79.6 ms (+37.3 MiB)** | **1.70×** | 0.73× (23.9× less MiB) |

```sh
"$P" -m metallic.bench_cce --mode both --tune both --rows 512 --dim 1024 --vocab 151936 --supervised-fraction 1.0
"$P" -m metallic.bench_cce --mode head --tune both --dtype float16 --rows 512 --dim 1024 --vocab 151936
"$P" -m metallic.bench_cce --base 4bit --mode head --dtype float16 --rows 512 --dim 1024 --vocab 151936
```

## Long-context KV cache quantization and fused compressed-domain attention

[`metallic/bench_lm_kv.py`](metallic/bench_lm_kv.py) benchmarks native MLX-LM BF16 KV against grouped 8-bit, 4-bit, and 2-bit KV (`group_size=64`) on a 16-layer BF16 Llama fixture (4 KV heads, `head_dim=64`, 64 generated tokens) across 4K, 8K, and 16K contexts.

Initial measurements ([stock KV samples](results/m1max-lm-kv.json)) exposed a major bottleneck in stock MLX-LM: quantizing KV **during** prefill (`quantized_kv_start < prompt_len`, including MLX-LM's default `5000` on prompts longer than 5K) leaves MLX's fused FlashAttention path and runs three unfused ops (`quantized_matmul` → `softmax` → `quantized_matmul`), materializing full `[B, H, L, S]` score/probability buffers. At 16K context, that nearly doubled TTFT (`1.99 → 3.89 s`) and tripled peak memory (`1.25 → 3.65 GiB`). Quantizing right **after** prefill (`quantized_kv_start = len(prompt)`) preserved FlashAttention TTFT (`1.999 s`) and peak memory (`1.25 GiB`) while cutting KV 3.56× (4-bit) / 6.40× (2-bit).

Inspired by [Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) (Dao et al., 2023) and [Open-TQ-Metal](https://arxiv.org/abs/2604.16957), [`metallic/qsdpa.py`](metallic/qsdpa.py) originally used two hardware-MMA (`simdgroup_matrix<half, 8, 8>`) Metal kernels that operate directly on non-contiguous sliced `QuantizedKVCache` tensors (`ensure_row_contiguous=False`, vectorized `uint4`/`uint2` loads, 2/4/8-bit, group sizes 32/64/128, head dims 64/128/256) with zero `[B, H, L, S]` materialization:

1. **GQA-packed Split-S Flash-Decoding (`L = 1`):** packs up to 8 query heads sharing a KV head into one 8×8 MMA tile with 4-way ILP `Q @ K^T` accumulators, splits sequence length across threadgroups to saturate M1 Max's 32 GPU cores, and merges splits with a 32-lane `float4` reduction.
2. **Fused Quantized FlashAttention Prefill (`L >= 2`):** tiles queries (`BL = 32` for `D ∈ {64, 128}`, `BL = 16` for `D = 256`) against `BN = 32` key/value tiles with streaming `fast::exp2` softmax and named register accumulators (avoiding Apple Metal's array-indexed `simdgroup_matrix` stack spill, which doubled runtime before elimination).

The following two tables are the original baselines. See [the updated schedules and timings](#short-cached-chunks-and-register-resident-prefill) for the current implementation.

### Isolated kernel benchmarks ([raw samples](results/m1max-qsdpa.json))

Cold multi-layer decode (`L = 1`, non-contiguous sliced KV views) and causal prefill (`B=1, Hq=32, Hkv=8, D=128`) on M1 Max / MLX 0.32.5:

| Configuration | Fused Metallic | Stock MLX Q-SDPA | BF16 FlashAttention | vs Stock Q | vs BF16 |
|---|---:|---:|---:|---:|---:|
| Decode `Hq=32, Hkv=8, D=128` 4-bit, `S=16,384` | **0.269 ms** | 0.343 ms | 0.283 ms | **1.27×** | **1.05×** |
| Decode `Hq=32, Hkv=8, D=128` 4-bit, `S=32,768` | **0.463 ms** | 0.573 ms | 0.483 ms | **1.24×** | **1.04×** |
| Decode `Hq=32, Hkv=4 (G=8), D=128` 4-bit, `S=16,384` | **0.179 ms** | 0.340 ms | 0.291 ms | **1.90×** | **1.63×** |
| Decode `Hq=32, Hkv=4 (G=8), D=128` 4-bit, `S=32,768` | **0.291 ms** | 0.566 ms | 0.476 ms | **1.94×** | **1.63×** |
| Decode `Hq=16, Hkv=4, D=64` 4-bit, `S=16,384` | **0.133 ms** | 0.208 ms | 0.217 ms | **1.57×** | **1.64×** |
| Decode `Hq=32, Hkv=8, D=128` 8-bit, `S=16,384` | **0.322 ms** | 0.358 ms | 0.287 ms | **1.11×** | 0.89× |
| Decode `Hq=32, Hkv=8, D=128` 2-bit, `S=16,384` | **0.333 ms** | 0.491 ms | 0.422 ms | **1.47×** | **1.27×** |
| Prefill 4-bit `L=2048, S=2048` | **9.38 ms (+0 MiB)** | 18.24 ms (+212 MiB) | 7.08 ms (+0 MiB) | **1.95×** | 0.75× |
| Prefill 4-bit `L=2048, S=16,384` | **121.64 ms (+0 MiB)** | 142.05 ms (+2032 MiB) | 92.23 ms (+0 MiB) | **1.17×** | 0.76× |
| Prefill 8-bit `L=2048, S=2048` | **8.93 ms (+0 MiB)** | 18.28 ms (+212 MiB) | 7.36 ms (+0 MiB) | **2.05×** | 0.82× |

### End-to-end MLX-LM generation ([raw samples](results/m1max-lm-kv-fused.json))

Full 16-layer Llama fixture (`dim=1024, Hq=16, Hkv=4, D=64`, 64 generated tokens, 3 interleaved trials; 100% greedy token-sequence match across all arms):

| Context | Arm | Median TTFT | Decode tok/s | Retained KV | Peak MLX memory |
|---:|---|---:|---:|---:|---:|
| 8,192 | BF16 control | 702.3 ms | 314.5 (1.00×) | 132.0 MiB | 1,127.3 MiB |
| 8,192 | Stock 4-bit prefill (`start=0`) | 1,235.1 ms | 266.7 (0.85×) | 37.1 MiB | 2,055.7 MiB |
| 8,192 | **Metallic Fused 4-bit prefill** | **998.1 ms** | **326.3 (1.04×)** | 37.1 MiB | **1,033.3 MiB** |
| 8,192 | **Metallic Fused 4-bit post-prefill** | **689.7 ms** | **317.1 (1.01×)** | 37.1 MiB | 1,127.3 MiB |
| 16,384 | BF16 control | 2,017.7 ms | 216.0 (1.00×) | 260.0 MiB | 1,251.3 MiB |
| 16,384 | Stock 8-bit prefill (`start=0`) | 4,002.6 ms | 208.6 (0.97×) | 138.1 MiB | 3,725.9 MiB |
| 16,384 | **Metallic Fused 8-bit prefill** | **3,326.5 ms** | **242.1 (1.12×)** | 138.1 MiB | **1,194.6 MiB** |
| 16,384 | **Metallic Fused 8-bit post-prefill** | **2,028.1 ms** | **242.8 (1.12×)** | 138.1 MiB | 1,251.3 MiB |
| 16,384 | Stock 4-bit prefill (`start=0`) | 4,035.4 ms | 224.5 (1.04×) | 73.1 MiB | 3,653.3 MiB |
| 16,384 | **Metallic Fused 4-bit prefill** | **3,352.5 ms** | **255.4 (1.18×)** | 73.1 MiB | **1,094.5 MiB** |
| 16,384 | **Metallic Fused 4-bit post-prefill** | **2,023.7 ms** | **253.0 (1.17×)** | 73.1 MiB | 1,251.2 MiB |

With `--kv-bits 4 --fused-kv-attn` (default post-prefill), generation keeps exact BF16 FlashAttention TTFT (`2,024 ms`), shrinks KV **3.56×**, and speeds up full-model 16K decode **+17% over BF16** (`216 → 253 tok/s`) and **+12% over stock Q4**. With `--quantized-kv-start 0 --fused-kv-attn`, strict memory-bounded prefill cuts peak memory **3.34×** (`3,653 → 1,095 MiB`, below BF16's `1,251 MiB`), cuts TTFT **20%**, and decodes **+18% faster than BF16** (`255.4 tok/s`).

```sh
"$P" -m metallic.bench_qsdpa
"$P" -m metallic.bench_lm_kv --include-fused --contexts 4096 8192 16384 --bits 8 4 --tokens 64 --trials 3
```

### Short cached chunks and register-resident prefill

The useful unit of parallel work depends on the query length `L`, not just the cache length `S`:

- **Short cached chunks** (e.g. a suffix or a block of proposed tokens): following [FlashInfer’s GQA query tiling](https://proceedings.mlsys.org/paper_files/paper/2025/file/dbf02b21d77409a2db30e56866a8ab3a-Paper-Conference.pdf#page=5), pack the query heads sharing a KV head **and their token positions** into eight-row MMA tiles. Each partition scans only part of KV. Each row masks its own future keys; treating the entire block as ordinary single-token decode would leak future tokens. Dispatch at `2 ≤ L ≤ 16`, `S ≥ 1024`, `D = 64 or 128`. Decode (`L = 1`) still uses split-KV; when there is just one partition, write the normalized output directly without partial buffers or a merge launch.
- **Long prefill** (`L ≥ 128`, `D = 64 or 128`): following [FlashAttention-2’s sliced-Q partitioning](https://proceedings.iclr.cc/paper_files/paper/2024/file/98ed250b203d1ac6b24bbcf263e3d4a7-Paper-Conference.pdf#page=6), give each SIMD group eight complete query rows. Only dequantized K/V tiles cross threadgroup memory. Row maxima and sums take two lane shuffles each; probabilities feed the value MMA directly from registers. This halves the barriers per KV tile (four to two). A trial at `D = 256` was slower with this layout, so it and the unmeasured middle query lengths keep the cooperative prefill tile. Neither fused prefill path writes a full score matrix.

**Attention latency** ([raw samples](results/m1max-qsdpa-schedules.json)): M1 Max, MLX 0.32.5, batch 1, BF16 queries, causal mask, group size 64. Nine shuffled, synchronized trials after warm-up; each short-query trial processes six distinct layers’ sliced KV caches and reports ms/layer. The “previous” arm is the retained cooperative prefill tile on the *same* tensors, not stock MLX.

| KV | Hq/Hkv, D | L / S | Previous (ms) | New (ms) | Speedup | Stock Q (ms) |
|---|---|---|---:|---:|---:|---:|
| Q4 | 32/8, 128 | 2 / 16384 | 2.775 | 0.288 | 9.65× | 0.622 |
| Q4 | 32/8, 128 | 4 / 16384 | 2.783 | 0.483 | 5.76× | 1.626 |
| Q4 | 32/8, 128 | 8 / 16384 | 2.782 | 0.880 | 3.16× | 2.412 |
| Q4 | 32/8, 128 | 16 / 16384 | 2.785 | 1.674 | 1.66× | 2.434 |
| Q4 | 16/4, 64 | 2048 / 8192 | 18.284 | 10.446 | 1.75× | 23.350 |
| Q4 | 32/8, 128 | 2048 / 2048 | 9.079 | 6.676 | 1.36× | 18.202 |
| Q8 | 32/8, 128 | 2048 / 2048 | 8.825 | 7.286 | 1.21× | 18.015 |

**Full generation** ([raw samples](results/m1max-lm-kv-schedules.json)): on the 16-layer random-weight Llama fixture, 16K prompt, 64 generated tokens, three interleaved trials, memory-bounded fused Q4 prefill (`--quantized-kv-start 0`) reached the first token in **2.067 s**, versus **3.888 s** for stock Q4 prefill and **1.989 s** for BF16. Peak MLX memory was **1,095 / 3,653 / 1,251 MiB**, respectively. The fused arm decoded at **262.5 tok/s** vs **226.4** for stock Q4. All three trials matched the BF16 greedy sequence. These are fixture timings and token checks, not a quality evaluation on a pretrained model.

```sh
"$P" -m metallic.bench_qsdpa --schedules --trials 9
"$P" -m metallic.bench_lm_kv --include-fused --contexts 16384 --bits 4 --tokens 64 --trials 3
```

### Paper-driven v3 schedules: FOSCAR affine folding, token-first GQA Sliced-Q, and FlashAttention-4 conditional rescaling

Profiling the v2 schedules above against M1 Max rooflines exposed three remaining bottlenecks:

1. **Narrow-GQA / MHA decode (`G ≤ 2`, and `D = 256` with `bits ≤ 4, G ≤ 4`):** packing `G = 1` or `2` heads into an 8-row `simdgroup_matrix` tile left 75–87.5% of matrix rows padded with zeros, making fused MHA decode slower than unfused stock Q4 (`0.430` vs `0.217 ms`). Following [FOSCAR](https://arxiv.org/abs/2611.09722) (Zhuang et al., 2026), [`metallic/qsdpa.py`](metallic/qsdpa.py) adds a **zero-threadgroup-memory, zero-barrier wide-load decode kernel** (`_foscar_wide_decode_kernel`): 4/8/16 lanes per token issue 100%-coalesced 64/128-bit loads across 2/4/8 concurrent token streams per SIMD group, fold K scale/bias onto precomputed per-group Q-sums and V scale/bias onto softmax weights + scalar bias accumulators in FP32, and merge token streams purely via `simd_shuffle_xor`.
2. **Wide-GQA decode (`G ≥ 3`, `D ∈ {64, 128}`):** replacing the 4-SIMD-group, 4-barrier decode tile with a **1-SIMD-group (`32`-thread) register-resident MMA Split-KV kernel** (`_sg1_decode_kernel`, `BN = 16`, `4 KiB` `KVs` buffer, intra-SIMD `simdgroup_barrier`, vectorized `half4` threadgroup stores) removes cross-SIMD-group barriers and threadgroup `Qs`/`Ss`/`Ps` traffic.
3. **Cached chunks (`G·L > 16`) and long prefill (`D ∈ {64, 128}`):** the prior 8-row chunk kernel re-read KV 4–8× at `L = 8–16`, left `17 ≤ L ≤ 127` on the unsplit 4-barrier cooperative kernel, and tiled `L ≥ 128` per head at `BL = 32`. Combining [FlashInfer’s `(tok, g_head)` GQA tiling](https://arxiv.org/abs/2501.01005), [LeanAttention-style Split-KV](https://arxiv.org/abs/2405.10480), [FlashAttention-2’s sliced-Q layout](https://arxiv.org/abs/2307.08691), Longest-Processing-Time causal block reversal, and [FlashAttention-4’s conditional softmax rescaling](https://arxiv.org/abs/2603.05451) ($\tau = 8.0$, skipping `O` rescaling when tile max stays within $2^8$ of the running reference) into one unified kernel (`_gqa_sliced_q_kernel`, `BL = 32` for `G·L < 64`, `BL = 64` for `G·L ≥ 64`, `BN = 64` at `D = 64`, Split-KV whenever base threadgroups `< 64`, vectorized `half4` TG stores, `D_PAD = D + 8`) eliminates the `17 ≤ L ≤ 127` cliff and halves KV loads/dequantizations during long prefill.

**Negative M1 Max findings (tested and rejected):**
- Applying FOSCAR affine folding inside the `simdgroup_matrix` tile at `D = 128` (`G ≥ 4`) increased live register pressure past Apple G13's spill cliff (`0.322 → 0.424 ms`).
- Removing `D_PAD = D + 8` padding in Sliced-Q to fit `Ks + Vs` into `16 KiB` slowed prefill and cached chunks ~5–30% from threadgroup bank conflicts on transposed `simdgroup_load`.
- Split-D register-Q prefill for `D = 256` was slower than the cooperative 8-accumulator tile (`25.4` vs `15.8 ms`), so `D = 256` prefill keeps the cooperative kernel (upgraded with `half4` TG stores and LPT causal block reversal).

**Direct interleaved A/B vs previous Metallic (`4fcdb6a`) and native BF16 FlashAttention** (M1 Max, MLX 0.32.5, BF16, `group_size = 64`, 5–9 shuffled trials; standalone reports in [v3 schedules](results/m1max-qsdpa-v3-schedules.json) and [v3 full sweep](results/m1max-qsdpa-v3.json)):

| Workload | Prev Metallic (ms) | **New Metallic (ms)** | vs Prev | Native BF16 Flash (ms) | vs BF16 |
|---|---:|---:|---:|---:|---:|
| Decode MHA `G=1` (`16/16, D=128, Q4, S=16K`) | 0.430 | **0.217** | **1.98×** | 0.447 | **2.06×** |
| Decode `G=2` (`16/8, D=128, Q4, S=16K`) | 0.253 | **0.208** | **1.22×** | 0.269 | **1.30×** |
| Decode Llama-3 `Q4` (`32/8, D=128, S=32K`) | 0.445 | **0.426** | **1.04×** | 0.477 | **1.12×** |
| Decode Llama-3 `Q2` (`32/8, D=128, S=16K`) | 0.257 | **0.247** | **1.04×** | 0.279 | **1.13×** |
| Decode Llama-3 `Q8` (`32/8, D=128, S=16K`) | 0.299 | **0.286** | **1.04×** | 0.289 | **1.01×** |
| Decode Qwen `G=8` (`32/4, D=128, Q4, S=32K`) | 0.293 | **0.275** | **1.07×** | 0.481 | **1.75×** |
| Decode `D=64, G=4` (`16/4, Q4, S=16K`) | 0.111 | **0.102** | **1.08×** | 0.176 | **1.72×** |
| Cached chunk `L=8, S=16K` (`32/8, D=128, Q4`) | 0.897 | **0.499** | **1.80×** | 1.814 | **3.63×** |
| Cached chunk `L=16, S=16K` (`32/8, D=128, Q4`) | 1.682 | **0.771** | **2.18×** | 2.864 | **3.72×** |
| Cached chunk `L=32, S=16K` (`32/8, D=128, Q4`) | 3.520 | **1.575** | **2.24×** | 2.883 | **1.83×** |
| Cached chunk `L=64, S=16K` (`32/8, D=128, Q4`) | 4.329 | **2.880** | **1.50×** | 3.198 | **1.11×** |
| Cached chunk `L=96, S=16K` (`32/8, D=128, Q4`) | 8.296 | **5.461** | **1.52×** | 6.171 | **1.13×** |
| Prefill `D=64, Q4` (`16/4, L=2048, S=8192`) | 10.676 | **9.580** | **1.11×** | 9.918 | **1.04×** |
| Prefill `D=128, Q4` (`32/8, L=2048, S=2048`) | 6.650 | **6.192** | **1.07×** | 6.845 | **1.11×** |
| Prefill `D=128, Q8` (`32/8, L=2048, S=2048`) | 7.398 | **6.130** | **1.21×** | 6.960 | **1.14×** |
| Prefill `D=128, Q4` (`32/8, L=512, S=16384`) | 23.650 | **20.823** | **1.14×** | 28.490 | **1.37×** |
| Prefill `D=128, Q4` (`32/8, L=2048, S=16384`) | 87.679 | **75.864** | **1.16×** | 91.201 | **1.20×** |

**Full 16K generation** ([v3 raw samples](results/m1max-lm-kv-v3.json)): on the 16-layer random-weight Llama fixture (`16K` prompt, `64` generated tokens, three interleaved trials), memory-bounded fused Q4 prefill (`--quantized-kv-start 0`) reached first token in **1.943 s** — now **faster than full BF16 (`1.988 s`)** and **2.02× faster than stock Q4 prefill (`3.919 s`)** — while cutting peak MLX memory **3.34×** (`3,653 → 1,095 MiB`, `157 MiB` below BF16's `1,251 MiB`), shrinking KV **3.56×** (`260 → 73.1 MiB`), decoding **1.13× faster than BF16** (`243.9` vs `215.9 tok/s`), and matching the BF16 greedy sequence in 3/3 trials.

```sh
"$P" -m metallic.bench_qsdpa --schedules --trials 9
"$P" -m metallic.bench_qsdpa --trials 7 --prefill-trials 5
"$P" -m metallic.bench_lm_kv --include-fused --contexts 16384 --bits 4 --tokens 64 --trials 3
```

## Fused Metal SwiGLU activation

Inspired by [Liger Kernel](https://arxiv.org/abs/2410.10989) (Hsu et al., 2024), [`metallic/swiglu.py`](metallic/swiglu.py) fuses `silu(gate) * up` forward and backward into 4-wide Metal kernels that recompute `sigmoid(gate)` in registers during VJP instead of saving intermediate sigmoid/silu activation tensors across layers.

Measured on M1 Max / MLX 0.32.5 ([raw samples](results/m1max-swiglu.json)):

- **Isolated Fwd + VJP vs compiled `mlx_lm` SwiGLU:** **1.71×** at `(512, 4096)` BF16 (`0.561 → 0.329 ms`), **1.94×** at `(1024, 8192)` BF16 (`1.092 → 0.562 ms`, `239 GB/s`), and **2.32×** at `(2048, 11008)` BF16 (`2.565 → 1.108 ms`, `326 GB/s` — 81% of M1 Max's 400 GB/s DRAM ceiling; `2.10×` in FP16).
- **Complete 12-layer Llama LoRA step (`dim=1536, inter=6144, seq=1024, V=32000, CCE`):** saves **247.7 MiB** of activation memory (`2,260.6 → 2,012.9 MiB`, 11.0% of total step memory) with a modest `1.008×` step speedup (`391.7 → 388.7 ms`, because GEMMs dominate total step time) and matching loss (`9.1925` vs `9.1929`). Exposed opt-in via `metallic.lm train --fused-swiglu` and `metallic.swiglu.use_fused_swiglu(model)`.

```sh
"$P" -m metallic.bench_swiglu
```

## Majorana-1 v2 inference and Talc / HyperLoRA

Work on `SyzygyResearch/Majorana-1` (`inkling_packed_v1`, rev `286650951c520d657809d1893a1bcf5b47047413`, 24 layers with core `L06..L17` looped 3× = 48 visits, 128 experts top-8, hidden `2304`, inter `1152`, vocab `200,058` / `201,024` padded) on Apple M1 Max (64 GiB, MLX 0.32.5, `mlx-vlm` 0.8.1, `mlx-dspark` 0.21.4). All measurements exclude checkpoint edits and installed-package patches.

### Phase 1 codebook audit, antipodal symmetry, and rejected representations

Static inspection of all eight V4 trellis lookup tables (`v4_050`..`v4_250`, each `[65536, 4]` FP16 = `512 KiB`, `4 MiB` total; [raw audit](results/majorana1-phase1-profile.json)):

- **No exact deduplication or algebraic factorization (negative result):** every table contains `65,536 / 65,536` unique rows and zero exact cross-table row overlaps. A 16-bit linear fit gives `rel_L2 = 0.9996–1.0000`, an 8+8 additive decomposition gives `0.9981–0.9989`, and rank-32 SVD over reshaped `256×256` slices still leaves `0.641–0.702` error. Factorized or QTIP-style arithmetic decoding cannot represent the published V4 tables without requantizing from full-precision weights.
- **Strong bit-0 antipodal symmetry (adopted in `slim` / `adaptive`):** across all eight tables, `lut[s ^ 1] ≈ -lut[s]` with `rel_L2 = 0.00869–0.00952` (`sum_std ≈ 0.0087–0.0095`). Folding pairs via midpoint `(lut[2i] - lut[2i+1]) / 2` halves table rows (`32,768 × 4`): FP16 midpoint (`2 MiB` total) has `rel_L2 = 0.00436–0.00477`, and **E2M5 midpoint (`1 MiB` total, 128 KiB/table)** has `rel_L2 = 0.00820–0.00854` (vs INT8 midpoint `0.00864–0.00972`). On an 8-table 67.1M-lookup random gather microbenchmark, 1 MiB antipodal E2M5 ran in **`3.512 ms` vs `4.629 ms` FP16 (`1.318×` faster)**; full 2 MiB E2M5 ran in `3.953 ms` (`1.172×`).
- **E2M5 beats INT8 for full V4 expansion (adopted in `core`, `fast-v4`, `fast`):** per-table `rel_L2` across `v4_050..v4_250` is **`0.00696–0.00712`** for optimal-scale rotated E2M5, vs `0.00789–0.00912` for max-scaled INT8 (`0.00747–0.00851` clipped INT8) and `0.02649–0.02660` for FP8 E4M3. Replacing INT8 with E2M5 lowered `fast` end-to-end probe logit `rel_L2` vs exact pre-MXFP8 trellis from `0.00755` (v1) to **`0.00374`** (v2, less than half of `reference` MXFP8's `0.00868`).
- **6-bit Lloyd-Max rejected:** shared 6-bit Lloyd-Max gave `rel_L2 = 0.0326–0.0379` (per-table `0.0302–0.0352`), both worse than `decode.py`'s MXFP8 (`0.0266`).

### Pipelined `T=1` profile, kernel changes, and `expert_run_len` prefill fix

Per-op synchronous timing overestimated small ops; pipelined `T=1` isolation ([`results/majorana1-phase1-profile.json`](results/majorana1-phase1-profile.json)):

| Mode | Active GiB | Full step | `qkvgr` | `o_proj` | `moe_gu` core / outer | `moe_down` core / outer | `head` | `route + fwht + mid + comb` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `compact` | 5.74 | 54.9 ms | 6.9 ms | 3.6 ms | 19.4 / 7.8 ms | 7.1 / 3.5 ms | 2.1 ms | 4.6 ms |
| `core` | 11.99 | 41.2 ms | 4.2 ms | 2.2 ms | 7.0 / 7.6 ms | 4.2 / 3.4 ms | 1.4 ms | 3.2 ms |
| `fast` | 24.50 | 29.9 ms | 4.0 ms | 2.0 ms | 5.1 / 1.9 ms | 3.0 / 1.1 ms | 1.4 ms | 2.9 ms |

Expanding only attention + output head to bit-exact E2M5 (`+0.60 GiB`, combined with the 1 MiB antipodal V4 LUT in `slim`) saves `~5.4 ms/tok` at `T=1`. Additional kernel findings:

- **Adopted:** single-launch mixed gate+up kernel (`routed_expert_mixed_gate_up`); templated `USE_AP_LUT` / `USE_FAST_POOL` / `SMALL_T` flags in `_EXPERT_MIXED_SRC`; dummy pool pointers bound to real device buffers (`arena`, `wave_gamma`) to prevent Metal `constant` address-space mismatches; per-slot `pool[i] = row` fill loop (`1.4 ms`) replacing slow MLX scatter `pool[idx] = patch` (`130 ms`).
- **Prefill regression caught and fixed (`expert_run_len`):** adding boundary-crossing run deduplication initially scanned backwards (`while (p > 0 && ids[p-1] == e_i) --p`) for `SMALL_T == false`, turning 871-token prefill (`R = 6,968` routes, avg run `54`, hot runs `100–300`) into an `O(run_len)` scan across every threadgroup and dropping `fast` prefill `281.7 → 175.4 tok/s` (`core` `200.1 → 121.1`, `compact` `130.7 → 99.9`). Switching `SMALL_T == false` to an exact `O(1)` 8-aligned partition while preserving boundary-crossing deduplication for `SMALL_T == true` (`n_tokens <= 8`) lifted 871-token prefill across all native modes: **`fast` `175.4 → 333.1 tok/s`** (`340.2` isolated, beating `reference` `318.9`), `fast-v4` `134.9 → 232.2`, `core` `121.1 → 180.7` (`193.4` cool), `compact` `99.9 → 133.2` (`135.8` isolated).
- **Rejected:** splitting mixed vs fast-pool rows into two dispatches (mixed megakernel was only `1.08–1.09×` slower on E2M5 rows); changing `o_proj` from `LANES=16` to `LANES=8` (`2.12 ms` vs `1.44 ms`).

### Routing locality, `AdaptiveExpertCache`, and speculative `PrefixCap`

Across 384 decode tokens (`147,456` routes): same-token cross-pass expert overlap in core `L06..L17` is **`64.6%`** (`p0/p1`), **`57.3%`** (`p1/p2`), **`48.2%`** (`p0/p2`), and **`42.4%`** (all 3 passes); previous-token same-visit overlap is `41.8%`. Simulated online global LRU warm hit rates reach `54.6%` (`+2 GiB`), `74.2%` (`+4 GiB`), `82.1%` (`+6 GiB`), `87.3%` (`+8 GiB`), and `93.7%` (`+12 GiB`).

`AdaptiveExpertCache` in [`metallic/majorana.py`](metallic/majorana.py) manages a preallocated per-layer E2M5 fast pool atop `slim` using decaying LFU counts, `3×` core-layer weight, `2.5×` V4 priority, prefill-exit batch fills (`max_evict_prefill=48`), and low-churn decode refreshes (`refresh_every=64`, `hysteresis=2.0`, `max_fills_decode=8`). MoE layers hold a `weakref` (`_adaptive_cache_ref`) so reloading models releases arenas immediately without cyclic retention.

- **Head-to-head `core` vs `adaptive` (cool dedicated run, [`results/majorana1-adaptive-vs-core-m1max.json`](results/majorana1-adaptive-vs-core-m1max.json)):** at identical `11.99 GiB` active RAM (`14.70 GiB` peak), `adaptive@12` (`64.1%` hit, 2,285 slots) beat static `core` on prefill (`194.7` vs `193.4 tok/s`), greedy (`26.0` vs `25.6 tok/s`), and DSpark `cap=4` (`33.1` vs `32.3 tok/s`). `adaptive@14` (`13.99 GiB`, `72.4%` hit, 3,094 slots) reached `209.6 tok/s` prefill and `27.0 / 35.1 tok/s` greedy/DSpark. In the unthrottled 3-arm pre-fix run, `adaptive@12` reached `26.1 / 34.0` (`66.7%` hit) and `adaptive@14` reached `28.0 / 36.6` (`75.1%` hit). Caveat: because promoted experts decode with full E2M5 while evicted experts decode through the antipodal E2M5 LUT, `adaptive` outputs can differ across repeated runs while the cache is mutating (use `cache.freeze()` or static modes for exact repeat determinism).
- **Dynamic draft width (`PrefixCap`, `--adaptive-cap`, mixed/negative mean result):** calibrated M1 Max verify cost curves (`_M1MAX_VERIFY_COSTS_MS`) gave wins on `compact` (`24.3` vs `23.5 tok/s`, all-match vs greedy) and `core` (`30.8` vs `30.0`), and pushed `9x7` (`mean_accept = 4.89`) to `70.3 tok/s` on `fast` (vs `66.6`). On 4-prompt means it trailed fixed `cap=4` on `slim` (`24.0` vs `25.6`), `adaptive@8` (`25.9` vs `28.7`), `adaptive@12` (`28.3` vs `29.3`), `adaptive@14` (`28.8` vs `31.7`), `fast-v4` (`38.9` vs `40.3`), and `fast` (`48.0` vs `49.0`) due to wider speculative probes on lower-acceptance prompts (`2.2–3.1` accept). Kept opt-in.

### Differentiable packed backward engine (`majorana_train.py`)

[`metallic/majorana_train.py`](metallic/majorana_train.py) propagates exact activation gradients through frozen Majorana-1 weights via `@mx.custom_function` VJPs without dequantizing the backbone:

- Self-adjoint `fwht_block_diff` (verified `H_12` symmetric orthogonal: `max|H - H^T| = 0.0`), `rot_dense_e2m5_diff`, `rot_dense_v1_4_diff`, transposed Metal `routed_expert_dx` (all rates `0..13`, antipodal LUT, and `fast_pool`), `fused_moe_mid_diff`, `fused_moe_combine_diff` (gradients to both `y_rot` and router weights), and chunked streaming `majorana_head_loss` (`chunk_size=8192`, CE + sparse top-`K` KL, avoiding full `[B, T, 201024]` FP32 logit buffers).
- `module_checkpoint` explicitly threads trainable parameters through `mx.checkpoint` (closure-captured MLX module parameters otherwise receive zero gradients, and `nn.checkpoint` is absent in MLX 0.32.5).
- `majorana_diff_mode` temporarily routes `mlx-vlm`'s three non-differentiable Inkling 2 `CustomKernel`s (`short_convolution`, `prepare_attention_heads`, and `banded_additive_mask`) to exact pure-MLX fallbacks and restores everything on exit.
- **Real 26B `vjp-bench` (2.25M-param `hyper_coeff` + dynamic router + recurrent memory, 48 visits, gradient-checkpointed):** `compact` (`seq=63`) runs in **`5.30 GiB` active / `6.44 GiB` peak** at **`3.70 s/step`** (`loss 1.168 → 1.068`); `fast` (`seq=63`) runs in `24.06 / 25.21 GiB` at `2.93 s/step` (`loss 1.167 → 1.054`); `fast` (`seq=87`, [`results/majorana1-talc-ablations-m1max.json`](results/majorana1-talc-ablations-m1max.json)) runs in `24.07 / 25.28 GiB` at `3.84 s/step` (`loss 0.852 → 0.777`). `step0_max_abs_diff = 0.0` in all runs.

### Talc and HyperLoRA ablations on frozen Majorana 1

All arms use strict identity initialization (`step0_max_abs_diff = 0.0`) on `fast` mode (`max_len=88`, disjoint 24-seq / `1,956`-tok train across math/code/science/logic, 12-seq / `932`-tok val, and 6-seq / `298`-tok unseen OOD prose across astronomy, culinary, economics, history, linguistics, music; [raw JSON](results/majorana1-talc-ablations-m1max.json)). *(Method note: an initial run evaluated val outside `majorana_diff_mode`, silently dropping attention/MoE hooks on non-memory arms; `_eval_split` was fixed and all arms below were re-run cleanly.)*

**Zero-shot loop scaling (val, `932` tokens, frozen base):**

| Core passes `k` | Visits | Val CE | Val PPL | KL vs `k=3` | Top-1 agree vs `k=3` | Unfused loop tok/s | Math probe behavior |
|---:|---:|---:|---:|---:|---:|---:|---|
| `k=1` | 24 | 1.8747 | 6.519 | 0.7951 | 67.6% | 41.5 | Repeats `"harmonic mean of"` |
| `k=2` | 36 | 1.5464 | 4.695 | 0.4623 | 79.8% | 25.9 | Repeats `"60 km/h 60 km/h"` |
| `k=3` (default) | 48 | 1.1439 | 3.139 | 0.0277\* | 100.0% | 19.0 | Coherent step-by-step setup |
| `k=4` | 60 | 1.4267 | 4.165 | 0.3329 | 84.9% | 14.9 | Over-loops (`180+180 = 180 km`) |

*\*Non-zero self-KL is the tail truncation residual of top-`64` sparse teacher KL.*

**Parameter-matched pure-KL compute-aware distillation (`k=3 → k=2`, `ce_weight=0.0, kl_weight=1.0`, 22 steps, `grad_accum=2`, `lr=1.2e-3`):**

| Arm | Params | Val CE | Val PPL | Val KL | Val Top-1 | OOD CE | OOD PPL | OOD KL | OOD Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_k3` (teacher) | 0 | 1.1439 | 3.139 | 0.0277 | 100.0% | 1.9961 | 7.361 | 0.0355 | 100.0% |
| `base_k2` (zero-shot) | 0 | 1.5464 | 4.695 | 0.4623 | 79.8% | 2.7559 | 15.735 | 0.6493 | 73.2% |
| `static_lora_r12` | 2,027,520 | 1.2288 | 3.417 | 0.1230 | 90.8% | **2.0906** | **8.090** | 0.1410 | 84.2% |
| `loop_lora_r6x2` | 2,027,520 | 1.2294 | 3.419 | 0.1145 | 90.8% | 2.1033 | 8.193 | 0.1429 | 86.6% |
| **`hyper_coeff_r11`** | 2,012,833 | **1.2261** | **3.408** | **0.1143** | 90.6% | 2.1310 | 8.424 | **0.1408** | **88.9%** |
| `hyper_shared_r64` | **1,147,680** | 1.2487 | 3.486 | 0.1278 | **91.1%** | 2.1487 | 8.573 | 0.1625 | 84.6% |
| `hyper_expert` | 2,025,653 | 1.2407 | 3.458 | 0.1197 | **91.1%** | 2.1624 | 8.692 | 0.1665 | 85.6% |
| `hyper_talc_full` | 1,962,805 | 1.2600 | 3.526 | 0.1302 | 90.7% | 2.1410 | 8.508 | 0.1724 | 86.2% |

Using pure KL (zero reference-token CE supervision) eliminated `75–78%` of `k=2` KL divergence on both in-domain val (`0.462 → 0.114`) and completely unseen OOD prose (`0.649 → 0.141`, PPL `15.73 → 8.09–8.42` vs teacher `7.36`). `hyper_coeff_r11` edged out parameter-matched `static_lora_r12` on val PPL, val KL, OOD KL, and OOD top-1 agreement (`+4.7 pp`), while `hyper_shared_r64` stayed competitive with **43% fewer parameters**. More complex arms (`hyper_expert`, `hyper_talc_full`) lagged slightly at 22 steps because splitting the same 2M budget across more modules reduced attention rank (`r=7` vs `r=11`).

**Parameter-matched `k=3` CE adaptation control (`16` steps, `grad_accum=2`, `lr=8.4e-4`):**

| Arm | Params | Val CE / PPL | OOD CE / PPL |
|---|---:|---:|---:|
| `base_k3` | 0 | 1.1439 / 3.139 | 1.9961 / 7.361 |
| `static_lora_r12` | 2,027,520 | **0.9643 / 2.623** | **1.7855 / 5.962** |
| `loop_lora_r4x3` | 2,027,520 | 1.0348 / 2.814 | 1.8712 / 6.496 |
| `hyper_coeff_r11` | 2,012,865 | 1.0244 / 2.785 | 1.8423 / 6.311 |
| `hyper_moe_shared` | 2,003,649 | 1.0049 / 2.732 | 1.9202 / 6.822 |

At native `k=3` over only 16 CE steps, plain `static_lora_r12` adapted fastest (no pass-reallocation problem to solve, unlike `k=3 → k=2`, where `hyper_coeff_r11` and `loop_lora_r6x2` beat `static_lora_r12` on KL and OOD top-1).

**Token-level `ExitController` cascade (`147,586` params, trained on frozen `k=1,2` hidden states vs `k=3` top-1):**

| Threshold `τ` | Frac `k=1 / k=2 / k=3` | Mean passes | Mean visits | Est. visit speedup | Val top-1 agree vs `k=3` |
|---:|---|---:|---:|---:|---:|
| 0.60 | 0.814 / 0.109 / 0.076 | 1.262 | 27.1 | 1.769× | 77.5% |
| 0.80 | 0.738 / 0.145 / 0.117 | 1.379 | 28.5 | 1.682× | 81.0% |
| 0.90 | 0.689 / 0.174 / 0.137 | 1.448 | 29.4 | 1.634× | 82.6% |
| 0.95 | 0.653 / 0.186 / 0.161 | 1.508 | 30.1 | 1.595× | 84.4% |

*(Unadapted base agreement is `67.6%` at `k=1` and `79.8%` at `k=2`; token-level cascade is evaluated offline on teacher-forced states, not live KV-cache skipping.)*

**Zero-extra-FWHT spatial basis folding in `talc_inference_context` (real KV-cached `decode_session`, `fast` mode, 3 prompts `math / code / salt`, 96 tokens):**

The initial inference wrapper ran FP32 adapters, 4 extra `fwht_block` launches per adapted visit, unbatched cross-loop messages, and omitted `SCHEDULE_EVERY` `mx.async_eval` for `cap=0` — adding `+9.4 ms/tok` at `k=2` (`31.70 tok/s`, slower than `base_k3`!). Pre-rotating attention bases once on context entry (`25–36 ms`: `U_sp = (U^T H_768 * s_in)^T`, `V_sp = (V H_m * s_out) * scale`), pre-folding constant `(layer_emb, pass_emb)` hypernetwork biases, compiling FP16 adapter ops, batching base messages, and restoring `SCHEDULE_EVERY = 4` pipelining cut adapter overhead by **~6×**:

| Configuration | Before fold (tok/s) | After fold (tok/s) | Overhead vs unadapted same `k` | Notes |
|---|---:|---:|---:|---|
| `base_k3` (`cap=0` / `cap=4`) | 33.64 / 40.47 | 33.82 / 41.02 | — | Reference (`2.40–2.60` accept at `cap=4`) |
| `base_k2` (`cap=0`, unadapted) | 45.26 | 45.50 | — | Degenerate repetition loops on all 3 prompts |
| `talc_static_id_k2` (`cap=0`) | — | 43.28 | `+1.13 ms/tok` | Static LoRA `r=12` overhead control |
| **`talc_kl_k2` (`hyper_coeff_r11`, `cap=0`)** | 31.70 | **42.42** (`+33.8%`) | **`+1.60 ms/tok`** | Coherent `<|content_thinking|>`; `+25.4%` vs `base_k3` |
| `talc_full_k2` (`hyper_talc_full`, `cap=0`) | 30.65 | **40.15** (`+31.0%`) | `+2.93 ms/tok` | Includes router + memory + dynamic messages |
| `talc_id_k3` (`hyper_coeff_r11`, `cap=0`) | 22.23 | **31.27** (`+40.7%`) | `+2.41 ms/tok` | Exact identity outputs |
| `talc_id_k3` (`hyper_coeff_r11`, `cap=4`) | 32.54 | **37.30** (`+14.6%`) | `+2.43 ms/tok` | Identical DSpark acceptance (`2.40–2.60`) |

Logit parity between `talc_inference_context` and `majorana_diff_mode` on `best_talc_k2_kl` is `rel_L2 = 0.00388` (prefill) and **`0.00268`** (`T=1` fused-QKVGR decode), with exact `top-1` agreement. End-to-end CLI verification on `--mode adaptive --budget-gib 12 --talc-adapter ... --passes 2` used `11.51 GiB` active (`12.60 GiB` peak), decoded at `31.99 tok/s` plain greedy (`108` tokens), and returned the exact answer `72 km/h`.

**Caveats:** the ablation corpus is tiny (`1,956` train tokens, `932` val, `298` OOD) and trained for only `16–22` optimizer steps; these results validate end-to-end differentiable training, identity initialization, pure-KL loop recovery, and low-overhead inference on a 26B 1.7-bit model, **not** benchmark-scale reasoning quality (GSM8K, HumanEval, MMLU, long-context). Because `dspark-Inkling-2-Mini-Q8_0.gguf` targets 48-visit layers `[5, 23, 41, 48]`, combining `k=2` Talc with speculation would require training or adapting a 36-visit drafter.

```sh
P="$HOME/.venvs/dspark/bin/python"
"$P" -m metallic.bench_majorana --tokens 96 --cap 4 --warmup 1 --repeats 3 --include-adaptive-cap --json results/majorana1-m1max-v2.json
"$P" -m metallic.bench_majorana --modes core adaptive@12 adaptive@14 --tokens 96 --cap 4 --warmup 1 --repeats 3 --json results/majorana1-adaptive-vs-core-m1max.json
"$P" -m metallic.bench_talc --mode fast --max-len 88 --steps-k2 22 --steps-k3 16 --grad-accum 2 --lr 1.2e-3 --k-top 64 --json results/majorana1-talc-ablations-m1max.json
```

### SB-HyperLoRA scaling, fused Metal engine, and variable-pass DSpark

To move beyond the 22-step / 1,956-token proof of concept above, we accelerated differentiable packed training, diagnosed three failure modes in coefficient-based `hyper_coeff` HyperLoRA at scale, evaluated 34 controlled 60-step ablations and 10 scaled adapters across standard held-out benchmarks (Apple M1 Max, 64 GiB unified memory, zero-leakage splits), fused `talc_inference_context` decode kernels, and unlocked variable-pass DSpark speculative decoding for `k=2` (36 visits) and `k=1` (24 visits). Raw reports: [34-arm ablations](results/majorana1-sb-hyperlora-ablations-m1max.json) · [10-model scale & extended GSM8K/HumanEval](results/majorana1-sb-hyperlora-scale-m1max.json) · [inference fusion & variable-pass DSpark](results/majorana1-k2-dspark-m1max.json).

**1. 4.8–5.0× faster packed training & exact 2-pass 200K-vocab distillation (`metallic/majorana_train.py`):**
- **`routed_expert_dx_e2m5`:** profiling showed 93% of layer backward (`156.5 ms` of `168.7 ms` at `T=256`) sat in scalar `routed_expert_dx`. Replacing it on fast E2M5 (rate 13) banks with a coalesced `16×128` `uint4`-load `simdgroup_half8x8` MMA kernel (explicit scalar accumulators `acc00..acc13` to prevent Metal register spill, FP32 accumulation, and per-route `amax > 1e-30` scaling before FP16 cast to preserve subnormals and avoid zero-row NaNs) sped layer-6 gate `dx` up **6.7×** at `T=88` (`19.24 → 2.89 ms`), **14.2×** at `T=256` (`52.00 → 3.65 ms`), and **17.2×** at `T=512` (`102.01 → 5.93 ms`, faster than forward `6.01 ms`) at `rel_L2 = 2.91e-4` (zero-row max `0.0`).
- **2-pass exact full-200,058-vocab `majorana_distill_loss`:** replaced the 3-pass sparse top-64 KL (which carried a `0.0277` truncation self-KL residual) with 2-pass streaming online exact forward `KL(p_T || p_S)` (stacking student and cached FP16 `k=3` teacher hidden states against each dequantized vocab chunk), optional exact JSD, CE, and final-hidden cosine/MSE terms, plus reusing LSE outputs in `majorana_head_loss` (`3 → 2` scans). Verified against dense 200K FP32 autodiff: `self_kl = 2.38e-7`, `self_jsd = 2.85e-7`, `rel_loss = 1.1–5.2e-6`, gradient cosine `0.999996–1.000000`.
- Combined with automatic `mx.stop_gradient` through the frozen prelude (`L00..L05`) when `min(adapted_layers) >= 6`, end-to-end 26B `k=2` training throughput rose from `30 tok/s` (`2.97 s`, `B=1, T=88`) to **`110.6 tok/s`** checkpointed (`4.63 s`, `26.43 GiB`) and **`139–150 tok/s`** uncheckpointed (`3.43–3.68 s`, `33.52 GiB`, `B=2, T=256`; `k=1` trains at `~234 tok/s`).

**2. Stabilized SB-HyperLoRA diagnoses & 34-arm controlled ablations (`metallic/talc.py`):**
- **Root cause #1 — `_SharedBasis` `V`-scale imbalance:** v1 initialized `std(V_0) = 1/sqrt(r) = 0.3016` (6.1× larger than trained `loop_lora` `std(B) = 0.0492`), creating a **13.2×** relative update gap (`||dU||/||U_0|| = 2.121` vs `||dV||/||V_0|| = 0.161`). Balanced `v_init_mode="fan_out"` (`std(V_0) = 1/sqrt(out_dim) ≈ 0.020`) restored **1.02×** symmetry (`2.283` vs `2.336`) across a smooth optimum `σ_v ∈ [0.02, 0.05]`; thin-QR `ortho_init=True` lowered KL further.
- **Root cause #2 — bilinear `tanh` dead-saturation:** without normalizing `silu(pre)`, hypernet pre-activations saturated to `±tanh_cap` (`mean_dyn_rms = 2.0000`, `mean_dyn_tok_std = 0.0000`), collapsing `hyper_v2_nonorm_r11` to static LoRA (`WT2 KL 0.0968`). Adding `hyper_norm=True` (`RMSNorm(silu(pre))` + `1/sqrt(H)` output scaling, omitting redundant global `b_out` when `per_lp_bias=True`) eliminated saturation cleanly (per-layer stats show pass-1 exit layers `L14–L17` develop ~2× larger `c_bias_rms` than pass 0).
- **Root cause #3 — pass-collapse saddle point:** zero-`V` with uniform `c_bias = 1.0` (`hyper_z1_norm_r11`) collapsed to static LoRA (`VAL KL 0.1284`). Pass-partitioned `zero_pass_gate` escaped to `0.0870`, and `fan_out` (`c=0`) escaped without hard-splitting rank to `0.0791`.
- All **top 18 of 34** controlled 60-step arms (`30,720` train tok, `bs=2×256`, `lr=1.5e-3`, seed 7, evaluated on `15,360` mixed VAL + `32,768` unseen WikiText-2 test + `4,352` on-policy `<|content_thinking|>` val tokens) were stabilized `SB-HyperLoRA` / `hyper_norm` variants (selected rows; full 34-arm ranking in [JSON](results/majorana1-sb-hyperlora-ablations-m1max.json)):

| Arm (60 steps, `30.7K` tok, `k=2`) | Params | VAL KL (top-1) | WT2 test PPL / KL (top-1) | On-policy KL (top-1) | Takeaway |
|---|---:|---:|---:|---:|---|
| `base_k2` (unadapted) | 0 | 0.5923 (70.10%) | 23.886 / 0.6266 (63.71%) | 0.7463 (66.04%) | Reference floor |
| **`sb_qkvgo_ortho_r6`** | **1.76M** | **0.0771 (89.82%)** | **13.755 / 0.0732 (86.98%)** | 0.1280 (86.40%) | #1 overall; adding `k` & attn `gate` gave largest gain |
| `loss_exact_kl_hcos` (`coda + h_cos=2.0`) | 1.93M | 0.0791 (89.46%) | 13.844 / 0.0750 (86.72%) | 0.1346 (86.21%) | #2; beats KL-only (`0.0792`), tap (`0.0773`), T=1.5 (`0.0786`) |
| `sb_coda_r7` (`L06..L23`) | 1.90M | 0.0800 (89.57%) | 13.822 / 0.0766 (86.63%) | **0.1271** (85.80%) | Extending to coda improves WT2 & on-policy |
| `sb_fanout_ortho` (`L06..L17`) | 2.01M | 0.0791 (89.65%) | 13.851 / 0.0771 (86.68%) | 0.1316 (86.14%) | `fan_out` + thin-QR ortho baseline |
| `sb_coda_moe_s005` (`moe_scale=0.05`) | 1.89M | 0.0809 (89.35%) | 13.806 / 0.0765 (86.68%) | 0.1279 (86.63%) | Rescues MoE adapter (unscaled had 168× grad mismatch) |
| `loop_lora_r6x2` | 2.03M | 0.0885 (88.70%) | 13.879 / 0.0829 (86.03%) | 0.1396 (85.39%) | Best non-hyper arm (#19/34) |
| `loop_coda_r5` | 2.11M | 0.0990 (88.55%) | 13.868 / 0.0837 (85.86%) | 0.1543 (85.39%) | Rank-starved when spread across `core_coda` |
| `sb_shared_ortho_r64` (1 shared basis) | **1.16M** | 0.0927 (88.97%) | 13.956 / 0.0879 (85.83%) | 0.1429 (85.41%) | 43% fewer params, still beats `static_lora_r12` |
| `static_lora_r12` | 2.03M | 0.1222 (87.59%) | 14.124 / 0.0968 (84.95%) | 0.1894 (83.87%) | +32.2% higher WT2 KL than `sb_qkvgo_ortho_r6` |
| `loss_sparse_topk64` (old v1 loss) | 1.93M | 0.0987 (88.97%) | 14.532 / 0.1036 (86.01%) | 0.1454 (85.85%) | Exact 200K KL cuts WT2 KL by **-23.6%** (`0.0792`) |
| `sb_static_cap0` (hypernet muted `1e-6`) | 1.88M | 0.1364 (87.47%) | 14.246 / 0.1165 (84.12%) | 0.2292 (83.34%) | Causal proof: dynamic coeffs cut WT2 KL **-33.8%** |
| `hyper_v1_r11` (old unstabilized v1) | 2.01M | 0.1245 (86.41%) | 14.225 / 0.1169 (83.45%) | 0.2116 (82.61%) | Stabilized `sb_qkvgo_ortho_r6` cuts WT2 KL **-37.4%** |

Negative ablation results: adding `0.1` target text CE (`WT2 KL 0.0838`) or `0.5` JSD (`0.0854`) hurt relative to pure exact KL (`0.0792`); unscaled MoE shared adapters hurt severely (`loop_moe_r4_m5` `0.1399`, `sb_moe_r8` `0.0982` VAL KL vs `0.0841` with `moe_scale=0.05`), and even scaled MoE trailed attention-only `qkvgo` without avoiding MoE wrapper cost. Note: `hyper_lr_mult` recorded on `hyper_v2_hlr_r11` (`0.0813`) scales hypernet gradients before AdamW and is largely normalized out by AdamW's second moment.

**3. Scaled multi-domain + on-policy training & 6-benchmark evaluation:**
Training corpus: `600` offline sequences (`153,600` tok: FineWeb-Edu `sample-10BT`, GSM8K train, Python code instructions) mixed with `2×` repeated `88` self-generated `base_k3` on-policy `<|content_thinking|>` rollouts (`22,528` tok from disjoint train prompts), trained with `exact_kl + 2.0 * hidden_cos` (`bs=2×256`, `300` steps = `153.6K` tok for 1M–2M; `400` steps = `204.8K` tok for 6M `k=2`; `350` steps for `k=1` and universal `k ∈ {2,3}`). Standard held-out evaluation (`fast` mode, `cap=4` zero-shot DSpark for adapted `k=2` and `k=3`, `cap=0` for `k=1` and unadapted `base_k2`; `max_tokens=320` including thinking tokens; note 60/50-item screen ran prior to Phase-5A fusion):

| Model | `k` | Params (f16) | VAL KL (top-1) | WT2 PPL / KL | OP KL (top-1) | ARC-C (200) | GSM8K (60) | HE (50) | Rep (G/H %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_k3` (ref, 48v) | 3 | 0 | 0.0000 (100.0%) | 13.009 / 0.0000 | 0.0000 (100.0%) | 63.5% | 96.7% | 42.0% | 0 / 2 |
| `base_k2` (36v) | 2 | 0 | 0.5923 (70.10%) | 23.886 / 0.6266 | 0.7463 (66.04%) | 52.0% | 11.7% | 6.0% | 38 / 26 |
| `base_k1` (24v) | 1 | 0 | 0.8012 (62.62%) | 32.757 / 0.9494 | 1.0628 (58.39%) | 41.0% | 1.7% | 0.0% | 87 / 72 |
| `sb_qkvgo_cc_6m` | 2 | 6.01M (11.5 MiB) | 0.0623 (**90.79%**) | 13.681 / 0.0633 | **0.0930 (88.83%)** | 60.0% | 96.7% | 36.0% | 0 / 2 |
| `loop_qkvgo_cc_6m` | 2 | 6.15M (11.7 MiB) | **0.0617** (90.72%) | 13.706 / **0.0630** | 0.0940 (88.56%) | **63.0%** | 90.0% | 38.0% | 0 / 0 |
| `sb_qkvgo_cc_2m` | 2 | 1.79M (3.4 MiB) | 0.0659 (90.31%) | **13.660** / 0.0662 | 0.0977 (88.51%) | **63.0%** | 90.0% | 30.0% | 0 / 0 |
| `sb_qkvgo_cc_2m_no_onpol` | 2 | 1.79M (3.4 MiB) | 0.0629 (90.75%) | 13.671 / 0.0643 | 0.1072 (87.78%) | 62.0% | 88.3% | 26.0% | 0 / 0 |
| `loop_qkvgo_cc_2m` | 2 | 2.05M (3.9 MiB) | 0.0652 (90.71%) | 13.698 / 0.0633 | 0.0978 (88.35%) | 61.0% | 91.7% | 34.0% | 0 / 0 |
| `static_lora_2m` | 2 | 2.03M (3.9 MiB) | 0.0680 (90.42%) | 13.736 / 0.0666 | 0.1046 (88.23%) | 62.5% | 96.7% | 36.0% | 0 / 0 |
| `hyper_v1_2m` (old v1) | 2 | 2.01M (3.8 MiB) | 0.0731 (89.87%) | 13.827 / 0.0749 | 0.1178 (87.16%) | 60.0% | 88.3% | 36.0% | 0 / 2 |
| `sb_shared_1m` (1 basis) | 2 | **1.16M (2.2 MiB)** | 0.0665 (90.55%) | 13.732 / 0.0643 | 0.1016 (88.10%) | 61.5% | 91.7% | 32.0% | 0 / 0 |
| `sb_qkvgo_k1_6m` (24v) | 1 | 5.94M (11.3 MiB) | 0.1701 (84.11%) | 16.113 / 0.2249 | 0.2779 (79.60%) | 50.5% | 65.0% | 28.0% | 0 / 0 |
| `sb_univ_k23_6m` (`budget_cond`) | 2 | 6.05M (11.6 MiB) | 0.0757 (90.01%) | 13.880 / 0.0735 | 0.1179 (87.29%) | 61.5% | 90.0% | 44.0% | 0 / 0 |
| `sb_univ_k23_6m` (`budget_cond`) | 3 | 6.05M (11.6 MiB) | 0.0714 (89.87%) | 13.687 / 0.0737 | 0.1147 (87.06%) | 60.0% | 96.7% | 36.0% | 0 / 0 |

Extended evaluation on **GSM8K (`n=150`)** and **full HumanEval (`n=164`, `max_tokens=320`)** post-fusion (`fast`, `cap=4`, zero-shot `[5, 23, 29, 36]` for `k=2`) removed the `n=50–60` sampling noise and aligned strictly monotonically with distillation KL:

| Model | `k` | Params | GSM8K (`n=150`) | Agree vs `k=3` | GSM8K med tok/s (accept) | HumanEval (`n=164`) | HE rep | HE med tok/s (accept) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `base_k3` (ref) | 3 | 0 | `138/150` (92.0%) | 100.0% | 51.8 (3.197) | `45/164` (27.4%) | 0.6% | 52.0 (3.230) |
| `loop_qkvgo_cc_6m` | 2 | 6.15M | **`133/150` (88.7%)** | 86.7% | **63.9** (`+23.4%`, 3.204) | **`32/164` (19.5%)** | **0.0%** | 63.7 (`+22.5%`, 3.249) |
| `sb_qkvgo_cc_6m` | 2 | 6.01M | `132/150` (88.0%) | **87.3%** | 61.8 (`+19.3%`, 3.172) | `30/164` (18.3%) | 0.6% | 62.6 (`+20.4%`, 3.235) |
| `static_lora_2m` | 2 | 2.03M | `131/150` (87.3%) | 85.3% | 63.8 (`+23.2%`, 3.174) | `27/164` (16.5%) | **0.0%** | **65.2** (`+25.4%`, 3.309) |

Key scaling conclusions:
- **Stabilization persists at 300 steps (>5× sample efficiency):** `sb_qkvgo_ortho_r6` at 60 steps (`WT2 KL 0.0732`) already beat old `hyper_v1_2m` at 300 steps (`0.0749`). At 300 steps, `sb_qkvgo_cc_2m` (`1.79M`) still led `hyper_v1_2m` (`2.01M`) on every LM metric (`OP KL 0.0977 vs 0.1178`, `-17.1%`), ARC (`63.0% vs 60.0%`), GSM8K (`90.0% vs 88.3%`), and repetition (`0/0% vs 0/2%`).
- **On-policy rollouts matter for generation:** mixing `22.5K` `base_k3` `<|content_thinking|>` tokens traded a tiny offline KL increase (`VAL 0.0629 → 0.0659`) for `-8.9%` on-policy KL (`0.1072 → 0.0977`), `+1.0 pp` ARC, `+1.7 pp` GSM8K (`+5.0 pp` teacher agreement, `86.7% → 91.7%`), and `+4.0 pp` HumanEval(50).
- **Honest `SB-HyperLoRA` vs `loop_lora` trade-off:** `SB-HyperLoRA` dominates low-budget training (`60` steps) and extreme sharing — the single cross-layer rank-64 basis `sb_shared_1m` (`1.16M`, `2.21 MiB` f16, `0.0044%` of 26B) beat both `static_lora_2m` and `hyper_v1_2m` on all three KL splits at 43% fewer parameters (`61.5%` ARC with `92.0%` teacher agreement, `91.7%` GSM8K(60)). Once trained for `300–400` steps with our `qkvgo + core_coda + exact_kl + h_cos + on-policy` recipe, however, `loop_qkvgo_cc` matches `sb_qkvgo_cc` on KL and extended GSM8K/HumanEval (within 1–2 items, while running `1.1–2.1 tok/s` faster), making `loop_qkvgo_cc_6m` the simplest fast Pareto point at `6M` / `k=2`.
- **Extreme `k=1` & universal `k ∈ {2,3}`:** removing half the model's total depth (`48 → 24` visits) with an `11.3 MiB` adapter trained in 12.8 min lifted GSM8K(60) from `1.7% → 65.0%` (`+63.3 pp`), HumanEval(50) from `0.0% → 28.0%`, and eliminated repetition (`87%/72% → 0%/0%`). Note on HumanEval `n=164`: `max_tokens=320` includes `<|content_thinking|>` tokens, so harder tail problems truncate more often than the first 50; a residual `-9.1 / -7.9 pp` gap to `base_k3` also remains at `k=2` after `204.8K` training tokens. On `sb_univ_k23_6m`, sharing `per_lp_bias` across `budget_k` drifted `k=3` away from identity (`KL 0 → 0.0714/0.0737`), so conditioning `c_bias` per `budget_k` (or simply bypassing the adapter at `k=3`) is recommended when lossless `k=3` is required.

**4. Fused Metal inference kernels (`metallic/talc.py`) and variable-pass DSpark (`metallic/majorana.py`):**
- Replaced per-visit `Slice` ops, separate Q/Gate/K/V down/up projections, and multi-kernel hypernetwork execution on `1 <= T <= 8` with a precomputed flat `visit_plan`, coefficient permutation into `_QKVGRBundle.ORDER`, a single fused `_talc_qkvg_up_add_kernel` (reading raw stride-8576 `y` and compact active-block transposed `v_t [r, m_act]` once across all `T=1..8` tokens, respecting exact `xk is xq` / `xv is xq` aliasing on looped passes), and a single-launch `_talc_hyper_v2_kernel` (RMSNorm → `wx` → optional FiLM/extra → SiLU → optional RMSNorm → `wo` → tanh → `c_bias` in one 256-threadgroup kernel per token).
- Against bare unadapted `k=2` (`45.49 / 45.53 tok/s`, 5 prompts × 128 tokens, `fast`), `sb_qkvgo_cc_6m` `cap=0` jumped `40.19 → 42.68 tok/s` (halving adapter overhead from **`+2.90 → +1.47 ms/tok`**, **1.97×**; incremental hypernet gap vs `loop_6m` `1.39 → 0.66 ms/tok`, **2.11×**) and `cap=4` rose `55.37 → 58.72 tok/s` (median `55.99 → 59.59`); `loop_qkvgo_cc_6m` improved `42.57 → 43.92 tok/s` (`+1.51 → +0.81 ms/tok`) and `cap=4` `57.66 → 61.28 tok/s` (median `63.85`). `T=1` fused vs `B=2` unfused `logit_cos` was `0.998734–0.999864` (matching `base_k2`'s `v7 rel_L2 = 0.0059`).
- Removing the `--passes 3` block via `dspark_tap_context` (`default_dspark_tap_ids(2) = [5, 23, 29, 36]`, `default_dspark_tap_ids(1) = [5, 11, 17, 24]`) works zero-shot at `k=2` because the adapted target already aligns tightly to `k=3`'s taps (`tap_cos = [0.9455, 0.9634, 0.9824]`), yielding **`59.58 tok/s`** (`accept=2.986`) zero-shot vs `47.5` `base_k3 cap=4` (`[5, 17, 29, 36]` hit `61.49 tok/s`, `accept=3.079`, while omitting visit 29 collapsed to `2.08`). Training `DsparkTapAdapter` at `k=2` did not beat zero-shot taps (`59.14 tok/s` at `taps6_r0`, `6,930` params; ranks `64/128` overfit), so zero-shot stays default for `k=2`. At **`k=1`** (larger tap shift, `val_loss = 0.1702`), a **`6,924`-param (`13.5 KiB` f16) `DsparkTapAdapter(rank=0)`** trained in `6.7 s` lifted throughput from `78.49` (`accept=2.674`) to **`80.69 tok/s`** (`accept=2.761`, `2.38×` vs `base_k3 cap=0` `33.97 tok/s`; single-prompt CLI hit **`86.37 tok/s`** answering `72 km/h`). Across `cap ∈ {3,4,5,6}`, `cap=4` remained fastest for both `k=2` and `k=1`.
- Parity note: even unmodified frozen `base_k3 cap=4` matches serial greedy SHA on `1/5` of the 5 × 128-token prompts (first diffs at token positions 68, 112, 96, 6) due to FP16 `T=1` GEMV vs `T=5` MMA rounding across sparse top-8-of-128 MoE routing boundaries; `k=2` zero-shot `[5, 23, 29, 36]` matched `2/5` and `k=1` `taps4_r0` matched `2/5`.

Cross-RAM-mode `sb_qkvgo_cc_6m` (`k=2`, zero-shot `[5, 23, 29, 36]`, 5 prompts × 128 tokens, isolated subprocesses):

| Mode | Active GiB | `base_k3` (`cap=0 / 4`) | `k=2` (`cap=0 / 4` zs) | Speedup (`cap=0 / 4`) | `k=2` mean accept |
|---|---:|---:|---:|---:|---:|
| `compact` | 5.77 | 19.5 / 22.5 tok/s | **24.0 / 28.4 tok/s** | +23.1% / +26.2% | 2.85 |
| `slim` | 6.37 | 20.9 / 24.2 tok/s | **26.2 / 30.8 tok/s** | +25.4% / +27.3% | 2.93 |
| `adaptive@12` | 12.02 | 25.0 / 31.5 tok/s | **32.6 / 39.2 tok/s** | +30.4% / +24.4% | 2.87 |
| `adaptive@14` | 14.02 | 26.3 / 32.9 tok/s | **34.0 / 42.6 tok/s** | +29.3% / +29.5% | 2.93 |
| `fast` | 24.53 | 34.0 / 47.5 tok/s | **42.8 / 59.6 tok/s** | +25.9% / +25.5% | 2.99 |

## Next experiments

- **Scale `k=2` / `k=1` distillation further & add per-`k` bias gating:** extend from `204.8K` tokens / `seq=256` to multi-million-token long-context distillation (with longer HumanEval token budgets and an unquantized BF16 teacher if available) to close the remaining `k=2` gap (`88.7% vs 92.0%` GSM8K `n=150`, `19.5% vs 27.4%` HumanEval `n=164`), and index `c_bias` by `budget_k` so universal multi-`k` adapters stay exact identity at `k=3`.
- **Native 24-visit drafter distillation for `k=1`:** zero-shot tap remapping already matches `base_k3` acceptance at `k=2` (`3.17–3.31` on GSM8K/HumanEval), whereas `k=1` sits at `2.76` even with `DsparkTapAdapter(rank=0)` (`80.7 tok/s`); fine-tuning the DSpark drafter weights against `k=1` logits could push `k=1` past `100 tok/s`.
- **Majorana KV quantization, sliding-window circular buffers, and prefix caching:** wire Metallic's quantized KV (`qsdpa`) and chunked prefill / prefix reuse onto Majorana's 48-visit Inkling cache for long-context workloads.
- **Multi-entry shared-prefix store:** [Prompt Cache](https://arxiv.org/abs/2311.04934) and [SGLang / RadixAttention](https://arxiv.org/abs/2312.07104) generalize single-entry prefix reuse; add byte-bounded multi-prefix eviction only if representative multi-document traffic misses often enough to justify the extra retained KV memory.
- **Pretrained long-context quality evaluation:** evaluate post-prefill and prefill-quantized fused 4-bit vs 2-bit KV (and KIVI if 2-bit quality lags on needle-in-a-haystack / perplexity benchmarks) on a real cached long-context checkpoint.
- **Fused RMSNorm / RoPE / residual training kernels:** profile whether fusing remaining elementwise backbone activations in MLX-LM yields further activation-memory savings alongside CCE and SwiGLU on deeper (24–32 layer) models.
