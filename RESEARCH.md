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

## Next experiments

- **Multi-entry shared-prefix store:** [Prompt Cache](https://arxiv.org/abs/2311.04934) and [SGLang / RadixAttention](https://arxiv.org/abs/2312.07104) generalize single-entry prefix reuse; add byte-bounded multi-prefix eviction only if representative multi-document traffic misses often enough to justify the extra retained KV memory.
- **Pretrained long-context quality evaluation:** evaluate post-prefill and prefill-quantized fused 4-bit vs 2-bit KV (and KIVI if 2-bit quality lags on needle-in-a-haystack / perplexity benchmarks) on a real cached long-context checkpoint.
- **Fused RMSNorm / RoPE / residual training kernels:** profile whether fusing remaining elementwise backbone activations in MLX-LM yields further activation-memory savings alongside CCE and SwiGLU on deeper (24–32 layer) models.
