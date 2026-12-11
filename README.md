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

### Majorana 1 (1.716-bit packed trellis, text only)

Metallic loads [SyzygyResearch/Majorana-1](https://huggingface.co/SyzygyResearch/Majorana-1) (`inkling_packed_v1`, 5.59 GB text weights) directly on MLX/Metal without PyTorch, `decode.py materialize`, or writing a ~28 GB checkpoint to disk. If the published `dspark-Inkling-2-Mini-Q8_0.gguf` draft is cached, speculative decoding defaults to `cap=4`; otherwise it runs plain greedy (`cap=0`). `metallic-chat` discovers complete cached snapshots automatically.

```sh
hf download SyzygyResearch/Majorana-1 --revision 286650951c520d657809d1893a1bcf5b47047413 --exclude 'assets/*'

P="$HOME/.venvs/dspark/bin/python"
"$P" -m metallic.generate --model SyzygyResearch/Majorana-1 --prompt 'What is 9 times 7? Reply with just the number.' --tokens 64
"$P" -m metallic.majorana --mode slim --cap 0 --prompt 'What is 9 times 7? Reply with just the number.' --tokens 64
"$P" -m metallic.majorana --mode adaptive --budget-gib 12 --prompt 'What is 9 times 7? Reply with just the number.' --tokens 64
"$P" -m metallic.bench_majorana --tokens 96 --cap 4 --warmup 1 --repeats 3 --include-adaptive-cap --json results/majorana1-m1max-v2.json
```

The kernels ([`metallic/majorana_kernels.py`](metallic/majorana_kernels.py), [`metallic/majorana.py`](metallic/majorana.py)) compute directly in Majorana-1's Hadamard-rotated domain:
- Shared expert `su_bits` across all 128 `gate`/`up` experts rotates each token once; mixed banks launch `gate` and `up` in one Metal grid (`routed_expert_mixed_gate_up`); shared `sv_bits` across trellis `down` experts sums all 8 routes before one inverse `H_768` (rare NVFP4 `down` experts, 8/9,216 matrices, stay unrotated).
- `expert_run_len<SMALL_T>` deduplicates boundary-crossing sorted runs without splitting at `r % 8` during decode / speculative verification (`n_tokens <= 8`) and uses an `O(1)` 8-aligned partition during large-batch prefill (`n_tokens > 8`).
- Attention fuses `q`, `gate`, `k`, `v`, and `r` into 3 Metal launches per visit (5-way `fwht_in`, concatenated 8,576-row matmul, 5-way `fwht_out`), cutting 720 attention projection launches/token down to 144.
- Embedding (`115.9 MB`) decodes requested token rows on demand on GPU (`DCT-9` + `FWHT-256`). Output head (`unembed`, `145.5 MB` packed) exploits `hgs_group == rot_blk == 256` to emit FP32 logits without stock `mlx-vlm`'s 1.85 GB FP32 copy.
- Modes (`--majorana-mode` / `--mode`):
  - `compact` (`5.74 GiB` active): untouched native trellis (`0.0` extra rounding).
  - `slim` (`6.34 GiB` active): bit-exact `E2M5` attention/head plus a **1 MiB** total antipodal `E2M5` V4 codebook (`lut[s ^ 1] ≈ -lut[s]`, 4× smaller than the 4 MiB FP16 tables; per-table `rel_L2` `0.0082–0.0085`).
  - `adaptive` (`--majorana-budget-gib` / `--budget-gib`, default `12.0`): `slim` plus a budgeted `E2M5` fast-slot expert pool (`AdaptiveExpertCache`, decaying LFU with hysteresis, 3× core-layer weight, and `2.5×` V4 decode-cost priority; pass `--majorana-budget-gib` in `metallic-chat` / `metallic.generate`).
  - `core` (`11.99 GiB`), `fast-v4` (`20.32 GiB`), `fast` (`24.51 GiB`): expand attention/head and (in `fast`) V1 experts to bit-exact `E2M5`, and expand core (`L06..L17`) or all V4 experts to rotated **`E2M5`** (per-table `rel_L2` `0.0070–0.0071`, lower error than the earlier `INT8` `0.0079–0.0091` and ~3.8× lower than `decode.py`'s `MXFP8` `0.0265–0.0266`). `auto` picks by Metal working set size (`fast` on 64 GiB M1 Max).

Subprocess-isolated M1 Max (64 GiB) benchmark, 4 prompts (`paris`, `9x7`, `salt`, `code`), up to 96 tokens, 1 warmup + 3 interleaved trials, temperature 0 (`reference` is an exact in-memory MLX port of `decode.py`'s spatial `MXFP8` + `BF16` checkpoint):

| Mode / Arm | Load | Active GiB | 871-tok prefill | Mean decode tok/s (`paris / 9x7 / salt / code`) | Logit `rel_L2` vs exact trellis |
|---|---:|---:|---:|---:|---:|
| `reference` unfused / fused greedy (`cap=0`) | 33.5 s | 26.99 | 318.9 tok/s | 19.7 / 29.7 (`29.7 / 29.6 / 29.7 / 29.6`) | 0.00868 |
| `reference` stock / Metallic DSpark (`cap=4`) | 33.5 s | 26.99 | 318.9 tok/s | 20.8 / 36.2 (`37.9 / 48.8 / 28.5 / 29.7`) | 0.00868 |
| `compact` greedy / DSpark (`cap=4`) | 6.1 s | **5.74** | 133.2 tok/s | 19.4 / 23.5 (`23.7 / 32.9 / 17.8 / 19.6`) | **0.00000** |
| `slim` greedy / DSpark (`cap=4`) | 10.5 s | 6.34 | 124.5 tok/s | 20.9 / 25.6 (`25.5 / 35.1 / 20.5 / 21.2`) | 0.00420 |
| `adaptive@8` greedy / DSpark (`cap=4`, 35.3% hit) | 10.3 s | 7.99 | 165.1 tok/s | 23.1 / 28.7 (`29.4 / 39.3 / 21.6 / 24.3`) | 0.00870 |
| `core` greedy / DSpark (`cap=4`) | 6.8 s | 11.99 | 180.7 tok/s | 25.5 / 30.0\* (`31.8 / 38.0 / 26.1 / 24.1`) | 0.00790 |
| `adaptive@12` greedy / DSpark (`cap=4`, 66.6% hit) | 6.4 s | 11.99 | 171.9 tok/s | 23.1\* / 29.3\* (`30.4 / 40.5 / 23.1 / 23.1`) | 0.00336 |
| `adaptive@14` greedy / DSpark (`cap=4`, 75.0% hit) | 6.7 s | 13.99 | 193.7 tok/s | 24.2\* / 31.7\* (`31.5 / 45.2 / 24.4 / 25.6`) | 0.00573 |
| `fast-v4` greedy / DSpark (`cap=4`) | 8.3 s | 20.32 | 232.2 tok/s | 29.6 / 40.3 (`41.8 / 54.2 / 32.2 / 32.9`) | 0.01229 |
| **`fast` greedy (`cap=0`)** | **6.5 s** | 24.51 | **333.1 tok/s** | **33.6** (`33.5 / 33.4 / 33.8 / 33.9`) | **0.00374** |
| **`fast` DSpark (`cap=4`)** | **6.5 s** | 24.51 | **333.1 tok/s** | **49.0** (`49.9 / 66.6 / 39.8 / 39.7`) | **0.00374** |

\*In the 23-minute full sweep (`results/majorana1-m1max-v2.json`), `adaptive@12`, `adaptive@14`, and `core` hit a ~15% mid-run thermal dip with unchanged cache hit rates. In a dedicated cool head-to-head run ([`results/majorana1-adaptive-vs-core-m1max.json`](results/majorana1-adaptive-vs-core-m1max.json)), **`adaptive@12` beat `core` at identical `11.99 GiB` active RAM** (`194.7` vs `193.4 tok/s` prefill, **`26.0 / 33.1`** vs `25.6 / 32.3 tok/s` greedy/DSpark, `64.1%` hit), and **`adaptive@14`** reached `209.6 tok/s` prefill and **`27.0 / 35.1 tok/s`** (`72.4%` hit — within 3% of `reference` `36.2 tok/s` at half the RAM).

Optional dynamic draft width (`--adaptive-cap` / `--majorana-adaptive-cap`, via `PrefixCap`) improved `compact` (`24.3` vs `23.5 tok/s`, all-match) and `core` (`30.8` vs `30.0`), and peaked at **`70.3 tok/s`** on `9x7` (`fast`), but trailed fixed `cap=4` on average across `slim`, `adaptive`, `fast-v4`, and `fast`, so fixed `cap=4` stays the default. All static modes were deterministic across repeats on `greedy` and `dspark`, with `KL = 0.0`, `cosine >= 0.999969`, and exact `top-1` probe agreement vs exact trellis (`adaptive` can vary across repeats as hot experts shift between antipodal LUT and E2M5 fast slots). Speculative verification can still differ from serial greedy at near-tied tokens; use `--cap 0` when strict serial order is required. [v2 raw report](results/majorana1-m1max-v2.json) · [v1 baseline](results/majorana1-m1max.json) · [Phase 1 profile](results/majorana1-phase1-profile.json) · [implementation & negative results](RESEARCH.md#majorana-1-v2-inference-and-talc--hyperlora).

#### Differentiable packed training & Talc / HyperLoRA on Majorana 1

Metallic supports training frozen-backbone adapters directly through Majorana-1's packed Metal kernels — including **`compact` mode at `5.30 GiB` active / `6.44 GiB` peak** (`seq=63`, 48 visits with gradient checkpointing) — without permanently dequantizing the 26B weights:
- [`metallic/majorana_train.py`](metallic/majorana_train.py): custom MLX VJPs (`fwht_block_diff`, `rot_dense_{e2m5,v1_4}_diff`, scalar `routed_expert_dx` plus coalesced `16×128` `simdgroup_half8x8` MMA `routed_expert_dx_e2m5` up to **17.2× faster** at `T=512`, `fused_moe_mid_diff`, `fused_moe_combine_diff`), 2-pass streaming exact full-200,058-vocab `majorana_distill_loss` (`KL` / `JSD` / `CE` / hidden cosine, `self_kl = 2.38e-7`), 2-pass `majorana_head_loss`, `eval_exact_metrics`, frozen-prelude `stop_gradient`, `module_checkpoint`, and runtime pure-MLX differentiable fallbacks for `mlx-vlm`'s inference-only Inkling 2 custom kernels (**~139–150 tok/s** `k=2` uncheckpointed training on M1 Max, **~4.8–5.0×** faster than the initial `30 tok/s`).
- [`metallic/talc.py`](metallic/talc.py): identity-initialized (`step0_max_abs_diff = 0.0`) static LoRA, loop-specific LoRA, stabilized `SB-HyperLoRA` (`hyper_coeff` with `v_init_mode="fan_out"`, thin-QR `ortho_init`, `hyper_norm`, `per_lp_bias`, `per_lp_head`, `hyper_film`, `pass_feedback`, `budget_cond`, and `layer_scope="core_coda"`), cross-layer shared-basis HyperLoRA, `hyper_expert`, dynamic loop routers, recurrent cross-loop memory, dynamic message refinement, `ExitController`, and variable-pass DSpark remapping (`default_dspark_tap_ids`, `DsparkTapAdapter`, `dspark_tap_context`). At inference, `talc_inference_context` pre-rotates attention adapter bases into the spatial domain once (`H^T = H`, zero extra FWHTs), pre-folds static hypernet conditioning into a flat `visit_plan`, fuses `q/gate/k/v` up-projection + residual add (`_talc_qkvg_up_add_kernel`) and single-launch hypernetwork evaluation (`_talc_hyper_v2_kernel`) for `1 <= T <= 8`, and preserves `SCHEDULE_EVERY` async pipelining.
- [`metallic/bench_talc.py`](metallic/bench_talc.py): reproducible parameter-matched ablation runner (`vjp-bench`, `loop-eval`, `distill-k2`, `adapt-k3`, `exit-gate`).

```sh
# Run parameter-matched Talc / HyperLoRA ablations and save the best k=2 adapter:
"$P" -m metallic.bench_talc --mode fast --save-best-k2 ./my-talc-k2 --json results/majorana1-talc-ablations-m1max.json

# Run inference with a saved Talc adapter at k=2 core passes (add --cap 4 for zero-shot 36-visit DSpark speculation;
# non-default --passes defaults to --cap 0 unless --cap > 0, --draft, or a saved dspark_tap_adapter.json is present):
"$P" -m metallic.majorana --mode adaptive --budget-gib 12 --talc-adapter ./my-talc-k2 --passes 2 --cap 4 \
  --prompt 'A train travels 180 km at 60 km/h and returns at 90 km/h. What is its average speed?' --tokens 160
```

On the scaled zero-leakage multi-domain + on-policy `<|content_thinking|>` distillation study (exact 200K-vocab `KL + 2.0 * hidden_cos`; [34-arm ablations](results/majorana1-sb-hyperlora-ablations-m1max.json), [10-model benchmark JSON](results/majorana1-sb-hyperlora-scale-m1max.json), [variable-pass DSpark JSON](results/majorana1-k2-dspark-m1max.json)), stabilized `SB-HyperLoRA` occupied all top 18 of 34 controlled 60-step arms (`WT2 KL 0.0732` vs `0.0829` `loop_lora`, `0.0968` `static_lora`, `0.1169` old `hyper_v1`, achieving >5× sample efficiency over `hyper_v1`), and a `1.16M`-param (`2.21 MiB` f16) single cross-layer shared basis beat `2M` static LoRA and `hyper_v1` on all LM KL splits (`91.7%` GSM8K `n=60`, `61.5%` ARC-C `n=200`). After full `400`-step (`204.8K`-token) distillation at `k=2`, `loop_qkvgo_cc_6m` (`6.15M`) and `sb_qkvgo_cc_6m` (`6.01M`) recovered unadapted `k=2` from `11.7%` GSM8K / `6.0%` HumanEval (`38%/26%` repetition) to **`88.7%` / `88.0%`** on extended GSM8K (`n=150`, vs `92.0%` `base_k3`, `87.3%` `static_lora_2m`; `0%` rep) and **`19.5%` / `18.3%`** on full HumanEval (`n=164`, `max_tokens=320` incl. thinking, vs `27.4%` `base_k3`, `16.5%` `static_lora_2m`), matching `base_k3` DSpark acceptance (`3.17–3.25`) zero-shot at **`61.8–63.9 tok/s`** median (`+19.3%` to `+23.4%` vs `51.8–52.0 tok/s` `base_k3 cap=4`). Across RAM modes (5 prompts × 128 tok, `sb_qkvgo_cc_6m` `k=2`, fused Metal decode cutting adapter overhead `2.90 → 1.47 ms/tok`), throughput reached **`24.0 / 28.4 tok/s`** (`compact`, `5.77 GiB`), **`26.2 / 30.8`** (`slim`, `6.37 GiB`), **`32.6 / 39.2`** (`adaptive@12`, `12.02 GiB`), **`34.0 / 42.6`** (`adaptive@14`, `14.02 GiB`), and **`42.8 / 59.6`** (`fast`, `24.53 GiB`, vs `34.0 / 47.5` `base_k3`). Extreme `k=1` (24 visits, half total depth, `5.94M`) recovered GSM8K(60) from `1.7% → 65.0%` and HumanEval(50) from `0.0% → 28.0%` (`0%` rep), decoding at **`66.1 tok/s`** greedy and **`80.7 tok/s`** with a `13.5 KiB` (`6,924`-param) `DsparkTapAdapter(rank=0)` (peaking at `86.4 tok/s` on CLI smoke). See [full tables, diagnoses & caveats](RESEARCH.md#sb-hyperlora-scaling-fused-metal-engine-and-variable-pass-dspark) (and the earlier 22-step baseline in [raw JSON](results/majorana1-talc-ablations-m1max.json)).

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
