# Metallic

M1 Max / MLX kernels and local runners for **Inkling 2 Mini + DSpark**, shared-document inference, and **large-vocabulary output-head fine-tuning**. See [the latest optimizations, benchmarks and commands](OPTIMIZATIONS.md), including training on real Inkling features and loading the resulting adapter. It doesn't patch MLX, replace a Metal driver, change checkpoint files, install a service, or change the `mlx-dspark` default. The existing Python environment on this Mac is sufficient.

## Try it on this Mac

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
- [`metallic/loss.py`](metallic/loss.py): tiled stable log-sum-exp (one max/sum pair per 256 classes), followed by a row reduction and a custom first-order VJP. No full-size FP32 probability or capped-logit buffer. The backward computes `p - one_hot(target)` and the softcap derivative directly into the logits gradient. FP16, BF16 and FP32 finite logits, int32 class IDs; out-of-range labels are masked. CPU uses native MLX. Not a fused *projection* + loss: the caller still provides the logits.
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
