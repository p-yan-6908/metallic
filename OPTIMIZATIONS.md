# Metallic on M1 Max: resident decoding, shared documents and real head training

All timings are local, offline, one stream, on the 32-core GPU/64 GiB M1 Max with the released Inkling 2 Mini snapshot `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`. No checkpoint or site-packages changes. Inference here uses **bundled DSpark**, not DFlash 2. Exact output on a small test set isn't a guarantee on other inputs. The comparisons below intentionally distinguish *decoding*, *request latency*, *feature extraction*, and *optimizer steps*.

## Which inference option should I use?

- **Unrelated prompts:** run one `metallic.generate` process with repeated `--prompt` flags or `--interactive`; otherwise every process reloads the pair. The default resident drafter keeps its frozen Markov projection bound between requests. It does **not** retain prior prompt or completion state. For 16-token requests, v1 vs resident **619 → 577 ms** (9 paired runs, identical IDs). This is a one-off saving per request, not a faster first load. [Samples](results/v2-short-requests.json). The parity-gated `--profile results/inkling-heldout.json --match stock-dspark` from the README still works. `--no-reuse-fold` restores the v1 control.
- **Same long document, different questions:** try `--preamble FILE --cache-native-chunks`. Metallic keeps a single checkpoint of full **native prefill chunks** (512 tokens here) from the document. It inserts no new computational boundary and does nothing when the common prefix is shorter than one chunk. On [three questions about a 582–587-token prompt](results/v3-native-chunks.json), 16 generated tokens each, native chunk hits brought warmed request latency from **2,125 → 728 ms (2.92×)**. The first fill was **2,123 ms**; one 512-token checkpoint retained **107.9 MiB**. All **9/9** warm outputs matched both the ordinary unsplit run and matched-split control. An edit inside the shared prefix correctly forced a miss. This is the preferable starting point if you care about matching ordinary decoding.
- **Shorter documents / maximum reuse:** `--cache-preamble` takes the estimated full common prefix of the *rendered token IDs*. On three distinct questions with 16 output tokens, a 298-token hit cut **1,191 → 374 ms** end-to-end (3.19×); a **first fill cost 1,315 ms**, and retained **64.3 MiB** of tensors. Setup + prefill **901 → 116 ms**. Hit outputs matched a cold run split at the same boundary **9/9**, but ordinary unsplit output only **6/9**: changing the shape of the prefill can change a near-tie. [Full vs split vs fill vs hit](results/v3-preamble.json). A less aggressive manual 192-token boundary gave **1,189 → 756 ms** and matched both controls **9/9** here. [Raw samples](results/v3-prefix.json).
- **New target-vocabulary Metal kernel (`--wide-head`):** BF16 weight reads and FP32 matrix-unit accumulation; no full FP32 head shadow. Same-cap end-to-end decode with vs without it, *both with* resident reuse: **43.93 → 44.05 tok/s at cap 4** (too small to recommend as a default); **35.42 → 36.53 at cap 6** (+3.1%, a different prompt set). Do **not** increase the cap solely for the kernel. Same token sequences in **18/18 paired runs**, but target logits are not bit-identical (max absolute difference ~3.1e−5 on the fixed-position verifier test; taps and argmax matched). [Cap 4](results/v3-decode-cap4.json), [cap 6](results/v3-decode-cap6.json), [verifier](results/v3-target-head.json).
- **Adaptive draft width (`--adaptive-costs`):** optional, not a parity setting. A request-local controller uses measured verify costs plus observed prefix acceptance, leaving unobserved suffixes out of the failure counts. V1 fixed cap 4 → resident adaptive: **43.0 → 46.0 tok/s** on the held-out set; **40.8 → 45.8** on the shorter mix. Fixed-width resident alone gave **43.9** and **42.3**, respectively. Adaptive matched v1 **12/18**; one of three prompts in each set changed. [Holdout](results/v2-adaptive-holdout.json), [mix](results/v2-adaptive-mix.json). Its cost curve is for the unadapted target at short context, not a portable model setting.

```sh
cd ~/metallic
P="$HOME/.venvs/dspark/bin/python"
"$P" -m metallic.generate --kernel --cap 4 --tokens 16 \
  --preamble tests/harbor-handbook.txt --cache-native-chunks --prefix-cache-mib 256 \
  --prompt 'How much rain was measured?' --prompt 'Where is the instrument cabinet?'
# New independent questions on the same loaded document, one per input line:
# ... --interactive instead of the two --prompt flags
"$P" -m metallic.generate --kernel --cap 4 --adaptive-costs results/v2-verify-costs.json \
  --prompt 'Write a function that merges two sorted lists.'
```

`--prefix-tokens N` explicitly sets the shared boundary. With `--prefix-cache-mib 0` it splits there without storing anything (matched control). On any mismatch of the first N token IDs, cache reuse is refused, including byte-pair tokenization differences at the join. At least one suffix token is evaluated. The cache uses the *existing mlx-dspark target + drafter checkpoint/restore mechanism* and includes the target's convolution states, not just attention keys and values. Budget applies to **retained tensor payload**, not the entire process, temporary clone, or MLX allocator. One private process and model only; not a multi-tenant store, not persisted to disk. Close the session to release it. `--profile` was tested with unsplit unadapted prefill; use explicit `--cap`/`--kernel` for altered paths.

## Real Inkling output-head training and reload

`metallic.fit_head` takes a JSON list of `{"prompt": "…", "completion": "…"}` records. It runs the full frozen causal backbone and final norm on each teacher-forced example once, then fits **only** FP32 low-rank A/B on the released 200,058 × 2,304 BF16 head. Only continuation labels are supervised; no EOS is added. **No prompt token is dropped from transformer context.** The release's FP32 head logits, unpadded vocab and softcap (30) are preserved. The GPU kernel changes FP32 summation order; this is tolerance-checked, not a bit-exact trainer.

[Actual benchmark](results/v3-wide-head.json): three document QA examples of 318 / 312 / 309 input rows, with 7 / 7 / 5 supervised tokens. Rank 8, interleaved warmed medians, full head projection + loss + backward + both SGD updates. **No base logits cached.**

| Real head optimizer step | ms/step |
|---|---:|
| Dense native FP32 head, mask ignored labels after projection | 54.18 |
| Same native head, select supervised rows before projection | 9.50 |
| Same selected rows, `mlx-dspark`'s BF16-streamed FP32 head | 4.94 |
| **Same selected rows, Metallic matrix-unit head (`mma1`)** | **3.58** |

This is **15.1× vs the dense masked head**, but **1.38× vs the strongest compacted control**. The dense/compact FP32 controls are given a pre-promoted weight **outside timing**; the streamed paths need no ~1.72 GiB FP32 weight shadow. Widths 5–7 on the released M1 Max head select `mma1` in `--mode auto`; other supported narrow widths use the installed streamed head; >16 rows use compact native FP32. Wider split-K variants were within 1% of `mma1`. The older scalar kernel took **23.1 ms**, so it isn't the default. After six paired updates, max absolute differences vs dense for `mma1`: **5.8e−6 loss**, **<2e−9 for A/B**. The frozen backbone still cost **~0.91 s per example** in this run. The 15.1× is **not full-model training speed**, and these three QA examples establish neither convergence nor answer quality.

```sh
cd ~/metallic
P="$HOME/.venvs/dspark/bin/python"
# Choose a NEW output path; training refuses to overwrite an existing file.
"$P" -m metallic.fit_head --preamble tests/harbor-notes.txt --data tests/harbor-qa.json \
  --steps 6 --save harbor-adapter.npz
"$P" -m metallic.generate --adapter harbor-adapter.npz --kernel --cap 4 \
  --preamble tests/harbor-notes.txt --prompt 'Where is the instrument cabinet?'
```

The new artifact stores only `a`, `b`, a format version and checkpoint identifier. `--adapter` checks those, the shapes, dtype and finite parameters. Generation adds `(hidden @ a) @ b` to the **raw target** logits *before* softcapping. The proposal head stays unadapted and its guesses are still verified by the adapted target. Use `--cap 0` for a non-speculative check. The base checkpoint is never merged or overwritten. Old `metallic.train` NPZs use a different training/readout contract, not this format.

## Generic head-only and negative results

- `metallic.train --compact-supervised`: for NPZ features (`weight`, `hidden`, `targets`), compact non-ignored rows before the vocab projection. Buckets limit graph variants. Works with fresh hidden states and weights, doesn't need repeated data; the selection plan is bound to the labels, not a cache of model outputs. At 200,058 classes, synthetic BF16 H=256/rank 8 with 128 input rows: **5.13 → 2.57 ms at 25% supervised**, **5.30 → 3.16 ms at 50%**, **5.65 → 5.67 ms at 100%** (includes constructing the index plan each step). [25%](results/v3-supervised-25.json), [50%](results/v3-supervised-50.json), [all](results/v3-supervised-100.json).
- `metallic.train --base-cache-mib 256 --fuse-adapter`: separate option for **repeated fixed** minibatches and an unchanged frozen base. 200k synthetic complete step **5.66 → 3.70 ms** with 195.4 MiB retained and 14.9 ms of setup, or **5.67 → 5.52 ms** with the fused multiply/add alone and no cache. The cache cannot be used with changing hidden states/weights. [Repeated](results/v2-fused-cached.json), [uncached](results/v2-fused-fresh.json).
- Shortlisting the draft vocabulary reduced acceptance; bundling target Q/K/V/gate, packing weights, compiling the routed expert subgraph and label-shifted softcapped CE didn't give compelling general improvements. None is promoted to the default. [Shortlist](results/v2-decode-holdout.json), [bundling](results/v2-verify-bundle.json), [packing](results/v2-packed.json), [expert compilation](results/v2-verify.json), [loss](results/v2-bounded-loss.json).

## Reproduce

```sh
cd ~/metallic; P="$HOME/.venvs/dspark/bin/python"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
"$P" -m unittest discover -s tests -v
"$P" -m metallic.bench_prefix --native-chunks --preamble tests/harbor-handbook.txt --mib 256 --json /tmp/metallic-native.json
"$P" -m metallic.bench_prefix --auto --json /tmp/metallic-auto.json
"$P" -m metallic.bench_resident --wide-head --cap 4 --prompts tests/holdout-prompts.json --tokens 96 --trials 3 --json /tmp/metallic-requests.json
"$P" -m metallic.fit_head --benchmark --sweep --preamble tests/harbor-notes.txt --data tests/harbor-qa.json --repeats 9 --json /tmp/metallic-head.json
"$P" -m metallic.train --benchmark --compact-supervised --synthetic-supervised .25 --vocab 200058
"$P" tests/smoke_roundtrip.py  # temporary adapter, actual offline checkpoint
```
