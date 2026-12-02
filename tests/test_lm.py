from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from metallic.lm import main, make_training_loss
from metallic.lm_prefix import NativePrefixMemo


class TrainingMaskTests(unittest.TestCase):
    def test_supervises_completion_and_excludes_pad_at_sequence_end(self):
        batch = mx.array([[1, 2, 3, 4, 0], [4, 1, 0, 0, 0]], mx.int32)
        logits = mx.random.normal((2, 4, 5))
        loss = make_training_loss("native")

        def model(inputs):
            self.assertEqual(inputs.tolist(), [[1, 2, 3, 4], [4, 1, 0, 0]])
            return logits

        actual, count = loss(model, batch, mx.array([[2, 4], [0, 2]]))
        expected = nn.losses.cross_entropy(
            mx.stack([logits[0, 1], logits[0, 2], logits[1, 0]]), mx.array([3, 4, 1]), reduction="mean",
        )
        self.assertEqual(count.item(), 3)
        self.assertTrue(mx.allclose(actual, expected).item())

    def test_no_supervised_targets_give_zero_value_and_gradient(self):
        loss = make_training_loss("native")
        batch = mx.array([[0, 1, 2]])
        lengths = mx.array([[3, 3]])
        logits = mx.random.normal((1, 2, 3))
        objective = lambda x: loss(lambda _: x, batch, lengths)[0]
        value, grad = mx.value_and_grad(objective)(logits)
        self.assertEqual(value.item(), 0.0)
        self.assertTrue((grad == 0).all().item())


@unittest.skipUnless(find_spec("mlx_lm") is not None, "requires the MLX-LM extra")
class MLXLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mlx_lm.models import llama, qwen2
        from transformers import Qwen2Tokenizer

        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        # Transformers may enforce Qwen2's byte-level BPE tokenizer for its model type.
        vocab = ["<pad>", "<bos>", "<eos>", "<unk>", *"abcdefghijklmnopqrstuvwxyzĠ."]
        tokenizer = Qwen2Tokenizer(
            vocab={token: idx for idx, token in enumerate(vocab)}, merges=[], bos_token="<bos>", eos_token="<eos>",
            pad_token="<pad>", unk_token="<unk>",
            chat_template=("{% for m in messages %}{{ m.role }} {{ m.content }} {% endfor %}"
                           "{% if add_generation_prompt %}assistant {% endif %}"),
        )
        mx.random.seed(73)
        for name, family, quantized in (("llama", llama, False), ("qwen2", qwen2, False), ("qwen2-4bit", qwen2, True)):
            path = cls.root / name
            path.mkdir()
            config = dict(model_type="llama" if family is llama else "qwen2", hidden_size=64,
                          num_hidden_layers=1, intermediate_size=128, num_attention_heads=4,
                          num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=len(vocab),
                          tie_word_embeddings=family is llama)
            model = family.Model(family.ModelArgs(**config))
            if quantized:
                nn.quantize(model, group_size=32, bits=4)
                config["quantization"] = {"group_size": 32, "bits": 4, "mode": "affine"}
            config["eos_token_id"] = tokenizer.eos_token_id
            (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
            tokenizer.save_pretrained(path)
            mx.save_safetensors(str(path / "model.safetensors"), dict(tree_flatten(model.parameters())))
        cls.text = cls.root / "text"
        cls.text.mkdir()
        for split in ("train", "valid"):
            (cls.text / f"{split}.jsonl").write_text('{"text": "hello world answer"}\n', encoding="utf-8")
        cls.completions = cls.root / "completions"
        cls.completions.mkdir()
        (cls.completions / "train.jsonl").write_text(
            '{"prompt": "question hello", "completion": "answer world"}\n', encoding="utf-8",
        )

    def invoke(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err), patch.dict(sys.modules, {"mlx_dspark": None}):
            try:
                main([str(arg) for arg in args])
            except SystemExit as exc:
                self.fail(f"command exited {exc.code}: {err.getvalue()}")
        return out.getvalue(), err.getvalue()

    def test_llama_and_qwen_generation_matches_stock(self):
        from mlx_lm import load, stream_generate

        for name, chat in (("llama", False), ("qwen2", True)):
            with self.subTest(model=name):
                path = self.root / name
                prompt = "hello world"
                model, tokenizer = load(str(path))
                ids = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}], add_generation_prompt=True, return_dict=False,
                ) if chat else prompt
                expected = "".join(r.text for r in stream_generate(model, tokenizer, ids, max_tokens=4))
                self.assertTrue(expected.strip())
                out, err = self.invoke("generate", "--model", path, "--prompt", prompt, "--max-tokens", 4,
                                       "--stats", *(["--chat"] if chat else []))
                self.assertEqual(out, expected + "\n")
                self.assertIn("peak MLX memory:", err)

    def test_native_prefix_matches_stock_logits_for_two_model_families(self):
        from mlx_lm import load
        from mlx_lm.generate import generate_step

        for name in ("llama", "qwen2"):
            with self.subTest(model=name):
                model, _ = load(str(self.root / name))
                prefix = list(range(4, 20))
                memo = NativePrefixMemo(model, tokens=len(prefix), budget_bytes=2**20, step=8)
                for i in range(3):
                    prompt = prefix + [7, 3 + i, 5]
                    stock = list(generate_step(mx.array(prompt), model, max_tokens=4, prefill_step_size=8))
                    tail, opts, reused = memo.plan(prompt)
                    self.assertEqual(reused, len(prefix) if i else 0)
                    result = list(generate_step(mx.array(tail), model, max_tokens=4, **opts))
                    self.assertEqual([tok for tok, _ in result], [tok for tok, _ in stock])
                    for (_, actual), (_, expected) in zip(result, stock):
                        self.assertTrue(mx.array_equal(actual, expected).item())

    def test_multi_prompt_cli_reuses_shared_document(self):
        doc = self.root / "preamble.txt"
        doc.write_text("hello world " * 5, encoding="utf-8")
        common = ("generate", "--model", self.root / "llama", "--stats", "--max-tokens", 4,
                  "--prefill-step-size", 8, "--preamble", doc, "--prompt", "question", "--prompt", "answer")
        stock, _ = self.invoke(*common)
        cached, stats = self.invoke(*common, "--prefix-cache-mib", 1)
        self.assertEqual(cached, stock)
        self.assertIn("prefix: 0 tokens reused", stats)
        self.assertRegex(stats, r"prefix: [1-9][0-9]* tokens reused")

    def test_llama_full_step_updates_backbone_and_reloads(self):
        from mlx_lm import load

        path = self.root / "llama"
        source = path / "model.safetensors"
        original = source.read_bytes()
        common = ("train", "--model", path, "--data", self.text, "--tune", "full", "--steps", 1,
                  "--learning-rate", 0.01, "--max-seq-length", 32)
        output = self.root / "llama-full-native"
        self.invoke(*common, "--output", output, "--loss-backend", "native")
        weights = mx.load(str(output / "adapters.safetensors"))
        if mx.metal.is_available():
            output = self.root / "llama-full-metal"
            self.invoke(*common, "--output", output, "--loss-backend", "metal")
            metal = mx.load(str(output / "adapters.safetensors"))
            self.assertEqual(metal.keys(), weights.keys())
            for name in weights:
                self.assertTrue(mx.allclose(metal[name], weights[name], rtol=2e-4, atol=2e-5).item(), name)
            weights = metal
        base = mx.load(str(source))
        self.assertEqual(weights.keys(), base.keys())
        self.assertFalse(mx.array_equal(weights["model.layers.0.self_attn.q_proj.weight"],
                                        base["model.layers.0.self_attn.q_proj.weight"]).item())
        reloaded, _ = load(str(path), adapter_path=str(output))
        self.assertTrue(mx.array_equal(reloaded.model.embed_tokens.weight, weights["model.embed_tokens.weight"]).item())
        self.assertEqual(source.read_bytes(), original)

    def test_qwen_lora_and_qlora_steps_update_only_adapters(self):
        from mlx_lm import load, stream_generate

        for name in ("qwen2", "qwen2-4bit"):
            with self.subTest(model=name):
                path = self.root / name
                source = path / "model.safetensors"
                original = source.read_bytes()
                output = self.root / f"{name}-adapter"
                backend = "metal" if name.endswith("4bit") and mx.metal.is_available() else "auto"
                self.invoke("train", "--model", path, "--data", self.completions, "--output", output, "--steps", 1,
                            "--max-seq-length", 64, "--learning-rate", 0.01, "--rank", 2, "--mask-prompt",
                            "--loss-backend", backend)
                weights = mx.load(str(output / "adapters.safetensors"))
                self.assertTrue(weights)
                self.assertTrue(all(name.endswith((".lora_a", ".lora_b")) for name in weights))
                self.assertTrue(any(mx.any(w != 0).item() for key, w in weights.items() if key.endswith(".lora_b")))
                model, tokenizer = load(str(path), adapter_path=str(output))
                self.assertEqual(dict(tree_flatten(model.parameters()))["model.layers.0.self_attn.q_proj.linear.weight"].dtype,
                                 mx.uint32 if name.endswith("4bit") else mx.float32)
                self.assertTrue(list(stream_generate(model, tokenizer, "hello world", max_tokens=2)))
                self.assertEqual(source.read_bytes(), original)

    def test_refuses_to_overwrite_existing_output(self):
        output = self.root / "already-there"
        output.mkdir()
        (output / "sentinel").write_text("keep", encoding="utf-8")
        errors = io.StringIO()
        with self.assertRaises(SystemExit), redirect_stderr(errors):
            main(["train", "--model", "unused", "--data", str(self.text), "--output", str(output)])
        self.assertIn("refusing to overwrite", errors.getvalue())
        self.assertEqual((output / "sentinel").read_text(encoding="utf-8"), "keep")

    @unittest.skipUnless(mx.metal.is_available(), "Metal GPU required")
    def test_cce_training_matches_native_for_dense_and_qlora_and_fused_swiglu(self):
        path = self.root / "llama"
        common = ("train", "--model", path, "--data", self.text, "--tune", "full", "--steps", 1,
                  "--learning-rate", 0.01, "--max-seq-length", 32)
        out_nat = self.root / "llama-cce-nat"
        out_cce = self.root / "llama-cce-fused"
        out_sw = self.root / "llama-cce-swiglu"
        self.invoke(*common, "--output", out_nat, "--loss-backend", "native")
        self.invoke(*common, "--output", out_cce, "--loss-backend", "cce")
        self.invoke(*common, "--output", out_sw, "--loss-backend", "cce", "--fused-swiglu")
        w_nat = mx.load(str(out_nat / "adapters.safetensors"))
        w_cce = mx.load(str(out_cce / "adapters.safetensors"))
        w_sw = mx.load(str(out_sw / "adapters.safetensors"))
        self.assertEqual(w_nat.keys(), w_cce.keys())
        self.assertEqual(w_nat.keys(), w_sw.keys())
        for name in w_nat:
            self.assertTrue(mx.allclose(w_cce[name], w_nat[name], rtol=2e-4, atol=2e-5).item(), name)
            self.assertTrue(mx.allclose(w_sw[name], w_nat[name], rtol=2e-4, atol=2e-5).item(), name)

        # 4-bit QLoRA checkpoint head now works with fused quantized CCE and matches native!
        q4_common = ("train", "--model", self.root / "qwen2-4bit", "--data", self.completions,
                     "--tune", "lora", "--steps", 1, "--learning-rate", 0.01, "--max-seq-length", 32)
        q4_nat = self.root / "qwen-4bit-nat"
        q4_cce = self.root / "qwen-4bit-cce"
        self.invoke(*q4_common, "--output", q4_nat, "--loss-backend", "native")
        self.invoke(*q4_common, "--output", q4_cce, "--loss-backend", "cce")
        qw_nat = mx.load(str(q4_nat / "adapters.safetensors"))
        qw_cce = mx.load(str(q4_cce / "adapters.safetensors"))
        self.assertEqual(qw_nat.keys(), qw_cce.keys())
        for name in qw_nat:
            self.assertTrue(mx.allclose(qw_cce[name], qw_nat[name], rtol=5e-4, atol=5e-5).item(), name)

    def test_generate_supports_quantized_kv_and_fused_attn_options(self):
        from mlx_lm.models import llama

        kv_dir = self.root / "llama-kv"
        kv_dir.mkdir()
        src_cfg = json.loads((self.root / "llama" / "config.json").read_text(encoding="utf-8"))
        # head_dim = 64 so Metallic fused quantized SDPA executes on Metal GPU!
        cfg = {**src_cfg, "hidden_size": 128, "intermediate_size": 256,
               "num_attention_heads": 2, "num_key_value_heads": 2}
        model = llama.Model(llama.ModelArgs(**{k: v for k, v in cfg.items() if k != "eos_token_id"}))
        model.set_dtype(mx.bfloat16)
        (kv_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        for fname in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
            src = self.root / "llama" / fname
            if src.exists():
                (kv_dir / fname).write_bytes(src.read_bytes())
        mx.save_safetensors(str(kv_dir / "model.safetensors"), dict(tree_flatten(model.parameters())))

        out_stock, err_stock = self.invoke(
            "generate", "--model", kv_dir, "--prompt", "hello world",
            "--max-tokens", 4, "--kv-bits", 4, "--kv-group-size", 64, "--stats",
        )
        out_fused, err_fused = self.invoke(
            "generate", "--model", kv_dir, "--prompt", "hello world",
            "--max-tokens", 4, "--kv-bits", 4, "--kv-group-size", 64, "--fused-kv-attn", "--stats",
        )
        self.assertTrue(out_stock.strip())
        self.assertEqual(out_stock, out_fused)
        self.assertIn("peak MLX memory:", err_stock)
        self.assertIn("peak MLX memory:", err_fused)

        # --fused-kv-attn without --kv-bits fails cleanly
        errors = io.StringIO()
        with self.assertRaises(SystemExit), redirect_stderr(errors):
            main(["generate", "--model", str(kv_dir), "--prompt", "hello", "--fused-kv-attn"])
        self.assertIn("--fused-kv-attn requires --kv-bits", errors.getvalue())
