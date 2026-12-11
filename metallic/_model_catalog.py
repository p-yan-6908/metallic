"""Offline metadata inventory for the terminal model picker."""
from dataclasses import dataclass
import json
import os
from pathlib import Path

from ._qwen4_dflash_config import DFLASH_REPO, matches_target_config, validate_draft_config


_INKLING_GGUF = "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
_INKLING_DRAFT = "dspark-Inkling-2-Mini-Q8_0.gguf"
_DISPLAY_CONTROLS = dict.fromkeys((*range(32), *range(127, 160)), " ")


def display_line(value):
    return str(value).translate(_DISPLAY_CONTROLS)


@dataclass(frozen=True)
class ModelChoice:
    name: str
    path: Path
    backend: str
    quant: str
    weight_bytes: int
    requires_code: bool = False
    dflash_compatible: bool = False
    dflash_draft: Path | None = None

    @property
    def details(self):
        return f"{self.quant}  ·  {self.weight_bytes / 1e9:.2f} GB  ·  {self.backend}"


def _json(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _hub_cache():
    env_cache = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if env_cache:
        return Path(env_cache).expanduser()
    xdg = Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser()
    return Path(os.environ.get("HF_HOME") or xdg / "huggingface").expanduser() / "hub"


def _quant_label(config):
    text = config.get("text_config")
    text = text if isinstance(text, dict) else {}
    q = (config.get("quantization") or config.get("quantization_config")
         or text.get("quantization_config") or {})
    if isinstance(q, dict):
        entries = [q, *(v for v in q.values() if isinstance(v, dict))]
        bits = sorted({v["bits"] for v in entries if type(v.get("bits")) is int})
        if bits:
            label = "/".join(map(str, bits)) + "-bit"
            mode = q.get("mode")
            return label + (f" {mode}" if isinstance(mode, str) else "") + (" mixed" if len(bits) > 1 else "")
        if q.get("quant_algo") or q.get("quant_method"):
            return str(q.get("quant_algo") or q["quant_method"]).upper()
    dtype = text.get("dtype") or config.get("dtype") or config.get("torch_dtype")
    return {"bfloat16": "BF16", "float16": "FP16", "float32": "FP32"}.get(str(dtype), "Quantization unknown")


def _checkpoint_weights(path):
    index = path / "model.safetensors.index.json"
    mapping = {}
    if index.is_file():
        mapping = _json(index).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            return (), {}
        filenames = list(mapping.values())
        if any(not isinstance(f, str) or Path(f).name != f or not f.endswith(".safetensors") for f in filenames):
            return (), {}
        files = tuple(path / f for f in set(filenames))
    else:
        # A sharded snapshot without its index may still be transferring.
        files = tuple(p for p in path.glob("model*.safetensors") if "-of-" not in p.name)
    if all(f.is_file() and f.stat().st_size > 0 for f in files):
        return files, mapping
    return (), {}


def _complete_dflash(path):
    try:
        weights = path / "model.safetensors"
        if not weights.is_file() or not weights.stat().st_size:
            return False
        validate_draft_config(_json(path / "config.json"))
    except (OSError, ValueError):
        return False
    return True


def _choices(name, path, *, has_inkling_tokenizer, has_gguf_draft=False, dflash_draft=None):
    from .majorana import is_majorana_dir, majorana_weight_bytes

    if is_majorana_dir(path):
        label = "1.716-bit trellis + Q8_0 draft" if has_gguf_draft else "1.716-bit trellis"
        yield ModelChoice(name, path, "inkling", label, majorana_weight_bytes(path))
        return
    config = _json(path / "config.json")
    if config.get("architectures") == ["DFlash2DraftModel"]:
        return  # Draft weights cannot be used as a standalone chat model.
    model_type = config.get("model_type")
    tokenizer = path / "tokenizer_config.json"
    if isinstance(model_type, str) and (tokenizer.is_file() or (path / "tokenizer.json").is_file()):
        files, weights = _checkpoint_weights(path)
        if model_type == "inkling2_loop":
            backend = "inkling"
            draft = path / "mtp.safetensors"
            files = tuple(dict.fromkeys((*files, draft))) if (
                files and draft.is_file() and (path / "hf_quant_config.json").is_file()
            ) else ()
        elif model_type == "qwen4_moe" and any(
            key.startswith("model.layers.") and key.endswith(".ple.ple_embedding.ngram_embedding.0.weight")
            for key in weights
        ):
            # MLX-LM writes per-head tables; MLX-VLM expects equal row shards
            # and a different vision projection. Both advertise qwen4_moe.
            backend = "mlx-lm"
        elif model_type.startswith("qwen4") or config.get("vision_config"):
            backend = "mlx-vlm"
        else:
            backend = "mlx-lm"
        if files:
            processor = _json(path / "processor_config.json")
            requires_code = backend == "mlx-vlm" and bool(
                _json(tokenizer).get("auto_map") or processor.get("auto_map")
                or config.get("auto_map") or config.get("model_file") or (path / "tokenization_qwen4.py").is_file()
            )
            compatible = backend == "mlx-lm" and matches_target_config(config)
            yield ModelChoice(name, path, backend, _quant_label(config), sum(f.stat().st_size for f in files),
                              requires_code, dflash_compatible=compatible,
                              dflash_draft=dflash_draft if compatible else None)
    target, draft = path / _INKLING_GGUF, path / _INKLING_DRAFT
    if has_inkling_tokenizer and target.is_file() and draft.is_file():
        yield ModelChoice(name, target, "inkling", "IQ3_S GGUF + Q8_0 draft", target.stat().st_size + draft.stat().st_size)


def discover_models(cache_dir=None, model_dirs=()):
    """Return complete cached snapshots and immediate subdirs of explicit local roots."""
    hub = Path(cache_dir).expanduser() if cache_dir is not None else _hub_cache()
    repos = sorted(hub.glob("models--*"))
    snapshots = []
    for repo in repos:
        try:
            main = (repo / "refs" / "main").read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            main = ""
        paths = (p for p in (repo / "snapshots").glob("*") if p.is_dir() and not p.name.startswith("."))
        paths = sorted(paths, key=lambda p: (p.name == main, p.stat().st_mtime, p.name), reverse=True)
        snapshots.append((repo.name.removeprefix("models--").replace("--", "/"), paths))
    from .spec import TARGET

    has_inkling_tokenizer = any(
        (p / "config.json").is_file() and (p / "tokenizer_config.json").is_file()
        for name, paths in snapshots if name == TARGET for p in paths
    )
    has_gguf_draft = any(
        (p / _INKLING_DRAFT).is_file()
        for _, paths in snapshots for p in paths
    )
    draft = next((p for name, paths in snapshots if name == DFLASH_REPO for p in paths if _complete_dflash(p)), None)
    out = {}
    for name, paths in snapshots:
        if name == DFLASH_REPO:
            continue
        for path in paths:
            choices = list(_choices(name, path, has_inkling_tokenizer=has_inkling_tokenizer,
                                    has_gguf_draft=has_gguf_draft, dflash_draft=draft))
            if choices:
                out.update((item.path.resolve(), item) for item in choices)
                break
    for root in model_dirs:
        path = Path(root).expanduser().absolute()
        for directory in (path, *sorted(p for p in path.glob("*") if p.is_dir())):
            for item in _choices(directory.name, directory, has_inkling_tokenizer=has_inkling_tokenizer,
                                 has_gguf_draft=has_gguf_draft, dflash_draft=draft):
                out.setdefault(item.path.resolve(), item)
    return sorted(out.values(), key=lambda item: (item.name.casefold(), item.quant, str(item.path)))
