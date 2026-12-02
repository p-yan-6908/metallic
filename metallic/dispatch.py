"""Hardware and workload policy for portable Metallic operators."""
from math import prod

import mlx.core as mx

LOSS_BACKENDS = ("auto", "native", "metal")

# Measured winning regions on M1 Max / MLX 0.32.5 (compiled BF16/FP16 loss + backward):
# - rows >= 256 and vocab >= 65_536: 1.28-2.22x faster (covers mlx_lm's 32k and max_seq_length-1 shapes)
# - rows >= 128 and vocab >= 128_000: 1.15-2.04x faster (covers Llama 3, Qwen2/3, Inkling, Gemma)
# Smaller batches (<128 rows), narrow vocabs (<65_536), and FP32 stay on native MLX.
_M1_FAST_DTYPES = (mx.bfloat16, mx.float16)


def _is_measured_m1_loss(rows, vocab, dtype) -> bool:
    if dtype not in _M1_FAST_DTYPES:
        return False
    return (rows >= 256 and vocab >= 65_536) or (rows >= 128 and vocab >= 128_000)


def loss_backend(shape, dtype, softcap, *, backend="auto") -> str:
    """Select a backend for validated logits. None preserves legacy GPU dispatch."""
    if backend is not None and backend not in LOSS_BACKENDS:
        raise ValueError(f"loss backend must be one of {', '.join(LOSS_BACKENDS)}")
    rows = prod(shape[:-1])
    if backend == "native" or rows == 0:
        return "native"
    if backend == "auto" and (
        not _is_measured_m1_loss(rows, shape[-1], dtype)
        or mx.__version__ != "0.32.5"
    ):
        return "native"
    if mx.default_device() != mx.Device(mx.gpu) or not mx.metal.is_available():
        if backend == "metal":
            raise RuntimeError("the Metal loss backend requires an active MLX Metal GPU")
        return "native"
    if backend == "auto":
        info = mx.device_info()
        if (info.get("device_name"), info.get("architecture")) != ("Apple M1 Max", "applegpu_g13s"):
            return "native"
    return "metal"
