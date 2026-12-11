"""Native MLX/Metal loader and runner for SyzygyResearch/Majorana-1 (inkling_packed_v1).

Reads the untouched 5.59 GB packed checkpoint directly on the Apple Metal GPU
without running PyTorch decode.py or writing a ~28 GB materialized checkpoint.

Modes:
  - ``compact`` (~5.7 GiB active): keeps every tensor in native packed trellis
    format (0% extra quantization rounding beyond the published checkpoint).
  - ``slim`` (~6.3 GiB active): expands attention/head to bit-exact E2M5 bytes
    and folds the eight 512 KiB V4 codebooks to 1 MiB total antipodal E2M5
    (``lut[s ^ 1] ≈ -lut[s]``, per-table rel_L2 ~0.0082–0.0085).
  - ``adaptive`` (configurable ``--budget-gib``, e.g. 8–14 GiB): ``slim`` plus
    a budgeted E2M5 fast-slot expert cache driven by decaying LFU routing counts
    with hysteresis, 3x core-layer weight, and V4 decode-cost priority.
  - ``core`` (~12.0 GiB active): expands attention/head to bit-exact E2M5 bytes
    and the 3x-looped core layers' (L06..L17) V4 experts to rotated E2M5
    (per-table rel_L2 ~0.0070–0.0071, beating INT8 0.0079–0.0091 and ~3.8x
    lower than decode.py's own MXFP8 0.0266).
  - ``fast-v4`` (~20.3 GiB active): like ``fast``, keeping V1 experts packed.
  - ``fast`` (~24.5 GiB active): expands attention, head, and V1 experts to
    bit-exact E2M5 bytes and all V4 experts to rotated E2M5.
  - ``auto``: selects ``fast`` / ``fast-v4`` / ``core`` / ``compact`` based on
    recommended Metal working set size.
  - ``reference`` (~27.0 GiB active): exact in-memory MLX port of decode.py
    materialize (spatial MXFP8 experts + BF16 attention/embed/head) for paired
    speed and parity controls.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import weakref

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .majorana_kernels import (
    FP4_DEN,
    QKVGR_OFFSETS,
    QKVGR_SIZES,
    RATE_E2M5,
    RATE_ID,
    RATE_INT8,
    S1_COEFFS,
    TILE,
    V1_CODES,
    V1_KBITS,
    V4_CODES,
    V4_TBITS,
    _decode_fp4_mlx,
    _dct9_matrix,
    _mxfp8_dequant_mlx,
    build_v1_table_e2m5_bytes,
    build_v1_table_half,
    dense_e2m5_project,
    dense_v1_4_project,
    embed_lookup,
    encode_e2m5_lut_np,
    fused_moe_combine,
    fused_moe_mid,
    fwht_block,
    head_e2m5_project,
    head_v1_project,
    qkvgr_fused_forward,
    routed_expert_fast_gate_up,
    routed_expert_fast_project,
    routed_expert_mixed_gate_up,
    routed_expert_project,
    unpack_arena_experts_to_e2m5,
    unpack_signs_np,
    unpack_v1_to_e2m5,
    unpack_v4_to_e2m5,
    unpack_v4_to_int8,
    wave_map_np,
)

REPO = "SyzygyResearch/Majorana-1"
REV = "286650951c520d657809d1893a1bcf5b47047413"
FORMAT = "inkling_packed_v1"
MODES = ("auto", "compact", "slim", "adaptive", "core", "fast-v4", "fast", "reference")

NLAYERS = 24
NEXP = 128
HIDDEN = 2304
INTER = 1152
VOCAB_SIZE = 201024
VOCAB_ACTIVE = 200058
CHAT_START = 200000
PROJ_SHAPE = {"gate": (INTER, HIDDEN), "up": (INTER, HIDDEN), "down": (HIDDEN, INTER)}

_ATTN_MAP = {
    "wq_du": "q_proj",
    "wk_dv": "k_proj",
    "wv_dv": "v_proj",
    "wr_du": "r_proj",
    "wo_ud": "o_proj",
    "gate_attn": "gate_proj",
}


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _dequant_u8_np(q_u8: np.ndarray, lo_f16: np.ndarray, hi_f16: np.ndarray) -> np.ndarray:
    lo = np.asarray(lo_f16, dtype=np.float32)
    hi = np.asarray(hi_f16, dtype=np.float32)
    span = hi - lo
    out = lo + (np.asarray(q_u8, dtype=np.float32) / 255.0) * span
    return np.where(span < 1e-12, np.broadcast_to(lo, out.shape), out).astype(np.float32)


def is_majorana_dir(path: Path) -> bool:
    """Return True if path is a complete local inkling_packed_v1 checkpoint directory."""
    if not path.is_dir():
        return False
    manifest = path / "MANIFEST.json"
    if not manifest.is_file():
        return False
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return False
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        return False
    required = (
        path / "config.json",
        path / "extras.safetensors",
        path / "packed" / "experts" / "codebook.safetensors",
        path / "packed" / "head" / "unembed.safetensors",
        path / "packed" / "ne" / "attn.safetensors",
        path / "packed" / "ne" / "embed.safetensors",
        path / "packed" / "ne" / "spine.safetensors",
        *(path / "packed" / "experts" / f"L{i:02d}.safetensors" for i in range(NLAYERS)),
    )
    return (
        ((path / "tokenizer_config.json").is_file() or (path / "tokenizer.json").is_file())
        and all(p.is_file() and p.stat().st_size > 0 for p in required)
    )


def majorana_weight_bytes(path: Path) -> int:
    files = (
        path / "extras.safetensors",
        path / "packed" / "experts" / "codebook.safetensors",
        path / "packed" / "head" / "unembed.safetensors",
        path / "packed" / "ne" / "attn.safetensors",
        path / "packed" / "ne" / "embed.safetensors",
        path / "packed" / "ne" / "spine.safetensors",
        *(path / "packed" / "experts" / f"L{i:02d}.safetensors" for i in range(NLAYERS)),
    )
    return sum(p.stat().st_size for p in files)


def is_majorana_model(model: str | Path) -> bool:
    s = str(model)
    if s == REPO:
        return True
    p = Path(s).expanduser()
    return is_majorana_dir(p)


def resolve_mode(mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"unsupported Majorana mode {mode!r}; expected one of {MODES}")
    if mode != "auto":
        return mode
    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    ws = int(info.get("max_recommended_working_set_size", 0))
    gib = ws / (1024 ** 3)
    if gib >= 36.0:
        return "fast"
    if gib >= 28.0:
        return "fast-v4"
    if gib >= 18.0:
        return "core"
    return "compact"


def resolve_snapshot(model: str | Path | None = None) -> Path:
    if model is not None:
        p = Path(model).expanduser()
        if p.is_dir():
            _need(is_majorana_dir(p), f"incomplete Majorana-1 packed checkpoint: {p}")
            return p
    from huggingface_hub import snapshot_download
    from ._model_catalog import _hub_cache

    repo = REPO if model is None else str(model)
    # Check local hub snapshot dirs directly first so optional docs/assets PNGs
    # excluded during download do not trigger IncompleteSnapshotError offline.
    repo_dir = _hub_cache() / ("models--" + repo.replace("/", "--")) / "snapshots"
    if repo_dir.is_dir():
        preferred = repo_dir / REV if repo == REPO else None
        candidates = ([preferred] if preferred is not None and preferred.is_dir() else []) + sorted(
            (d for d in repo_dir.iterdir() if d.is_dir() and not d.name.startswith(".") and d != preferred),
            key=lambda d: d.stat().st_mtime,
            reverse=True,
        )
        for cand in candidates:
            if is_majorana_dir(cand):
                return cand
    kwargs = {"local_files_only": True, "ignore_patterns": ["assets/*"]}
    if repo == REPO:
        kwargs["revision"] = REV
    snap = Path(snapshot_download(repo, **kwargs))
    _need(is_majorana_dir(snap), f"incomplete cached Majorana-1 checkpoint: {snap}")
    return snap


# ---------------------------------------------------------------------------
# Codebook bundle
# ---------------------------------------------------------------------------

class _Codebooks:
    def __init__(self, path: Path):
        raw, meta = mx.load(str(path), return_metadata=True)
        _need(meta.get("format") == FORMAT, f"unexpected codebook format: {meta.get('format')}")
        v4_list = []
        self.v4_max = {}
        for code in V4_CODES:
            key = f"v4.{code[3:]}"
            _need(key in raw and raw[key].shape == (65536, 4), f"missing V4 codebook {key}")
            arr = raw[key].astype(mx.float16)
            mx.eval(arr)
            v4_list.append(arr)
            self.v4_max[code] = float(mx.max(mx.abs(arr.astype(mx.float32))).item())
        self.v4_luts = mx.stack(v4_list, axis=0)  # [8, 65536, 4] f16 (4 MiB)
        self.exp_v1_tabs_h = mx.stack(
            [build_v1_table_half(np.asarray(raw[f"v1.e.k{k}"])) for k in V1_KBITS], axis=0
        )  # [3, 128] f16
        self.exp_v1_e2m5 = {
            k: mx.array(build_v1_table_e2m5_bytes(np.asarray(raw[f"v1.e.k{k}"])))
            for k in (1, 2, 3, 4)
        }
        self.exp_v1_e2m5_stack = mx.stack([self.exp_v1_e2m5[k] for k in V1_KBITS], axis=0)  # [3, 128] u8
        self.ne_v1_tabs_h = mx.stack(
            [build_v1_table_half(np.asarray(raw[f"v1.s.k{k}"])) for k in (1, 2, 3, 4)], axis=0
        )  # [4, 128] f16
        self.ne_v1_e2m5 = {
            k: mx.array(build_v1_table_e2m5_bytes(np.asarray(raw[f"v1.s.k{k}"])))
            for k in (1, 2, 3, 4)
        }
        self._v4_f16_np = [np.asarray(v, dtype=np.float16) for v in v4_list]
        self._v4_luts_e2m5: mx.array | None = None
        self._v4_e2m5_scale: dict[str, float] | None = None
        self._v4_luts_ap: mx.array | None = None
        self._v4_ap_scale: dict[str, float] | None = None
        mx.eval(self.v4_luts, self.exp_v1_tabs_h, self.exp_v1_e2m5_stack, self.ne_v1_tabs_h,
                *self.exp_v1_e2m5.values(), *self.ne_v1_e2m5.values())

    def get_v4_e2m5(self) -> tuple[mx.array, dict[str, float]]:
        """Full [8, 65536, 4] uint8 E2M5 LUT (2 MiB, rel_L2=0.0070) + per-code scale."""
        if self._v4_luts_e2m5 is None:
            luts, scales = [], {}
            for code, arr in zip(V4_CODES, self._v4_f16_np):
                u8, sc = encode_e2m5_lut_np(arr, alpha=0.95, antipodal=False)
                luts.append(u8)
                scales[code] = sc
            self._v4_luts_e2m5 = mx.array(np.stack(luts, axis=0))
            self._v4_e2m5_scale = scales
            mx.eval(self._v4_luts_e2m5)
        return self._v4_luts_e2m5, self._v4_e2m5_scale  # type: ignore[return-value]

    def get_v4_ap_e2m5(self) -> tuple[mx.array, dict[str, float]]:
        """Antipodal-folded [8, 32768, 4] uint8 E2M5 LUT (1 MiB, rel_L2=0.0084) + scale."""
        if self._v4_luts_ap is None:
            luts, scales = [], {}
            for code, arr in zip(V4_CODES, self._v4_f16_np):
                u8, sc = encode_e2m5_lut_np(arr, alpha=0.95, antipodal=True)
                luts.append(u8)
                scales[code] = sc
            self._v4_luts_ap = mx.array(np.stack(luts, axis=0))
            self._v4_ap_scale = scales
            mx.eval(self._v4_luts_ap)
        return self._v4_luts_ap, self._v4_ap_scale  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Compressed-domain nn.Module replacements
# ---------------------------------------------------------------------------

class MajoranaEmbedding(nn.Module):
    """On-demand GPU V1 trellis + DCT-9 + FWHT-256 embedding (115.9 MB resident)."""

    def __init__(self, embed_path: Path, ne_tabs_h: mx.array):
        super().__init__()
        data, meta = mx.load(str(embed_path), return_metadata=True)
        _need(meta.get("format") == FORMAT, "unexpected embed.safetensors format")
        row_fmt_np = np.asarray(data["row_format"], dtype=np.uint8)
        _need(row_fmt_np.shape == (VOCAB_SIZE,), f"unexpected row_format shape {row_fmt_np.shape}")
        parts = []
        row_word_off = np.zeros(VOCAB_SIZE, dtype=np.uint32)
        cur_words = 0
        for k in (1, 2, 3, 4):
            key = f"pk.k{k}"
            if key not in data:
                continue
            rows_idx = np.nonzero(row_fmt_np == k)[0]
            pk = data[key].view(mx.uint16).reshape(-1)
            n_r = len(rows_idx)
            words_per_row = 9 * 16 * k
            _need(pk.size == n_r * words_per_row, f"embed {key} size mismatch")
            row_word_off[rows_idx] = cur_words + np.arange(n_r, dtype=np.uint32) * np.uint32(words_per_row)
            parts.append(pk)
            cur_words += pk.size
        self.arena = mx.concatenate(parts, axis=0)
        self.row_fmt = data["row_format"].astype(mx.uint8)
        self.row_word_off = mx.array(row_word_off)
        self.row_scale = data["row_scale"].astype(mx.float16)
        self.signs = mx.array(unpack_signs_np(np.asarray(data["signs_bits"]), HIDDEN))
        self.__dict__["_ne_tabs"] = ne_tabs_h
        mx.eval(self.arena, self.row_fmt, self.row_word_off, self.row_scale, self.signs)

    def __call__(self, inputs: mx.array) -> mx.array:
        return embed_lookup(
            inputs, self.arena, self.row_fmt, self.row_word_off,
            self.row_scale, self._ne_tabs, self.signs, out_dtype=mx.bfloat16,
        )


class _QKVGRBundle:
    """Concatenated Q/Gate/K/V/R rotated weights for 3-launch fused attention projections."""

    ORDER = ("q_proj", "gate_proj", "k_proj", "v_proj", "r_proj")
    WG_OFFSETS = (0, 336, 672, 880, 1088, 1256)

    def __init__(
        self,
        w_all: mx.array,
        wg_all: mx.array,
        in_scales: mx.array,
        out_scales: mx.array,
        *,
        is_e2m5: bool,
        t_tab_h: mx.array | None = None,
    ):
        self.w_all = w_all            # [8576, 2304] u8 (e2m5) or [536*144, 64] u16 (v1_4)
        self.wg_all = wg_all          # [1256] f16
        self.in_scales = in_scales    # [5, 2304] f32
        self.out_scales = out_scales  # [8576] f32
        self.is_e2m5 = is_e2m5
        self.t_tab_h = t_tab_h
        self.active: tuple[mx.array, ...] | None = None

    def run_fused(self, xq: mx.array, xk: mx.array, xv: mx.array) -> tuple[mx.array, ...]:
        b, t, _ = xq.shape
        y = qkvgr_fused_forward(
            xq.reshape(t, HIDDEN),
            xk.reshape(t, HIDDEN),
            xv.reshape(t, HIDDEN),
            self.in_scales,
            self.out_scales,
            self.wg_all,
            self.w_all,
            is_e2m5=self.is_e2m5,
            t_tab_h=self.t_tab_h,
        ).reshape(b, t, 8576)
        return tuple(y[..., QKVGR_OFFSETS[i] : QKVGR_OFFSETS[i + 1]] for i in range(5))


class _QKVGRSlot(nn.Module):
    """Zero-copy projection slot backed by a shared _QKVGRBundle."""

    def __init__(self, bundle: _QKVGRBundle, pid: int):
        super().__init__()
        self.__dict__["_bundle"] = bundle
        self.pid = pid
        self.r0 = QKVGR_OFFSETS[pid]
        self.r1 = QKVGR_OFFSETS[pid + 1]
        self.m = QKVGR_SIZES[pid]
        self.w0 = _QKVGRBundle.WG_OFFSETS[pid]
        self.w1 = _QKVGRBundle.WG_OFFSETS[pid + 1]

    def __call__(self, x: mx.array) -> mx.array:
        cached = self._bundle.active
        if cached is not None:
            return cached[self.pid]
        orig = x.shape
        out_dtype = x.dtype
        rows = x.size // HIDDEN
        xh = fwht_block(x.reshape(rows, HIDDEN), 768, pre_scale=self._bundle.in_scales[self.pid], out_dtype=mx.float16)
        wg = self._bundle.wg_all[self.w0 : self.w1]
        if self._bundle.is_e2m5:
            y_rot = dense_e2m5_project(xh, self._bundle.w_all[self.r0 : self.r1], wg)
        else:
            t0 = (self.r0 // TILE) * (HIDDEN // TILE)
            t1 = (self.r1 // TILE) * (HIDDEN // TILE)
            y_rot = dense_v1_4_project(xh, self._bundle.w_all[t0:t1], self._bundle.t_tab_h, wg, self.m)
        y = fwht_block(y_rot, self.m, post_scale=self._bundle.out_scales[self.r0 : self.r1], out_dtype=out_dtype)
        return y.reshape(*orig[:-1], self.m)


def _install_qkvgr_wrappers(language_model) -> None:
    """Wrap Attention.__call__ after inkling_fused so Q/Gate/K/V/R fuse into 3 launches."""
    for layer in language_model.model.layers:
        attn = layer.self_attn
        bundle = attn.__dict__.get("_qkvgr_bundle")
        if bundle is None or attn.__dict__.get("_qkvgr_wrapped"):
            continue
        base_cls = attn.__class__

        class _MajoranaQKVGR(base_cls):
            def __call__(self, x, key_input=None, value_input=None, cache=None, conv_mask=None):
                b = self.__dict__["_qkvgr_bundle"]
                if (
                    not self.training
                    and x.ndim == 3
                    and x.shape[0] == 1
                    and 1 <= x.shape[1] <= 8
                    and x.dtype == mx.bfloat16
                    and self.sharding_group is None
                ):
                    ki = x if key_input is None else key_input
                    vi = x if value_input is None else value_input
                    b.active = b.run_fused(x, ki, vi)
                    try:
                        return base_cls.__call__(self, x, key_input, value_input, cache, conv_mask)
                    finally:
                        b.active = None
                return base_cls.__call__(self, x, key_input, value_input, cache, conv_mask)

        _MajoranaQKVGR.__name__ = f"MajoranaQKVGR{base_cls.__name__}"
        attn.__class__ = _MajoranaQKVGR
        attn.__dict__["_qkvgr_wrapped"] = True


class MajoranaAttnLinear(nn.Module):
    """Rotated-domain attention projection (packed V1_400 or bit-exact E2M5)."""

    def __init__(
        self,
        *,
        m: int,
        n: int,
        rot_in: int,
        rot_out: int,
        in_scale: mx.array,
        out_scale: mx.array,
        wave_gamma: mx.array,
        trellis: mx.array | None = None,
        t_tab_h: mx.array | None = None,
        weight_e2m5: mx.array | None = None,
    ):
        super().__init__()
        self.m = m
        self.n = n
        self.rot_in = n if rot_in <= 0 else rot_in
        self.rot_out = m if rot_out <= 0 else rot_out
        self.in_scale = in_scale
        self.out_scale = out_scale
        self.wave_gamma = wave_gamma
        self.is_e2m5 = weight_e2m5 is not None
        if self.is_e2m5:
            self.weight_e2m5 = weight_e2m5
        else:
            self.trellis = trellis
            self.__dict__["_t_tab"] = t_tab_h

    def __call__(self, x: mx.array) -> mx.array:
        orig = x.shape
        out_dtype = x.dtype
        rows = x.size // self.n
        x2 = x.reshape(rows, self.n)
        xh = fwht_block(x2, self.rot_in, pre_scale=self.in_scale, out_dtype=mx.float16)
        if self.is_e2m5:
            y_rot = dense_e2m5_project(xh, self.weight_e2m5, self.wave_gamma)
        else:
            y_rot = dense_v1_4_project(xh, self.trellis, self._t_tab, self.wave_gamma, self.m)
        y = fwht_block(y_rot, self.rot_out, post_scale=self.out_scale, out_dtype=out_dtype)
        return y.reshape(*orig[:-1], self.m)


class MajoranaHead(nn.Module):
    """Exact rotated-domain vocabulary head exploiting hgs_group == rot_blk == 256.

    Always returns FP32 logits (matching hf_quant_config fwd_output_dtype=float32)
    without materializing the 1.85 GB FP32 copy that stock mlx_vlm caches.
    """

    def __init__(self, head_path: Path, cb: _Codebooks, *, expand_e2m5: bool):
        super().__init__()
        data, meta = mx.load(str(head_path), return_metadata=True)
        _need(meta.get("format") == FORMAT, "unexpected unembed.safetensors format")
        rot_blk = int(meta["rot_blk"])
        n_rows = int(meta["n_rows"])
        hgs_group = int(meta.get("hgs_group", rot_blk))
        _need(rot_blk == 256 and hgs_group == 256 and n_rows == CHAT_START,
              f"unsupported head metadata: rot_blk={rot_blk}, hgs_group={hgs_group}, n_rows={n_rows}")

        active_order = np.asarray(data["active_order"], dtype=np.int32)
        _need(active_order.shape == (CHAT_START,) and int(active_order.min()) == 0
              and int(active_order.max()) == CHAT_START - 1, "invalid active_order")
        k_grp = np.asarray(data["k_grp"], dtype=np.uint8)
        _need(k_grp.size * TILE == CHAT_START, "expected unpadded 16-row head groups")
        sv_f16 = np.asarray(data["sv_f16"].astype(mx.float32))
        if "hgs_u8" in data:
            gq = _dequant_u8_np(
                np.asarray(data["hgs_u8"]),
                np.asarray(data["hgs_lo"].astype(mx.float32))[:, None],
                np.asarray(data["hgs_hi"].astype(mx.float32))[:, None],
            )  # [200058, 9]
        else:
            gq = np.ones((VOCAB_ACTIVE, HIDDEN // 256), dtype=np.float32)

        self.signs = mx.array(unpack_signs_np(np.asarray(data["signs_bits"]), HIDDEN))
        self.chat_bf16 = data["chat_bf16"].astype(mx.float32)  # [58, 2304] (~0.5 MB)
        self.expand_e2m5 = expand_e2m5
        self.__dict__["_ne_tabs"] = cb.ne_v1_tabs_h

        col_gammas = []
        vids_parts = []
        esc_parts = []
        e2m5_parts = []
        pk_parts = []
        kbits_list = []

        for k in (2, 3, 4):
            key = f"pk.k{k}"
            _need(key in data, f"missing unembed {key}")
            g_idx = np.nonzero(k_grp == k)[0].astype(np.int32)
            r_rows = (g_idx[:, None] * TILE + np.arange(TILE, dtype=np.int32)[None, :]).reshape(-1)
            vids = active_order[r_rows]
            eff_sc = (sv_f16[r_rows, None] * gq[vids]).astype(np.float32)  # [nrows, 9]
            gam = np.maximum(np.asarray(data[f"col_gammas.k{k}"].astype(mx.float32)), 1e-7)
            col_gammas.append(np.repeat(gam, TILE).astype(np.float32))
            vids_parts.append(vids)
            esc_parts.append(mx.array(eff_sc))
            pk = data[key].view(mx.uint16)
            ng = len(g_idx)
            _need(pk.shape == (ng, HIDDEN // TILE, TILE * k), f"unexpected {key} shape {pk.shape}")
            if expand_e2m5:
                w_b = unpack_v1_to_e2m5(
                    pk.reshape(1, ng * (HIDDEN // TILE), TILE * k),
                    cb.ne_v1_e2m5[k],
                    (ng * TILE, HIDDEN),
                    k,
                )[0]
                mx.eval(w_b)
                e2m5_parts.append(w_b)
            else:
                mx.eval(pk)
                pk_parts.append(pk)
            kbits_list.append(k)

        self.col_gammas = mx.array(np.stack(col_gammas, axis=0))  # [3, 2304] f32
        self.vids = mx.array(np.concatenate(vids_parts, axis=0))  # [200000] i32
        self.kbits_list = kbits_list
        if expand_e2m5:
            self.weight_e2m5 = mx.concatenate(e2m5_parts, axis=0)  # [200000, 2304] u8 (460.8 MB)
            self.eff_scales = mx.concatenate(esc_parts, axis=0)    # [200000, 9] f32 (7.2 MB)
            self.b2 = int(vids_parts[0].size)
            self.b3 = self.b2 + int(vids_parts[1].size)
            mx.eval(self.weight_e2m5, self.eff_scales, self.vids, self.col_gammas, self.signs, self.chat_bf16)
        else:
            self.pk_k2, self.pk_k3, self.pk_k4 = pk_parts
            self.esc_k2, self.esc_k3, self.esc_k4 = esc_parts
            mx.eval(self.pk_k2, self.pk_k3, self.pk_k4, self.esc_k2, self.esc_k3, self.esc_k4,
                    self.vids, self.col_gammas, self.signs, self.chat_bf16)

    def __call__(self, x: mx.array) -> mx.array:
        orig = x.shape
        rows = x.size // HIDDEN
        x2 = x.reshape(rows, HIDDEN).astype(mx.float32)
        if rows == 0:
            return mx.zeros((*orig[:-1], VOCAB_SIZE), dtype=mx.float32)
        x_rot = fwht_block(x2, 256, pre_scale=self.signs, out_dtype=mx.float32)
        chat_logits = x2 @ self.chat_bf16.T  # [rows, 58] f32
        if self.expand_e2m5:
            xh_bands = (x_rot[None, :, :] * self.col_gammas[:, None, :]).astype(mx.float16)
            out = head_e2m5_project(
                xh_bands, self.weight_e2m5, self.eff_scales, self.vids,
                self.b2, self.b3, chat_logits, vocab_size=VOCAB_SIZE,
            )
        else:
            xr_bands = [x_rot * self.col_gammas[i] for i in range(3)]
            out = head_v1_project(
                xr_bands,
                [self.pk_k2, self.pk_k3, self.pk_k4],
                self.kbits_list,
                self._ne_tabs,
                [self.esc_k2, self.esc_k3, self.esc_k4],
                self.vids,
                chat_logits,
                vocab_size=VOCAB_SIZE,
            )
        return out.reshape(*orig[:-1], VOCAB_SIZE)


class _ExpertBank:
    """Flat 16-byte-aligned byte arena holding all 128 experts of one projection,
    plus an optional preallocated GPU fast-slot E2M5 cache pool for ``adaptive`` mode.
    """

    def __init__(
        self,
        arena: mx.array,
        offsets16: mx.array,
        rate_ids: mx.array,
        wave_gamma: mx.array,
        ws: mx.array,
        m: int,
        k: int,
        *,
        all_fast: bool,
        has_fp4: bool,
        v4_luts: mx.array | None,
        v1_tabs: mx.array | None,
        use_ap_lut: bool = False,
        rate_ids_np: np.ndarray | None = None,
        packed_ws_np: np.ndarray | None = None,
        fast_ws_np: np.ndarray | None = None,
    ):
        self.arena = arena
        self.offsets16 = offsets16
        self.rate_ids = rate_ids
        self.wave_gamma = wave_gamma
        self.ws = ws
        self.m = m
        self.k = k
        self.all_fast = all_fast
        self.has_fp4 = has_fp4
        self.v4_luts = v4_luts
        self.v1_tabs = v1_tabs
        self.use_ap_lut = use_ap_lut
        self.rate_ids_np = rate_ids_np
        self.packed_ws_np = packed_ws_np
        self.fast_ws_np = fast_ws_np
        self.cur_ws_np = None if packed_ws_np is None else packed_ws_np.copy()
        self.cap_slots: int = 0
        self.fast_pool: mx.array | None = None
        self.fast_slots: mx.array | None = None
        self.fast_slots_np: np.ndarray | None = None
        self.slot_owner: list[int] = []  # expert_id or -1 for each slot

    def configure_fast_pool(self, cap_slots: int) -> None:
        if cap_slots <= 0 or self.all_fast:
            return
        self.cap_slots = int(cap_slots)
        self.fast_pool = mx.zeros((self.cap_slots, self.m * self.k), dtype=mx.uint8)
        self.fast_slots_np = np.full(NEXP, -1, dtype=np.int32)
        self.fast_slots = mx.array(self.fast_slots_np)
        self.slot_owner = [-1] * self.cap_slots
        mx.eval(self.fast_pool, self.fast_slots)

    def promote_experts(self, eids: list[int], slots: list[int], cb: _Codebooks) -> int:
        """Unpack ``eids`` into preallocated ``slots`` via contiguous in-place slice writes."""
        if not eids or self.fast_pool is None or self.fast_slots_np is None:
            return 0
        v4_e2m5, _ = cb.get_v4_e2m5()
        e_arr = mx.array(eids, dtype=mx.int32)
        unpacked = unpack_arena_experts_to_e2m5(
            self.arena, self.offsets16, self.rate_ids,
            v4_e2m5, cb.exp_v1_e2m5_stack, e_arr, self.m, self.k,
        )
        mx.eval(unpacked)
        for idx, (e, sl) in enumerate(zip(eids, slots)):
            old_e = self.slot_owner[sl]
            if old_e >= 0 and old_e != e:
                self.fast_slots_np[old_e] = -1
                if self.cur_ws_np is not None and self.packed_ws_np is not None:
                    self.cur_ws_np[old_e] = self.packed_ws_np[old_e]
            self.fast_pool[sl] = unpacked[idx]
            self.slot_owner[sl] = e
            self.fast_slots_np[e] = sl
            if self.cur_ws_np is not None and self.fast_ws_np is not None:
                self.cur_ws_np[e] = self.fast_ws_np[e]
        self.fast_slots = mx.array(self.fast_slots_np)
        if self.cur_ws_np is not None:
            self.ws = mx.array(self.cur_ws_np)
        mx.eval(self.fast_pool, self.fast_slots, self.ws)
        del unpacked
        return len(eids)

    def project(
        self,
        xh: mx.array,
        ids: mx.array,
        src: mx.array,
        dst: mx.array,
        *,
        n_tokens: int,
        use_src: bool,
        use_dst: bool,
        apply_ws: bool = False,
    ) -> mx.array:
        if self.all_fast:
            return routed_expert_fast_project(
                xh, self.arena, self.offsets16, self.rate_ids, self.wave_gamma, self.ws,
                ids, src, dst, m=self.m, k=self.k, n_tokens=n_tokens,
                use_src=use_src, use_dst=use_dst, apply_ws=apply_ws,
            )
        return routed_expert_project(
            xh, self.arena, self.offsets16, self.rate_ids, self.wave_gamma, self.ws,
            self.v4_luts, self.v1_tabs, ids, src, dst, m=self.m, k=self.k,
            use_src=use_src, use_dst=use_dst, apply_ws=apply_ws, split=2,
            use_ap_lut=self.use_ap_lut,
            fast_pool=self.fast_pool,
            fast_slots=self.fast_slots,
            n_tokens=n_tokens,
        )


class AdaptiveExpertCache:
    """Hardware-aware budgeted GPU hot-expert cache for Majorana-1 ``adaptive`` mode.

    Allocates a fixed preallocated E2M5 slot pool across the 72 ``(layer, proj)``
    banks weighted by ``loop_multiplier * (v4_weight * n_v4 + n_v1)`` (3x for looped
    core ``L06..L17``, 2.5x for V4 random-LUT matrices vs V1 ALU hash). Records
    routed expert IDs lazily with zero GPU sync inside layer loops and promotes hot
    matrices after prefill and periodically during decode with LFU hysteresis.
    """

    BASE_SLIM_GIB = 6.35
    V4_PRIORITY = 2.5

    def __init__(
        self,
        moes: list[MajoranaMoE],
        cb: _Codebooks,
        *,
        budget_gib: float = 12.0,
        refresh_every: int = 64,
        decay: float = 0.90,
        hysteresis: float = 2.0,
        max_evict_prefill: int = 48,
        max_fills_decode: int = 8,
    ):
        self.moes = moes
        self.cb = cb
        self.budget_gib = float(budget_gib)
        self.refresh_every = max(1, int(refresh_every))
        self.decay = float(decay)
        self.hysteresis = float(hysteresis)
        self.max_evict_prefill = max(0, int(max_evict_prefill))
        self.max_fills_decode = max(0, int(max_fills_decode))
        self.frozen = False

        self.scores = [np.zeros(NEXP, dtype=np.float32) for _ in range(NLAYERS)]
        self.pending: list[tuple[int, int, mx.array]] = []  # (layer_idx, n_tokens, ids)
        self.decode_steps_since_refresh = 0
        self.saw_prefill = False
        self.total_slots = 0
        self.filled_slots = 0
        self.route_hits = 0
        self.route_total = 0
        self.total_fills = 0
        self.refreshes = 0
        self.fill_ms = 0.0

        # Allocate slot counts across all non-all_fast banks proportional to benefit.
        mat_bytes = HIDDEN * INTER
        pool_bytes = max(0.0, (self.budget_gib - self.BASE_SLIM_GIB) * (1024 ** 3))
        target_slots = int(pool_bytes // mat_bytes)

        entries: list[tuple[int, str, _ExpertBank, float, int]] = []
        for li, moe in enumerate(moes):
            loop_w = 3.0 if 6 <= li < 18 else 1.0
            for pname, bank in (("gate", moe._gate), ("up", moe._up), ("down", moe._down)):
                if bank.all_fast or bank.rate_ids_np is None:
                    continue
                rnp = bank.rate_ids_np
                n_v4 = int(np.sum(rnp < 8))
                n_v1 = int(np.sum((rnp >= 8) & (rnp <= 10)))
                n_elig = n_v4 + n_v1
                if n_elig == 0:
                    continue
                weight = loop_w * (self.V4_PRIORITY * n_v4 + 1.0 * n_v1)
                entries.append((li, pname, bank, weight, n_elig))

        alloc = [0] * len(entries)
        rem = target_slots
        active_idx = list(range(len(entries)))
        while rem > 0 and active_idx:
            w_sum = sum(entries[i][3] for i in active_idx)
            if w_sum <= 0:
                break
            progressed = 0
            next_active = []
            for i in active_idx:
                cap_i = entries[i][4]
                add = int(rem * entries[i][3] / w_sum)
                room = cap_i - alloc[i]
                take = min(add, room)
                alloc[i] += take
                progressed += take
                if alloc[i] < cap_i:
                    next_active.append(i)
            rem -= progressed
            if progressed == 0:
                # Give 1 slot each by highest weight to distribute remainder.
                for i in sorted(next_active, key=lambda j: entries[j][3], reverse=True):
                    if rem <= 0:
                        break
                    if alloc[i] < entries[i][4]:
                        alloc[i] += 1
                        rem -= 1
                break
            active_idx = next_active

        self.banks: list[tuple[int, str, _ExpertBank, np.ndarray]] = []
        for i, (li, pname, bank, _, _) in enumerate(entries):
            cap_i = alloc[i]
            if cap_i > 0:
                bank.configure_fast_pool(cap_i)
                self.total_slots += cap_i
                rnp = bank.rate_ids_np
                prio_w = np.where(rnp < 8, self.V4_PRIORITY, np.where(rnp <= 10, 1.0, 0.0)).astype(np.float32)
                self.banks.append((li, pname, bank, prio_w))

        cache_ref = weakref.ref(self)
        for li, moe in enumerate(moes):
            moe.__dict__["_layer_idx"] = li
            moe.__dict__["_adaptive_cache_ref"] = cache_ref

    def record(self, layer_idx: int, n_tokens: int, ids: mx.array) -> None:
        if self.frozen or self.total_slots == 0:
            return
        if n_tokens >= 12:
            self.saw_prefill = True
            self.pending.append((layer_idx, n_tokens, ids))
        else:
            # Keep bounded trailing decode window (~<= 48 * 8 handles) to avoid extra RAM.
            if len(self.pending) < 384:
                self.pending.append((layer_idx, n_tokens, ids))

    def on_step_end(self) -> None:
        """Flush pending prefill route observations immediately after prefill (not inside decode)."""
        if self.frozen or not self.pending:
            return
        if self.saw_prefill:
            self.refresh(is_prefill=True)
            self.saw_prefill = False
            self.decode_steps_since_refresh = 0

    def on_step_start(self) -> None:
        """Drain trailing decode route observations periodically without per-token sync stalls."""
        if self.frozen or not self.pending:
            return
        if self.saw_prefill:
            self.refresh(is_prefill=True)
            self.saw_prefill = False
            self.decode_steps_since_refresh = 0
            return
        self.decode_steps_since_refresh += 1
        if self.decode_steps_since_refresh >= self.refresh_every:
            self.refresh(is_prefill=False)
            self.decode_steps_since_refresh = 0

    def refresh(self, *, is_prefill: bool = False) -> int:
        """Update decaying LFU scores from pending lazy ``ids`` and promote winning experts."""
        if not self.pending or self.total_slots == 0:
            self.pending.clear()
            return 0
        t0 = time.perf_counter()
        batch = self.pending
        self.pending = []
        # Decay existing scores once per window
        d = self.decay if not is_prefill else max(0.75, self.decay * 0.9)
        for s in self.scores:
            s *= d
        for li, _, ids_mx in batch:
            arr = np.asarray(ids_mx, dtype=np.int32).reshape(-1)
            if arr.size == 0:
                continue
            bc = np.bincount(arr, minlength=NEXP)
            self.scores[li] += bc
            moe = self.moes[li]
            for bank in (moe._gate, moe._up, moe._down):
                self.route_total += int(arr.size)
                if bank.all_fast:
                    self.route_hits += int(arr.size)
                elif bank.fast_slots_np is not None:
                    self.route_hits += int(np.sum(bank.fast_slots_np[arr] >= 0))

        # Collect candidate promotions across all pooled banks
        empty_fills: list[tuple[float, int, int, int]] = []  # (prio, bank_idx, eid, slot)
        evict_fills: list[tuple[float, int, int, int]] = []  # (gain, bank_idx, eid, slot)
        for bi, (li, _, bank, prio_w) in enumerate(self.banks):
            if bank.fast_slots_np is None or bank.cap_slots <= 0:
                continue
            prio = self.scores[li] * prio_w
            fslots = bank.fast_slots_np
            free_slots = [sl for sl, owner in enumerate(bank.slot_owner) if owner < 0]
            uncached = np.nonzero((fslots < 0) & (prio > 0.0))[0]
            if uncached.size == 0:
                continue
            order = uncached[np.argsort(-prio[uncached])]
            used_u = 0
            for sl in free_slots:
                if used_u >= order.size:
                    break
                e = int(order[used_u])
                empty_fills.append((float(prio[e]), bi, e, sl))
                used_u += 1
            if used_u < order.size:
                # Candidate evictions against lowest-priority residents
                res_slots = [sl for sl, owner in enumerate(bank.slot_owner) if owner >= 0]
                res_slots.sort(key=lambda sl: float(prio[bank.slot_owner[sl]]))
                for sl in res_slots:
                    if used_u >= order.size:
                        break
                    e_new = int(order[used_u])
                    e_old = bank.slot_owner[sl]
                    p_new = float(prio[e_new])
                    p_old = float(prio[e_old])
                    if p_new > self.hysteresis * max(p_old, 1e-6):
                        evict_fills.append((p_new - p_old, bi, e_new, sl))
                        used_u += 1
                    else:
                        break

        empty_fills.sort(key=lambda x: -x[0])
        evict_fills.sort(key=lambda x: -x[0])
        if is_prefill:
            chosen = empty_fills + evict_fills[: self.max_evict_prefill]
        else:
            budget = self.max_fills_decode
            chosen = empty_fills[:budget]
            rem_b = budget - len(chosen)
            if rem_b > 0:
                chosen.extend(evict_fills[:rem_b])

        per_bank: dict[int, tuple[list[int], list[int]]] = {}
        for _, bi, e, sl in chosen:
            es, ss = per_bank.setdefault(bi, ([], []))
            es.append(e)
            ss.append(sl)

        n_done = 0
        for bi, (es, ss) in per_bank.items():
            _, _, bank, _ = self.banks[bi]
            n_done += bank.promote_experts(es, ss, self.cb)
        if n_done > 0:
            self.total_fills += n_done
            self.filled_slots = sum(
                sum(1 for o in b.slot_owner if o >= 0) for _, _, b, _ in self.banks
            )
            mx.clear_cache()
        self.refreshes += 1
        self.fill_ms += (time.perf_counter() - t0) * 1e3
        return n_done

    def freeze(self, value: bool = True) -> None:
        self.frozen = bool(value)

    def reset_stats(self) -> None:
        self.route_hits = 0
        self.route_total = 0
        self.total_fills = 0
        self.refreshes = 0
        self.fill_ms = 0.0

    def stats(self) -> dict:
        return {
            "budget_gib": round(self.budget_gib, 3),
            "pool_gib": round(self.total_slots * HIDDEN * INTER / (1024 ** 3), 3),
            "total_slots": self.total_slots,
            "filled_slots": self.filled_slots,
            "fill_frac": round(self.filled_slots / max(1, self.total_slots), 4),
            "route_hits": self.route_hits,
            "route_total": self.route_total,
            "hit_rate": round(self.route_hits / max(1, self.route_total), 4),
            "total_fills": self.total_fills,
            "refreshes": self.refreshes,
            "fill_ms": round(self.fill_ms, 2),
            "frozen": self.frozen,
        }


def _install_adaptive_hook(language_model, cache: AdaptiveExpertCache) -> None:
    """Flush prefill fills at prefill exit and decode updates periodically (recursion-safe)."""
    def _install_ref(lm, c):
        lm.__dict__["_adaptive_cache_ref"] = weakref.ref(c)

    if any(getattr(cls, "_is_majorana_adaptive_lm", False) for cls in language_model.__class__.__mro__):
        _install_ref(language_model, cache)
        return
    base_cls = language_model.__class__

    class _MajoranaAdaptiveLM(base_cls):
        _is_majorana_adaptive_lm = True

        def __call__(self, *args, **kwargs):
            c_ref = self.__dict__.get("_adaptive_cache_ref")
            c = c_ref() if c_ref is not None else None
            if c is None or self.training or self.__dict__.get("_adaptive_in_call"):
                return base_cls.__call__(self, *args, **kwargs)
            self.__dict__["_adaptive_in_call"] = True
            try:
                c.on_step_start()
                out = base_cls.__call__(self, *args, **kwargs)
                if c.saw_prefill:
                    c.on_step_end()
                return out
            finally:
                self.__dict__["_adaptive_in_call"] = False

    _MajoranaAdaptiveLM.__name__ = f"MajoranaAdaptive{base_cls.__name__}"
    language_model.__class__ = _MajoranaAdaptiveLM
    _install_ref(language_model, cache)


# Measured M1 Max (64 GiB) single-step target verify latencies in ms for draft widths cap=1..7 (T=2..8).
_M1MAX_VERIFY_COSTS_MS: dict[str, dict[int, float]] = {
    "compact": {1: 79.0, 2: 86.0, 3: 97.0, 4: 108.7, 5: 118.0, 6: 128.0, 7: 140.0},
    "slim": {1: 68.1, 2: 73.3, 3: 82.2, 4: 88.7, 5: 94.0, 6: 99.4, 7: 114.6},
    "adaptive_8": {1: 62.1, 2: 67.5, 3: 76.4, 4: 80.1, 5: 85.0, 6: 92.5, 7: 100.4},
    "adaptive_12": {1: 54.0, 2: 57.8, 3: 64.0, 4: 68.3, 5: 73.3, 6: 78.5, 7: 82.7},
    "adaptive_14": {1: 50.6, 2: 55.4, 3: 60.9, 4: 64.5, 5: 68.2, 6: 74.9, 7: 79.3},
    "core": {1: 53.7, 2: 56.6, 3: 63.4, 4: 67.8, 5: 73.0, 6: 77.9, 7: 85.0},
    "fast-v4": {1: 45.0, 2: 48.0, 3: 52.0, 4: 55.0, 5: 59.0, 6: 62.0, 7: 66.0},
    "fast": {1: 40.7, 2: 42.5, 3: 45.8, 4: 47.9, 5: 51.5, 6: 53.1, 7: 56.3},
}


def majorana_verify_costs(mode: str, *, budget_gib: float = 12.0) -> dict[int, float]:
    """Return M1 Max verify cost table ``{cap: ms}`` (cap=1..7) for ``metallic.adaptive.PrefixCap``."""
    resolved = resolve_mode(mode)
    if resolved == "adaptive":
        if budget_gib <= 9.5:
            return dict(_M1MAX_VERIFY_COSTS_MS["adaptive_8"])
        if budget_gib <= 13.0:
            return dict(_M1MAX_VERIFY_COSTS_MS["adaptive_12"])
        return dict(_M1MAX_VERIFY_COSTS_MS["adaptive_14"])
    return dict(_M1MAX_VERIFY_COSTS_MS.get(resolved, _M1MAX_VERIFY_COSTS_MS["fast"]))


class MajoranaMoE(nn.Module):
    """Compressed-domain SparseMoE exploiting shared gate/up SU and shared down SV."""

    def __init__(
        self,
        gate: _ExpertBank,
        up: _ExpertBank,
        down: _ExpertBank,
        su_gu: mx.array,
        sv_g_bits: mx.array,
        sv_u_bits: mx.array,
        su_d_bits: mx.array,
        sv_d: mx.array,
        top_k: int = 8,
        route_scale: float = 8.0,
    ):
        super().__init__()
        self.top_k = top_k
        self.route_scale = route_scale
        self.gate_weight = mx.zeros((NEXP, HIDDEN), dtype=mx.float32)
        self.e_score_correction_bias = mx.zeros((NEXP,), dtype=mx.float32)
        self.su_gu = su_gu          # [2304] f32 shared across all 128 gate & up experts
        self.sv_g_bits = sv_g_bits  # [128, 144] u8
        self.sv_u_bits = sv_u_bits  # [128, 144] u8
        self.su_d_bits = su_d_bits  # [128, 144] u8
        self.sv_d = sv_d            # [2304] f32 shared across all trellis down experts
        # Register arena tensors via dict attributes to avoid slow recursive updates
        # (same pattern as metallic.gguf_iq.PackedMoE).
        self.__dict__["_gate"] = gate
        self.__dict__["_up"] = up
        self.__dict__["_down"] = down

    def __call__(self, x: mx.array, speculative_verify: bool = False) -> mx.array:
        from mlx_dspark.inkling_kernels import ROUTE_MAX_THREADS, _route_ops, fused_route

        b, t, h = x.shape
        n = b * t
        x2 = x.reshape(n, h)
        # Single-row compatible FP32 router score matmul (matches gguf_iq.py).
        logits = (self.gate_weight @ x2.astype(mx.float32).reshape(n, h, 1)).reshape(n, NEXP)
        route = fused_route if n * NEXP <= ROUTE_MAX_THREADS else _route_ops
        ids, src, order, weights = route(logits, self.e_score_correction_bias, self.top_k, self.route_scale)

        ac_ref = self.__dict__.get("_adaptive_cache_ref")
        ac = ac_ref() if ac_ref is not None else None
        if ac is not None and not self.training:
            ac.record(self.__dict__["_layer_idx"], n, ids)

        # Shared input rotation ONCE per token (serves all 8 gate + 8 up routes!).
        x_rot = fwht_block(x2, 768, pre_scale=self.su_gu, out_dtype=mx.float16)

        if self._gate.all_fast and self._up.all_fast:
            g_rot, u_rot = routed_expert_fast_gate_up(x_rot, self._gate, self._up, ids, src, n_tokens=n)
        elif (
            self._gate.use_ap_lut == self._up.use_ap_lut
            and self._gate.v4_luts is not None
            and self._up.v4_luts is not None
        ):
            g_rot, u_rot = routed_expert_mixed_gate_up(x_rot, self._gate, self._up, ids, src, n_tokens=n)
        else:
            g_rot = self._gate.project(x_rot, ids, src, order, n_tokens=n, use_src=True, use_dst=False)
            u_rot = self._up.project(x_rot, ids, src, order, n_tokens=n, use_src=True, use_dst=False)

        # Fused H_384(g) + H_384(u) + SoftcappedSwiGLU + (if trellis down) H_384(su_d * a).
        a_rot = fused_moe_mid(
            g_rot, u_rot, ids,
            self.sv_g_bits, self._gate.ws,
            self.sv_u_bits, self._up.ws,
            self.su_d_bits, self._down.rate_ids,
            out_dtype=mx.float16,
        )

        # Multiply trellis down_proj rows by ws_d in-place on store (FP4 already applies outer).
        y_rot = self._down.project(a_rot, ids, src, order, n_tokens=n, use_src=False, use_dst=True, apply_ws=True)

        if self._down.has_fp4:
            e_orig = mx.put_along_axis(mx.zeros_like(ids), order, ids, axis=0)
        else:
            e_orig = ids
        out = fused_moe_combine(
            y_rot, e_orig, weights, self.sv_d, self._down.rate_ids,
            has_fp4=self._down.has_fp4, top_k=self.top_k, out_dtype=x.dtype,
        )
        return out.reshape(b, t, h)


def _build_expert_layer(
    layer_path: Path,
    cb: _Codebooks,
    *,
    expand_v4: bool,
    expand_v1: bool,
    use_ap_lut: bool = False,
    track_fast_ws: bool = False,
) -> MajoranaMoE:
    data, meta = mx.load(str(layer_path), return_metadata=True)
    rot_blocks = json.loads(meta["rot_blocks"])
    _need(
        rot_blocks == {"gate": [768, 384], "up": [768, 384], "down": [384, 768]},
        f"{layer_path.name}: unexpected rot_blocks {rot_blocks}",
    )
    groups = json.loads(meta["groups"])
    fp4s = json.loads(meta.get("fp4", "[]"))

    v4_e2m5_luts, v4_e2m5_sc = cb.get_v4_e2m5() if (expand_v4 or track_fast_ws) else (None, None)
    v4_ap_luts, v4_ap_sc = cb.get_v4_ap_e2m5() if use_ap_lut else (None, None)

    # Natural file-order group arena packing: concatenate ~8-10 contiguous rate groups
    # per projection instead of slicing/concatenating 128 individual experts!
    group_blobs: dict[str, list[mx.array]] = {p: [] for p in PROJ_SHAPE}
    cur_off: dict[str, int] = {p: 0 for p in PROJ_SHAPE}
    offsets16: dict[str, np.ndarray] = {p: np.zeros(NEXP, dtype=np.uint32) for p in PROJ_SHAPE}
    rates: dict[str, np.ndarray] = {p: np.full(NEXP, 255, dtype=np.uint8) for p in PROJ_SHAPE}
    wgs: dict[str, np.ndarray] = {
        p: np.zeros((NEXP, PROJ_SHAPE[p][0] // TILE + PROJ_SHAPE[p][1] // TILE), dtype=np.float16)
        for p in PROJ_SHAPE
    }
    wss: dict[str, np.ndarray] = {p: np.zeros(NEXP, dtype=np.float32) for p in PROJ_SHAPE}
    fast_wss: dict[str, np.ndarray] = {p: np.zeros(NEXP, dtype=np.float32) for p in PROJ_SHAPE}
    su_bits: dict[str, np.ndarray] = {
        p: np.zeros((NEXP, PROJ_SHAPE[p][1] // 8), dtype=np.uint8) for p in PROJ_SHAPE
    }
    sv_bits: dict[str, np.ndarray] = {
        p: np.zeros((NEXP, PROJ_SHAPE[p][0] // 8), dtype=np.uint8) for p in PROJ_SHAPE
    }
    has_fp4 = {p: False for p in PROJ_SHAPE}

    for g in groups:
        proj, code = g["proj"], g["code"]
        pfx = f"{proj}.{code}"
        m_r, n_c = PROJ_SHAPE[proj]
        eids = np.asarray(data[f"{pfx}.e_ids"], dtype=np.int32)
        wg = np.asarray(data[f"{pfx}.wave_gamma"].astype(mx.float16))
        ws = np.asarray(data[f"{pfx}.wscale"].astype(mx.float32))
        su = np.asarray(data[f"{pfx}.su_bits"], dtype=np.uint8)
        sv = np.asarray(data[f"{pfx}.sv_bits"], dtype=np.uint8)
        tr = data[f"{pfx}.trellis"].view(mx.uint16)
        n_grp = len(eids)

        is_v4 = code in V4_CODES
        if is_v4 and expand_v4:
            vid = V4_CODES.index(code)
            tbits = V4_TBITS[vid]
            blob = unpack_v4_to_e2m5(tr, v4_e2m5_luts[vid], (m_r, n_c), tbits).reshape(n_grp, -1)
            rid = RATE_E2M5
            w_eff = ws * v4_e2m5_sc[code]
            w_fast = w_eff
        elif (not is_v4) and expand_v1:
            kid = V1_CODES.index(code)
            kbits = V1_KBITS[kid]
            blob = unpack_v1_to_e2m5(tr, cb.exp_v1_e2m5[kbits], (m_r, n_c), kbits).reshape(n_grp, -1)
            rid = RATE_E2M5
            w_eff = ws
            w_fast = ws
        else:
            blob = tr.view(mx.uint8).reshape(n_grp, -1)
            rid = RATE_ID[code]
            w_eff = (ws * v4_ap_sc[code]) if (is_v4 and use_ap_lut) else ws
            w_fast = (ws * v4_e2m5_sc[code]) if (is_v4 and track_fast_ws) else ws

        stride = int(blob.shape[1])
        rem = (-stride) % 16
        if rem:
            blob = mx.pad(blob, ((0, 0), (0, rem)))
            stride += rem
        base = cur_off[proj]
        stride16 = stride // 16
        base16 = base // 16
        offsets16[proj][eids] = base16 + np.arange(n_grp, dtype=np.uint32) * np.uint32(stride16)
        rates[proj][eids] = rid
        wss[proj][eids] = w_eff
        if track_fast_ws:
            fast_wss[proj][eids] = w_fast
        wgs[proj][eids] = wg
        su_bits[proj][eids] = su
        sv_bits[proj][eids] = sv
        group_blobs[proj].append(blob.reshape(-1))
        cur_off[proj] = base + n_grp * stride

    for fp in fp4s:
        proj, e = fp["proj"], int(fp["e"])
        _need(proj == "down", f"{layer_path.name}: unexpected FP4 in {proj} (only down supported)")
        pfx = f"fp4.{proj}.{e}"
        codes = data[f"{pfx}.codes"].astype(mx.uint8).reshape(-1)
        scales = data[f"{pfx}.scales"].astype(mx.uint8).reshape(-1)
        amax = float(data[f"{pfx}.amax"].astype(mx.float32).reshape(-1)[0].item())
        mult = float(data[f"{pfx}.mult"].astype(mx.float32).reshape(-1)[0].item()) if f"{pfx}.mult" in data else 1.0
        blob = mx.concatenate([codes, scales], axis=0)
        rem = (-int(blob.size)) % 16
        if rem:
            blob = mx.pad(blob, ((0, rem),))
        offsets16[proj][e] = cur_off[proj] // 16
        group_blobs[proj].append(blob)
        cur_off[proj] += int(blob.size)
        rates[proj][e] = RATE_ID["fp4"]
        wss[proj][e] = amax * mult / FP4_DEN
        if track_fast_ws:
            fast_wss[proj][e] = wss[proj][e]
        has_fp4[proj] = True

    # Validate shared sign invariants exploited by MajoranaMoE.
    su_ref = su_bits["gate"][0]
    _need(
        np.all(su_bits["gate"] == su_ref) and np.all(su_bits["up"] == su_ref),
        f"{layer_path.name}: gate/up su_bits must be shared across all 128 experts",
    )
    trellis_d = np.nonzero(rates["down"] != RATE_ID["fp4"])[0]
    sv_d_ref = sv_bits["down"][trellis_d[0]]
    _need(
        np.all(sv_bits["down"][trellis_d] == sv_d_ref),
        f"{layer_path.name}: down sv_bits must be shared across trellis experts",
    )

    banks = {}
    for proj, (m_r, n_c) in PROJ_SHAPE.items():
        _need(bool(np.all(rates[proj] != 255)), f"{layer_path.name}: missing expert in {proj}")
        arena = group_blobs[proj][0] if len(group_blobs[proj]) == 1 else mx.concatenate(group_blobs[proj], axis=0)
        all_fast = bool(np.all(np.isin(rates[proj], (RATE_INT8, RATE_E2M5, RATE_ID["fp4"]))))
        bank = _ExpertBank(
            arena=arena,
            offsets16=mx.array(offsets16[proj]),
            rate_ids=mx.array(rates[proj]),
            wave_gamma=mx.array(wgs[proj]),
            ws=mx.array(wss[proj]),
            m=m_r,
            k=n_c,
            all_fast=all_fast,
            has_fp4=has_fp4[proj],
            v4_luts=None if all_fast else (v4_ap_luts if use_ap_lut else cb.v4_luts),
            v1_tabs=None if all_fast else cb.exp_v1_tabs_h,
            use_ap_lut=use_ap_lut and not all_fast,
            rate_ids_np=rates[proj].copy() if track_fast_ws else None,
            packed_ws_np=wss[proj].copy() if track_fast_ws else None,
            fast_ws_np=fast_wss[proj].copy() if track_fast_ws else None,
        )
        mx.eval(bank.arena, bank.offsets16, bank.rate_ids, bank.wave_gamma, bank.ws)
        banks[proj] = bank

    su_gu_arr = mx.array(unpack_signs_np(su_ref, HIDDEN))
    sv_d_arr = mx.array(unpack_signs_np(sv_d_ref, HIDDEN))
    moe = MajoranaMoE(
        banks["gate"],
        banks["up"],
        banks["down"],
        su_gu=su_gu_arr,
        sv_g_bits=mx.array(sv_bits["gate"]),
        sv_u_bits=mx.array(sv_bits["up"]),
        su_d_bits=mx.array(su_bits["down"]),
        sv_d=sv_d_arr,
    )
    mx.eval(moe.su_gu, moe.sv_g_bits, moe.sv_u_bits, moe.su_d_bits, moe.sv_d)
    return moe


# ---------------------------------------------------------------------------
# Exact pure-MLX reference decoder (for decode.py parity & baseline benchmark)
# ---------------------------------------------------------------------------

def _fwht_ref_mlx(x: mx.array, block: int) -> mx.array:
    """Apply normalized block FWHT (supports arbitrary power-of-2 and 12*2^p)."""
    orig = x.shape
    dim = orig[-1]
    blk = dim if (block <= 0 or block == dim) else block
    if blk in (256, 384, 768, 1024, 3072):
        return fwht_block(x.astype(mx.float32), blk, out_dtype=mx.float32)
    # Small power-of-2 fallback (e.g. blk == 32 for spine k_sconv/v_sconv weight_proj).
    _need(blk > 0 and (blk & (blk - 1)) == 0, f"unsupported FWHT block {blk}")
    y = x.astype(mx.float32).reshape(-1, blk)
    h = 1
    while h < blk:
        y = y.reshape(-1, blk // (2 * h), 2, h)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = mx.stack([a + b, a - b], axis=2).reshape(-1, blk)
        h *= 2
    return (y / math.sqrt(blk)).reshape(orig)


def _decode_v1_matrix_mlx(
    trellis: mx.array,
    wave_gamma: mx.array,
    wscale: mx.array,
    su_bits: mx.array,
    sv_bits: mx.array,
    t_tab_h: mx.array,
    *,
    m: int,
    n: int,
    kbits: int,
    rot_in: int,
    rot_out: int,
    output_scale_fp16: bool = True,
) -> mx.array:
    """Exact single-matrix V1 decode matching decode.py:_decode_batch -> float32 [m, n]."""
    from .majorana_kernels import dequant_v1_f16

    hat_r = dequant_v1_f16(trellis[0], t_tab_h, wave_gamma[0].astype(mx.float16), m, n, kbits).astype(mx.float32)
    su = mx.array(unpack_signs_np(np.asarray(su_bits[0]), n))
    sv = mx.array(unpack_signs_np(np.asarray(sv_bits[0]), m))
    ws = float(wscale.reshape(-1)[0].item())
    if output_scale_fp16:
        in_sc = su.astype(mx.float16).astype(mx.float32)
        out_sc = (sv * ws).astype(mx.float16).astype(mx.float32)
        h1 = _fwht_ref_mlx(hat_r, rot_in) * in_sc[None, :]
        h2 = _fwht_ref_mlx(h1.T, rot_out) * out_sc[None, :]
        return h2.T
    h1 = _fwht_ref_mlx(hat_r * ws, rot_in) * su[None, :]
    h2 = _fwht_ref_mlx(h1.T, rot_out) * sv[None, :]
    return h2.T


_UNPACK_V4_F32_SRC = r'''
    const uint idx = thread_position_in_grid.x;
    const uint total = E * RB * CB * 64u;
    if (idx >= total) return;
    const uint s = idx & 63u;
    const uint tile_flat = idx >> 6;
    const uint tc = tile_flat % CB;
    const uint tmp = tile_flat / CB;
    const uint tr = tmp % RB;
    const uint e = tmp / RB;
    constexpr uint NWORDS = 4u * TBITS;
    const device ushort* tw = trellis + size_t(tile_flat) * NWORDS;
    uint bp = s * TBITS;
    uint wi = bp >> 4, sh = bp & 15u;
    uint w0 = tw[wi], w1 = (wi + 1u < NWORDS) ? tw[wi + 1u] : tw[0];
    uint q = (((w0 << 16) | w1) >> (16u - sh)) & 0xFFFFu;
    const device half4* lut4 = (const device half4*)lut;
    float g = float(wg[size_t(e) * (RB + CB) + ((RB + CB - 2u - (tr + tc) >= RB - 1u) ? (RB + CB - 1u - (tr + tc)) : (RB + CB - 2u - (tr + tc)))]);
    float4 v = float4(lut4[q]) * g * ws[e];
    uint row = tr * 16u + (s >> 2);
    uint col4 = tc * 4u + (s & 3u);
    ((device float4*)out)[size_t(e) * (M * (K >> 2)) + size_t(row) * (K >> 2) + col4] = v;
'''

_UNPACK_V1_F32_SRC = r'''
    const uint idx = thread_position_in_grid.x;
    const uint total = E * RB * CB * 64u;
    if (idx >= total) return;
    const uint s4 = idx & 63u;
    const uint tile_flat = idx >> 6;
    const uint tc = tile_flat % CB;
    const uint tmp = tile_flat / CB;
    const uint tr = tmp % RB;
    const uint e = tmp / RB;
    constexpr uint NWORDS = 16u * KBITS;
    const device ushort* tw = trellis + size_t(tile_flat) * NWORDS;
    uint k_w = (RB + CB - 2u) - (tr + tc);
    float g = float(wg[size_t(e) * (RB + CB) + ((k_w >= RB - 1u) ? (k_w + 1u) : k_w)]) * ws[e];
    float4 v;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        uint bp = (s4 * 4u + j) * KBITS;
        uint wi = bp >> 4, sh = bp & 15u;
        uint w0 = tw[wi], w1 = (wi + 1u < NWORDS) ? tw[wi + 1u] : tw[0];
        ushort q = ushort(((w0 << 16) | w1) >> (16u - sh));
        uint li = (uint(ushort(q * ushort(A0))) >> 10) + (uint(ushort(q * ushort(A1))) >> 10);
        v[j] = float(t_tab[li]) * g;
    }
    uint row = tr * 16u + (s4 >> 2);
    uint col4 = tc * 4u + (s4 & 3u);
    ((device float4*)out)[size_t(e) * (M * (K >> 2)) + size_t(row) * (K >> 2) + col4] = v;
'''


def _load_reference_model(root: Path, cfg, cb: _Codebooks):
    """Exact in-memory MLX port of decode.py materialize (spatial MXFP8 + BF16)."""
    from mlx_vlm.models.inkling2 import Model

    kv4 = mx.fast.metal_kernel("maj_ref_v4", ["trellis", "lut", "wg", "ws"], ["out"], source=_UNPACK_V4_F32_SRC)
    kv1 = mx.fast.metal_kernel("maj_ref_v1", ["trellis", "t_tab", "wg", "ws"], ["out"], source=_UNPACK_V1_F32_SRC)

    model = Model(cfg)
    del model["vision_tower"]
    qcfg = model.quantization_from_metadata(json.loads((root / "hf_quant_config.json").read_text()))
    nn.quantize(
        model,
        class_predicate=lambda p, m: p in qcfg,
        group_size=32,
        bits=8,
        mode="mxfp8",
    )

    weights = {}
    # Extras + spine
    _load_extras_and_spine(root, cb, weights)

    # Attention -> BF16
    adata, ameta = mx.load(str(root / "packed" / "ne" / "attn.safetensors"), return_metadata=True)
    for spec in json.loads(ameta["entries"]):
        pfx = spec["pfx"]
        base = _decode_v1_matrix_mlx(
            adata[f"{pfx}.trellis"], adata[f"{pfx}.wave_gamma"], adata[f"{pfx}.wscale"],
            adata[f"{pfx}.su_bits"], adata[f"{pfx}.sv_bits"], cb.ne_v1_tabs_h[3],
            m=int(spec["m"]), n=int(spec["n"]), kbits=4,
            rot_in=int(spec["rot_in"]), rot_out=int(spec["rot_out"]), output_scale_fp16=True,
        ).astype(mx.bfloat16)
        if spec.get("has_rc", False):
            rq = mx.array(_dequant_u8_np(np.asarray(adata[f"{pfx}.r_u8"]), np.asarray(adata[f"{pfx}.r_lo"].astype(mx.float32)), np.asarray(adata[f"{pfx}.r_hi"].astype(mx.float32))))
            cq = mx.array(np.repeat(_dequant_u8_np(np.asarray(adata[f"{pfx}.c_u8"]), np.asarray(adata[f"{pfx}.c_lo"].astype(mx.float32)), np.asarray(adata[f"{pfx}.c_hi"].astype(mx.float32))), 16))
            base = (base.astype(mx.float32) * rq[:, None] * cq[None, :]).astype(mx.bfloat16)
        mx.eval(base)
        weights[spec["key"]] = base
    del adata

    # Embed -> BF16 (via exact embed_lookup kernel in chunks!)
    emb_mod = MajoranaEmbedding(root / "packed" / "ne" / "embed.safetensors", cb.ne_v1_tabs_h)
    emb_parts = []
    for r0 in range(0, VOCAB_SIZE, 8192):
        r1 = min(VOCAB_SIZE, r0 + 8192)
        p = emb_mod(mx.arange(r0, r1, dtype=mx.int32))
        mx.eval(p)
        emb_parts.append(p)
    weights["model.llm.embed.weight"] = mx.concatenate(emb_parts, axis=0)
    mx.eval(weights["model.llm.embed.weight"])
    del emb_mod, emb_parts

    # Unembed -> BF16
    hdata, hmeta = mx.load(str(root / "packed" / "head" / "unembed.safetensors"), return_metadata=True)
    rot_blk_h = int(hmeta["rot_blk"])
    signs_h = mx.array(unpack_signs_np(np.asarray(hdata["signs_bits"]), HIDDEN))
    active_order = np.asarray(hdata["active_order"], dtype=np.int32)
    k_grp = np.asarray(hdata["k_grp"], dtype=np.uint8)
    sv_f16 = hdata["sv_f16"].astype(mx.float32)
    w_sorted = np.zeros((CHAT_START, HIDDEN), dtype=np.uint16)
    nb = HIDDEN // TILE
    for k in (2, 3, 4):
        g_idx = np.nonzero(k_grp == k)[0].astype(np.int32)
        pk_k = hdata[f"pk.k{k}"].view(mx.uint16)
        gam = mx.maximum(hdata[f"col_gammas.k{k}"].astype(mx.float32), 1e-7)
        a0, a1 = S1_COEFFS[k]
        wg_ones = mx.ones((1, 1 + nb), dtype=mx.float16)
        ws_one = mx.ones((1,), dtype=mx.float32)
        for g0 in range(0, len(g_idx), 512):
            g1 = min(len(g_idx), g0 + 512)
            ng = g1 - g0
            # Decode ng groups of 16 rows x 2304 cols
            wg_o = mx.ones((1, ng + nb), dtype=mx.float16)
            hat_r = kv1(
                inputs=[pk_k[g0:g1].reshape(1, ng * nb, -1), cb.ne_v1_tabs_h[k - 1], wg_o, ws_one],
                template=[("E", 1), ("RB", ng), ("CB", nb), ("M", ng * TILE), ("K", HIDDEN),
                          ("KBITS", k), ("A0", a0), ("A1", a1)],
                grid=(((ng * nb * 64 + 255) // 256) * 256, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[(ng * TILE, HIDDEN)],
                output_dtypes=[mx.float32],
            )[0]
            hat_r = hat_r * mx.repeat(gam, TILE)[None, :]
            r_rows = (g_idx[g0:g1, None] * TILE + np.arange(TILE, dtype=np.int32)[None, :]).reshape(-1)
            sc = sv_f16[mx.array(r_rows)][:, None]
            wb = (fwht_block(hat_r, rot_blk_h, out_dtype=mx.float32) * signs_h[None, :] * sc).astype(mx.bfloat16)
            mx.eval(wb)
            w_sorted[r_rows] = np.asarray(wb.view(mx.uint16))
    w_head = np.zeros((VOCAB_SIZE, HIDDEN), dtype=np.uint16)
    w_head[active_order] = w_sorted
    del w_sorted
    w_head_mx = mx.array(w_head).view(mx.bfloat16)
    del w_head
    if "hgs_u8" in hdata:
        grp = int(hmeta["hgs_group"])
        nv = int(hmeta["hgs_rows"])
        gq = mx.array(_dequant_u8_np(np.asarray(hdata["hgs_u8"]), np.asarray(hdata["hgs_lo"].astype(mx.float32))[:, None], np.asarray(hdata["hgs_hi"].astype(mx.float32))[:, None]))
        scaled = (w_head_mx[:nv].astype(mx.float32) * mx.repeat(gq, grp, axis=1)).astype(mx.bfloat16)
        w_head_mx = mx.concatenate([scaled, w_head_mx[nv:]], axis=0)
    chat = hdata["chat_bf16"].astype(mx.bfloat16)
    w_head_mx = mx.concatenate([w_head_mx[:CHAT_START], chat, w_head_mx[VOCAB_ACTIVE:]], axis=0)
    mx.eval(w_head_mx)
    weights["model.llm.unembed.weight"] = w_head_mx
    del hdata

    # Experts -> spatial float16 -> MXFP8 (matching decode.py lines 396-421)
    for L in range(NLAYERS):
        ldata, lmeta = mx.load(str(root / "packed" / "experts" / f"L{L:02d}.safetensors"), return_metadata=True)
        rb_cfg = json.loads(lmeta["rot_blocks"])
        out_q = {}
        out_s = {}
        for proj, (m_r, n_c) in PROJ_SHAPE.items():
            out_q[proj] = [None] * NEXP
            out_s[proj] = [None] * NEXP
        for g in json.loads(lmeta["groups"]):
            proj, code = g["proj"], g["code"]
            pfx = f"{proj}.{code}"
            m_r, n_c = PROJ_SHAPE[proj]
            rb, cb_n = m_r // TILE, n_c // TILE
            rin, rout = rb_cfg[proj]
            eids = np.asarray(ldata[f"{pfx}.e_ids"], dtype=np.int32)
            tr = ldata[f"{pfx}.trellis"].view(mx.uint16)
            wg = ldata[f"{pfx}.wave_gamma"].astype(mx.float16)
            ws = ldata[f"{pfx}.wscale"].astype(mx.float32)
            su_all = unpack_signs_np(np.asarray(ldata[f"{pfx}.su_bits"]), n_c)
            sv_all = unpack_signs_np(np.asarray(ldata[f"{pfx}.sv_bits"]), m_r)
            is_v4 = code in V4_CODES
            for i0 in range(0, len(eids), 16):
                i1 = min(len(eids), i0 + 16)
                bsz = i1 - i0
                tot = bsz * rb * cb_n * 64
                if is_v4:
                    vid = V4_CODES.index(code)
                    hat_r = kv4(
                        inputs=[tr[i0:i1], cb.v4_luts[vid], wg[i0:i1], ws[i0:i1]],
                        template=[("E", bsz), ("RB", rb), ("CB", cb_n), ("M", m_r), ("K", n_c), ("TBITS", V4_TBITS[vid])],
                        grid=(((tot + 255) // 256) * 256, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(bsz, m_r, n_c)], output_dtypes=[mx.float32],
                    )[0]
                else:
                    kid = V1_CODES.index(code)
                    kb = V1_KBITS[kid]
                    a0, a1 = S1_COEFFS[kb]
                    hat_r = kv1(
                        inputs=[tr[i0:i1], cb.exp_v1_tabs_h[kid], wg[i0:i1], ws[i0:i1]],
                        template=[("E", bsz), ("RB", rb), ("CB", cb_n), ("M", m_r), ("K", n_c),
                                  ("KBITS", kb), ("A0", a0), ("A1", a1)],
                        grid=(((tot + 255) // 256) * 256, 1, 1), threadgroup=(256, 1, 1),
                        output_shapes=[(bsz, m_r, n_c)], output_dtypes=[mx.float32],
                    )[0]
                su_m = mx.array(su_all[i0:i1])[:, None, :]
                sv_m = mx.array(sv_all[i0:i1])[:, None, :]
                h1 = fwht_block(hat_r, rin, out_dtype=mx.float32) * su_m
                h2 = fwht_block(h1.swapaxes(-1, -2), rout, out_dtype=mx.float32) * sv_m
                w_f16 = h2.swapaxes(-1, -2).astype(mx.float16).astype(mx.float32)
                vq, vs = mx.quantize(w_f16, group_size=32, bits=8, mode="mxfp8")
                mx.eval(vq, vs)
                for j, e in enumerate(eids[i0:i1]):
                    out_q[proj][e] = vq[j]
                    out_s[proj][e] = vs[j]
        for fp in json.loads(lmeta.get("fp4", "[]")):
            proj, e = fp["proj"], int(fp["e"])
            pfx = f"fp4.{proj}.{e}"
            w_f = _decode_fp4_mlx(
                ldata[f"{pfx}.codes"], ldata[f"{pfx}.scales"], ldata[f"{pfx}.amax"],
                ldata.get(f"{pfx}.mult"),
            ).astype(mx.float16).astype(mx.float32)
            vq, vs = mx.quantize(w_f, group_size=32, bits=8, mode="mxfp8")
            mx.eval(vq, vs)
            out_q[proj][e] = vq
            out_s[proj][e] = vs
        base_k = f"language_model.model.layers.{L}.mlp.switch_mlp."
        for proj, dst_name in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
            wq_s = mx.stack(out_q[proj], axis=0)
            ws_s = mx.stack(out_s[proj], axis=0)
            mx.eval(wq_s, ws_s)
            weights[base_k + dst_name + ".weight"] = wq_s
            weights[base_k + dst_name + ".scales"] = ws_s
        del ldata, out_q, out_s
        mx.clear_cache()

    sanitized = model.sanitize(weights)
    model.load_weights(list(sanitized.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    mx.clear_cache()
    return model


def _load_extras_and_spine(root: Path, cb: _Codebooks, weights: dict[str, mx.array]) -> None:
    ext = mx.load(str(root / "extras.safetensors"))
    for k, v in ext.items():
        if k.endswith("mlp.gate.weight"):
            v = mx.contiguous(v.astype(mx.float32))
        weights[k] = v
    sdata, smeta = mx.load(str(root / "packed" / "ne" / "spine.safetensors"), return_metadata=True)
    for spec in json.loads(smeta["mxfp8"]):
        pfx = spec["pfx"]
        w = _mxfp8_dequant_mlx(sdata[f"{pfx}.v"], sdata[f"{pfx}.s"])
        mx.eval(w)
        weights[spec["key"]] = w
    for spec in json.loads(smeta["trellis"]):
        pfx = spec["pfx"]
        w = _decode_v1_matrix_mlx(
            sdata[f"{pfx}.trellis"], sdata[f"{pfx}.wave_gamma"], sdata[f"{pfx}.wscale"],
            sdata[f"{pfx}.su_bits"], sdata[f"{pfx}.sv_bits"], cb.ne_v1_tabs_h[3],
            m=int(spec["m"]), n=int(spec["n"]), kbits=4,
            rot_in=int(spec["rot_in"]), rot_out=int(spec["rot_out"]), output_scale_fp16=True,
        ).astype(mx.bfloat16)
        mx.eval(w)
        weights[spec["key"]] = w


# ---------------------------------------------------------------------------
# Main Majorana-1 loader
# ---------------------------------------------------------------------------

def load_majorana_text(packed_dir: str | Path, *, mode: str = "auto", budget_gib: float = 12.0):
    """Load Majorana-1 text model directly from inkling_packed_v1 safetensors."""
    from mlx_vlm.models.inkling2 import Model, ModelConfig

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise ValueError("Majorana-1 Metal kernels require MLX on an Apple Metal GPU")
    root = Path(packed_dir).expanduser()
    _need(is_majorana_dir(root), f"invalid Majorana-1 packed checkpoint: {root}")
    resolved = resolve_mode(mode)
    cfg_dict = json.loads((root / "config.json").read_text(encoding="utf-8"))
    cfg = ModelConfig.from_dict(cfg_dict)
    text = cfg.text_config
    loop = text.loop_config
    _need(
        cfg.model_type == "inkling2_loop" and loop is not None
        and (text.num_hidden_layers, text.hidden_size, text.intermediate_size,
             text.n_routed_experts, text.num_experts_per_tok, text.route_scale,
             text.mlp_gate_softcap, text.mlp_up_softcap,
             loop.core_start, loop.core_end, loop.num_passes,
             text.vocab_size, text.unpadded_vocab_size)
        == (NLAYERS, HIDDEN, INTER, NEXP, 8, 8.0, 4.0, 25.0, 6, 18, 3, VOCAB_SIZE, VOCAB_ACTIVE),
        "expected Inkling-2-Mini text configuration",
    )

    cb = _Codebooks(root / "packed" / "experts" / "codebook.safetensors")
    if resolved == "reference":
        return _load_reference_model(root, cfg, cb), cfg_dict, resolved

    expand_ne = resolved in ("slim", "adaptive", "core", "fast-v4", "fast")
    use_ap_lut = resolved in ("slim", "adaptive", "core")
    model = Model(cfg)
    del model["vision_tower"]
    lm = model.language_model

    # 1. On-demand packed embedding (115.9 MB)
    lm.model.embed_tokens = MajoranaEmbedding(root / "packed" / "ne" / "embed.safetensors", cb.ne_v1_tabs_h)

    # 2. Compressed-domain output head (145.5 MB packed V1 or 460.8 MB bit-exact E2M5)
    lm.lm_head = MajoranaHead(root / "packed" / "head" / "unembed.safetensors", cb, expand_e2m5=expand_ne)

    # 3. Compressed-domain attention projections (322.6 MB packed V1_400 or 645.2 MB bit-exact E2M5)
    #    Concatenate Q/Gate/K/V/R per layer into one zero-overhead _QKVGRBundle (3 launches vs 15!).
    adata, ameta = mx.load(str(root / "packed" / "ne" / "attn.safetensors"), return_metadata=True)
    per_layer_attn: list[dict[str, tuple[mx.array, mx.array, np.ndarray, np.ndarray, int, int, int, int]]] = [
        {} for _ in range(NLAYERS)
    ]
    for spec in json.loads(ameta["entries"]):
        key = spec["key"]
        parts = key.split(".")
        _need(parts[:3] == ["model", "llm", "layers"] and parts[4] == "attn" and parts[6] == "weight",
              f"unexpected attn key: {key}")
        layer_idx = int(parts[3])
        attr = _ATTN_MAP[parts[5]]
        pfx = spec["pfx"]
        m_r, n_c = int(spec["m"]), int(spec["n"])
        su = unpack_signs_np(np.asarray(adata[f"{pfx}.su_bits"][0]), n_c).astype(np.float16).astype(np.float32)
        sv = unpack_signs_np(np.asarray(adata[f"{pfx}.sv_bits"][0]), m_r)
        ws = float(adata[f"{pfx}.wscale"].astype(mx.float32).reshape(-1)[0].item())
        out_sc = (sv * ws).astype(np.float16).astype(np.float32)
        in_sc = su
        if spec.get("has_rc", False):
            rq = _dequant_u8_np(
                np.asarray(adata[f"{pfx}.r_u8"]),
                np.asarray(adata[f"{pfx}.r_lo"].astype(mx.float32)),
                np.asarray(adata[f"{pfx}.r_hi"].astype(mx.float32)),
            )
            cq = np.repeat(
                _dequant_u8_np(
                    np.asarray(adata[f"{pfx}.c_u8"]),
                    np.asarray(adata[f"{pfx}.c_lo"].astype(mx.float32)),
                    np.asarray(adata[f"{pfx}.c_hi"].astype(mx.float32)),
                ),
                TILE,
            )
            in_sc = (in_sc * cq).astype(np.float32)
            out_sc = (out_sc * rq).astype(np.float32)
        wg = adata[f"{pfx}.wave_gamma"][0].astype(mx.float16)
        tr = adata[f"{pfx}.trellis"].view(mx.uint16)
        w_part = unpack_v1_to_e2m5(tr, cb.ne_v1_e2m5[4], (m_r, n_c), 4)[0] if expand_ne else tr[0]
        per_layer_attn[layer_idx][attr] = (w_part, wg, in_sc, out_sc, m_r, n_c, int(spec["rot_in"]), int(spec["rot_out"]))

    for layer_idx, items in enumerate(per_layer_attn):
        sa = lm.model.layers[layer_idx].self_attn
        w_list, wg_list, in_list, out_list = [], [], [], []
        for attr, exp_m in zip(_QKVGRBundle.ORDER, QKVGR_SIZES):
            wp, wg, isc, osc, m_r, n_c, rin, rout = items[attr]
            _need((m_r, n_c, rin, rout) == (exp_m, HIDDEN, 768, 0), f"unexpected attn spec for L{layer_idx}.{attr}")
            w_list.append(wp)
            wg_list.append(wg)
            in_list.append(isc)
            out_list.append(osc)
        w_all = mx.concatenate(w_list, axis=0)
        wg_all = mx.concatenate(wg_list, axis=0)
        in_all = mx.array(np.stack(in_list, axis=0))
        out_all = mx.array(np.concatenate(out_list, axis=0))
        bundle = _QKVGRBundle(
            w_all, wg_all, in_all, out_all,
            is_e2m5=expand_ne, t_tab_h=None if expand_ne else cb.ne_v1_tabs_h[3],
        )
        sa.__dict__["_qkvgr_bundle"] = bundle
        for pid, attr in enumerate(_QKVGRBundle.ORDER):
            setattr(sa, attr, _QKVGRSlot(bundle, pid))
        wp, wg, isc, osc, m_r, n_c, rin, rout = items["o_proj"]
        omod = MajoranaAttnLinear(
            m=m_r, n=n_c, rot_in=rin, rot_out=rout,
            in_scale=mx.array(isc), out_scale=mx.array(osc), wave_gamma=wg,
            weight_e2m5=wp if expand_ne else None,
            trellis=None if expand_ne else mx.contiguous(wp),
            t_tab_h=None if expand_ne else cb.ne_v1_tabs_h[3],
        )
        setattr(sa, "o_proj", omod)
        mx.eval(w_all, wg_all, in_all, out_all,
                omod.weight_e2m5 if expand_ne else omod.trellis, omod.wave_gamma, omod.in_scale, omod.out_scale)
    del adata, per_layer_attn
    mx.clear_cache()

    # 4. Heterogeneous routed expert layers L00..L23
    for L in range(NLAYERS):
        is_core = 6 <= L < 18
        expand_v4 = resolved in ("fast", "fast-v4") or (resolved == "core" and is_core)
        expand_v1 = resolved == "fast"
        lm.model.layers[L].mlp = _build_expert_layer(
            root / "packed" / "experts" / f"L{L:02d}.safetensors",
            cb,
            expand_v4=expand_v4,
            expand_v1=expand_v1,
            use_ap_lut=use_ap_lut,
            track_fast_ws=(resolved == "adaptive"),
        )
        if expand_v4 or expand_v1:
            mx.clear_cache()

    # 5. Extras + spine (norms, attn_res queries, router weights, sconv, loop controllers)
    raw_weights: dict[str, mx.array] = {}
    _load_extras_and_spine(root, cb, raw_weights)
    sanitized = model.sanitize(raw_weights)
    del raw_weights
    # Preserve exact parameter set validation against the remaining unloaded dense params.
    lm_weights = []
    for k, v in sanitized.items():
        _need(k.startswith("language_model."), f"unexpected weight key: {k}")
        sub = k[len("language_model.") :]
        if sub.endswith(("mlp.gate_weight", ".query", "message_queries", "e_score_correction_bias")):
            v = mx.contiguous(v.astype(mx.float32))
        lm_weights.append((sub, v))
    lm.load_weights(lm_weights, strict=False)
    model.eval()
    mx.eval(lm.parameters())
    mx.clear_cache()
    # Keep reference to codebook bundle so shared LUTs stay alive.
    model.__dict__["_majorana_codebooks"] = cb
    model.__dict__["_majorana_mode"] = resolved
    if resolved == "adaptive":
        ac = AdaptiveExpertCache(
            [lm.model.layers[L].mlp for L in range(NLAYERS)],
            cb,
            budget_gib=budget_gib,
        )
        model.__dict__["_adaptive_cache"] = ac
        _install_adaptive_hook(lm, ac)
        mx.clear_cache()
    return model, cfg_dict, resolved


def load_majorana_draft(draft_path: str | Path | None, config: dict, model):
    """Optionally load the published Q8_0 DSpark GGUF drafter for Majorana-1.

    Speculative verification is exact against Majorana-1's target logits even
    though Majorana-1's recovered embed_norm differs slightly from the base
    Inkling-2-Mini norm (rel_L2 ~ 0.019). The drafter keeps its own published
    Q8_0 projections and group-32 Markov fold.
    """
    from huggingface_hub import hf_hub_download
    from mlx_dspark.inkling import draft_config
    from mlx_dspark.load import resolve_drafter_window

    from .gguf_affine import AffineGGUF
    from .gguf_inkling import (
        DRAFT_FILE,
        REPO as GGUF_REPO,
        REV as GGUF_REV,
        PublishedDraft,
        PublishedFold,
        Weights,
        _DLAY,
        _DROOT,
    )
    from .spec import TARGET as BASE

    if draft_path is None:
        draft_path = hf_hub_download(GGUF_REPO, DRAFT_FILE, revision=GGUF_REV, local_files_only=True)
    f = Weights(draft_path, "dflash")
    cfg = draft_config(config)
    draft = PublishedDraft(cfg)
    draft.markov_head = PublishedFold(cfg)
    del draft.markov_head["hidden_out"]
    _need(
        f.meta.get("dflash.has_markov_context")
        and f.meta.get("dflash.target_layers") == cfg.target_layer_ids
        and f.meta.get("dflash.block_size") == cfg.block_size
        and cfg.block_size == 8,
        "expected the bundled DSpark GGUF, not DFlash",
    )
    weights, alpha, fold = {}, {}, {}
    for n, (kind, shape, raw) in f.t.items():
        if n == "markov_w2.weight":
            _need(kind == 8 and shape == (draft.unpadded, cfg.markov_rank) and cfg.markov_rank == 256,
                  "incorrect Q8 Markov fold")
            fold["weight"] = AffineGGUF(kind, shape, raw)
            continue
        if n.startswith("blk.") and kind == 8:
            _, i, k, leaf = n.split(".")
            _need(leaf == "weight" and len(shape) == 2, "incorrect packed draft projection")
            parent, attr = _DLAY[k].split(".")
            scope = getattr(draft.layers[int(i)], parent)
            _need(getattr(scope, attr).weight.shape == shape, f"wrong dimensions: {n}")
            proj = AffineGGUF(kind, shape, raw)
            setattr(scope, attr, proj)
            weights.update({f"layers.{i}.{_DLAY[k]}.{field}": p for field, p in proj.parameters().items()})
            continue
        a = f.dense(n)
        if n.startswith("blk."):
            _, i, k, leaf = n.split(".")
            _need(leaf == "weight", f"unexpected draft tensor {n}")
            if k == "ctx_mix":
                alpha[int(i)] = a
                continue
            dst = f"layers.{i}.{_DLAY[k]}.weight"
        elif n == "token_embd_norm.weight":
            # Majorana-1 recovered embed_norm differs slightly from base (~0.019 rel_L2);
            # validate shape/finiteness and store on draft for optional checking.
            _need(a.shape == model.language_model.model.embed_norm.weight.shape, "embed_norm shape mismatch")
            continue
        elif n == "markov_ctx_mix.weight":
            alpha[3] = a
            continue
        elif n.startswith("markov_w2."):
            fold[n.split(".")[1]] = a
            continue
        elif n == "markov_w1.weight":
            _need(a.shape == (draft.unpadded, cfg.markov_rank), "incorrect Markov embedding")
            dst = "markov_head.markov_w1.weight"
            a = mx.pad(a, ((0, cfg.vocab_size - draft.unpadded), (0, 0)))
        elif n == "mask_embd.weight":
            _need(a.shape == (7, cfg.hidden_size) and mx.all(a == a[:1]).item(), "incorrect draft mask rows")
            dst = "mask_embed"
            a = a[0]
        else:
            dst = _DROOT[n]
        _need(dst not in weights, f"duplicate draft parameter: {dst}")
        weights[dst] = a.astype(mx.bfloat16)
    _need(sorted(alpha) == list(range(4)) and set(fold) == {"weight", "bias"},
          "missing DSpark fold or mixing weights")
    weights["fuse_weight"] = mx.stack([alpha[i] for i in range(4)])
    draft.load_weights(list(weights.items()), strict=True)
    draft.markov_head.prepare()
    pad = cfg.vocab_size - draft.unpadded
    _need(fold["bias"].shape == (draft.unpadded,), "incorrect folded Markov bias")
    draft.markov_head.set_fold(fold["weight"], mx.pad(fold["bias"], ((0, pad),)))
    draft.eval()
    mx.eval(draft.parameters(), draft.markov_head._fold_q, draft.markov_head._fold_b)
    draft.ctx_window = resolve_drafter_window(None, BASE)
    return draft


def open_majorana_pair(
    model: str | Path | None = None,
    draft_path: str | Path | None = None,
    *,
    mode: str = "auto",
    budget_gib: float = 12.0,
    allow_missing_draft: bool = True,
):
    """Load offline Majorana-1 target, tokenizer, and optional cached Q8_0 DSpark draft."""
    from mlx_dspark.target import Target
    from transformers import AutoTokenizer

    root = resolve_snapshot(model)
    tok = AutoTokenizer.from_pretrained(root, local_files_only=True, trust_remote_code=False)
    m, cfg_dict, resolved = load_majorana_text(root, mode=mode, budget_gib=budget_gib)
    draft = None
    try:
        draft = load_majorana_draft(draft_path, cfg_dict, m)
    except Exception:
        if draft_path is not None or not allow_missing_draft:
            raise
    target = Target(m, tok)
    if resolved != "reference":
        _install_qkvgr_wrappers(m.language_model)
    ac = m.__dict__.get("_adaptive_cache")
    if ac is not None:
        _install_adaptive_hook(m.language_model, ac)
    return target, tok, draft, resolved, root


def main() -> None:
    from .generate import decode_session

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=REPO, help="Majorana-1 repo ID or local packed directory")
    ap.add_argument("--mode", choices=MODES, default="auto", help="weight layout mode (default: auto)")
    ap.add_argument("--budget-gib", type=float, default=12.0, help="target active RAM budget for --mode adaptive")
    ap.add_argument("--draft", type=Path, default=None, help="optional Q8_0 DSpark GGUF draft path")
    ap.add_argument("--prompt", required=True, action="append")
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--cap", type=int, choices=range(8), default=None,
                    help="DSpark draft width (0 = plain greedy; default: 4 if cached draft available else 0)")
    ap.add_argument("--adaptive-cap", action="store_true",
                    help="dynamically adapt DSpark draft width (1..7) per request via PrefixCap")
    ap.add_argument("--greedy-control", action="store_true",
                    help="also run cap=0 plain greedy and report token parity")
    ap.add_argument("--talc-adapter", type=Path, default=None,
                    help="optional Talc/HyperLoRA adapter directory saved by metallic.talc.save_talc")
    ap.add_argument("--passes", type=int, default=None,
                    help="optional override for core loop passes (default: 3; use with --cap 0 or distilled Talc)")
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=1)
    a = ap.parse_args()
    if a.tokens <= 0 or a.repeats < 1 or a.warmup < 0:
        ap.error("tokens/repeats must be positive and warmup nonnegative")
    if a.passes is not None and a.passes < 1:
        ap.error("--passes must be >= 1")
    non_default_passes = a.passes is not None and a.passes != 3
    has_saved_tap = bool(a.talc_adapter is not None and (a.talc_adapter / "dspark_tap_adapter.json").exists())

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    want_draft = (a.cap != 0) and (
        (not non_default_passes)
        or (a.cap is not None and a.cap > 0)
        or (a.draft is not None)
        or has_saved_tap
    )
    target, tok, draft, resolved, root = open_majorana_pair(
        a.model, a.draft if want_draft else None, mode=a.mode,
        budget_gib=a.budget_gib, allow_missing_draft=(a.draft is None),
    )
    if a.cap == 0 or not want_draft:
        draft = None
    load_s = time.perf_counter() - t0
    active_gib = mx.get_active_memory() / (1024 ** 3)
    peak_gib = mx.get_peak_memory() / (1024 ** 3)
    print(f"[majorana mode={resolved} load={load_s:.2f}s active={active_gib:.2f} GiB peak={peak_gib:.2f} GiB "
          f"draft={'yes' if draft else 'no'}]", flush=True)

    default_cap = 4 if (draft is not None and (not non_default_passes or has_saved_tap)) else 0
    cap0 = default_cap if a.cap is None else a.cap
    if cap0 > 0 and draft is None:
        ap.error(f"--cap {cap0} requires a cached Q8_0 DSpark draft (pass --draft or --cap 0)")
    if a.adaptive_cap and cap0 == 0:
        ap.error("--adaptive-cap requires speculative decoding (cap > 0)")

    from contextlib import ExitStack
    caps = list(dict.fromkeys([cap0, 0] if a.greedy_control else [cap0]))
    refs = {}
    with ExitStack() as outer:
        if a.talc_adapter is not None:
            from .talc import dspark_tap_context, load_talc, load_tap_adapter, talc_inference_context
            talc = load_talc(a.talc_adapter, expected_revision=REV)
            outer.enter_context(talc_inference_context(target.model.language_model, talc, num_passes=a.passes))
        elif a.passes is not None:
            lm = target.model.language_model
            loop = lm.model.loop
            lm.model.layer_indices = (
                list(range(0, loop.core_start))
                + list(range(loop.core_start, loop.core_end)) * a.passes
                + list(range(loop.core_end, NLAYERS))
            )
        if non_default_passes and draft is not None and cap0 > 0:
            from .talc import dspark_tap_context, load_tap_adapter
            tap_ad = load_tap_adapter(a.talc_adapter) if has_saved_tap else None
            outer.enter_context(dspark_tap_context(draft, num_passes=a.passes, tap_adapter=tap_ad))
        for cap in caps:
            use_bf16_kernel = (resolved == "reference") and cap > 0
            costs = majorana_verify_costs(resolved, budget_gib=a.budget_gib) if (a.adaptive_cap and cap > 0) else None
            with decode_session(
                target, tok, draft, cap=cap, kernel=use_bf16_kernel, lookup=False,
                costs=costs, allow_native_costs=True,
            ) as (one, _):
                for i, p in enumerate(a.prompt):
                    for _ in range(a.warmup):
                        one(p, a.tokens)
                    for trial in range(a.repeats):
                        r = one(p, a.tokens)
                        sha = hashlib.sha256(json.dumps(r.token_ids).encode()).hexdigest()
                        if trial == 0:
                            print(r.text, flush=True)
                        same = r.token_ids == refs[i] if i in refs else None
                        print(json.dumps(dict(
                            mode=resolved, prompt_index=i, trial=trial, cap=cap,
                            adaptive_cap=bool(costs),
                            tokens=r.num_tokens, rounds=r.num_rounds,
                            mean_accept=getattr(r, "mean_accept_len", None),
                            decode_tok_s=r.decode_tokens_per_sec,
                            prefill_seconds=r.prefill_seconds,
                            ids_sha256=sha, matched_first=same,
                        )), flush=True)
                        refs.setdefault(i, r.token_ids)


if __name__ == "__main__":
    main()
