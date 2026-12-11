"""Talc & HyperLoRA modules (Phase 6) for looped quantized Majorana-1 backbones.

All modules are **strictly identity-initialized** (step-0 output equals the exact
frozen pretrained Majorana-1 checkpoint with zero numerical perturbation) and run
directly inside Majorana-1's Hadamard-rotated coordinate spaces so adapters reuse
the base model's FWHT transforms at zero extra transform cost.

Supported adapter families (``TalcConfig.adapter_type``):
- ``"none"``: frozen identity baseline.
- ``"static"``: shared low-rank rotated-domain LoRA across loop passes
  (controls for 1.716-bit quantization recovery).
- ``"loop"``: separate low-rank rotated-domain LoRA per loop pass ``p``
  (encourages pass specialization inside the looped core ``L06..L17``).
- ``"hyper_coeff"``: coefficient-based HyperLoRA generating per-token dynamic
  coefficients ``c(norm(h), pass_emb, layer_emb[, mem])`` over shared low-rank
  directions ``((x_rot @ U) * c) @ V`` (optionally sharing ``(U, V)`` across
  layers via ``share_basis=True``).
- ``"hyper_expert"``: ``hyper_coeff`` plus expert-conditioned coefficient
  HyperLoRA inside MoE ``gate``/``up`` rotated space over a shared cross-expert
  basis using compact per-expert embeddings ``E[128, d_e]``.

Optional architectural extensions (independently toggleable for controlled ablations):
- ``adapt_moe_shared``: shared-input rotated-domain MoE residual adapter reusing
  ``x_rot = H_768(su_gu * x)``.
- ``dynamic_router``: zero-init per-``(layer, pass)`` router bias + optional
  low-rank state-conditioned router logits delta.
- ``mem_dim > 0``: compact recurrent cross-loop latent state passed between
  passes of ``L06..L17`` (zero-init injection into prelude + fed into hypernet).
- ``dynamic_messages``: zero-init context-dependent query refinement and gating
  on top of Inkling's cross-loop message bank.
- ``ExitController``: lightweight pass-level adaptive looping / early-exit gate.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from .majorana import HIDDEN, INTER, NEXP, NLAYERS, REV

PROJ_DIMS: dict[str, tuple[int, int]] = {
    "q_proj": (HIDDEN, 3072),
    "gate_proj": (HIDDEN, 3072),
    "k_proj": (HIDDEN, 1024),
    "v_proj": (HIDDEN, 1024),
    "r_proj": (HIDDEN, 384),
    "o_proj": (3072, HIDDEN),
}

ADAPTER_TYPES = ("none", "static", "loop", "hyper_coeff", "hyper_expert")


@dataclass
class TalcConfig:
    adapter_type: str = "hyper_coeff"
    rank: int = 16
    alpha: float = 16.0
    targets: tuple[str, ...] = ("q_proj", "v_proj", "o_proj")
    core_only: bool = True
    layer_scope: str | None = None  # None -> core_only; else "core" | "core_coda" | "all"
    core_start: int = 6
    core_end: int = 18
    max_passes: int = 4
    hyper_hidden: int = 64
    hyper_emb_dim: int = 32
    hyper_tanh_cap: float = 2.0
    per_lp_bias: bool = False       # decomposed static c_bias[l, p] + bounded dynamic delta
    hyper_film: bool = False        # multiplicative FiLM (1 + tanh(cond @ w_film)) gating
    pass_feedback: bool = False     # condition core pass p>=1 on prev-pass core output bank[...,-1,:]
    prev_pass_rank: int = 16        # bottleneck rank for factorized prev-pass feedback projection
    ortho_init: bool = False        # exact thin-QR orthonormal basis initialization
    v_init_mode: str = "gauss"      # "gauss" (v1), "fan_out" (1/sqrt(out_dim), recommended), "small" (0.02), "zero_ones", "zero_pass_gate"
    v_init_std: float | None = None # optional explicit std for V in _SharedBasis
    hyper_norm: bool = False        # RMSNorm(silu(h)) + 1/sqrt(H) output scaling to prevent tanh saturation
    per_lp_head: bool = False       # dedicated W_out[layer, pass, H, C] fixing cross-layer basis alignment
    budget_cond: bool = False       # target pass-count k embedding for universal multi-k adapters
    share_basis: bool = False
    adapt_moe_shared: bool = False
    moe_rank: int = 16
    moe_scale: float | None = None  # optional override for shared MoE residual scale (avoids post-sv_d grad mismatch)
    expert_emb_dim: int = 16
    expert_rank: int = 8
    dynamic_router: bool = False
    router_rank: int = 0
    mem_dim: int = 0
    dynamic_messages: bool = False
    msg_rank: int = 16
    dtype: str = "float32"
    base_revision: str = REV
    seed: int = 0

    def __post_init__(self):
        if self.adapter_type not in ADAPTER_TYPES:
            raise ValueError(f"unsupported adapter_type={self.adapter_type!r}; expected one of {ADAPTER_TYPES}")
        self.targets = tuple(self.targets)
        for t in self.targets:
            if t not in PROJ_DIMS:
                raise ValueError(f"unsupported target projection {t!r}; expected subset of {tuple(PROJ_DIMS)}")

    @property
    def mx_dtype(self) -> mx.Dtype:
        return {"float32": mx.float32, "bfloat16": mx.bfloat16, "float16": mx.float16}[self.dtype]

    @property
    def scale(self) -> float:
        return float(self.alpha) / max(1, int(self.rank))

    @property
    def adapted_layers(self) -> list[int]:
        if self.layer_scope is not None:
            if self.layer_scope == "core":
                return list(range(self.core_start, self.core_end))
            if self.layer_scope == "core_coda":
                return list(range(self.core_start, NLAYERS))
            if self.layer_scope == "all":
                return list(range(NLAYERS))
            raise ValueError(f"unsupported layer_scope={self.layer_scope!r}; expected 'core', 'core_coda', or 'all'")
        if self.core_only:
            return list(range(self.core_start, self.core_end))
        return list(range(NLAYERS))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["targets"] = list(self.targets)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TalcConfig:
        kw = dict(d)
        if "targets" in kw:
            kw["targets"] = tuple(kw["targets"])
        return cls(**kw)


def _norm_f32(x: mx.array, eps: float = 1e-6) -> mx.array:
    return mx.fast.rms_norm(x.astype(mx.float32), None, eps)


class _LoRAPair(nn.Module):
    """Identity-initialized low-rank pair ``(x @ A) @ B * scale`` (``B = 0``)."""

    def __init__(self, in_dim: int, out_dim: int, rank: int, scale: float, dtype: mx.Dtype, key):
        super().__init__()
        std = 1.0 / math.sqrt(float(in_dim))
        self.a = (mx.random.normal((in_dim, rank), key=key) * std).astype(dtype)
        self.b = mx.zeros((rank, out_dim), dtype=dtype)
        self.scale = float(scale)

    def __call__(self, x: mx.array) -> mx.array:
        xf = x.astype(self.a.dtype)
        return ((xf @ self.a) @ self.b).astype(mx.float32) * self.scale


def _ortho_matrix(rows: int, cols: int, key, target_col_norm: float) -> mx.array:
    """Thin-QR orthonormal matrix with mutually orthogonal vectors (exact on CPU stream)."""
    if rows >= cols:
        g = mx.random.normal((rows, cols), key=key, dtype=mx.float32)
        q, r = mx.linalg.qr(g, stream=mx.cpu)
        d = mx.sign(mx.diag(r, stream=mx.cpu))
        q = q * mx.where(d == 0.0, 1.0, d)[None, :]
        return q * float(target_col_norm)
    g = mx.random.normal((cols, rows), key=key, dtype=mx.float32)
    q, r = mx.linalg.qr(g, stream=mx.cpu)
    d = mx.sign(mx.diag(r, stream=mx.cpu))
    q = q * mx.where(d == 0.0, 1.0, d)[None, :]
    return q.T * float(target_col_norm)


class _SharedBasis(nn.Module):
    """Non-zero orthonormal-scaled low-rank basis ``(U[in, R], V[R, out])`` for HyperLoRA.

    Because the hypernetwork emits ``c = 0`` at initialization, ``((x @ U) * c) @ V == 0``
    identically at step 0 while ``dc`` is **immediately non-zero on step 1**.
    """

    def __init__(self, in_dim: int, out_dim: int, rank: int, scale: float, dtype: mx.Dtype, k1, k2, *, ortho_init: bool = False, v_init_mode: str = "gauss", v_init_std: float | None = None):
        super().__init__()
        if ortho_init and rank <= min(in_dim, out_dim):
            self.u = _ortho_matrix(in_dim, rank, k1, 1.0).astype(dtype)
        else:
            self.u = (mx.random.normal((in_dim, rank), key=k1) * (1.0 / math.sqrt(float(in_dim)))).astype(dtype)
        if v_init_std is not None:
            std_v = float(v_init_std)
            self.v = (_ortho_matrix(rank, out_dim, k2, std_v * math.sqrt(float(out_dim))) if (ortho_init and rank <= min(in_dim, out_dim) and std_v > 0) else mx.random.normal((rank, out_dim), key=k2) * std_v).astype(dtype)
        elif v_init_mode in ("zero_ones", "zero_pass_gate"):
            self.v = mx.zeros((rank, out_dim), dtype=dtype)
        elif v_init_mode == "fan_out":
            # Balanced fan-out init: ||u_j|| == 1, ||v_j|| == 1 -> prevents frozen random V and matches LoRA scale!
            if ortho_init and rank <= min(in_dim, out_dim):
                self.v = _ortho_matrix(rank, out_dim, k2, 1.0).astype(dtype)
            else:
                self.v = (mx.random.normal((rank, out_dim), key=k2) * (1.0 / math.sqrt(float(out_dim)))).astype(dtype)
        elif v_init_mode == "small":
            if ortho_init and rank <= min(in_dim, out_dim):
                self.v = _ortho_matrix(rank, out_dim, k2, 0.02 * math.sqrt(float(out_dim))).astype(dtype)
            else:
                self.v = (mx.random.normal((rank, out_dim), key=k2) * 0.02).astype(dtype)
        elif ortho_init and rank <= min(in_dim, out_dim):
            self.v = _ortho_matrix(rank, out_dim, k2, math.sqrt(float(out_dim) / float(max(1, rank)))).astype(dtype)
        else:
            self.v = (mx.random.normal((rank, out_dim), key=k2) * (1.0 / math.sqrt(float(rank)))).astype(dtype)
        self.scale = float(scale)

    def apply(self, x: mx.array, coeffs: mx.array) -> mx.array:
        # x: [N, in_dim], coeffs: [N, rank]
        xf = x.astype(self.u.dtype)
        h = (xf @ self.u) * coeffs.astype(self.u.dtype)
        return (h @ self.v).astype(mx.float32) * self.scale


class _CoeffHyperNet(nn.Module):
    """Compact MLP mapping ``(norm(h), pass_emb, layer_emb[, mem, prev_pass, budget_k]) -> coeffs[N, total_rank]``.

    Final projection (and optional decomposed ``c_bias[l, p]``) is strictly
    zero-initialized so ``coeffs == 0`` at step 0.
    """

    def __init__(
        self,
        in_dim: int,
        hidden: int,
        out_dim: int,
        emb_dim: int,
        n_layers: int,
        n_passes: int,
        mem_dim: int,
        tanh_cap: float,
        dtype: mx.Dtype,
        key,
        *,
        per_lp_bias: bool = False,
        hyper_film: bool = False,
        pass_feedback: bool = False,
        prev_pass_rank: int = 16,
        budget_cond: bool = False,
        hyper_norm: bool = False,
        per_lp_head: bool = False,
    ):
        super().__init__()
        k1, k2, k3, k4, k5, k6, k7 = mx.random.split(key, 7)
        n_pslots = n_passes + 2
        self.w_x = (mx.random.normal((in_dim, hidden), key=k1) * (1.0 / math.sqrt(float(in_dim)))).astype(dtype)
        self.layer_emb = (mx.random.normal((n_layers, emb_dim), key=k2) * 0.1).astype(dtype)
        self.pass_emb = (mx.random.normal((n_pslots, emb_dim), key=k3) * 0.1).astype(dtype)
        self.w_cond = (mx.random.normal((2 * emb_dim + mem_dim, hidden), key=k4) * (1.0 / math.sqrt(float(max(1, 2 * emb_dim + mem_dim))))).astype(dtype)
        self.b_h = mx.zeros((hidden,), dtype=dtype)
        # Zero-init output head -> EXACT identity at step 0!
        self.per_lp_head = bool(per_lp_head)
        if self.per_lp_head:
            self.w_out = mx.zeros((n_layers, n_pslots, hidden, out_dim), dtype=dtype)
        else:
            self.w_out = mx.zeros((hidden, out_dim), dtype=dtype)
        self.b_out = mx.zeros((out_dim,), dtype=dtype)
        self.c_bias = mx.zeros((n_layers, n_pslots, out_dim), dtype=dtype) if per_lp_bias else None
        self.w_film = mx.zeros((2 * emb_dim, hidden), dtype=dtype) if hyper_film else None
        if pass_feedback:
            pr = max(1, int(prev_pass_rank))
            self.w_prev_down = (mx.random.normal((in_dim, pr), key=k5) * (1.0 / math.sqrt(float(in_dim)))).astype(dtype)
            self.w_prev_up = (mx.random.normal((pr, hidden), key=k6) * (1.0 / math.sqrt(float(pr)))).astype(dtype)
        else:
            self.w_prev_down = None
            self.w_prev_up = None
        self.budget_emb = (mx.random.normal((max(6, n_passes + 2), hidden), key=k7) * 0.05).astype(dtype) if budget_cond else None
        self.tanh_cap = float(tanh_cap)
        self.mem_dim = int(mem_dim)
        self.per_lp_bias = bool(per_lp_bias)
        self.hyper_film = bool(hyper_film)
        self.pass_feedback = bool(pass_feedback)
        self.budget_cond = bool(budget_cond)
        self.hyper_norm = bool(hyper_norm)
        self.out_scale = (1.0 / math.sqrt(float(max(1, hidden)))) if hyper_norm else 1.0

    def __call__(
        self,
        state: mx.array,
        layer_slot: int,
        pass_slot: int,
        memory: mx.array | None = None,
        prev_pass: mx.array | None = None,
        budget_k: int | None = None,
    ) -> mx.array:
        # state: [N, HIDDEN]
        n = int(state.shape[0])
        dt = self.w_x.dtype
        xs = _norm_f32(state).astype(dt)
        le = self.layer_emb[layer_slot]
        pe = self.pass_emb[pass_slot]
        cond_lp = mx.concatenate([le, pe], axis=-1)  # [2 * emb_dim]
        ed2 = int(cond_lp.shape[0])
        x_proj = xs @ self.w_x
        if self.w_film is not None:
            film = (1.0 + mx.tanh((cond_lp @ self.w_film).astype(mx.float32))).astype(dt)
            x_proj = x_proj * film[None, :]
        pre = x_proj + (cond_lp @ self.w_cond[:ed2])[None, :] + self.b_h
        if self.mem_dim > 0 and memory is not None:
            m2 = memory.reshape(n, self.mem_dim).astype(dt)
            pre = pre + m2 @ self.w_cond[ed2:]
        if self.w_prev_down is not None and self.w_prev_up is not None and prev_pass is not None:
            # prev_pass from Inkling loop bank is already RMS-normalized
            p2 = prev_pass.reshape(n, self.w_prev_down.shape[0]).astype(dt)
            pre = pre + (p2 @ self.w_prev_down) @ self.w_prev_up
        if self.budget_emb is not None and budget_k is not None:
            bi = min(max(int(budget_k), 0), self.budget_emb.shape[0] - 1)
            pre = pre + self.budget_emb[bi][None, :]
        h = nn.silu(pre)
        if self.hyper_norm:
            h = _norm_f32(h).astype(dt)
        wo = self.w_out[layer_slot, pass_slot] if self.per_lp_head else self.w_out
        if self.hyper_norm and self.c_bias is not None:
            # c_bias[l, p] carries the exact per-(layer, pass) static offset; omit redundant global DC b_out
            raw = (h @ wo).astype(mx.float32) * self.out_scale
        else:
            raw = (h @ wo + self.b_out).astype(mx.float32) * self.out_scale
        dyn = (self.tanh_cap * mx.tanh(raw / self.tanh_cap)) if self.tanh_cap > 0.0 else raw
        if self.c_bias is not None:
            return self.c_bias[layer_slot, pass_slot].astype(mx.float32)[None, :] + dyn
        return dyn


class _RecurrentMemoryCell(nn.Module):
    """Compact gated cross-loop latent state ``m ∈ R^{B, T, mem_dim}`` (zero-init injection)."""

    def __init__(self, hidden_dim: int, mem_dim: int, dtype: mx.Dtype, key):
        super().__init__()
        k1, k2 = mx.random.split(key, 2)
        in_d = hidden_dim + mem_dim
        sc = 1.0 / math.sqrt(float(in_d))
        self.w_gate = (mx.random.normal((in_d, mem_dim), key=k1) * sc).astype(dtype)
        self.b_gate = mx.full((mem_dim,), -1.0, dtype=dtype)
        self.w_cand = (mx.random.normal((in_d, mem_dim), key=k2) * sc).astype(dtype)
        self.b_cand = mx.zeros((mem_dim,), dtype=dtype)
        # Strictly zero-init injection back into prelude hidden state!
        self.w_inject = mx.zeros((mem_dim, hidden_dim), dtype=dtype)
        self.mem_dim = int(mem_dim)

    def init_state(self, x: mx.array) -> mx.array:
        return mx.zeros((*x.shape[:-1], self.mem_dim), dtype=self.w_gate.dtype)

    def step(self, mem: mx.array, prelude: mx.array, core_out: mx.array) -> tuple[mx.array, mx.array]:
        xn = _norm_f32(core_out).astype(self.w_gate.dtype)
        pair = mx.concatenate([xn, mem], axis=-1)
        z = mx.sigmoid(pair @ self.w_gate + self.b_gate)
        cand = mx.tanh(pair @ self.w_cand + self.b_cand)
        new_mem = (1.0 - z) * mem + z * cand
        delta = (new_mem @ self.w_inject).astype(prelude.dtype)
        return new_mem, prelude + delta


class _DynamicMessageRefiner(nn.Module):
    """Zero-init context-dependent query refinement + gate for Inkling's cross-loop messages."""

    def __init__(self, n_core: int, max_passes: int, rank: int, mem_dim: int, dtype: mx.Dtype, key):
        super().__init__()
        k1, k2 = mx.random.split(key, 2)
        in_d = HIDDEN + mem_dim
        self.w_down = (mx.random.normal((in_d, rank), key=k1) * (1.0 / math.sqrt(float(in_d)))).astype(dtype)
        self.pass_scale = mx.zeros((n_core, max_passes + 1, 4), dtype=dtype)  # zero-init gate residual
        self.w_up = mx.zeros((n_core, rank, 4 * HIDDEN), dtype=dtype)          # zero-init query delta
        self.mem_dim = int(mem_dim)

    def __call__(self, base_query: mx.array, bank: mx.array, x: mx.array, memory: mx.array | None, core_slot: int, pass_id: int) -> mx.array:
        # base_query: [4, D], bank: [B, T, S, D], x: [B, T, D]
        xn = _norm_f32(x).astype(self.w_down.dtype)
        if self.mem_dim > 0:
            m = memory.astype(self.w_down.dtype) if memory is not None else mx.zeros((*x.shape[:-1], self.mem_dim), dtype=self.w_down.dtype)
            xn = mx.concatenate([xn, m], axis=-1)
        h = nn.silu(xn @ self.w_down)  # [B, T, rank]
        dq = (h @ self.w_up[core_slot]).reshape(*x.shape[:-1], 4, HIDDEN).astype(mx.float32)
        q = base_query.astype(mx.float32) + dq  # [B, T, 4, D]
        scores = (q @ bank.swapaxes(-1, -2)) * (HIDDEN ** -0.5)
        msgs = mx.softmax(scores, axis=-1) @ bank  # [B, T, 4, D]
        ps = self.pass_scale[core_slot, min(max(pass_id, 0), self.pass_scale.shape[1] - 1)]
        gate = 1.0 + mx.tanh(ps.astype(mx.float32))[:, None]  # 1.0 at init!
        return msgs * gate


class ExitController(nn.Module):
    """Lightweight adaptive looping / early-exit confidence classifier (Items 48, 51)."""

    def __init__(self, n_passes: int = 3, hidden_dim: int = HIDDEN, proj_dim: int = 32, seed: int = 0):
        super().__init__()
        key = mx.random.key(seed)
        self.w1 = mx.random.normal((n_passes, hidden_dim, proj_dim), key=key) * (1.0 / math.sqrt(float(hidden_dim)))
        self.b1 = mx.zeros((n_passes, proj_dim))
        self.w2 = mx.zeros((n_passes, proj_dim, 1))
        self.b2 = mx.zeros((n_passes, 1))

    def __call__(self, h: mx.array, pass_idx: int) -> mx.array:
        """Return exit logits ``[...,]`` for core pass ``pass_idx`` (0-based)."""
        xn = _norm_f32(h)
        p = min(max(int(pass_idx), 0), self.w1.shape[0] - 1)
        z = nn.silu(xn @ self.w1[p] + self.b1[p])
        return (z @ self.w2[p] + self.b2[p])[..., 0]


class TalcSystem(nn.Module):
    """Composable rotated-domain Talc / HyperLoRA adapter system for frozen Majorana-1."""

    def __init__(self, config: TalcConfig):
        super().__init__()
        self.config = config
        dt = config.mx_dtype
        self._adapted_set = set(config.adapted_layers)
        self._layer_to_slot = {li: si for si, li in enumerate(config.adapted_layers)}
        n_ad = len(config.adapted_layers)
        n_core = config.core_end - config.core_start
        rng = mx.random.key(config.seed)

        def _next_key():
            nonlocal rng
            rng, sub = mx.random.split(rng)
            return sub

        self.attn_static: dict[str, Any] = {}
        self.attn_loop: dict[str, Any] = {}
        self.attn_basis: dict[str, Any] = {}
        self.hyper_net: _CoeffHyperNet | None = None
        self.moe_shared_static: dict[str, Any] = {}
        self.moe_shared_loop: dict[str, Any] = {}
        self.moe_shared_basis: dict[str, Any] = {}
        self.expert_emb: mx.array | None = None
        self.expert_basis: dict[str, Any] = {}
        self.expert_hyper_w: mx.array | None = None
        self.expert_hyper_b: mx.array | None = None
        self.router_bias: mx.array | None = None
        self.router_down: mx.array | None = None
        self.router_up: mx.array | None = None
        self.memory_cell: _RecurrentMemoryCell | None = None
        self.msg_refiner: _DynamicMessageRefiner | None = None

        at = config.adapter_type
        if at == "static":
            for li in config.adapted_layers:
                for t in config.targets:
                    din, dout = PROJ_DIMS[t]
                    self.attn_static[f"L{li}_{t}"] = _LoRAPair(din, dout, config.rank, config.scale, dt, _next_key())
            if config.adapt_moe_shared:
                ms = float(config.moe_scale) if config.moe_scale is not None else (config.alpha / max(1, config.moe_rank))
                for li in config.adapted_layers:
                    self.moe_shared_static[f"L{li}"] = _LoRAPair(HIDDEN, HIDDEN, config.moe_rank, ms, dt, _next_key())

        elif at == "loop":
            for li in config.adapted_layers:
                is_core = config.core_start <= li < config.core_end
                np_l = config.max_passes if is_core else 1
                for p in range(np_l):
                    for t in config.targets:
                        din, dout = PROJ_DIMS[t]
                        self.attn_loop[f"L{li}_p{p}_{t}"] = _LoRAPair(din, dout, config.rank, config.scale, dt, _next_key())
            if config.adapt_moe_shared:
                ms = float(config.moe_scale) if config.moe_scale is not None else (config.alpha / max(1, config.moe_rank))
                for li in config.adapted_layers:
                    is_core = config.core_start <= li < config.core_end
                    np_l = config.max_passes if is_core else 1
                    for p in range(np_l):
                        self.moe_shared_loop[f"L{li}_p{p}"] = _LoRAPair(HIDDEN, HIDDEN, config.moe_rank, ms, dt, _next_key())

        elif at in ("hyper_coeff", "hyper_expert"):
            oi = bool(config.ortho_init)
            vim = str(config.v_init_mode)
            vis = config.v_init_std
            if vim not in ("gauss", "fan_out", "small", "zero_ones", "zero_pass_gate"):
                raise ValueError(f"unsupported v_init_mode={vim!r}")
            if config.share_basis:
                for t in config.targets:
                    din, dout = PROJ_DIMS[t]
                    self.attn_basis[f"shared_{t}"] = _SharedBasis(din, dout, config.rank, config.scale, dt, _next_key(), _next_key(), ortho_init=oi, v_init_mode=vim, v_init_std=vis)
            else:
                for li in config.adapted_layers:
                    for t in config.targets:
                        din, dout = PROJ_DIMS[t]
                        self.attn_basis[f"L{li}_{t}"] = _SharedBasis(din, dout, config.rank, config.scale, dt, _next_key(), _next_key(), ortho_init=oi, v_init_mode=vim, v_init_std=vis)
            total_c = len(config.targets) * config.rank
            if config.adapt_moe_shared:
                ms = float(config.moe_scale) if config.moe_scale is not None else (config.alpha / max(1, config.moe_rank))
                if config.share_basis:
                    self.moe_shared_basis["shared"] = _SharedBasis(HIDDEN, HIDDEN, config.moe_rank, ms, dt, _next_key(), _next_key(), ortho_init=oi, v_init_mode=vim, v_init_std=vis)
                else:
                    for li in config.adapted_layers:
                        self.moe_shared_basis[f"L{li}"] = _SharedBasis(HIDDEN, HIDDEN, config.moe_rank, ms, dt, _next_key(), _next_key(), ortho_init=oi, v_init_mode=vim, v_init_std=vis)
                total_c += config.moe_rank
            if at == "hyper_expert":
                es = config.alpha / max(1, config.expert_rank)
                self.expert_emb = (mx.random.normal((n_ad, NEXP, config.expert_emb_dim), key=_next_key()) * 0.1).astype(dt)
                evim = "fan_out" if vim in ("fan_out", "small") else "gauss"
                if config.share_basis:
                    self.expert_basis["shared_g"] = _SharedBasis(HIDDEN, INTER, config.expert_rank, es, dt, _next_key(), _next_key(), ortho_init=oi, v_init_mode=evim)
                    self.expert_basis["shared_u"] = _SharedBasis(HIDDEN, INTER, config.expert_rank, es, dt, _next_key(), _next_key(), ortho_init=oi, v_init_mode=evim)
                else:
                    for li in config.adapted_layers:
                        self.expert_basis[f"L{li}_g"] = _SharedBasis(HIDDEN, INTER, config.expert_rank, es, dt, _next_key(), _next_key(), ortho_init=oi, v_init_mode=evim)
                        self.expert_basis[f"L{li}_u"] = _SharedBasis(HIDDEN, INTER, config.expert_rank, es, dt, _next_key(), _next_key(), ortho_init=oi, v_init_mode=evim)
                # Combine token-level hyper context (2 * expert_rank) with expert embedding (zero-init!)
                total_c += config.expert_emb_dim
                self.expert_hyper_w = mx.zeros((config.expert_emb_dim, 2 * config.expert_rank), dtype=dt)
                self.expert_hyper_b = mx.zeros((2 * config.expert_rank,), dtype=dt)
            need_lp_bias = bool(config.per_lp_bias or vim in ("zero_ones", "zero_pass_gate"))
            self.hyper_net = _CoeffHyperNet(
                HIDDEN, config.hyper_hidden, total_c, config.hyper_emb_dim,
                n_ad, config.max_passes, config.mem_dim, config.hyper_tanh_cap, dt, _next_key(),
                per_lp_bias=need_lp_bias,
                hyper_film=config.hyper_film,
                pass_feedback=config.pass_feedback,
                prev_pass_rank=config.prev_pass_rank,
                budget_cond=config.budget_cond,
                hyper_norm=config.hyper_norm,
                per_lp_head=config.per_lp_head,
            )
            if vim in ("zero_ones", "zero_pass_gate") and self.hyper_net.c_bias is not None:
                # Because V == 0, non-zero c_bias preserves EXACT 0.0 step-0 identity while
                # giving V full-strength step-1 gradients and breaking pass/layer symmetry!
                import numpy as _np
                cb_np = _np.zeros(self.hyper_net.c_bias.shape, dtype=_np.float32)
                n_attn_c = len(config.targets) * config.rank
                n_moe_c = config.moe_rank if config.adapt_moe_shared else 0
                slices = [(i * config.rank, config.rank) for i in range(len(config.targets))]
                if n_moe_c > 0:
                    slices.append((n_attn_c, n_moe_c))
                mp = max(1, int(config.max_passes))
                for si, li in enumerate(config.adapted_layers):
                    is_core = config.core_start <= li < config.core_end
                    if vim == "zero_ones":
                        for s0, rlen in slices:
                            cb_np[si, :, s0 : s0 + rlen] = 1.0
                    else:
                        if is_core:
                            for p in range(mp):
                                ps_idx = min(p + 1, mp)
                                for s0, rlen in slices:
                                    if config.share_basis:
                                        # Assign orthogonal/Rademacher symmetry-breaking signs across (layer, pass)
                                        rng_sb = _np.random.default_rng(config.seed * 1009 + si * 31 + p * 7 + s0)
                                        mask = ((_np.arange(rlen) % mp) == p).astype(_np.float32)
                                        signs = rng_sb.choice([-1.0, 1.0], size=rlen).astype(_np.float32)
                                        cb_np[si, ps_idx, s0 : s0 + rlen] = mask * signs
                                    else:
                                        mask = ((_np.arange(rlen) % mp) == p).astype(_np.float32)
                                        cb_np[si, ps_idx, s0 : s0 + rlen] = mask
                        else:
                            ps_idx = 0 if li < config.core_start else (mp + 1)
                            for s0, rlen in slices:
                                if config.share_basis:
                                    rng_sb = _np.random.default_rng(config.seed * 1009 + si * 31 + 99 + s0)
                                    cb_np[si, ps_idx, s0 : s0 + rlen] = rng_sb.choice([-1.0, 1.0], size=rlen).astype(_np.float32)
                                else:
                                    cb_np[si, ps_idx, s0 : s0 + rlen] = 1.0
                self.hyper_net.c_bias = mx.array(cb_np, dtype=dt)

        if config.dynamic_router:
            self.router_bias = mx.zeros((n_ad, config.max_passes + 2, NEXP), dtype=mx.float32)
            if config.router_rank > 0:
                self.router_down = (mx.random.normal((n_ad, HIDDEN, config.router_rank), key=_next_key()) * (1.0 / math.sqrt(float(HIDDEN)))).astype(mx.float32)
                self.router_up = mx.zeros((n_ad, config.max_passes + 2, config.router_rank, NEXP), dtype=mx.float32)

        if config.mem_dim > 0:
            self.memory_cell = _RecurrentMemoryCell(HIDDEN, config.mem_dim, dt, _next_key())

        if config.dynamic_messages:
            self.msg_refiner = _DynamicMessageRefiner(n_core, config.max_passes, config.msg_rank, config.mem_dim, dt, _next_key())

    # ---- Cross-loop hooks ----

    def init_memory(self, x: mx.array) -> mx.array | None:
        return self.memory_cell.init_state(x) if self.memory_cell is not None else None

    def update_memory(self, mem: mx.array | None, prelude: mx.array, core_out: mx.array, *, pass_id: int):
        if self.memory_cell is None or mem is None:
            return mem, prelude
        return self.memory_cell.step(mem, prelude, core_out)

    def refine_messages(self, query: mx.array, bank: mx.array, x: mx.array, mem: mx.array | None, *, layer_idx: int, pass_id: int) -> mx.array:
        if self.msg_refiner is None:
            scores = (query @ bank.swapaxes(-1, -2)) * (x.shape[-1] ** -0.5)
            return mx.softmax(scores, axis=-1) @ bank
        return self.msg_refiner(query, bank, x, mem, layer_idx - self.config.core_start, pass_id)

    # ---- Per-visit rotated-domain hook binding ----

    def _pass_slot(self, layer_idx: int, pass_id: int) -> int:
        if pass_id < 0:
            return 0
        if self.config.core_start <= layer_idx < self.config.core_end:
            return min(pass_id + 1, self.config.max_passes)
        return self.config.max_passes + 1

    def bind_visit(self, layer: Any, *, layer_idx: int, pass_id: int, state_hint: mx.array, memory: mx.array | None = None, prev_pass: mx.array | None = None, budget_k: int | None = None) -> None:
        if layer_idx not in self._adapted_set:
            return
        cfg = self.config
        slot = self._layer_to_slot[layer_idx]
        p_slot = self._pass_slot(layer_idx, pass_id)
        is_core = cfg.core_start <= layer_idx < cfg.core_end
        p_idx = min(max(pass_id, 0), cfg.max_passes - 1) if is_core else 0
        sa = layer.self_attn
        mlp = layer.mlp

        if cfg.adapter_type == "static":
            for t in cfg.targets:
                mod = self.attn_static[f"L{layer_idx}_{t}"]
                getattr(sa, t).__dict__["_talc_hook"] = mod
            if cfg.adapt_moe_shared:
                mmod = self.moe_shared_static[f"L{layer_idx}"]
                mlp.__dict__["_talc_out_hook"] = lambda xr, x2, _m=mmod: _m(xr)

        elif cfg.adapter_type == "loop":
            for t in cfg.targets:
                mod = self.attn_loop[f"L{layer_idx}_p{p_idx}_{t}"]
                getattr(sa, t).__dict__["_talc_hook"] = mod
            if cfg.adapt_moe_shared:
                mmod = self.moe_shared_loop[f"L{layer_idx}_p{p_idx}"]
                mlp.__dict__["_talc_out_hook"] = lambda xr, x2, _m=mmod: _m(xr)

        elif cfg.adapter_type in ("hyper_coeff", "hyper_expert") and self.hyper_net is not None:
            n_rows = state_hint.size // HIDDEN
            coeffs = self.hyper_net(state_hint.reshape(n_rows, HIDDEN), slot, p_slot, memory, prev_pass=prev_pass, budget_k=budget_k)  # [N, total_c]
            off = 0
            for t in cfg.targets:
                c_slice = coeffs[:, off : off + cfg.rank]
                off += cfg.rank
                bkey = f"shared_{t}" if cfg.share_basis else f"L{layer_idx}_{t}"
                basis = self.attn_basis[bkey]
                getattr(sa, t).__dict__["_talc_hook"] = lambda xh, _b=basis, _c=c_slice: _b.apply(xh, _c)
            if cfg.adapt_moe_shared:
                c_m = coeffs[:, off : off + cfg.moe_rank]
                off += cfg.moe_rank
                bkey = "shared" if cfg.share_basis else f"L{layer_idx}"
                mbasis = self.moe_shared_basis[bkey]
                mlp.__dict__["_talc_out_hook"] = lambda xr, x2, _b=mbasis, _c=c_m: _b.apply(xr, _c)
            if cfg.adapter_type == "hyper_expert" and self.expert_emb is not None and self.expert_hyper_w is not None:
                tok_ctx = coeffs[:, off : off + cfg.expert_emb_dim]  # [N, de]
                e_tab = self.expert_emb[slot]  # [128, de]
                ew = self.expert_hyper_w
                eb = self.expert_hyper_b
                bg = self.expert_basis["shared_g" if cfg.share_basis else f"L{layer_idx}_g"]
                bu = self.expert_basis["shared_u" if cfg.share_basis else f"L{layer_idx}_u"]
                er = cfg.expert_rank
                cap_t = cfg.hyper_tanh_cap

                def _gu_hook(xr, ids, src, _tc=tok_ctx, _et=e_tab, _ew=ew, _eb=eb, _bg=bg, _bu=bu, _er=er, _cap=cap_t):
                    # Factorized FiLM-style token x expert modulation over shared basis!
                    # Project xr once per token: [N, er], gather per route: [R, er]
                    hg_tok = xr.astype(_bg.u.dtype) @ _bg.u  # [N, er]
                    hu_tok = xr.astype(_bu.u.dtype) @ _bu.u  # [N, er]
                    ctx_r = mx.take(_tc, src, axis=0)         # [R, de]
                    emb_r = mx.take(_et, ids, axis=0).astype(mx.float32)  # [R, de]
                    joint = (ctx_r + ctx_r * emb_r).astype(_ew.dtype)
                    c_gu = (joint @ _ew + _eb).astype(mx.float32)  # [R, 2*er]
                    if _cap > 0.0:
                        c_gu = _cap * mx.tanh(c_gu / _cap)
                    cg = c_gu[:, :_er].astype(_bg.v.dtype)
                    cu = c_gu[:, _er:].astype(_bu.v.dtype)
                    dg = ((mx.take(hg_tok, src, axis=0) * cg) @ _bg.v).astype(mx.float32) * _bg.scale
                    du = ((mx.take(hu_tok, src, axis=0) * cu) @ _bu.v).astype(mx.float32) * _bu.scale
                    return dg, du

                mlp.__dict__["_talc_gu_hook"] = _gu_hook

        if cfg.dynamic_router and self.router_bias is not None:
            rb = self.router_bias[slot, p_slot]
            if cfg.router_rank > 0 and self.router_down is not None and self.router_up is not None:
                rd = self.router_down[slot]
                ru = self.router_up[slot, p_slot]
                mlp.__dict__["_talc_router_hook"] = lambda xf, _rb=rb, _rd=rd, _ru=ru: _rb + (_norm_f32(xf) @ _rd) @ _ru
            else:
                mlp.__dict__["_talc_router_hook"] = lambda xf, _rb=rb: _rb

    def unbind_visit(self, layer: Any) -> None:
        sa = layer.self_attn
        for t in self.config.targets:
            getattr(sa, t).__dict__.pop("_talc_hook", None)
        mlp = layer.mlp
        mlp.__dict__.pop("_talc_out_hook", None)
        mlp.__dict__.pop("_talc_gu_hook", None)
        mlp.__dict__.pop("_talc_router_hook", None)

    def param_summary(self) -> dict[str, Any]:
        flat = tree_flatten(self.trainable_parameters())
        total_params = 0
        total_bytes = 0
        by_group: dict[str, int] = {}
        for k, v in flat:
            n = int(v.size)
            total_params += n
            total_bytes += int(v.nbytes)
            grp = k.split(".")[0]
            by_group[grp] = by_group.get(grp, 0) + n
        return {
            "adapter_type": self.config.adapter_type,
            "total_params": total_params,
            "total_mib": round(total_bytes / (1024 ** 2), 3),
            "by_group": by_group,
        }


# ---------------------------------------------------------------------------
# Serialization (saves ONLY tiny adapter weights + config, never touches base)
# ---------------------------------------------------------------------------

def save_talc(out_dir: str | Path, talc: TalcSystem, *, metadata: dict[str, Any] | None = None) -> Path:
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    cfg_payload = talc.config.to_dict()
    if metadata:
        cfg_payload["_metadata"] = metadata
    (p / "talc_config.json").write_text(json.dumps(cfg_payload, indent=2) + "\n", encoding="utf-8")
    weights = {k: v for k, v in tree_flatten(talc.parameters())}
    mx.save_safetensors(str(p / "talc_adapters.safetensors"), weights)
    return p


def load_talc(in_dir: str | Path, *, expected_revision: str | None = None) -> TalcSystem:
    p = Path(in_dir)
    raw_cfg = json.loads((p / "talc_config.json").read_text(encoding="utf-8"))
    raw_cfg.pop("_metadata", None)
    cfg = TalcConfig.from_dict(raw_cfg)
    if expected_revision is not None and cfg.base_revision != expected_revision:
        raise ValueError(f"Talc adapter revision {cfg.base_revision!r} != expected {expected_revision!r}")
    talc = TalcSystem(cfg)
    weights = mx.load(str(p / "talc_adapters.safetensors"))
    talc.load_weights(list(weights.items()), strict=True)
    mx.eval(talc.parameters())
    return talc


# ---------------------------------------------------------------------------
# Fast inference integration (supports variable num_passes & KV cache!)
# ---------------------------------------------------------------------------

def _safe_inf_dtype(*arrs: mx.array) -> mx.Dtype:
    for a in arrs:
        if float(mx.max(mx.abs(a.astype(mx.float32))).item()) > 16384.0:
            return mx.bfloat16
    return mx.float16


def _apply_lora_add_raw(base: mx.array, x2: mx.array, u: mx.array, v: mx.array) -> mx.array:
    dt = u.dtype
    d = (x2.astype(dt) @ u) @ v
    return base + d.reshape(base.shape).astype(base.dtype)


def _apply_coeff_add_raw(base: mx.array, x2: mx.array, u: mx.array, v: mx.array, c: mx.array) -> mx.array:
    dt = u.dtype
    d = ((x2.astype(dt) @ u) * c.astype(dt)) @ v
    return base + d.reshape(base.shape).astype(base.dtype)


def _apply_coeff_rot_raw(y_rot: mx.array, xh: mx.array, u: mx.array, v: mx.array, c: mx.array) -> mx.array:
    dt = u.dtype
    d = ((xh.astype(dt) @ u) * c.astype(dt)) @ v
    return y_rot + d.astype(y_rot.dtype)


def _apply_lora_rot_raw(y_rot: mx.array, xh: mx.array, u: mx.array, v: mx.array) -> mx.array:
    dt = u.dtype
    d = (xh.astype(dt) @ u) @ v
    return y_rot + d.astype(y_rot.dtype)


def _hyper_nomem_raw(state: mx.array, wx: mx.array, cond_b: mx.array, wout: mx.array, bout: mx.array, cap: float) -> mx.array:
    xs = mx.fast.rms_norm(state.astype(mx.float32), None, 1e-6).astype(wx.dtype)
    h = nn.silu(xs @ wx + cond_b)
    raw = h @ wout + bout
    if cap > 0.0:
        return (cap * mx.tanh(raw.astype(mx.float32) * (1.0 / cap))).astype(wx.dtype)
    return raw


def _hyper_mem_raw(state: mx.array, mem: mx.array, wx: mx.array, wm: mx.array, cond_b: mx.array, wout: mx.array, bout: mx.array, cap: float) -> mx.array:
    xs = mx.fast.rms_norm(state.astype(mx.float32), None, 1e-6).astype(wx.dtype)
    h = nn.silu(xs @ wx + mem.astype(wm.dtype) @ wm + cond_b)
    raw = h @ wout + bout
    if cap > 0.0:
        return (cap * mx.tanh(raw.astype(mx.float32) * (1.0 / cap))).astype(wx.dtype)
    return raw


def _hyper_v2_raw(
    state: mx.array,
    wx: mx.array,
    cond_b: mx.array,
    film_s: mx.array | None,
    extra_h: mx.array | None,
    wout: mx.array,
    bout: mx.array | None,
    cbias: mx.array | None,
    cap: float,
    norm_h: bool = False,
) -> mx.array:
    dt = wx.dtype
    xs = mx.fast.rms_norm(state.astype(mx.float32), None, 1e-6).astype(dt)
    pre = xs @ wx
    if film_s is not None:
        pre = pre * film_s
    pre = pre + cond_b
    if extra_h is not None:
        pre = pre + extra_h
    h = nn.silu(pre)
    if norm_h:
        h = mx.fast.rms_norm(h.astype(mx.float32), None, 1e-6).astype(dt)
    raw = (h @ wout) if bout is None else (h @ wout + bout)
    dyn = (cap * mx.tanh(raw.astype(mx.float32) * (1.0 / cap))).astype(dt) if cap > 0.0 else raw
    return (cbias + dyn) if cbias is not None else dyn


_apply_lora_add = mx.compile(_apply_lora_add_raw)
_apply_coeff_add = mx.compile(_apply_coeff_add_raw)
_apply_coeff_rot = mx.compile(_apply_coeff_rot_raw)
_apply_lora_rot = mx.compile(_apply_lora_rot_raw)

@lru_cache(maxsize=64)
def _talc_qkvg_up_add_kernel(rank: int, n_slots: int, t_len: int, slot_map: tuple[int, ...], blk_map: tuple[int, ...], m_act: int):
    """Fused 1-launch Q/Gate/K/V low-rank up-projection + residual add for T in 1..8."""
    sr = n_slots * rank
    smap_s = ", ".join(str(x) for x in slot_map)
    bmap_s = ", ".join(str(x) for x in blk_map)
    src = f"""
        uint m = thread_position_in_grid.x;
        if (m >= 8192u) return;
        constexpr int SMAP[8] = {{{smap_s}}};
        constexpr int BMAP[8] = {{{bmap_s}}};
        uint blk = m >> 10;
        int slot = SMAP[blk];
        if (slot < 0) {{
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < {t_len}u; ++t) {{
                out[t * 8192u + m] = y[t * 8576u + m];
            }}
            return;
        }}
        uint bm = uint(BMAP[blk]) * 1024u + (m & 1023u);
        float acc[{t_len}];
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < {t_len}u; ++t) acc[t] = 0.0f;
        uint h_base = uint(slot) * {rank}u;
        for (uint k = 0u; k < {rank}u; ++k) {{
            float w = float(v_t[k * {m_act}u + bm]);
            #pragma clang loop unroll(full)
            for (uint t = 0u; t < {t_len}u; ++t) {{
                acc[t] = fma(float(h[t * {sr}u + h_base + k]), w, acc[t]);
            }}
        }}
        #pragma clang loop unroll(full)
        for (uint t = 0u; t < {t_len}u; ++t) {{
            out[t * 8192u + m] = OT(float(y[t * 8576u + m]) + acc[t]);
        }}
    """
    return mx.fast.metal_kernel(
        name=f"talc_qkvg_up_{rank}_{n_slots}_{t_len}_{m_act}",
        input_names=["y", "h", "v_t"],
        output_names=["out"],
        source=src,
    )


@lru_cache(maxsize=64)
def _talc_hyper_v2_kernel(
    hidden: int,
    out_dim: int,
    has_film: bool,
    has_extra: bool,
    has_bout: bool,
    has_cbias: bool,
    cap: float,
    norm_h: bool,
):
    """Fused 1-launch RMSNorm + MLP + optional FiLM/RMSNorm/tanh/c_bias hypernetwork kernel."""
    film_line = "acc *= float(fs[j]);" if has_film else ""
    extra_line = f"acc += float(ex[t * {hidden}u + j]);" if has_extra else ""
    bout_line = "raw += float(bo[o]);" if has_bout else ""
    cbias_line = "raw += float(co[o]);" if has_cbias else ""
    cap_line = (
        f"raw = {cap!r}f * metal::precise::tanh(metal::clamp(raw * {(1.0 / cap)!r}f, -10.0f, 10.0f));"
        if cap > 0.0
        else ""
    )
    norm_block = (
        f"""
        float sq_h = 0.0f;
        for (uint j = tid; j < {hidden}u; j += 256u) {{
            float hv = h_s[j];
            sq_h = fma(hv, hv, sq_h);
        }}
        sq_h = simd_sum(sq_h);
        if (lane == 0u) red[sg] = sq_h;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {{
            float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
            red[0] = metal::rsqrt(tot * {(1.0 / float(hidden))!r}f + 1e-6f);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_h = red[0];
        for (uint j = tid; j < {hidden}u; j += 256u) {{
            h_s[j] = float(half(h_s[j] * inv_h));
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        if norm_h
        else ""
    )
    src = f"""
        uint tid = thread_position_in_threadgroup.x;
        uint t = threadgroup_position_in_grid.y;
        uint sg = tid >> 5;
        uint lane = tid & 31u;
        threadgroup half xs_s[2304];
        threadgroup float h_s[{hidden}];
        threadgroup float red[8];

        uint s_off = t * 2304u;
        float xr[9];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 9u; ++u) {{
            float v = float(state[s_off + u * 256u + tid]);
            xr[u] = v;
            sq = fma(v, v, sq);
        }}
        sq = simd_sum(sq);
        if (lane == 0u) red[sg] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {{
            float tot = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
            red[0] = metal::rsqrt(tot * {(1.0 / 2304.0)!r}f + 1e-6f);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = red[0];
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 9u; ++u) {{
            xs_s[u * 256u + tid] = half(xr[u] * inv);
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const threadgroup half4* xs4 = reinterpret_cast<const threadgroup half4*>(xs_s);
        for (uint j = sg; j < {hidden}u; j += 8u) {{
            const device half4* w4 = reinterpret_cast<const device half4*>(wx_t + j * 2304u);
            float4 acc4 = float4(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 18u; ++i) {{
                uint idx = i * 32u + lane;
                acc4 = fma(float4(xs4[idx]), float4(w4[idx]), acc4);
            }}
            float acc = simd_sum((acc4.x + acc4.y) + (acc4.z + acc4.w));
            if (lane == 0u) {{
                {film_line}
                acc += float(cb[j]);
                {extra_line}
                float sig;
                if (acc >= 0.0f) {{
                    sig = 1.0f / (1.0f + metal::exp(-acc));
                }} else {{
                    float e = metal::exp(acc);
                    sig = e / (1.0f + e);
                }}
                h_s[j] = float(half(acc * sig));
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {norm_block}
        for (uint o = tid; o < {out_dim}u; o += 256u) {{
            float raw = 0.0f;
            for (uint j = 0u; j < {hidden}u; ++j) {{
                raw = fma(h_s[j], float(wo[j * {out_dim}u + o]), raw);
            }}
            {bout_line}
            {cap_line}
            {cbias_line}
            out[t * {out_dim}u + o] = half(raw);
        }}
    """
    tag = f"{int(has_film)}{int(has_extra)}{int(has_bout)}{int(has_cbias)}{int(cap > 0.0)}{int(norm_h)}"
    return mx.fast.metal_kernel(
        name=f"talc_hyper_v2_{hidden}_{out_dim}_{tag}",
        input_names=["state", "wx_t", "cb", "fs", "ex", "wo", "bo", "co"],
        output_names=["out"],
        source=src,
    )


_qkvg_down_scale = mx.compile(lambda x2, u_all, c: (x2.astype(mx.float16) @ u_all) * c)
_qkvg_down_plain = mx.compile(lambda x2, u_all: x2.astype(mx.float16) @ u_all)


@contextmanager
def talc_inference_context(language_model, talc: TalcSystem, *, num_passes: int | None = None):
    """Attach a trained ``TalcSystem`` to a Majorana ``language_model`` for inference.

    Runs inside Majorana's fast Metal rotated-domain inference kernels (no custom
    VJP overhead) with optional variable ``num_passes`` (e.g. ``k=2`` distilled!).
    Pre-rotates attention adapter bases into the spatial domain once on entry so
    fused QKVGR slots incur **zero** extra FWHT launches, pre-folds constant
    ``(layer_emb, pass_emb)`` hypernetwork biases, executes adapters in FP16,
    batches cross-loop base messages, and preserves ``SCHEDULE_EVERY`` async
    pipelining. Restores original classes and ``layer_indices`` cleanly on exit.
    """
    from .majorana_kernels import dense_e2m5_project, dense_v1_4_project, fwht_block, fused_moe_combine, fused_moe_mid, qkvgr_fused_forward, routed_expert_fast_gate_up, routed_expert_mixed_gate_up
    from mlx_dspark.inkling_kernels import ROUTE_MAX_THREADS, _route_ops, fused_route
    try:
        from mlx_dspark.inkling_fused import SCHEDULE_EVERY as _SCHED_EVERY
    except Exception:
        _SCHED_EVERY = 4

    tm = language_model.model
    cfg = talc.config
    saved_cls: list[tuple[Any, type]] = []
    orig_indices = list(tm.layer_indices)
    orig_loop = tm.loop
    loop = tm.loop
    k_passes = loop.num_passes if (num_passes is None and loop is not None) else int(num_passes or 1)
    if loop is not None:
        new_indices = (
            list(range(0, loop.core_start))
            + list(range(loop.core_start, loop.core_end)) * k_passes
            + list(range(loop.core_end, len(tm.layers)))
        )
        tm.layer_indices = new_indices

    # ---- Pre-rotate & cast adapter bases once at context entry ----
    # Since Paley H_12 (x) H_{2^p} is symmetric orthogonal (H^T = H = H^-1):
    #   ((x * s_in) H_768 U * c) V * scale H_m * s_out
    #   == ((x @ U_sp) * c) @ V_sp
    # where U_sp = (U^T H_768 * s_in)^T and V_sp = (V H_m * s_out) * scale.
    def _fold_slot_uv(sub, u_rot: mx.array, v_rot: mx.array, scale: float) -> tuple[mx.array, mx.array]:
        s_in = sub._bundle.in_scales[sub.pid]
        s_out = sub._bundle.out_scales[sub.r0 : sub.r1]
        u_sp_f = fwht_block(u_rot.T.astype(mx.float32), 768, post_scale=s_in, out_dtype=mx.float32).T
        v_sp_f = fwht_block(v_rot.astype(mx.float32), sub.m, post_scale=s_out, out_dtype=mx.float32) * float(scale)
        dt = _safe_inf_dtype(u_sp_f, v_sp_f)
        return u_sp_f.astype(dt), v_sp_f.astype(dt)

    def _fold_rot_uv(u_rot: mx.array, v_rot: mx.array, scale: float) -> tuple[mx.array, mx.array]:
        v_s = v_rot.astype(mx.float32) * float(scale)
        dt = _safe_inf_dtype(u_rot, v_s)
        return u_rot.astype(dt), v_s.astype(dt)

    slot_uv: dict[tuple[int, int, str], tuple[mx.array, mx.array]] = {}
    oproj_uv: dict[tuple[int, int], tuple[mx.array, mx.array]] = {}
    moe_shared_uv: dict[tuple[int, int], tuple[mx.array, mx.array]] = {}
    to_eval: list[mx.array] = []

    at = cfg.adapter_type
    for li in cfg.adapted_layers:
        sa = tm.layers[li].self_attn
        is_core = cfg.core_start <= li < cfg.core_end
        if at == "static":
            for t in cfg.targets:
                m = talc.attn_static[f"L{li}_{t}"]
                sub = getattr(sa, t)
                pair = _fold_rot_uv(m.a, m.b, m.scale) if t == "o_proj" else _fold_slot_uv(sub, m.a, m.b, m.scale)
                if t == "o_proj":
                    oproj_uv[(li, 0)] = pair
                else:
                    slot_uv[(li, 0, t)] = pair
                to_eval.extend(pair)
            if cfg.adapt_moe_shared:
                mm = talc.moe_shared_static[f"L{li}"]
                pair = _fold_rot_uv(mm.a, mm.b, mm.scale)
                moe_shared_uv[(li, 0)] = pair
                to_eval.extend(pair)
        elif at == "loop":
            np_l = cfg.max_passes if is_core else 1
            for p in range(np_l):
                for t in cfg.targets:
                    m = talc.attn_loop[f"L{li}_p{p}_{t}"]
                    sub = getattr(sa, t)
                    pair = _fold_rot_uv(m.a, m.b, m.scale) if t == "o_proj" else _fold_slot_uv(sub, m.a, m.b, m.scale)
                    if t == "o_proj":
                        oproj_uv[(li, p)] = pair
                    else:
                        slot_uv[(li, p, t)] = pair
                    to_eval.extend(pair)
                if cfg.adapt_moe_shared:
                    mm = talc.moe_shared_loop[f"L{li}_p{p}"]
                    pair = _fold_rot_uv(mm.a, mm.b, mm.scale)
                    moe_shared_uv[(li, p)] = pair
                    to_eval.extend(pair)
        elif at in ("hyper_coeff", "hyper_expert"):
            for t in cfg.targets:
                bkey = f"shared_{t}" if cfg.share_basis else f"L{li}_{t}"
                b = talc.attn_basis[bkey]
                sub = getattr(sa, t)
                pair = _fold_rot_uv(b.u, b.v, b.scale) if t == "o_proj" else _fold_slot_uv(sub, b.u, b.v, b.scale)
                if t == "o_proj":
                    oproj_uv[(li, 0)] = pair
                else:
                    slot_uv[(li, 0, t)] = pair
                to_eval.extend(pair)
            if cfg.adapt_moe_shared:
                bkey = "shared" if cfg.share_basis else f"L{li}"
                mb = talc.moe_shared_basis[bkey]
                pair = _fold_rot_uv(mb.u, mb.v, mb.scale)
                moe_shared_uv[(li, 0)] = pair
                to_eval.extend(pair)

    # Pre-fold _CoeffHyperNet static (layer_emb, pass_emb[, budget_k]) -> bias/FiLM/c_bias & cast to FP16
    hn_fast = None
    prev_proj_fast = None
    if at in ("hyper_coeff", "hyper_expert") and talc.hyper_net is not None:
        hn = talc.hyper_net
        ed2 = 2 * cfg.hyper_emb_dim
        w_cond_lp = hn.w_cond[:ed2].astype(mx.float32)
        w_cond_mem = hn.w_cond[ed2:].astype(mx.float32) if hn.mem_dim > 0 else None
        le_proj = hn.layer_emb.astype(mx.float32) @ w_cond_lp[: cfg.hyper_emb_dim]   # [n_ad, H]
        pe_proj = hn.pass_emb.astype(mx.float32) @ w_cond_lp[cfg.hyper_emb_dim :]    # [np+2, H]
        cond_bias_f = le_proj[:, None, :] + pe_proj[None, :, :] + hn.b_h.astype(mx.float32)[None, None, :]
        if hn.budget_emb is not None:
            bi = min(max(int(k_passes), 0), hn.budget_emb.shape[0] - 1)
            cond_bias_f = cond_bias_f + hn.budget_emb[bi].astype(mx.float32)[None, None, :]
        film_f = None
        if hn.w_film is not None:
            wf = hn.w_film.astype(mx.float32)
            lf = hn.layer_emb.astype(mx.float32) @ wf[: cfg.hyper_emb_dim]
            pf = hn.pass_emb.astype(mx.float32) @ wf[cfg.hyper_emb_dim :]
            film_f = 1.0 + mx.tanh(lf[:, None, :] + pf[None, :, :])
        cbias_f = hn.c_bias.astype(mx.float32) if hn.c_bias is not None else None
        chk_arrs = [hn.w_x, cond_bias_f, hn.w_out, hn.b_out]
        if film_f is not None:
            chk_arrs.append(film_f)
        if cbias_f is not None:
            chk_arrs.append(cbias_f)
        h_dt = _safe_inf_dtype(*chk_arrs)
        wx_h = hn.w_x.astype(h_dt)
        cb_h = cond_bias_f.astype(h_dt)
        h_norm = bool(getattr(hn, "hyper_norm", False))
        o_sc = float(getattr(hn, "out_scale", 1.0))
        wo_f = hn.w_out.astype(mx.float32) * o_sc
        bo_f = hn.b_out.astype(mx.float32) * o_sc
        # Reorder attention target coefficient slices to match _QKVGRBundle.ORDER
        # (q_proj, gate_proj, k_proj, v_proj, then o_proj) so the fused bundle
        # consumes one contiguous coeffs[:, :slot_dim] slice with zero runtime gather.
        _b_order = ("q_proj", "gate_proj", "k_proj", "v_proj")
        _orig_pos = {t: i for i, t in enumerate(cfg.targets)}
        _reordered_targets = [t for t in _b_order if t in _orig_pos] + [t for t in cfg.targets if t not in _b_order]
        _perm: list[int] = []
        for _t in _reordered_targets:
            _oi = _orig_pos[_t]
            _perm.extend(range(_oi * cfg.rank, (_oi + 1) * cfg.rank))
        _tot_out = int(wo_f.shape[-1])
        _perm.extend(range(len(cfg.targets) * cfg.rank, _tot_out))
        if _perm != list(range(_tot_out)):
            _pi = mx.array(_perm, dtype=mx.int32)
            wo_f = mx.take(wo_f, _pi, axis=-1)
            bo_f = mx.take(bo_f, _pi, axis=-1)
            if cbias_f is not None:
                cbias_f = mx.take(cbias_f, _pi, axis=-1)
        wo_h = wo_f.astype(h_dt)
        bo_h = bo_f.astype(h_dt)
        omit_bo = h_norm and (cbias_f is not None)
        wm_h = w_cond_mem.astype(h_dt) if w_cond_mem is not None else None
        fs_h = film_f.astype(h_dt) if film_f is not None else None
        co_h = cbias_f.astype(h_dt) if cbias_f is not None else None
        h_cap = float(hn.tanh_cap)
        wx_t_h = mx.contiguous(wx_h.T) if (h_dt == mx.float16 and HIDDEN == 2304 and int(wx_h.shape[1]) <= 256) else None
        if wx_t_h is not None:
            to_eval.append(wx_t_h)
        if hn.w_prev_down is not None and hn.w_prev_up is not None:
            wpd_h = hn.w_prev_down.astype(h_dt)
            wpu_h = hn.w_prev_up.astype(h_dt)
            prev_proj_fast = mx.compile(lambda p: (p.astype(h_dt) @ wpd_h) @ wpu_h)
            to_eval.extend([wpd_h, wpu_h])
        # Specialize compiled hypernet without dynamic branches inside trace
        has_fs = fs_h is not None
        has_co = co_h is not None
        has_lph = bool(getattr(hn, "per_lp_head", False))
        if wm_h is None and not has_fs and not has_co and prev_proj_fast is None and not h_norm and not has_lph:
            _hn_fn = mx.compile(lambda s, cb: _hyper_nomem_raw(s, wx_h, cb, wo_h, bo_h, h_cap))
            hn_mode = "nomem"
        elif has_lph:
            bo_arg = None if omit_bo else bo_h
            _hn_noex = mx.compile(
                lambda s, cb, fs, wo_s, co: _hyper_v2_raw(s, wx_h, cb, fs if has_fs else None, None, wo_s, bo_arg, co if has_co else None, h_cap, h_norm)
            )
            _hn_ex = mx.compile(
                lambda s, cb, fs, wo_s, co, ex: _hyper_v2_raw(s, wx_h, cb, fs if has_fs else None, ex, wo_s, bo_arg, co if has_co else None, h_cap, h_norm)
            )
            _dummy_h = mx.zeros((1,), dtype=h_dt)
            _hn_fn = (_hn_noex, _hn_ex, _dummy_h, wo_h)
            hn_mode = "v2_lph"
            to_eval.append(_dummy_h)
        else:
            bo_arg = None if omit_bo else bo_h
            _hn_noex = mx.compile(
                lambda s, cb, fs, co: _hyper_v2_raw(s, wx_h, cb, fs if has_fs else None, None, wo_h, bo_arg, co if has_co else None, h_cap, h_norm)
            )
            _hn_ex = mx.compile(
                lambda s, cb, fs, co, ex: _hyper_v2_raw(s, wx_h, cb, fs if has_fs else None, ex, wo_h, bo_arg, co if has_co else None, h_cap, h_norm)
            )
            _dummy_h = mx.zeros((1,), dtype=h_dt)
            _hn_fn = (_hn_noex, _hn_ex, _dummy_h)
            hn_mode = "v2"
            to_eval.append(_dummy_h)
        hn_fast = (hn_mode, cb_h, wm_h, fs_h, co_h, _hn_fn)
        to_eval.extend([wx_h, cb_h, wo_h, bo_h])
        for opt_a in (wm_h, fs_h, co_h):
            if opt_a is not None:
                to_eval.append(opt_a)

    # Pack contiguous per-(layer, pass) Q/Gate/K/V spatial bases for 2-launch decode/verify
    _b_order = ("q_proj", "gate_proj", "k_proj", "v_proj")
    bundle_targets = tuple(t for t in _b_order if t in cfg.targets)
    reordered_targets = bundle_targets + tuple(t for t in cfg.targets if t not in _b_order)
    _blk_ranges = {"q_proj": (0, 1, 2), "gate_proj": (3, 4, 5), "k_proj": (6,), "v_proj": (7,)}
    _smap = [-1] * 8
    _bmap = [-1] * 8
    _next_blk = 0
    for _si, _bt in enumerate(bundle_targets):
        for _bi in _blk_ranges[_bt]:
            _smap[_bi] = _si
            _bmap[_bi] = _next_blk
            _next_blk += 1
    slot_map_t = tuple(_smap)
    blk_map_t = tuple(_bmap)
    m_act_b = _next_blk * 1024
    n_bslots = len(bundle_targets)
    slot_dim = n_bslots * cfg.rank
    has_oproj = "o_proj" in cfg.targets
    o_c_off = slot_dim
    has_q_b = "q_proj" in bundle_targets
    has_g_b = "gate_proj" in bundle_targets
    has_k_b = "k_proj" in bundle_targets
    has_v_b = "v_proj" in bundle_targets
    n_qg_b = int(has_q_b) + int(has_g_b)

    bundle_uv: dict[tuple[int, int], tuple[Any, ...]] = {}
    if n_bslots > 0 and at != "none":
        _pkeys = sorted({(li, pk) for (li, pk, _) in slot_uv})
        for li, pk in _pkeys:
            b_obj = tm.layers[li].self_attn.__dict__.get("_qkvgr_bundle")
            if b_obj is None:
                continue
            pairs_b = [slot_uv[(li, pk, t)] for t in bundle_targets]
            if not all(u.dtype == mx.float16 and v.dtype == mx.float16 for u, v in pairs_b):
                continue
            us = [u for u, _ in pairs_b]
            vs = [v for _, v in pairs_b]
            u_all = mx.contiguous(mx.concatenate(us, axis=-1))
            v_t = mx.contiguous(mx.concatenate(vs, axis=-1))
            u_qg = mx.contiguous(mx.concatenate(us[:n_qg_b], axis=-1)) if n_qg_b > 0 else None
            u_kv = mx.contiguous(mx.concatenate(us[n_qg_b:], axis=-1)) if (has_k_b or has_v_b) else None
            u_k = mx.contiguous(us[n_qg_b]) if has_k_b else None
            u_v = mx.contiguous(us[n_qg_b + int(has_k_b)]) if has_v_b else None
            bundle_uv[(li, pk)] = (u_all, v_t, u_qg, u_kv, u_k, u_v)
            to_eval.extend(x_a for x_a in (u_all, v_t, u_qg, u_kv, u_k, u_v) if x_a is not None)

    # Pre-slice per-visit hypernetwork weights so decode executes zero Slice ops
    adapted_set = talc._adapted_set
    layer_to_slot = talc._layer_to_slot
    target_offsets = [(t, i * cfg.rank, (i + 1) * cfg.rank) for i, t in enumerate(reordered_targets)]
    moe_c_off = len(reordered_targets) * cfg.rank
    exp_c_off = moe_c_off + (cfg.moe_rank if cfg.adapt_moe_shared else 0)
    need_moe_swap = bool(cfg.adapt_moe_shared or at == "hyper_expert" or cfg.dynamic_router)

    core_span = (loop.core_end - loop.core_start) if loop is not None else 0
    has_msg_refiner = talc.msg_refiner is not None
    per_layer_msg = int(tm.message_queries.shape[1]) if loop is not None else 0

    hn_kernel_pack = None
    if hn_fast is not None and wx_t_h is not None:
        _h_dim = int(wx_h.shape[1])
        _o_dim = int(wo_h.shape[-1])
        _has_fs_k = fs_h is not None
        _has_co_k = co_h is not None
        _has_bo_k = not omit_bo
        _dmy_k = mx.zeros((1,), dtype=mx.float16)
        _k_noex = _talc_hyper_v2_kernel(_h_dim, _o_dim, _has_fs_k, False, _has_bo_k, _has_co_k, h_cap, h_norm)
        _k_ex = _talc_hyper_v2_kernel(_h_dim, _o_dim, _has_fs_k, True, _has_bo_k, _has_co_k, h_cap, h_norm)
        hn_kernel_pack = (_k_noex, _k_ex, wx_t_h, bo_h if _has_bo_k else _dmy_k, _dmy_k, _o_dim)
        to_eval.append(_dmy_k)

    visit_plan: list[tuple[Any, ...] | None] = []
    for _v, _li in enumerate(tm.layer_indices):
        if _li not in adapted_set:
            visit_plan.append(None)
            continue
        _sa = tm.layers[_li].self_attn
        _mlp_d = tm.layers[_li].mlp.__dict__
        _b_obj = _sa.__dict__.get("_qkvgr_bundle")
        _b_d = _b_obj.__dict__ if (_b_obj is not None and _sa.sharding_group is None) else None
        _op_d = _sa.o_proj.__dict__ if has_oproj else None
        _is_core = cfg.core_start <= _li < cfg.core_end
        if loop is not None and _li < loop.core_start:
            _pid = -1
        elif loop is not None and _li < loop.core_end:
            _pid = (_v - loop.core_start) // core_span
        else:
            _pid = k_passes
        _pk = min(max(_pid, 0), cfg.max_passes - 1) if (at == "loop" and _is_core) else 0
        _buv = bundle_uv.get((_li, _pk))
        _op_pair = oproj_uv.get((_li, _pk)) if has_oproj else None
        _slot_ents = tuple((getattr(_sa, _t).__dict__, slot_uv[(_li, _pk, _t)], _c0, _c1) for _t, _c0, _c1 in target_offsets if _t != "o_proj")
        _moe_pair = moe_shared_uv.get((_li, _pk)) if cfg.adapt_moe_shared else None
        _hn_slices = None
        if hn_fast is not None:
            _sl = layer_to_slot[_li]
            _psl = talc._pass_slot(_li, _pid)
            _dmy_s = hn_kernel_pack[4] if hn_kernel_pack is not None else mx.zeros((1,), dtype=h_dt)
            _cb_s = mx.contiguous(cb_h[_sl, _psl])
            _fs_s = mx.contiguous(fs_h[_sl, _psl]) if fs_h is not None else _dmy_s
            _co_s = mx.contiguous(co_h[_sl, _psl]) if co_h is not None else _dmy_s
            _wo_s = mx.contiguous(wo_h[_sl, _psl]) if bool(getattr(talc.hyper_net, "per_lp_head", False)) else wo_h
            _hn_slices = (_cb_s, _fs_s, _co_s, _wo_s, _sl, _psl)
            to_eval.extend([_cb_s, _fs_s, _co_s])
            if _wo_s is not wo_h:
                to_eval.append(_wo_s)
        visit_plan.append((_is_core, _b_d, _buv, _op_d, _op_pair, _slot_ents, _mlp_d, _moe_pair, _hn_slices))

    if to_eval:
        mx.eval(*to_eval)

    def _bind_fast(layer: Any, li: int, pass_id: int, state_hint: mx.array, rec_mem: mx.array | None, prev_h: mx.array | None) -> None:
        sa = layer.self_attn
        mlp = layer.mlp
        slot = layer_to_slot[li]
        p_slot = talc._pass_slot(li, pass_id)
        is_core = cfg.core_start <= li < cfg.core_end
        p_idx = min(max(pass_id, 0), cfg.max_passes - 1) if is_core else 0

        if at == "static":
            for t in cfg.targets:
                getattr(sa, t).__dict__["_talc_fast"] = (oproj_uv[(li, 0)] if t == "o_proj" else slot_uv[(li, 0, t)], None)
            if cfg.adapt_moe_shared:
                mlp.__dict__["_talc_out_fast"] = (moe_shared_uv[(li, 0)], None)
        elif at == "loop":
            for t in cfg.targets:
                getattr(sa, t).__dict__["_talc_fast"] = (oproj_uv[(li, p_idx)] if t == "o_proj" else slot_uv[(li, p_idx, t)], None)
            if cfg.adapt_moe_shared:
                mlp.__dict__["_talc_out_fast"] = (moe_shared_uv[(li, p_idx)], None)
        elif hn_fast is not None:
            hn_mode, cb_h, wm_h, fs_h, co_h, hn_fn = hn_fast
            n_rows = state_hint.size // HIDDEN
            s2 = state_hint.reshape(n_rows, HIDDEN)
            cb = cb_h[slot, p_slot]
            if hn_mode == "nomem":
                coeffs = hn_fn(s2, cb)
            elif hn_mode == "v2_lph":
                hn_noex, hn_ex, dmy, wo_all = hn_fn
                fs = fs_h[slot, p_slot] if fs_h is not None else dmy
                co = co_h[slot, p_slot] if co_h is not None else dmy
                wo_s = wo_all[slot, p_slot]
                ex = prev_h if (prev_h is not None and is_core) else None
                if wm_h is not None and rec_mem is not None:
                    mh = rec_mem.reshape(n_rows, cfg.mem_dim).astype(wm_h.dtype) @ wm_h
                    ex = mh if ex is None else (ex + mh)
                coeffs = hn_noex(s2, cb, fs, wo_s, co) if ex is None else hn_ex(s2, cb, fs, wo_s, co, ex)
            else:
                hn_noex, hn_ex, dmy = hn_fn
                fs = fs_h[slot, p_slot] if fs_h is not None else dmy
                co = co_h[slot, p_slot] if co_h is not None else dmy
                ex = prev_h if (prev_h is not None and is_core) else None
                if wm_h is not None and rec_mem is not None:
                    mh = rec_mem.reshape(n_rows, cfg.mem_dim).astype(wm_h.dtype) @ wm_h
                    ex = mh if ex is None else (ex + mh)
                coeffs = hn_noex(s2, cb, fs, co) if ex is None else hn_ex(s2, cb, fs, co, ex)
            for t, c0, c1 in target_offsets:
                cs = coeffs[:, c0:c1]
                pair = oproj_uv[(li, 0)] if t == "o_proj" else slot_uv[(li, 0, t)]
                getattr(sa, t).__dict__["_talc_fast"] = (pair, cs)
            if cfg.adapt_moe_shared:
                c_m = coeffs[:, moe_c_off : moe_c_off + cfg.moe_rank]
                mlp.__dict__["_talc_out_fast"] = (moe_shared_uv[(li, 0)], c_m)
            if at == "hyper_expert" and talc.expert_emb is not None and talc.expert_hyper_w is not None:
                tok_ctx = coeffs[:, exp_c_off : exp_c_off + cfg.expert_emb_dim].astype(mx.float32)
                e_tab = talc.expert_emb[slot]
                ew = talc.expert_hyper_w
                eb = talc.expert_hyper_b
                bg = talc.expert_basis["shared_g" if cfg.share_basis else f"L{li}_g"]
                bu = talc.expert_basis["shared_u" if cfg.share_basis else f"L{li}_u"]
                er = cfg.expert_rank
                cap_t = cfg.hyper_tanh_cap

                def _gu_hook(xr, ids, src, _tc=tok_ctx, _et=e_tab, _ew=ew, _eb=eb, _bg=bg, _bu=bu, _er=er, _cap=cap_t):
                    hg_tok = xr.astype(_bg.u.dtype) @ _bg.u
                    hu_tok = xr.astype(_bu.u.dtype) @ _bu.u
                    ctx_r = mx.take(_tc, src, axis=0)
                    emb_r = mx.take(_et, ids, axis=0).astype(mx.float32)
                    joint = (ctx_r + ctx_r * emb_r).astype(_ew.dtype)
                    c_gu = (joint @ _ew + _eb).astype(mx.float32)
                    if _cap > 0.0:
                        c_gu = _cap * mx.tanh(c_gu / _cap)
                    cg = c_gu[:, :_er].astype(_bg.v.dtype)
                    cu = c_gu[:, _er:].astype(_bu.v.dtype)
                    dg = ((mx.take(hg_tok, src, axis=0) * cg) @ _bg.v).astype(mx.float32) * _bg.scale
                    du = ((mx.take(hu_tok, src, axis=0) * cu) @ _bu.v).astype(mx.float32) * _bu.scale
                    return dg, du

                mlp.__dict__["_talc_gu_hook"] = _gu_hook

        if cfg.dynamic_router and talc.router_bias is not None:
            rb = talc.router_bias[slot, p_slot]
            if cfg.router_rank > 0 and talc.router_down is not None and talc.router_up is not None:
                rd = talc.router_down[slot]
                ru = talc.router_up[slot, p_slot]
                mlp.__dict__["_talc_router_hook"] = lambda xf, _rb=rb, _rd=rd, _ru=ru: _rb + (_norm_f32(xf) @ _rd) @ _ru
            else:
                mlp.__dict__["_talc_router_hook"] = lambda xf, _rb=rb: _rb

    def _unbind_fast(layer: Any) -> None:
        sa = layer.self_attn
        for t in cfg.targets:
            getattr(sa, t).__dict__.pop("_talc_fast", None)
        if need_moe_swap:
            mlp = layer.mlp
            mlp.__dict__.pop("_talc_out_fast", None)
            mlp.__dict__.pop("_talc_out_hook", None)
            mlp.__dict__.pop("_talc_gu_hook", None)
            mlp.__dict__.pop("_talc_router_hook", None)

    def _swap(mod, call_fn, tag):
        orig = mod.__class__
        saved_cls.append((mod, orig))
        mod.__class__ = type(f"{orig.__name__}_{tag}", (orig,), {"__call__": call_fn})

    # Zero-extra-FWHT spatial-folded QKVGR slot call
    def _inf_run_fused(self, xq: mx.array, xk: mx.array, xv: mx.array) -> tuple[mx.array, ...]:
        bf = self.__dict__.get("_talc_bfast")
        b, t, _ = xq.shape
        xq2 = xq.reshape(t, HIDDEN)
        xk2 = xq2 if (xk is xq) else xk.reshape(t, HIDDEN)
        xv2 = xq2 if (xv is xq) else (xk2 if (xv is xk) else xv.reshape(t, HIDDEN))
        y = qkvgr_fused_forward(
            xq2, xk2, xv2, self.in_scales, self.out_scales, self.wg_all, self.w_all,
            is_e2m5=self.is_e2m5, t_tab_h=self.t_tab_h,
        )
        if bf is None or t < 1 or t > 8:
            self.__dict__["_talc_handled"] = False
            y3 = y.reshape(b, t, 8576)
            return (y3[..., 0:3072], y3[..., 3072:6144], y3[..., 6144:7168], y3[..., 7168:8192], y3[..., 8192:8576])
        (u_all, v_t, u_qg, u_kv, u_k, u_v), c_slots = bf
        if xk2 is xq2 and xv2 is xq2:
            h = _qkvg_down_plain(xq2, u_all) if c_slots is None else _qkvg_down_scale(xq2, u_all, c_slots)
        else:
            parts = []
            if u_qg is not None:
                parts.append(xq2.astype(mx.float16) @ u_qg)
            if xk2 is xv2 and u_kv is not None:
                parts.append(xk2.astype(mx.float16) @ u_kv)
            else:
                if u_k is not None:
                    parts.append(xk2.astype(mx.float16) @ u_k)
                if u_v is not None:
                    parts.append(xv2.astype(mx.float16) @ u_v)
            h = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)
            if c_slots is not None:
                h = h * c_slots
        kern = _talc_qkvg_up_add_kernel(cfg.rank, n_bslots, t, slot_map_t, blk_map_t, m_act_b)
        y_mod = kern(
            inputs=[y, h, v_t],
            template=[("OT", mx.bfloat16)],
            grid=(8192, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(t, 8192)],
            output_dtypes=[mx.bfloat16],
        )[0].reshape(b, t, 8192)
        self.__dict__["_talc_handled"] = True
        return (y_mod[..., 0:3072], y_mod[..., 3072:6144], y_mod[..., 6144:7168], y_mod[..., 7168:8192], y[:, 8192:8576].reshape(b, t, 384))

    def _inf_slot(self, x: mx.array) -> mx.array:
        cached = self._bundle.active
        if cached is not None:
            if self._bundle.__dict__.get("_talc_handled"):
                return cached[self.pid]
            fast = self.__dict__.get("_talc_fast")
            if fast is None:
                return cached[self.pid]
            base = cached[self.pid]
            (u_sp, v_sp), c = fast
            x2 = x.reshape(x.size // HIDDEN, HIDDEN)
            return _apply_lora_add(base, x2, u_sp, v_sp) if c is None else _apply_coeff_add(base, x2, u_sp, v_sp, c)
        orig = x.shape
        out_dtype = x.dtype
        rows = x.size // HIDDEN
        x2 = x.reshape(rows, HIDDEN)
        xh = fwht_block(x2, 768, pre_scale=self._bundle.in_scales[self.pid], out_dtype=mx.float16)
        wg = self._bundle.wg_all[self.w0 : self.w1]
        if self._bundle.is_e2m5:
            y_rot = dense_e2m5_project(xh, self._bundle.w_all[self.r0 : self.r1], wg)
        else:
            t0 = (self.r0 // 16) * (HIDDEN // 16)
            t1 = (self.r1 // 16) * (HIDDEN // 16)
            y_rot = dense_v1_4_project(xh, self._bundle.w_all[t0:t1], self._bundle.t_tab_h, wg, self.m)
        fast = self.__dict__.get("_talc_fast")
        base = fwht_block(y_rot, self.m, post_scale=self._bundle.out_scales[self.r0 : self.r1], out_dtype=out_dtype).reshape(*orig[:-1], self.m)
        if fast is None:
            return base
        (u_sp, v_sp), c = fast
        return _apply_lora_add(base, x2, u_sp, v_sp) if c is None else _apply_coeff_add(base, x2, u_sp, v_sp, c)

    # Rotated-domain FP16 o_proj call (reuses xh and single inverse FWHT!)
    def _inf_oproj(self, x: mx.array) -> mx.array:
        fast = self.__dict__.get("_talc_fast")
        orig = x.shape
        out_dtype = x.dtype
        rows = x.size // self.n
        xh = fwht_block(x.reshape(rows, self.n), self.rot_in, pre_scale=self.in_scale, out_dtype=mx.float16)
        if self.is_e2m5:
            y_rot = dense_e2m5_project(xh, self.weight_e2m5, self.wave_gamma)
        else:
            y_rot = dense_v1_4_project(xh, self.trellis, self._t_tab, self.wave_gamma, self.m)
        if fast is not None:
            (u_r, v_r), c = fast
            y_rot = _apply_lora_rot(y_rot, xh, u_r, v_r) if c is None else _apply_coeff_rot(y_rot, xh, u_r, v_r, c)
        return fwht_block(y_rot, self.rot_out, post_scale=self.out_scale, out_dtype=out_dtype).reshape(*orig[:-1], self.m)

    def _inf_moe(self, x: mx.array, speculative_verify: bool = False) -> mx.array:
        rb_h = self.__dict__.get("_talc_router_hook")
        gu_h = self.__dict__.get("_talc_gu_hook")
        out_fast = self.__dict__.get("_talc_out_fast")
        out_h = self.__dict__.get("_talc_out_hook")
        b, t, h = x.shape
        n = b * t
        x2 = x.reshape(n, h)
        xf = x2.astype(mx.float32)
        logits = (self.gate_weight @ xf.reshape(n, h, 1)).reshape(n, NEXP)
        if rb_h is not None:
            logits = logits + rb_h(xf)
        route = fused_route if n * NEXP <= ROUTE_MAX_THREADS else _route_ops
        ids, src, order, weights = route(logits, self.e_score_correction_bias, self.top_k, self.route_scale)
        ac_ref = self.__dict__.get("_adaptive_cache_ref")
        ac = ac_ref() if ac_ref is not None else None
        if ac is not None:
            ac.record(self.__dict__["_layer_idx"], n, ids)
        x_rot = fwht_block(x2, 768, pre_scale=self.su_gu, out_dtype=mx.float16)
        if self._gate.all_fast and self._up.all_fast:
            g_rot, u_rot = routed_expert_fast_gate_up(x_rot, self._gate, self._up, ids, src, n_tokens=n)
        else:
            g_rot, u_rot = routed_expert_mixed_gate_up(x_rot, self._gate, self._up, ids, src, n_tokens=n)
        if gu_h is not None:
            dg, du = gu_h(x_rot, ids, src)
            g_rot = g_rot + dg
            u_rot = u_rot + du
        a_rot = fused_moe_mid(
            g_rot, u_rot, ids,
            self.sv_g_bits, self._gate.ws, self.sv_u_bits, self._up.ws,
            self.su_d_bits, self._down.rate_ids, out_dtype=mx.float16,
        )
        y_rot = self._down.project(a_rot, ids, src, order, n_tokens=n, use_src=False, use_dst=True, apply_ws=True)
        e_orig = mx.put_along_axis(mx.zeros_like(ids), order, ids, axis=0) if self._down.has_fp4 else ids
        out = fused_moe_combine(
            y_rot, e_orig, weights, self.sv_d, self._down.rate_ids,
            has_fp4=self._down.has_fp4, top_k=self.top_k, out_dtype=x.dtype,
        )
        if out_fast is not None:
            (u_m, v_m), c_m = out_fast
            out = _apply_lora_rot(out, x_rot, u_m, v_m) if c_m is None else _apply_coeff_rot(out, x_rot, u_m, v_m, c_m)
        elif out_h is not None:
            out = out + out_h(x_rot, x2).astype(x.dtype)
        return out.reshape(b, t, h)

    for li in cfg.adapted_layers:
        layer = tm.layers[li]
        sa = layer.self_attn
        b_obj = sa.__dict__.get("_qkvgr_bundle")
        if b_obj is not None and (li, 0) in bundle_uv and sa.sharding_group is None:
            _b_orig = b_obj.__class__
            saved_cls.append((b_obj, _b_orig))
            b_obj.__class__ = type(f"{_b_orig.__name__}_TalcBundle", (_b_orig,), {"run_fused": _inf_run_fused})
        for attr in cfg.targets:
            sub = getattr(sa, attr)
            if attr == "o_proj":
                _swap(sub, _inf_oproj, "TalcInf")
            elif "_bundle" in sub.__dict__:
                _swap(sub, _inf_slot, "TalcInf")
        if need_moe_swap:
            _swap(layer.mlp, _inf_moe, "TalcInf")

    def _inf_tm_call(self, inputs, cache=None, input_embeddings=None, skip_final_norm=False, capture_layer_ids=None, speculative_verify=False):
        captures = {}
        requested = set(capture_layer_ids or ())
        x = self.embed(inputs) if input_embeddings is None else input_embeddings
        blocks = []
        bank = None
        pass_messages = None
        prelude = None
        prelude_blocks = []
        prev_h = None
        rec_mem = talc.init_memory(x)
        visits = len(self.layer_indices)
        if cache and len(cache) != visits:
            raise ValueError("Inkling 2 requires a separate cache for every layer visit")
        do_sched = bool(_SCHED_EVERY) and (bool(cache) or speculative_verify)
        for visit, index in enumerate(self.layer_indices):
            if loop is not None and index < loop.core_start:
                pass_id = -1
            elif loop is not None and index < loop.core_end:
                pass_id = (visit - loop.core_start) // core_span
            else:
                pass_id = k_passes
            if loop is not None and index == loop.core_start:
                if visit == index:
                    prelude, prelude_blocks = x, blocks.copy()
                    prev_h = None
                else:
                    states = mx.stack([*blocks[len(prelude_blocks) + 1 :], x], axis=-2)
                    bank = mx.fast.rms_norm(states.astype(mx.float32), None, 1e-6)
                    if prev_proj_fast is not None:
                        pp = bank[..., -1, :]
                        prev_h = prev_proj_fast(pp.reshape(pp.size // HIDDEN, HIDDEN))
                    rec_mem, x_in = talc.update_memory(rec_mem, prelude, x, pass_id=pass_id)
                    x, blocks = x_in, prelude_blocks.copy()
                    if not has_msg_refiner:
                        queries = self.message_queries
                        scores = (queries.reshape(-1, queries.shape[-1]) @ bank.swapaxes(-1, -2)) * (x.shape[-1] ** -0.5)
                        pass_messages = mx.softmax(scores, axis=-1) @ bank
            messages = None
            if loop is not None and index < loop.core_end:
                if has_msg_refiner and bank is not None:
                    query = self.message_queries[index - loop.core_start]
                    messages = talc.refine_messages(query, bank, x, rec_mem, layer_idx=index, pass_id=pass_id)
                elif pass_messages is not None:
                    at_m = (index - loop.core_start) * per_layer_msg
                    messages = pass_messages[..., at_m : at_m + per_layer_msg, :]
            if visit in requested:
                captures[visit] = x
            layer = self.layers[index]
            vp = visit_plan[visit]
            if vp is not None:
                is_core_v, b_d, buv, op_d, op_pair, slot_ents, mlp_d, moe_pair, hn_sl = vp
                use_fused_b = (b_d is not None and buv is not None and x.ndim == 3 and x.shape[0] == 1 and 1 <= x.shape[1] <= 8 and x.dtype == mx.bfloat16)
                if at == "static" or at == "loop":
                    if use_fused_b:
                        b_d["_talc_bfast"] = (buv, None)
                    else:
                        for sd, pair, _, _ in slot_ents:
                            sd["_talc_fast"] = (pair, None)
                    if op_d is not None:
                        op_d["_talc_fast"] = (op_pair, None)
                    if moe_pair is not None:
                        mlp_d["_talc_out_fast"] = (moe_pair, None)
                elif hn_sl is not None:
                    cb_s, fs_s, co_s, wo_s, slot_v, pslot_v = hn_sl
                    n_rows = x.size // HIDDEN
                    s2 = x.reshape(n_rows, HIDDEN)
                    ex = prev_h if (prev_h is not None and is_core_v) else None
                    if wm_h is not None and rec_mem is not None:
                        mh = rec_mem.reshape(n_rows, cfg.mem_dim).astype(wm_h.dtype) @ wm_h
                        ex = mh if ex is None else (ex + mh)
                    if hn_kernel_pack is not None and 1 <= n_rows <= 8 and s2.dtype == mx.bfloat16:
                        k_noex, k_ex, wx_tk, bo_k, dmy_k, o_dim_k = hn_kernel_pack
                        kn = k_noex if ex is None else k_ex
                        coeffs = kn(
                            inputs=[s2, wx_tk, cb_s, fs_s, dmy_k if ex is None else ex, wo_s, bo_k, co_s],
                            grid=(256, n_rows, 1),
                            threadgroup=(256, 1, 1),
                            output_shapes=[(n_rows, o_dim_k)],
                            output_dtypes=[mx.float16],
                        )[0]
                    else:
                        hn_mode, _, _, _, _, hn_fn = hn_fast
                        if hn_mode == "nomem":
                            coeffs = hn_fn(s2, cb_s)
                        elif hn_mode == "v2_lph":
                            coeffs = hn_fn[0](s2, cb_s, fs_s, wo_s, co_s) if ex is None else hn_fn[1](s2, cb_s, fs_s, wo_s, co_s, ex)
                        else:
                            coeffs = hn_fn[0](s2, cb_s, fs_s, co_s) if ex is None else hn_fn[1](s2, cb_s, fs_s, co_s, ex)
                    if use_fused_b:
                        b_d["_talc_bfast"] = (buv, coeffs[:, :slot_dim])
                    else:
                        for sd, pair, c0, c1 in slot_ents:
                            sd["_talc_fast"] = (pair, coeffs[:, c0:c1])
                    if op_d is not None:
                        op_d["_talc_fast"] = (op_pair, coeffs[:, o_c_off : o_c_off + cfg.rank])
                    if moe_pair is not None:
                        mlp_d["_talc_out_fast"] = (moe_pair, coeffs[:, moe_c_off : moe_c_off + cfg.moe_rank])
                    if at == "hyper_expert" or cfg.dynamic_router:
                        _bind_fast(layer, index, pass_id, x, rec_mem, prev_h)
                if cfg.dynamic_router and at in ("static", "loop"):
                    _bind_fast(layer, index, pass_id, x, rec_mem, prev_h)
                try:
                    x = layer(x, blocks, cache[visit] if cache else None, messages, speculative_verify=speculative_verify)
                finally:
                    if use_fused_b:
                        b_d["_talc_bfast"] = None
                        b_d["_talc_handled"] = False
                    if (not use_fused_b) or at == "hyper_expert" or cfg.dynamic_router:
                        for sd, _, _, _ in slot_ents:
                            sd.pop("_talc_fast", None)
                    if op_d is not None:
                        op_d.pop("_talc_fast", None)
                    if need_moe_swap:
                        mlp_d.pop("_talc_out_fast", None)
                        if at == "hyper_expert" or cfg.dynamic_router:
                            mlp_d.pop("_talc_out_hook", None)
                            mlp_d.pop("_talc_gu_hook", None)
                            mlp_d.pop("_talc_router_hook", None)
            else:
                x = layer(x, blocks, cache[visit] if cache else None, messages, speculative_verify=speculative_verify)
            if do_sched and (visit + 1) % _SCHED_EVERY == 0:
                mx.async_eval(x)
        h = self.final_input(blocks, x)[..., 0, :]
        normalized = self.norm(h).astype(x.dtype)
        if visits in requested:
            captures[visits] = normalized
        result = h if skip_final_norm else normalized
        if capture_layer_ids is not None:
            return result, [captures[i] for i in capture_layer_ids]
        return result

    _swap(tm, _inf_tm_call, "TalcInf")
    try:
        yield language_model
    finally:
        for mod, orig in reversed(saved_cls):
            mod.__class__ = orig
        tm.layer_indices = orig_indices
        tm.loop = orig_loop


# ---------------------------------------------------------------------------
# Variable-pass DSpark tap remapping & lightweight TapAdapter (lossless spec!)
# ---------------------------------------------------------------------------

def default_dspark_tap_ids(num_passes: int, *, core_start: int = 6, core_end: int = 18, n_layers: int = NLAYERS) -> list[int]:
    """Map published 48-visit (k=3) DSpark taps ``[5, 23, 41, 48]`` to ``k`` core passes.

    Preserves exact layer identities where possible: end-of-prelude ``L05`` (visit 5),
    mid-core ``L11`` on final/penultimate pass, end-of-core ``L17`` on final pass, and
    final normalized residual state (visit ``12 + 12*k``).
    """
    k = max(1, int(num_passes))
    span = core_end - core_start
    coda = n_layers - core_end
    visits = core_start + k * span + coda
    if k == 3 and core_start == 6 and core_end == 18 and n_layers == 24:
        return [5, 23, 41, 48]
    if k == 2 and core_start == 6 and core_end == 18 and n_layers == 24:
        return [5, 23, 29, 36]
    if k == 1 and core_start == 6 and core_end == 18 and n_layers == 24:
        return [5, 11, 17, 24]
    mid_pass = max(0, k - 2)
    v_mid = core_start + mid_pass * span + (span // 2 - 1)
    v_last_core = core_start + (k - 1) * span + (span - 1)
    return [core_start - 1, v_mid, v_last_core, visits]


class DsparkTapAdapter(nn.Module):
    """Lightweight identity-init adapter mapping ``k``-pass target taps -> 48-visit DSpark taps.

    Tap 0 (visit 5, prelude output) is identical across loop counts and passed through
    unchanged. Taps 1..3 use a cross-tap linear mixer ``alpha[3, n_in]`` plus optional
    zero-initialized low-rank residual projectors ``((h_j @ A_j) @ B_j)`` and diagonal scale.
    Speculative verification remains 100% exact against the target's own logits.
    """

    def __init__(self, tap_ids: list[int], *, rank: int = 32, hidden_dim: int = HIDDEN, seed: int = 0):
        super().__init__()
        self.tap_ids = [int(v) for v in tap_ids]
        n_in = len(self.tap_ids)
        if n_in < 4:
            raise ValueError(f"DsparkTapAdapter requires >= 4 input taps, got {n_in}")
        self.n_in = n_in
        self.rank = int(rank)
        self.hidden_dim = int(hidden_dim)
        # Identity init selecting the last 3 taps for outputs 1..3 (tap 0 passed through exactly)
        a0 = mx.zeros((3, n_in), dtype=mx.float32)
        src_idx = [n_in - 3, n_in - 2, n_in - 1]
        for oi, si in enumerate(src_idx):
            a0 = a0.at[oi, si].add(1.0)
        self.alpha = a0  # [3, n_in]
        self.diag_delta = mx.zeros((3, hidden_dim), dtype=mx.float32)
        if self.rank > 0:
            key = mx.random.key(seed)
            keys = mx.random.split(key, 3)
            sc = 1.0 / math.sqrt(float(hidden_dim))
            self.a_proj = mx.stack([mx.random.normal((hidden_dim, self.rank), key=keys[i]) * sc for i in range(3)], axis=0)
            self.b_proj = mx.zeros((3, self.rank, hidden_dim), dtype=mx.float32)
        else:
            self.a_proj = None
            self.b_proj = None

    def __call__(self, taps: mx.array) -> mx.array:
        # taps: [B, T, n_in, D] or [N, n_in, D] -> returns [..., 4, D]
        orig_shape = taps.shape[:-2]
        d = self.hidden_dim
        dt = taps.dtype
        h = taps.reshape(-1, self.n_in, d).astype(mx.float32)  # [N, n_in, D]
        out0 = h[:, 0:1, :]
        outs = [out0]
        for oi in range(3):
            # Cross-tap scalar mix
            w = self.alpha[oi]  # [n_in]
            m = mx.sum(h * w[None, :, None], axis=1)  # [N, D]
            m = m * (1.0 + self.diag_delta[oi][None, :])
            if self.a_proj is not None and self.b_proj is not None:
                m = m + (m @ self.a_proj[oi]) @ self.b_proj[oi]
            outs.append(m[:, None, :])
        res = mx.concatenate(outs, axis=1)  # [N, 4, D]
        return res.reshape(*orig_shape, 4, d).astype(dt)


def save_tap_adapter(out_dir: str | Path, adapter: DsparkTapAdapter, *, num_passes: int, metadata: dict[str, Any] | None = None) -> Path:
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    cfg = {"tap_ids": adapter.tap_ids, "rank": adapter.rank, "hidden_dim": adapter.hidden_dim, "num_passes": int(num_passes)}
    if metadata:
        cfg["_metadata"] = metadata
    (p / "dspark_tap_adapter.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    weights = {k: v for k, v in tree_flatten(adapter.parameters())}
    mx.save_safetensors(str(p / "dspark_tap_adapter.safetensors"), weights)
    return p


def load_tap_adapter(in_dir: str | Path) -> DsparkTapAdapter:
    p = Path(in_dir)
    raw = json.loads((p / "dspark_tap_adapter.json").read_text(encoding="utf-8"))
    ad = DsparkTapAdapter(raw["tap_ids"], rank=int(raw.get("rank", 0)), hidden_dim=int(raw.get("hidden_dim", HIDDEN)))
    weights = mx.load(str(p / "dspark_tap_adapter.safetensors"))
    ad.load_weights(list(weights.items()), strict=True)
    mx.eval(ad.parameters())
    return ad


@contextmanager
def dspark_tap_context(
    draft,
    *,
    num_passes: int,
    tap_ids: list[int] | None = None,
    tap_adapter: DsparkTapAdapter | None = None,
):
    """Temporarily remap a published 48-visit Inkling DSpark drafter to ``num_passes`` visits.

    Optionally applies a compiled FP16 ``DsparkTapAdapter`` inside ``draft.update_context``
    before DFlare mixing. Restores ``draft.config.target_layer_ids`` and ``draft.__class__``
    on exit. Target verification stays 100% lossless.
    """
    orig_taps = list(draft.config.target_layer_ids)
    orig_cls = draft.__class__
    new_taps = list(tap_adapter.tap_ids) if tap_adapter is not None else (list(tap_ids) if tap_ids is not None else default_dspark_tap_ids(num_passes))
    draft.config.target_layer_ids = new_taps
    if tap_adapter is not None:
        n_in = tap_adapter.n_in
        d = tap_adapter.hidden_dim
        arrs = [tap_adapter.alpha, tap_adapter.diag_delta]
        if tap_adapter.a_proj is not None and tap_adapter.b_proj is not None:
            arrs.extend([tap_adapter.a_proj, tap_adapter.b_proj])
        dt = _safe_inf_dtype(*arrs)
        al_h = tap_adapter.alpha.astype(dt)
        dd_h = (1.0 + tap_adapter.diag_delta.astype(mx.float32)).astype(dt)
        ap_h = tap_adapter.a_proj.astype(dt) if tap_adapter.a_proj is not None else None
        bp_h = tap_adapter.b_proj.astype(dt) if tap_adapter.b_proj is not None else None
        mx.eval(*([al_h, dd_h] + ([ap_h, bp_h] if ap_h is not None else [])))

        def _map_raw(cat: mx.array) -> mx.array:
            b, t, _ = cat.shape
            h = cat.reshape(b * t, n_in, d).astype(dt)
            outs = [h[:, 0:1, :]]
            for oi in range(3):
                m = mx.sum(h * al_h[oi][None, :, None], axis=1) * dd_h[oi][None, :]
                if ap_h is not None and bp_h is not None:
                    m = m + (m @ ap_h[oi]) @ bp_h[oi]
                outs.append(m[:, None, :])
            return mx.concatenate(outs, axis=1).reshape(b, t, 4 * d).astype(cat.dtype)

        _map_fn = mx.compile(_map_raw)
        orig_upd = orig_cls.update_context

        def _wrapped_update(self, target_hidden_cat: mx.array, ctx_offset: int, ctx_caches) -> None:
            return orig_upd(self, _map_fn(target_hidden_cat), ctx_offset, ctx_caches)

        draft.__class__ = type(f"{orig_cls.__name__}_TapAd", (orig_cls,), {"update_context": _wrapped_update})
    try:
        yield draft
    finally:
        draft.__class__ = orig_cls
        draft.config.target_layer_ids = orig_taps
