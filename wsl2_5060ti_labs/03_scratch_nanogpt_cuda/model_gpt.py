#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
方向二：从零构建现代 LLaMA / Qwen 风格 Mini-GPT 架构。

核心组件（均附带清晰尺寸注释）：
  - RoPE（旋转位置编码）：采用实数 sin/cos rotate_half 实现，兼容 BF16/FP16 与 torch.compile；
  - GQA（Grouped-Query Attention）：多组 Query 共享 KV 头 + PyTorch SDPA（自动走 FlashAttention）；
  - SwiGLU 前馈网络 + RMSNorm（支持开启 Triton 融合算子）；
  - 自回归推理 KV Cache，支持按 16GB 显存预算切换 smoke / tiny / small(124M) / medium(350M) 档位。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from triton_fused_ops import build_rmsnorm


@dataclass
class GPTConfig:
    """Mini-GPT 结构超参配置。"""

    vocab_size: int = 256
    max_seq_len: int = 512
    d_model: int = 384
    n_layer: int = 6
    n_head: int = 6
    n_kv_head: int = 2
    d_ff: int = 1024
    dropout: float = 0.0
    rope_theta: float = 10000.0
    use_triton_norm: bool = False
    activation_checkpoint: bool = False

    def __post_init__(self) -> None:
        assert self.d_model % self.n_head == 0, "d_model 必须能被 n_head 整除"
        assert self.n_head % self.n_kv_head == 0, "n_head 必须能被 n_kv_head 整除（GQA 约束）"


# 面向 RTX 5060 Ti 16GB 的四档学习预设
PRESET_CONFIGS: dict[str, dict[str, Any]] = {
    # 约 1M 参数：十秒内跑通完整预训练与采样闭环
    "smoke": dict(max_seq_len=128, d_model=128, n_layer=4, n_head=4, n_kv_head=2, d_ff=384, activation_checkpoint=False),
    # 约 15M 参数：周末实时观察 Loss 曲线与中文续写效果（~2 分钟）
    "tiny": dict(max_seq_len=256, d_model=384, n_layer=6, n_head=6, n_kv_head=2, d_ff=1024, activation_checkpoint=False),
    # 约 110M 参数：GPT-2 Small 量级，验证单卡 BF16 AMP 从零预训练显存行为
    "small": dict(max_seq_len=512, d_model=768, n_layer=12, n_head=12, n_kv_head=4, d_ff=2048, activation_checkpoint=False),
    # 约 350M 参数：验证 activation checkpointing 如何在 16GB 下压低激活显存
    "medium": dict(max_seq_len=512, d_model=1024, n_layer=24, n_head=16, n_kv_head=4, d_ff=2816, activation_checkpoint=True),
}


def build_rope_cache(max_seq_len: int, head_dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """预计算旋转位置编码的 cos / sin 表，形状为 (max_seq_len, head_dim)。"""
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (T, head_dim // 2)
    emb = torch.cat((freqs, freqs), dim=-1)  # (T, head_dim)
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """将最后一维拆半并交错旋转：[-x2, x1]。"""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """对 Q、K 张量施加旋转位置编码；使用实数算术保证 BF16 与 torch.compile 兼容性。"""
    seq_len = q.shape[2]
    cos_slice = cos[pos_offset : pos_offset + seq_len].to(dtype=q.dtype, device=q.device)[None, None, :, :]
    sin_slice = sin[pos_offset : pos_offset + seq_len].to(dtype=q.dtype, device=q.device)[None, None, :, :]
    q_rot = q * cos_slice + _rotate_half(q) * sin_slice
    k_rot = k * cos_slice + _rotate_half(k) * sin_slice
    return q_rot, k_rot


class GroupedQueryAttention(nn.Module):
    """支持 GQA 与增量 KV Cache 的因果自注意力层。"""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.n_rep = cfg.n_head // cfg.n_kv_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.dropout = cfg.dropout

        self.q_proj = nn.Linear(cfg.d_model, cfg.n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.n_kv_head * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_head * self.head_dim, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_head, self.head_dim).transpose(1, 2)

        pos_offset = past_kv[0].shape[2] if past_kv is not None else 0
        q, k = apply_rope(q, k, cos, sin, pos_offset=pos_offset)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        new_kv = (k, v) if use_cache else None

        # 将 KV 头扩展到与 Query 头数量一致（n_rep = n_head // n_kv_head）
        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn, v_attn = k, v

        # 仅当无历史缓存且当前长度 > 1 时启用因果下三角掩码；单 token 增量解码可看到全部历史 KV
        is_causal = past_kv is None and seq_len > 1
        attn_out = F.scaled_dot_product_attention(
            q,
            k_attn,
            v_attn,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_head * self.head_dim)
        return self.o_proj(attn_out), new_kv


class SwiGLUMLP(nn.Module):
    """门控前馈网络：down(silu(gate(x)) * up(x))。"""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Pre-RMSNorm Transformer 解码器层。"""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.norm1 = build_rmsnorm(cfg.d_model, use_triton=cfg.use_triton_norm)
        self.attn = GroupedQueryAttention(cfg)
        self.norm2 = build_rmsnorm(cfg.d_model, use_triton=cfg.use_triton_norm)
        self.mlp = SwiGLUMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        h, new_kv = self.attn(self.norm1(x), cos, sin, past_kv=past_kv, use_cache=use_cache)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, new_kv


class MiniGPT(nn.Module):
    """现代 Decoder-only Mini-GPT 模型，支持权重共享、激活重计算与 KV-Cache 采样。"""

    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layer)])
        self.norm_f = build_rmsnorm(cfg.d_model, use_triton=cfg.use_triton_norm)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # 权重绑定（Weight Tying）：小规模语言模型上能显著减少词表参数并改善收敛
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.d_model // cfg.n_head, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        """返回去重后的可训练参数总数。"""
        seen = set()
        total = 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
        return total

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        x = self.tok_emb(idx)
        new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []

        for layer_idx, block in enumerate(self.layers):
            past = kv_caches[layer_idx] if kv_caches is not None else None
            if self.training and self.cfg.activation_checkpoint and not use_cache:
                # 激活检查点仅用于训练态，用重算前向换取 ~60% 激活显存节省
                def _run_block(inp: torch.Tensor, blk: TransformerBlock = block) -> torch.Tensor:
                    out, _ = blk(inp, self.rope_cos, self.rope_sin, past_kv=None, use_cache=False)
                    return out

                x = grad_checkpoint(_run_block, x, use_reentrant=False)
                new_kv = None
            else:
                x, new_kv = block(x, self.rope_cos, self.rope_sin, past_kv=past, use_cache=use_cache)

            if use_cache and new_kv is not None:
                new_caches.append(new_kv)

        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss, (new_caches if use_cache else None)

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int = 40,
        use_kv_cache: bool = True,
    ) -> torch.Tensor:
        """自回归生成（支持启用 KV Cache 加速解码）。"""
        self.eval()
        kv_caches = None
        for step in range(max_new_tokens):
            if use_kv_cache and kv_caches is not None:
                inp = idx[:, -1:]
            else:
                inp = idx[:, -self.cfg.max_seq_len :]
            # 防止缓存序列超过 RoPE 预计算长度
            if use_kv_cache and kv_caches is not None and kv_caches[0][0].shape[2] >= self.cfg.max_seq_len:
                kv_caches = None
                inp = idx[:, -self.cfg.max_seq_len :]

            logits, _, kv_caches = self(inp, kv_caches=kv_caches, use_cache=use_kv_cache)
            next_logits = logits[:, -1, :]
            if temperature <= 0:
                next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                    next_logits[next_logits < v[:, [-1]]] = float("-inf")
                probs = F.softmax(next_logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_tok), dim=1)
        return idx
