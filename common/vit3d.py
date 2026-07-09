"""Self-contained 3D Vision-Transformer core for BrainMet-WM.

Vendored so JMAWM is a standalone package with no external research-repo dependency:
the generic transformer block, attention, MLP, drop-path, cube-patch embedding,
3D sin-cos positional embedding, and truncated-normal init all live here.

Attention uses `F.scaled_dot_product_attention` (no flash-attn dependency; runs on
any torch 2.x build incl. CUDA 12.x / 5090 and CPU). Adapted from the I-JEPA /
Brain-JEPA design, ported from the fMRI 2-D grid to a 3-D structural-MRI volume grid.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Truncated-normal init
# --------------------------------------------------------------------------- #
def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x):
        return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0
    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


# --------------------------------------------------------------------------- #
# 3D sin-cos positional embedding (factorized over the three spatial axes)
# --------------------------------------------------------------------------- #
def _sincos_1d(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float) / (embed_dim / 2.0)
    omega = 1.0 / (10000 ** omega)
    out = np.einsum("m,d->md", pos.reshape(-1), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def get_3d_sincos_pos_embed(embed_dim: int, grid_size: Sequence[int]) -> np.ndarray:
    """[N, embed_dim] sin-cos pos-embed for a 3D grid (gh, gw, gd); embed_dim % 6 == 0."""
    assert embed_dim % 6 == 0, f"embed_dim ({embed_dim}) must be divisible by 6 for 3D sincos"
    gh, gw, gd = grid_size
    per = embed_dim // 3
    gh_i, gw_i, gd_i = (np.arange(gh, dtype=float), np.arange(gw, dtype=float), np.arange(gd, dtype=float))
    mh, mw, md = np.meshgrid(gh_i, gw_i, gd_i, indexing="ij")
    return np.concatenate([_sincos_1d(per, mh), _sincos_1d(per, mw), _sincos_1d(per, md)], axis=1)


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, act_layer=nn.GELU, drop=0.0):
        super().__init__()
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = attn_drop
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    rand = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
    return x.div(keep) * rand.floor_()


class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=True, drop=0.0,
                 attn_drop=0.0, drop_path=0.0, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed3D(nn.Module):
    """Cube-patch embedding via a single strided Conv3d."""

    def __init__(self, img_size=128, patch_size=16, in_chans=4, embed_dim=768):
        super().__init__()
        if isinstance(img_size, int):
            img_size = (img_size, img_size, img_size)
        if isinstance(patch_size, int):
            patch_size = (patch_size, patch_size, patch_size)
        assert all(i % p == 0 for i, p in zip(img_size, patch_size)), "img_size must be divisible by patch_size"
        self.grid_size = tuple(i // p for i, p in zip(img_size, patch_size))
        self.num_patches = int(np.prod(self.grid_size))
        self.proj = nn.Conv3d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)                       # [B, D, gh, gw, gd]
        return x.flatten(2).transpose(1, 2)    # [B, N, D]
