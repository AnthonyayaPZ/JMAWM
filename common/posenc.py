"""Positional / temporal encodings for JMAWM tokens.

A JMAWM token carries a tri-index (modality m, time t, spatial s). We compose its
embedding from three additive parts:
  - spatial : factorized 3D sin-cos over the patch grid (reused from the baseline
              backbone so *ours* and *vanilla* share the spatial code).
  - modality: a small learnable embedding over {T1, T1C, T2, FLAIR}.
  - time    : a Δt-conditioned **log-frequency sinusoidal** encoding (CLARITY eq.3),
              because follow-up sampling is sparse and irregular — Δt (days/months)
              must be injected explicitly, not just an ordinal time index.

`anatomical_pos_embed` is a hook for the optional anatomical positional encoding
(docs/14 supporting innovation, `--anatomical_pe on`); off by default it is a no-op.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from JMAWM.common.vit3d import get_3d_sincos_pos_embed


def spatial_sincos(embed_dim: int, grid_size) -> torch.Tensor:
    """[N_spatial, D] factorized 3D sin-cos pos-embed for the patch grid."""
    return torch.from_numpy(get_3d_sincos_pos_embed(embed_dim, grid_size)).float()


def delta_t_encoding(delta_t: torch.Tensor, dim: int,
                     min_period: float = 1.0, max_period: float = 1.0e4) -> torch.Tensor:
    """Log-frequency sinusoidal encoding of Δt (CLARITY eq.3 style).

    delta_t : [B] or [B,T] elapsed time (e.g. days) since the reference timepoint.
    Returns  : [..., dim] with dim split into sin/cos pairs over log-spaced periods.
    Δt is continuous and irregular, so we use geometrically spaced periods rather
    than the integer-position scheme of a standard transformer.
    """
    assert dim % 2 == 0, "delta_t encoding dim must be even"
    device, dtype = delta_t.device, torch.float32
    half = dim // 2
    # geometric periods from min_period..max_period (in the same unit as delta_t)
    freqs = torch.exp(torch.linspace(
        np.log(2 * np.pi / max_period), np.log(2 * np.pi / min_period), half,
        device=device, dtype=dtype))
    x = delta_t.to(dtype).unsqueeze(-1) * freqs           # [..., half]
    return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)  # [..., dim]


class ModalityEmbedding(nn.Module):
    """Learnable per-modality embedding over the fixed channel order [T1,T1C,T2,FLAIR]."""

    def __init__(self, n_modalities: int, dim: int):
        super().__init__()
        self.emb = nn.Parameter(torch.zeros(n_modalities, dim))
        nn.init.trunc_normal_(self.emb, std=0.02)

    def forward(self, modality_idx: torch.Tensor) -> torch.Tensor:
        return self.emb[modality_idx]                      # [..., dim]


def anatomical_pos_embed(enabled: bool, embed_dim: int, grid_size):
    """STUB hook for an anatomical/atlas-aligned positional encoding (default off).

    ⚠ This is NOT a real anatomical PE yet — when `--anatomical_pe on` it merely
    returns the plain spatial sin-cos so the switch is wired end-to-end. A real
    implementation would map each patch to an atlas region / brain-gradient
    coordinate (à la Brain-JEPA's gradient positioning); that needs atlas
    registration and is left as an explicit TODO. Default off; do not report it as
    an active feature until the TODO below is implemented."""
    if not enabled:
        return None
    # TODO(anatomical-PE): replace this sin-cos placeholder with real atlas-region /
    # brain-gradient coordinates. Until then `--anatomical_pe on` ≈ extra sin-cos only.
    return spatial_sincos(embed_dim, grid_size)
