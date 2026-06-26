"""Spatially-Aligned Dose Adapter — SADA (创新点 2 core novelty).

Reference: `Context/创新点2_SADA_module.pdf` (Alg. 1/2). With the Stage-1 encoder
frozen, the action-conditioned predictor Φ forecasts the post-treatment latent state
following the V-JEPA-2-AC backbone. Our contribution is *how the spatial dose action
is injected*:

  - **Global pathway** (as in V-JEPA-2-AC): low-dimensional factors (RT type τ,
    systemic-therapy class c, modulation κ, Δt) become K global tokens that every
    visual token attends to through ordinary self-attention.
  - **SADA pathway** (ours): the spatial dose field d is mapped to a biologically
    effective dose (BED), partitioned on the *same patch grid* as the encoder so it
    yields one dose token per latent token (aligned 1:1, sharing 3D positions), then
    in every predictor block each visual token n attends **only** to the dose tokens
    inside a hard spatial window  W(n) = {m : ‖p_m − p_n‖_∞ ≤ r}, |W| = (2r+1)³.

This enforces a one-to-one correspondence between *local dose* and *local dynamics*
(an inductive bias that is decisive in the small-cohort regime), and costs
O(N·(2r+1)³) — linear in the number of tokens. Whereas a global action broadcast
would force the model to *learn* dose locality from scarce data, SADA bakes it in.

`--dose` ablation parity: with `spatial_map` the dose tokens are present and SADA is
active; with `scalar`/`none` no dose tokens are produced and the SADA cross-attention
is a no-op, leaving the pure global-broadcast V-JEPA-2-AC predictor (the ablation).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from JMAWM.common.vit3d import trunc_normal_


# --------------------------------------------------------------------------- #
# Dose physics: linear–quadratic biologically effective dose (BED)
# --------------------------------------------------------------------------- #
def bed_transform(dose_map: torch.Tensor, n_fractions: Optional[torch.Tensor] = None,
                  ab_ratio: float = 10.0) -> torch.Tensor:
    """Voxel-wise fractionation-aware BED of a physical dose field (Gy).

    dose_map     : [B,1,S,S,S] total physical dose per voxel (Gy).
    n_fractions  : [B] number of fractions (≥1). None -> single fraction (n=1).
    BED = D · (1 + (D/n) / (α/β)).  (α/β = 10 Gy for tumour, the RANO-BM convention.)
    """
    if n_fractions is None:
        n = torch.ones(dose_map.shape[0], device=dose_map.device, dtype=dose_map.dtype)
    else:
        n = n_fractions.to(dose_map.dtype).clamp(min=1.0)
    n = n.view(-1, 1, 1, 1, 1)
    dose_per_fx = dose_map / n
    return dose_map * (1.0 + dose_per_fx / ab_ratio)


# --------------------------------------------------------------------------- #
# Hard local window over the latent patch grid
# --------------------------------------------------------------------------- #
def build_window_index(grid_size: Tuple[int, int, int], radius: int
                       ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute the SADA neighbourhood for every token on a 3D patch lattice.

    Returns:
      idx  : [N, Wmax] long  — for each token, the linear indices of the dose tokens
             inside its Chebyshev-radius-`radius` window (Wmax = (2r+1)³). Out-of-grid
             neighbours are padded with 0 (and masked out below).
      mask : [N, Wmax] bool  — True where the neighbour is a real in-grid token.
    The centre token is always valid, so no token has an all-masked window.
    """
    gh, gw, gd = grid_size
    N = gh * gw * gd
    offs = list(range(-radius, radius + 1))
    Wmax = (2 * radius + 1) ** 3
    idx = torch.zeros(N, Wmax, dtype=torch.long)
    mask = torch.zeros(N, Wmax, dtype=torch.bool)
    for i in range(gh):
        for j in range(gw):
            for k in range(gd):
                n = (i * gw + j) * gd + k
                w = 0
                for di in offs:
                    for dj in offs:
                        for dk in offs:
                            ii, jj, kk = i + di, j + dj, k + dk
                            if 0 <= ii < gh and 0 <= jj < gw and 0 <= kk < gd:
                                idx[n, w] = (ii * gw + jj) * gd + kk
                                mask[n, w] = True
                            w += 1
    return idx, mask


# --------------------------------------------------------------------------- #
# SADA: per-token local cross-attention from visual tokens to aligned dose tokens
# --------------------------------------------------------------------------- #
class SADALocalCrossAttention(nn.Module):
    """Each visual token attends ONLY to dose tokens within its hard spatial window.

    query : visual tokens   [B, N, D]
    kv    : aligned dose tokens [B, N, D]  (1:1 with visual tokens, same positions)
    The window gather + masked softmax realise Eq. (1) of the SADA note.
    """

    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0
        self.h, self.dh = num_heads, dim // num_heads
        self.scale = self.dh ** -0.5
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, vis: torch.Tensor, dose: torch.Tensor,
                win_idx: torch.Tensor, win_mask: torch.Tensor) -> torch.Tensor:
        B, N, D = vis.shape
        H, dh, W = self.h, self.dh, win_idx.shape[1]
        q = self.q(vis).view(B, N, H, dh)                       # [B,N,H,dh]
        k_all = self.k(dose)                                    # [B,N,D]
        v_all = self.v(dose)
        # gather the window dose tokens for every query token
        k_win = k_all[:, win_idx].view(B, N, W, H, dh)          # [B,N,W,H,dh]
        v_win = v_all[:, win_idx].view(B, N, W, H, dh)
        scores = torch.einsum("bnhd,bnwhd->bnhw", q, k_win) * self.scale   # [B,N,H,W]
        m = win_mask.view(1, N, 1, W)                           # [1,N,1,W]
        scores = scores.masked_fill(~m, float("-inf"))
        attn = scores.softmax(dim=-1)
        out = torch.einsum("bnhw,bnwhd->bnhd", attn, v_win).reshape(B, N, D)
        return self.proj(out)


class SADABlock(nn.Module):
    """One predictor block (Alg. 2): self-attention over [global ‖ visual] tokens,
    then SADA local dose cross-attention on the visual tokens, then an MLP.

    When `dose` is None (--dose none/scalar ablation) the SADA branch is skipped, so
    this degrades exactly to a V-JEPA-2-AC self-attention block (global broadcast).
    """

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_sada = nn.LayerNorm(dim, eps=1e-6)
        self.sada = SADALocalCrossAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
                                 nn.Linear(int(dim * mlp_ratio), dim))

    def forward(self, x: torch.Tensor, n_global: int,
                dose: Optional[torch.Tensor],
                win_idx: Optional[torch.Tensor],
                win_mask: Optional[torch.Tensor]) -> torch.Tensor:
        # 1) V-JEPA-2-AC pathway: all tokens (global ‖ visual) self-attend
        h = self.norm1(x)
        x = x + self.self_attn(h, h, h, need_weights=False)[0]
        # 2) SADA pathway: visual tokens attend to their local dose window
        if dose is not None:
            vis = x[:, n_global:]
            vis = vis + self.sada(self.norm_sada(vis), dose, win_idx, win_mask)
            x = torch.cat([x[:, :n_global], vis], dim=1)
        # 3) position-wise MLP
        x = x + self.mlp(self.norm2(x))
        return x
