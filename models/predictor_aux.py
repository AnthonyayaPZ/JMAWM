"""Stage-1 auxiliary JEPA predictor (docs/13 §C.2, narrow ViT, discarded after pretrain).

Given context-token representations and the *positions* of the masked targets, it
predicts the target encoder's representations at those positions. It is the third
JEPA network (collapse-prevention: stop-grad target + EMA teacher + narrow
predictor). Positions are rebuilt from the (t, m, s) tri-index so the predictor is
**explicitly conditioned on Δt** (the cross-temporal β/γ targets require knowing
how far in the future the held-out timepoint is).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from JMAWM.common.vit3d import Block, trunc_normal_
from JMAWM.common.posenc import delta_t_encoding, spatial_sincos
from JMAWM.masking.cross_modal_temporal import TriIndex


class PredictorAux(nn.Module):
    def __init__(self, embed_dim: int, tri_grid_size, n_modalities: int, Nsp: int,
                 predictor_embed_dim: int = 384, depth: int = 6, num_heads: int = 12,
                 mlp_ratio: float = 4.0):
        super().__init__()
        Dp = predictor_embed_dim
        self.Dp = Dp
        self.predictor_embed = nn.Linear(embed_dim, Dp)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, Dp))
        trunc_normal_(self.mask_token, std=0.02)

        self.register_buffer("spatial_pe", spatial_sincos(Dp, tri_grid_size), persistent=False)  # [Nsp,Dp]
        self.modality_emb = nn.Parameter(torch.zeros(n_modalities, Dp))
        trunc_normal_(self.modality_emb, std=0.02)

        self.blocks = nn.ModuleList([
            Block(Dp, num_heads, mlp_ratio, qkv_bias=True) for _ in range(depth)])
        self.norm = nn.LayerNorm(Dp, eps=1e-6)
        self.proj = nn.Linear(Dp, embed_dim)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0); nn.init.constant_(m.weight, 1.0)

    def _positions(self, idx, tri: TriIndex, delta_t: torch.Tensor) -> torch.Tensor:
        """Positional embedding [B, len(idx), Dp] for token indices `idx`."""
        device = self.spatial_pe.device
        t = torch.as_tensor(tri.t_of[idx], dtype=torch.long, device=device)
        m = torch.as_tensor(tri.m_of[idx], dtype=torch.long, device=device)
        s = torch.as_tensor(tri.s_of[idx], dtype=torch.long, device=device)
        pos = self.spatial_pe[s] + self.modality_emb[m]            # [k, Dp] (batch-indep)
        pos = pos.unsqueeze(0).expand(delta_t.size(0), -1, -1).clone()  # [B,k,Dp]
        if delta_t is not None:
            dt_tok = delta_t[:, t]                                 # [B,k] elapsed time per target
            pos = pos + delta_t_encoding(dt_tok, self.Dp)          # [B,k,Dp]
        return pos

    def forward(self, z_ctx: torch.Tensor, ctx_idx, tgt_idx, tri: TriIndex,
                delta_t: torch.Tensor) -> torch.Tensor:
        """z_ctx:[B,n_ctx,D] -> predicted target reps [B,n_tgt,D]."""
        x = self.predictor_embed(z_ctx) + self._positions(ctx_idx, tri, delta_t)
        n_ctx = x.shape[1]
        q = self.mask_token + self._positions(tgt_idx, tri, delta_t)   # [B,n_tgt,Dp]
        x = torch.cat([x, q], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)[:, n_ctx:]
        return self.proj(x)                                           # [B,n_tgt,D]


def build_predictor_aux(encoder, predictor_embed_dim=384, depth=6) -> PredictorAux:
    ce = encoder.context_encoder
    return PredictorAux(embed_dim=ce.embed_dim, tri_grid_size=ce.grid_size,
                        n_modalities=ce.tokenizer.M, Nsp=ce.Nsp,
                        predictor_embed_dim=predictor_embed_dim, depth=depth,
                        num_heads=ce.num_heads)


# --------------------------------------------------------------------------- #
# Clinical head: predicted latent -> tumour volume change -> RANO-BM category
# --------------------------------------------------------------------------- #
# RANO-BM volumetric-equivalent thresholds on the volume-change fraction
# Δv = (V_post - V_pre)/V_pre. Diameter criteria (PR ≤ -30%, PD ≥ +20%) map to volume
# via V ∝ d³: PR ≤ 0.7³-1 ≈ -0.66, PD ≥ 1.2³-1 ≈ +0.73, CR ≈ -1, else SD.
RANO_CLASSES = ["CR", "PR", "SD", "PD"]


def derive_rano(volume_change, cr_eps: float = -0.95, pr_thr: float = -0.65,
                pd_thr: float = 0.73) -> str:
    """RANO-BM category from a single volume-change fraction (labels from tumour masks)."""
    v = float(volume_change)
    if v <= cr_eps:
        return "CR"
    if v <= pr_thr:
        return "PR"
    if v >= pd_thr:
        return "PD"
    return "SD"


class VolumeRANOHead(nn.Module):
    """Maps a predicted post-treatment latent ẑ (and the pre latent) to a tumour
    volume-change fraction, from which the RANO-BM class (CR/PR/SD/PD) is derived by
    rule (创新点1 §8.1). Volume/RANO labels come from per-timepoint tumour masks, so no
    extra manual annotation is needed."""

    def __init__(self, embed_dim: int = 768, hidden: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(embed_dim * 2, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))

    def forward(self, z_pre: torch.Tensor, z_post: torch.Tensor) -> torch.Tensor:
        """z_pre/z_post:[B,N,D] -> predicted volume-change fraction [B] (tanh-bounded)."""
        h = torch.cat([z_pre.mean(1), z_post.mean(1)], dim=-1)         # [B,2D]
        return 0.99 * torch.tanh(self.mlp(h)).squeeze(-1)              # in (-0.99, 0.99)

    @staticmethod
    def rano_categories(volume_change: torch.Tensor):
        return [derive_rano(v) for v in volume_change.detach().reshape(-1).tolist()]


def build_volume_rano_head(encoder) -> VolumeRANOHead:
    return VolumeRANOHead(embed_dim=encoder.embed_dim)
