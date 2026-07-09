"""Flow-Matching one-step decoder (supporting innovation, docs/13 §C.5).

Decoupled, post-hoc, on-demand: NOT in the decision loop. It renders a latent token
grid back to an MRI volume so a clinician can inspect a latent rollout, and to argue
the latent kept clinically-relevant information. Conditional flow matching (rectified
-flow style): learn a velocity field v_θ(x_τ, τ | z) regressing the straight-line
target (x1 - x0); sample by integrating from noise x0~N(0,I) to data x1, optionally
in a **single** Euler step (the compute-efficiency claim vs multi-step diffusion).

Encoder is frozen throughout decoder training (docs/13 §C.5). Conditioning is the
per-token latent z [B,Nsp,D], broadcast onto the volume grid via a learned spatial
projection and concatenated to the noisy input.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _tau_embed(tau: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(torch.linspace(0, 8, half, device=tau.device))
    a = tau.view(-1, 1) * freqs.view(1, -1)
    return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)      # [B,dim]


class _ResBlock3d(nn.Module):
    def __init__(self, ch, cond_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, ch); self.conv1 = nn.Conv3d(ch, ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, ch); self.conv2 = nn.Conv3d(ch, ch, 3, padding=1)
        self.emb = nn.Linear(cond_dim, ch)

    def forward(self, x, t):
        h = self.conv1(F.gelu(self.norm1(x)))
        h = h + self.emb(t).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(F.gelu(self.norm2(h)))
        return x + h


class FlowMatchingDecoder(nn.Module):
    """Velocity field v_θ(x_τ, τ | z) -> out_chans MRI volume."""

    def __init__(self, embed_dim=768, grid_size=(8, 8, 8), img_size=128, patch_size=16,
                 out_chans=4, base_ch=32, cond_dim=256):
        super().__init__()
        self.out_chans = out_chans
        self.grid_size = grid_size
        self.patch_size = patch_size
        self.img_size = img_size
        self.latent_proj = nn.Linear(embed_dim, base_ch)        # per-token -> spatial cond channels
        self.tau_mlp = nn.Sequential(nn.Linear(base_ch, cond_dim), nn.GELU(),
                                     nn.Linear(cond_dim, cond_dim))
        self.in_conv = nn.Conv3d(out_chans + base_ch, base_ch, 3, padding=1)
        self.blocks = nn.ModuleList([_ResBlock3d(base_ch, cond_dim) for _ in range(4)])
        self.out_conv = nn.Conv3d(base_ch, out_chans, 3, padding=1)

    def _cond_volume(self, z: torch.Tensor) -> torch.Tensor:
        """Latent tokens [B,Nsp,D] -> upsampled spatial condition [B,base_ch,S,S,S]."""
        B = z.shape[0]
        gh, gw, gd = self.grid_size
        c = self.latent_proj(z).transpose(1, 2).reshape(B, -1, gh, gw, gd)   # [B,base_ch,gh,gw,gd]
        return F.interpolate(c, size=(self.img_size,) * 3, mode="trilinear", align_corners=False)

    def velocity(self, x_tau: torch.Tensor, tau: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        cond = self._cond_volume(z)
        t = self.tau_mlp(_tau_embed(tau, cond.shape[1]))
        h = self.in_conv(torch.cat([x_tau, cond], dim=1))
        for blk in self.blocks:
            h = blk(h, t)
        return self.out_conv(h)

    def flow_loss(self, x1: torch.Tensor, z: torch.Tensor,
                  seq_available: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Conditional flow-matching loss: regress (x1 - x0) along x_τ=(1-τ)x0+τ x1.
        Missing modalities are masked out (consistent with docs/18 B6)."""
        B = x1.shape[0]
        x0 = torch.randn_like(x1)
        tau = torch.rand(B, device=x1.device)
        x_tau = (1 - tau).view(B, 1, 1, 1, 1) * x0 + tau.view(B, 1, 1, 1, 1) * x1
        target = x1 - x0
        v = self.velocity(x_tau, tau, z)
        err = (v - target) ** 2
        if seq_available is not None:
            w = seq_available.to(err.dtype).view(B, self.out_chans, 1, 1, 1)
            return (err * w).sum() / (w.expand_as(err).sum().clamp(min=1.0))
        return err.mean()

    @torch.no_grad()
    def sample(self, z: torch.Tensor, steps: int = 1, shape=None) -> torch.Tensor:
        """Integrate noise->data. steps=1 is the one-step decode (efficiency claim)."""
        B = z.shape[0]
        S = self.img_size
        x = torch.randn(B, self.out_chans, S, S, S, device=z.device)
        dt = 1.0 / steps
        for i in range(steps):
            tau = torch.full((B,), i * dt, device=z.device)
            x = x + dt * self.velocity(x, tau, z)
        return x


def build_decoder_fm(encoder, out_chans=4) -> FlowMatchingDecoder:
    ce = encoder.context_encoder
    return FlowMatchingDecoder(embed_dim=ce.embed_dim, grid_size=ce.grid_size,
                               img_size=ce.tokenizer.patch_embed.proj.kernel_size[0] * ce.grid_size[0],
                               patch_size=ce.tokenizer.patch_embed.proj.kernel_size[0],
                               out_chans=out_chans)
