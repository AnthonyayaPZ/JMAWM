"""JEPA 3D encoder with a cross-modal/temporal tokenizer (docs/13 §C.2).

The tokenizer is what makes cross-modal/temporal masking possible: unlike the
vanilla baseline (which fuses the 4 modalities inside one Conv3d → a single token
grid per timepoint), here a **shared single-channel Conv3d** is applied to every
(time, modality) volume separately, so every token carries a (t, m, s) tri-index
and the masking module can hide along the modality or time axis.

Each token embedding = patch_conv(vol) + spatial-sincos(s) + modality-emb(m)
+ Δt-encoding(t). Missing sequences (seq_available==0) are replaced by a learnable
mask token (docs/13 §0.2) but keep their positional embedding so they can still be
prediction targets.

Three-network JEPA design (I-JEPA / V-JEPA):
  - online (context) encoder  : gradients, sees only context tokens
  - target encoder            : EMA of the online encoder (`--teacher ema`) or a
                                static frozen snapshot (`--teacher static`, US-JEPA
                                SALT), stop-gradient, sees the full clip
  - narrow predictor          : separate module (models/predictor_aux.py)
"""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn

from JMAWM.common.vit3d import Block, PatchEmbed3D, trunc_normal_
from JMAWM.common.posenc import ModalityEmbedding, delta_t_encoding, spatial_sincos, anatomical_pos_embed


def gather_tokens(x: torch.Tensor, idx) -> torch.Tensor:
    """x:[B,N,D], idx: 1-D LongTensor/array of token indices -> [B,len(idx),D]."""
    if not torch.is_tensor(idx):
        idx = torch.as_tensor(idx, dtype=torch.long, device=x.device)
    return x.index_select(1, idx.to(x.device))


class CMTTokenizer(nn.Module):
    """Cross-modal/temporal tokenizer: [B,T,M,S,S,S] -> [B, T*M*Nsp, D] tokens."""

    def __init__(self, img_size=128, patch_size=16, n_modalities=4, embed_dim=768,
                 delta_t_dim: Optional[int] = None, anatomical_pe: bool = False):
        super().__init__()
        self.M = n_modalities
        self.embed_dim = embed_dim
        # shared single-channel patch conv (reuse PatchEmbed3D with in_chans=1)
        self.patch_embed = PatchEmbed3D(img_size, patch_size, in_chans=1, embed_dim=embed_dim)
        self.grid_size = self.patch_embed.grid_size
        self.Nsp = self.patch_embed.num_patches

        sp = spatial_sincos(embed_dim, self.grid_size)               # [Nsp, D]
        self.register_buffer("spatial_pe", sp, persistent=False)
        ana = anatomical_pos_embed(anatomical_pe, embed_dim, self.grid_size)
        if ana is not None:
            self.register_buffer("anatomical_pe", ana, persistent=False)
        else:
            self.anatomical_pe = None

        self.modality_emb = ModalityEmbedding(n_modalities, embed_dim)
        self.seq_mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))  # for missing sequences
        trunc_normal_(self.seq_mask_token, std=0.02)
        self.delta_t_dim = delta_t_dim or embed_dim

    def forward(self, x: torch.Tensor, seq_available: Optional[torch.Tensor] = None,
                delta_t: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x:[B,T,M,S,S,S]; seq_available:[B,T,M]; delta_t:[B,T] (elapsed time per tp)."""
        # Volumes are stored/loaded as float16 (disk), but the encoder weights are
        # float32 (or bf16 under GPU autocast). Cast the input to the patch-embed's
        # dtype here so every forward path (pretrain / pair / trajectory / eval) is
        # dtype-safe without giving up the fp16-on-disk storage saving.
        x = x.to(next(self.patch_embed.parameters()).dtype)
        B, T, M, S, _, _ = x.shape
        assert M == self.M, f"expected {self.M} modalities, got {M}"
        Nsp, D = self.Nsp, self.embed_dim

        patches = self.patch_embed(x.reshape(B * T * M, 1, S, S, S))     # [B*T*M, Nsp, D]
        patches = patches.reshape(B, T, M, Nsp, D)                       # token *content*

        # Replace the CONTENT of missing sequences with the learnable mask token FIRST,
        # then add positional embeddings to every token — so a missing (t,m) token still
        # carries its spatial/modality/Δt position and can serve as a prediction target
        # (docs/13 §0.2: "learnable mask token + keep positional embedding").
        if seq_available is not None:
            avail = seq_available.to(patches.dtype).view(B, T, M, 1, 1)  # [B,T,M,1,1]
            patches = avail * patches + (1.0 - avail) * self.seq_mask_token.view(1, 1, 1, 1, D)

        sp = self.spatial_pe if self.anatomical_pe is None else (self.spatial_pe + self.anatomical_pe)
        patches = patches + sp.view(1, 1, 1, Nsp, D)                     # spatial PE
        patches = patches + self.modality_emb.emb.view(1, 1, M, 1, D)    # modality emb
        if delta_t is not None:
            tpe = delta_t_encoding(delta_t, D)                          # [B,T,D]
            patches = patches + tpe.view(B, T, 1, 1, D)                  # Δt time PE

        return patches.reshape(B, T * M * Nsp, D)                        # [B, N, D]


class CMTViTEncoder(nn.Module):
    """Tokenizer + Transformer blocks; can encode the full clip or a token subset."""

    def __init__(self, img_size=128, patch_size=16, n_modalities=4, embed_dim=768,
                 depth=12, num_heads=12, mlp_ratio=4.0, anatomical_pe=False):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.tokenizer = CMTTokenizer(img_size, patch_size, n_modalities, embed_dim,
                                      anatomical_pe=anatomical_pe)
        self.Nsp = self.tokenizer.Nsp
        self.grid_size = self.tokenizer.grid_size
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0); nn.init.constant_(m.weight, 1.0)

    def tokenize(self, x, seq_available=None, delta_t=None):
        return self.tokenizer(x, seq_available, delta_t)

    def encode_tokens(self, tokens: torch.Tensor, idx=None) -> torch.Tensor:
        """Run the transformer over (optionally a subset `idx` of) tokens."""
        h = tokens if idx is None else gather_tokens(tokens, idx)
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)

    def forward(self, x, seq_available=None, delta_t=None, idx=None):
        return self.encode_tokens(self.tokenize(x, seq_available, delta_t), idx)


class JEPAEncoder3D(nn.Module):
    """Online encoder + (EMA | static) target encoder, with stop-gradient targets."""

    def __init__(self, teacher: str = "ema", ema_momentum: float = 0.996, **enc_kw):
        super().__init__()
        assert teacher in ("ema", "static")
        self.teacher = teacher
        self.momentum = ema_momentum
        self.context_encoder = CMTViTEncoder(**enc_kw)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

    @property
    def embed_dim(self):
        return self.context_encoder.embed_dim

    @property
    def Nsp(self):
        return self.context_encoder.Nsp

    @torch.no_grad()
    def update_target(self):
        """EMA update (no-op for static teacher = frozen snapshot, SALT-style)."""
        if self.teacher == "static":
            return
        m = self.momentum
        for po, pt in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            pt.mul_(m).add_(po.detach(), alpha=1.0 - m)
        for bo, bt in zip(self.context_encoder.buffers(), self.target_encoder.buffers()):
            bt.copy_(bo)

    @torch.no_grad()
    def encode_targets(self, x, seq_available=None, delta_t=None, tgt_idx=None) -> torch.Tensor:
        """Full-clip target reps (stop-grad) at the masked target positions."""
        self.target_encoder.eval()
        full = self.target_encoder(x, seq_available, delta_t, idx=None)   # [B,N,D]
        return full if tgt_idx is None else gather_tokens(full, tgt_idx)

    def encode_context(self, x, seq_available=None, delta_t=None, ctx_idx=None) -> torch.Tensor:
        """Context reps over visible tokens (with gradients)."""
        return self.context_encoder(x, seq_available, delta_t, idx=ctx_idx)


def build_jepa_encoder(model_name="vit_base", img_size=128, patch_size=16, n_modalities=4,
                       teacher="ema", ema_momentum=0.996, anatomical_pe=False) -> JEPAEncoder3D:
    cfg = {"vit_small": dict(embed_dim=384, depth=12, num_heads=6),
           "vit_base":  dict(embed_dim=768, depth=12, num_heads=12),
           "vit_large": dict(embed_dim=1056, depth=24, num_heads=16)}[model_name]
    return JEPAEncoder3D(teacher=teacher, ema_momentum=ema_momentum,
                         img_size=img_size, patch_size=patch_size, n_modalities=n_modalities,
                         anatomical_pe=anatomical_pe, **cfg)


def load_frozen_encoder(ckpt_path: str, model_name="vit_base", img_size=128, patch_size=16,
                        device="cpu") -> JEPAEncoder3D:
    """Rebuild a JEPA encoder from a stage-1 checkpoint and freeze it (stages 2/decoder)."""
    ckpt = torch.load(ckpt_path, map_location="cpu")
    abl = ckpt.get("config", {}).get("ablation", {})
    enc = build_jepa_encoder(model_name, img_size=abl.get("cube_size", img_size),
                             patch_size=patch_size, n_modalities=4,
                             teacher="static", anatomical_pe=(abl.get("anatomical_pe") == "on"))
    enc.context_encoder.load_state_dict(ckpt["encoder"])
    enc.target_encoder.load_state_dict(ckpt.get("target_encoder", ckpt["encoder"]))
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc.to(device).eval()
