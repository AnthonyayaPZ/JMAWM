"""Factorized two-pathway action encoder for SADA (创新点 2, Alg. 1 of the SADA note).

A treatment plan is heterogeneous, so it is encoded through two pathways:

  GLOBAL pathway -> K low-dimensional action tokens g_a [B,K,D] (broadcast to all
    visual tokens via self-attention, as in V-JEPA-2-AC):
      - discrete RT type τ  (SRS / FSRT / WBRT)           -> learnable embedding token
      - continuous params   (total_dose, n_fractions, BED10, EQD2, systemic class κ)
                                                          -> affine MLP token
      - clinical context c  (KPS, #lesions, line, ...)    -> MLP token

  SADA pathway -> per-token aligned dose tokens D [B,N,D] (the spatial novelty):
      RTP dose_map [B,1,S,S,S] (Gy) -> BED(d) (fractionation-aware) -> 3D conv encoder
      on the SAME patch grid as the lesion latent -> one dose token per latent token,
      inheriting the 3D positions {p_n}. Injected only through SADA local windows.

The `--dose` ablation switches the SADA pathway:
  none           : no dose signal at all (pure global broadcast)
  scalar         : only a scalar dose summary enters via the continuous MLP (CLARITY-like)
  spatial_global : the full spatial dose field, but mean-pooled to ONE global action
                   token and broadcast (no SADA local window) — the "global inject"
                   ablation that isolates SADA's local-windowing contribution
  spatial_map    : full per-token spatial dose field + SADA local windows (main novelty)

Patients without an RTP get a `dose_available=0` flag and a learnable no-dose token.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from JMAWM.common.vit3d import trunc_normal_
from JMAWM.common.posenc import spatial_sincos
from JMAWM.models.sada import bed_transform

# RT modalities delivered in PROTEAS (clinical-table "Name of intervention").
# The decision layer's *proposable* action space (incl. surgery/observation) is a
# separate vocabulary in JMAWM.agents — it is intentionally NOT mixed in here.
TREATMENT_TYPES = ["SRS", "FSRT", "WBRT"]


class DoseFieldEncoder(nn.Module):
    """Encode RTP dose map [B,1,S,S,S] into per-token reps [B,Nsp,D] on the patch grid."""

    def __init__(self, img_size=128, patch_size=16, embed_dim=768, base_ch=16):
        super().__init__()
        # strided conv stack down to the patch grid, then 1x1 to embed_dim
        layers, ch_in, stride_total = [], 1, 1
        ch = base_ch
        while stride_total < patch_size:
            layers += [nn.Conv3d(ch_in, ch, 3, stride=2, padding=1), nn.GroupNorm(8, ch), nn.GELU()]
            ch_in, ch, stride_total = ch, min(ch * 2, embed_dim), stride_total * 2
        layers += [nn.Conv3d(ch_in, embed_dim, 1)]
        self.net = nn.Sequential(*layers)
        self.register_buffer("spatial_pe",
                             spatial_sincos(embed_dim, (img_size // patch_size,) * 3), persistent=False)
        self.no_dose_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        trunc_normal_(self.no_dose_token, std=0.02)

    def forward(self, dose_map: torch.Tensor, dose_available: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = dose_map.shape[0]
        h = self.net(dose_map)                       # [B,D,gh,gw,gd]
        tok = h.flatten(2).transpose(1, 2)           # [B,Nsp,D]
        tok = tok + self.spatial_pe.unsqueeze(0)
        if dose_available is not None:
            a = dose_available.to(tok.dtype).view(B, 1, 1)
            tok = a * tok + (1 - a) * self.no_dose_token
        return tok


class ActionEncoder(nn.Module):
    def __init__(self, embed_dim=768, n_treatment_types=3, n_cont=15, n_clinical=8,
                 n_systemic=5, dose: str = "spatial_map", img_size=128, patch_size=16,
                 use_bed: bool = True, n_fx_index: int = 1):
        super().__init__()
        assert dose in ("none", "scalar", "spatial_map", "spatial_global")
        self.dose_mode = dose
        self.embed_dim = embed_dim
        self.use_bed = use_bed
        self.n_systemic = n_systemic
        self.n_fx_index = n_fx_index           # column of cont_params holding n_fractions
        self.type_emb = nn.Embedding(n_treatment_types, embed_dim)
        self.cont_mlp = nn.Sequential(nn.Linear(n_cont, embed_dim), nn.GELU(),
                                      nn.Linear(embed_dim, embed_dim))
        self.clin_mlp = nn.Sequential(nn.Linear(n_clinical, embed_dim), nn.GELU(),
                                      nn.Linear(embed_dim, embed_dim))
        # systemic-therapy global token (创新点1 §6.4): chemo/immuno/targeted/hormonal + line
        self.sys_mlp = nn.Sequential(nn.Linear(n_systemic, embed_dim), nn.GELU(),
                                     nn.Linear(embed_dim, embed_dim))
        self.dose_field = (DoseFieldEncoder(img_size, patch_size, embed_dim)
                           if dose in ("spatial_map", "spatial_global") else None)

    def forward(self, treatment_type: torch.Tensor, cont_params: torch.Tensor,
                clinical: torch.Tensor, dose_map: Optional[torch.Tensor] = None,
                dose_available: Optional[torch.Tensor] = None,
                systemic: Optional[torch.Tensor] = None):
        """Two-pathway factorized action encoding (SADA Alg. 1).

        Returns:
          global_tokens : [B, K, D]   K=4 action tokens (type τ, RT params κ, clinical c,
                                       systemic-therapy class)
          dose_tokens   : [B, N, D]   aligned dose tokens (SADA) or None for ablations.
        """
        B = treatment_type.shape[0]
        g_type = self.type_emb(treatment_type)              # [B,D]
        g_cont = self.cont_mlp(cont_params)                 # [B,D]
        g_clin = self.clin_mlp(clinical)                    # [B,D]
        if systemic is None:
            systemic = torch.zeros(B, self.n_systemic, device=g_type.device, dtype=g_type.dtype)
        g_sys = self.sys_mlp(systemic)                      # [B,D]
        global_list = [g_type, g_cont, g_clin, g_sys]

        dose_tokens = None
        if self.dose_mode in ("spatial_map", "spatial_global"):
            assert dose_map is not None, f"--dose {self.dose_mode} needs a dose_map"
            field = dose_map
            if self.use_bed:
                n_fx = cont_params[:, self.n_fx_index] if cont_params.shape[1] > self.n_fx_index else None
                field = bed_transform(dose_map, n_fx)       # fractionation-aware BED
            field_tokens = self.dose_field(field, dose_available)   # [B,N,D]
            if self.dose_mode == "spatial_map":
                dose_tokens = field_tokens                  # SADA: per-token local windows
            else:
                # spatial_global ablation: the SAME spatial dose field, but mean-pooled
                # to one global action token and broadcast (no SADA local window). This
                # isolates the *local-windowed injection* as SADA's contribution.
                global_list.append(field_tokens.mean(dim=1))       # [B,D]
        global_tokens = torch.stack(global_list, dim=1)            # [B,K,D]
        return global_tokens, dose_tokens

    def evolution_action(self, global_tokens: torch.Tensor) -> torch.Tensor:
        """A 'no new intervention' global action for post-RT follow-up steps (创新点 §6.x):
        RT is delivered once (baseline→fu1); later transitions are natural disease evolution
        under irregular Δt, so they carry a neutral (zero) action and no spatial dose field."""
        return torch.zeros_like(global_tokens)
