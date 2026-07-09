"""Dose Predictor — structured prescription + lesion mask → RTP dose field (创新点 2 upstream).

In JMAWM the LLM agents never emit a dense 128³ dose map directly. Instead the policy
layer emits a *structured prescription* (RT type, total dose, fractions, dose/fx),
and this neural Dose Predictor turns it — together with the lesion masks and location
— into a spatial dose field d ∈ R^{1×S³} (Gy). That field is then BED-converted and
injected into the Dynamic Model through SADA. This module is therefore the upstream
spatial-action source for SADA (`Context/创新点3` §2.4, `创新点1` §9).

Architecture: a compact 3D U-Net over the lesion/brain masks, with the structured
prescription injected as FiLM (feature-wise affine) modulation at every stage, so the
predicted dose scales/localises with the prescribed dose, fractionation and modality.
Output passes through softplus → non-negative Gy. Trained on the real PROTEAS RTP dose
(`JMAWM.data.ProteasDoseDataset`); evaluated with DVH / γ-index (`JMAWM.eval.dose_eval`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from JMAWM.models.action_encoder import TREATMENT_TYPES


class FiLM(nn.Module):
    """Per-channel affine modulation (γ, β) produced from the prescription embedding."""

    def __init__(self, cond_dim: int, ch: int):
        super().__init__()
        self.to_gamma_beta = nn.Linear(cond_dim, 2 * ch)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.to_gamma_beta(cond).chunk(2, dim=1)
        g = gamma.view(gamma.shape[0], -1, 1, 1, 1)
        b = beta.view(beta.shape[0], -1, 1, 1, 1)
        return x * (1 + g) + b


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.c1 = nn.Conv3d(in_ch, out_ch, 3, padding=1)
        self.n1 = nn.GroupNorm(8, out_ch)
        self.film = FiLM(cond_dim, out_ch)
        self.c2 = nn.Conv3d(out_ch, out_ch, 3, padding=1)
        self.n2 = nn.GroupNorm(8, out_ch)

    def forward(self, x, cond):
        x = F.gelu(self.n1(self.c1(x)))
        x = self.film(x, cond)
        x = F.gelu(self.n2(self.c2(x)))
        return x


class DosePredictor(nn.Module):
    """3D U-Net: (lesion masks [B,in_ch,S,S,S], prescription) -> dose field [B,1,S,S,S] (Gy)."""

    def __init__(self, in_ch: int = 3, base_ch: int = 16, n_cont: int = 15,
                 n_treatment_types: int = 3, cond_dim: int = 128):
        super().__init__()
        self.type_emb = nn.Embedding(n_treatment_types, 16)
        self.cond_mlp = nn.Sequential(nn.Linear(n_cont + 16, cond_dim), nn.GELU(),
                                      nn.Linear(cond_dim, cond_dim))
        c1, c2, c3 = base_ch, base_ch * 2, base_ch * 4
        self.enc1 = ConvBlock(in_ch, c1, cond_dim)
        self.enc2 = ConvBlock(c1, c2, cond_dim)
        self.bott = ConvBlock(c2, c3, cond_dim)
        self.dec2 = ConvBlock(c3 + c2, c2, cond_dim)
        self.dec1 = ConvBlock(c2 + c1, c1, cond_dim)
        self.out = nn.Conv3d(c1, 1, 1)
        self.down = nn.MaxPool3d(2)

    def _cond(self, treatment_type: torch.Tensor, cont_params: torch.Tensor) -> torch.Tensor:
        return self.cond_mlp(torch.cat([self.type_emb(treatment_type), cont_params], dim=1))

    def forward(self, lesion: torch.Tensor, treatment_type: torch.Tensor,
                cont_params: torch.Tensor) -> torch.Tensor:
        cond = self._cond(treatment_type, cont_params)
        e1 = self.enc1(lesion, cond)                       # [B,c1,S,S,S]
        e2 = self.enc2(self.down(e1), cond)                # [B,c2,S/2]
        b = self.bott(self.down(e2), cond)                 # [B,c3,S/4]
        d2 = F.interpolate(b, scale_factor=2, mode="trilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1), cond)   # [B,c2,S/2]
        d1 = F.interpolate(d2, scale_factor=2, mode="trilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1), cond)   # [B,c1,S]
        return F.softplus(self.out(d1))                    # non-negative Gy [B,1,S,S,S]


def build_dose_predictor(in_ch: int = 3, base_ch: int = 16, n_cont: int = 15) -> DosePredictor:
    return DosePredictor(in_ch=in_ch, base_ch=base_ch, n_cont=n_cont,
                         n_treatment_types=len(TREATMENT_TYPES))
