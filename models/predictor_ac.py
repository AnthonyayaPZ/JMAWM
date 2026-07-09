"""Action-conditioned latent dynamics predictor with SADA (创新点 2, docs/13 §C.6/§C.7).

Operates on the **frozen** stage-1 encoder's patient-level whole-brain latent token
grid. One step maps the pre-treatment latent z_pre [B,N,D] to the post-treatment
latent ẑ_post [B,N,D], conditioned on the factorized action and Δt, following the
V-JEPA-2-AC backbone (Alg. 2 of `Context/创新点2_SADA_module.pdf`):

    h = InputHead(z_pre) (+spatial PE)        # visual tokens, dP
    u = global_action_tokens + TempEmb(Δt)    # K global tokens
    x = concat(u, h)
    for L blocks:  x += SelfAttn(LN(x));  visual += SADA(LN(visual), dose);  x += MLP(LN(x))
    ẑ = z_pre + OutputHead(LN(x_visual))      # residual (predict the change)

The spatial dose action enters *only* through SADA (per-token local-window cross
attention) — making the locus of the contribution explicit. The same module supports
stable multi-step **rollout** by feeding ẑ_post back as the next z_pre.

Training (train/train_ac_predictor.py) uses teacher-forcing + rollout dual loss;
`--loss tf_only` drops the rollout term, `--dose {none,scalar}` disables SADA (ablation).
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from JMAWM.common.vit3d import trunc_normal_
from JMAWM.common.posenc import delta_t_encoding, spatial_sincos
from JMAWM.models.sada import SADABlock, build_window_index


class ACPredictor(nn.Module):
    def __init__(self, embed_dim=768, grid_size=(8, 8, 8), depth=6, num_heads=12,
                 mlp_ratio=4.0, sada_radius=1):
        super().__init__()
        self.embed_dim = embed_dim
        self.sada_radius = sada_radius
        self.register_buffer("spatial_pe", spatial_sincos(embed_dim, grid_size), persistent=False)
        idx, mask = build_window_index(tuple(grid_size), sada_radius)
        self.register_buffer("win_idx", idx, persistent=False)         # [N,W]
        self.register_buffer("win_mask", mask, persistent=False)       # [N,W]
        self.input_head = nn.Linear(embed_dim, embed_dim)              # dE -> dP (=dE)
        self.output_head = nn.Linear(embed_dim, embed_dim)            # dP -> dE
        self.global_token_pe = nn.Parameter(torch.zeros(1, 1, embed_dim))  # marks global tokens
        trunc_normal_(self.global_token_pe, std=0.02)
        self.blocks = nn.ModuleList([SADABlock(embed_dim, num_heads, mlp_ratio)
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def step(self, z_pre: torch.Tensor, global_action: torch.Tensor,
             dose_tokens: Optional[torch.Tensor], delta_t: torch.Tensor) -> torch.Tensor:
        """One pre->post step. z_pre:[B,N,D]; global_action:[B,D] or [B,K,D];
        dose_tokens:[B,N,D] (SADA on) or None; delta_t:[B]."""
        B, Nsp, D = z_pre.shape
        sp = self.spatial_pe.unsqueeze(0)                       # [1,N,D]
        # visual tokens: project + spatial position
        h = self.input_head(z_pre) + sp                        # [B,N,D]
        # global tokens: K action tokens + temporal embedding + global PE marker
        u = global_action if global_action.dim() == 3 else global_action.unsqueeze(1)
        dt = delta_t_encoding(delta_t, D).unsqueeze(1)          # [B,1,D]
        u = u + dt + self.global_token_pe                       # [B,K,D]
        K = u.shape[1]
        x = torch.cat([u, h], dim=1)                            # [B,K+N,D]
        for blk in self.blocks:
            x = blk(x, K, dose_tokens, self.win_idx, self.win_mask)
        vis = self.norm(x[:, K:])                               # drop global tokens
        return z_pre + self.output_head(vis)                    # residual: predict the change

    def rollout(self, z0: torch.Tensor, global_actions: List[torch.Tensor],
                dose_tokens_seq: List[Optional[torch.Tensor]], deltas: List[torch.Tensor],
                teacher_states: Optional[List[torch.Tensor]] = None) -> List[torch.Tensor]:
        """Multi-step rollout. If teacher_states given, teacher-force the input of
        each step (z_pre = ground-truth) — used to compose the dual loss."""
        preds, z = [], z0
        for k in range(len(deltas)):
            z_in = teacher_states[k] if teacher_states is not None else z
            z = self.step(z_in, global_actions[k], dose_tokens_seq[k], deltas[k])
            preds.append(z)
        return preds                                            # list of [B,Nsp,D]


def build_ac_predictor(encoder, depth=6, sada_radius=1) -> ACPredictor:
    ce = encoder.context_encoder
    return ACPredictor(embed_dim=ce.embed_dim, grid_size=ce.grid_size,
                       depth=depth, num_heads=ce.num_heads, sada_radius=sada_radius)


def patient_latent(encoder, x_single_tp, seq_available=None) -> torch.Tensor:
    """Frozen-encoder whole-brain latent token grid for ONE timepoint.
    x_single_tp:[B,M,S,S,S] -> [B,Nsp,D]. Pools over the timepoint's modality tokens
    at each spatial patch, **weighted by seq_available** so a missing sequence's mask
    token does not pollute the patient latent (a plain mean would mix it in)."""
    B, M, S = x_single_tp.shape[0], x_single_tp.shape[1], x_single_tp.shape[-1]
    x = x_single_tp.unsqueeze(1)                                # [B,1,M,S,S,S]
    av = None if seq_available is None else seq_available.unsqueeze(1)
    dt = torch.zeros(B, 1, device=x_single_tp.device)
    with torch.no_grad():
        tok = encoder.target_encoder(x, av, dt)                 # [B, M*Nsp, D]
    Nsp, Dh = tok.shape[1] // M, tok.shape[-1]
    tok = tok.reshape(B, M, Nsp, Dh)                            # [B,M,Nsp,D]
    if seq_available is None:
        return tok.mean(1)                                      # [B,Nsp,D]
    w = seq_available.to(tok.dtype).view(B, M, 1, 1)            # [B,M,1,1]
    return (tok * w).sum(1) / w.sum(1).clamp(min=1.0)           # weighted over available seqs
