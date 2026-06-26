"""Patient-level survival head (docs/13 §C.8).

Two-way cross-attention between pre- and post-treatment latents -> MLP head that
outputs a risk score (for Cox partial likelihood) and a 1-year survival probability
(for the Brier score). Labels come from the patient-level survival.csv (time-from-
post, event). Used as the stage-2 survival branch and as the feedback signal the
decision layer optimises against (docs/13 §C.9).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SurvivalHead(nn.Module):
    def __init__(self, embed_dim=768, num_heads=8, hidden=256):
        super().__init__()
        self.pre2post = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.post2pre = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(2 * embed_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.risk = nn.Linear(hidden, 1)        # Cox log-risk
        self.surv1y = nn.Linear(hidden, 1)      # 1-year survival logit (Brier)

    def forward(self, z_pre: torch.Tensor, z_post: torch.Tensor):
        """z_pre,z_post:[B,Nsp,D] -> (risk[B], surv1y_prob[B])."""
        a, _ = self.pre2post(z_pre, z_post, z_post, need_weights=False)
        b, _ = self.post2pre(z_post, z_pre, z_pre, need_weights=False)
        feat = torch.cat([self.norm(a).mean(1), self.norm(b).mean(1)], dim=-1)
        h = self.mlp(feat)
        return self.risk(h).squeeze(-1), torch.sigmoid(self.surv1y(h).squeeze(-1))


def cox_ph_loss(risk: torch.Tensor, time: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Cox partial likelihood (Breslow). risk:[B] log-risk, time:[B], event:[B]∈{0,1}.
    For each event, -(risk_i - logsumexp risk over the at-risk set {j: time_j >= time_i})."""
    order = torch.argsort(time, descending=True)
    r = risk[order]; e = event[order]
    # cumulative logsumexp over the descending-time order = risk set at each point
    log_cum = torch.logcumsumexp(r, dim=0)
    ll = (r - log_cum) * e
    n_ev = e.sum().clamp(min=1.0)
    return -(ll.sum() / n_ev)


def brier_1y(surv_prob: torch.Tensor, time: torch.Tensor, event: torch.Tensor,
             horizon: float = 365.0) -> torch.Tensor:
    """Simplified Brier at a 1-year horizon (uncensored approximation).
    surv_prob = P(survive past horizon). Excludes subjects censored before horizon."""
    survived = (time >= horizon).float()                # 1 if known alive at horizon
    keep = ((event == 1) | (time >= horizon)).float()   # has a determinate label at horizon
    se = (surv_prob - survived) ** 2 * keep
    return se.sum() / keep.sum().clamp(min=1.0)
