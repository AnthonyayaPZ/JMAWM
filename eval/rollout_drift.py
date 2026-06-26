"""Multi-step rollout drift — the core vs-CLARITY stability metric (docs/13 §B.3).

Free-run the AC predictor for H steps from z0 and measure the latent L1 distance of
each step to the previous one (and to the teacher-forced reference). A stable,
dynamics-grounded predictor converges (drift → small); an under-constrained one
diverges. Compares BrainMet-WM (tf_rollout) vs the tf_only ablation / CLARITY*.

Usable with real checkpoints; `--smoke` runs on synthetic latents.
"""

from __future__ import annotations

import argparse
import json
from typing import List

import numpy as np
import torch


def rollout_drift(acp, z0, global_actions, dose_seq, deltas) -> List[float]:
    """Return per-step drift ||z_k - z_{k-1}||_1 along a free-running rollout."""
    preds = acp.rollout(z0, global_actions, dose_seq, deltas)
    drift = []
    prev = z0
    for z in preds:
        drift.append((z - prev).abs().mean().item())
        prev = z
    return drift


def _smoke():
    from JMAWM.models.encoder import build_jepa_encoder
    from JMAWM.models.predictor_ac import build_ac_predictor
    torch.manual_seed(0)
    S = 32
    enc = build_jepa_encoder("vit_small", img_size=S, patch_size=16)
    acp = build_ac_predictor(enc, depth=2)
    B, Nsp, D = 2, enc.Nsp, enc.embed_dim
    z0 = torch.randn(B, Nsp, D)
    H = 5
    g = [torch.randn(B, D) for _ in range(H)]
    deltas = [torch.full((B,), 60.0) for _ in range(H)]
    drift = rollout_drift(acp, z0, g, [None] * H, deltas)
    print("rollout drift per step:", [f"{d:.4f}" for d in drift])
    return drift


def main():
    ap = argparse.ArgumentParser(description="rollout drift curve")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.smoke:
        drift = _smoke()
        if args.out:
            json.dump({"drift": drift}, open(args.out, "w"), indent=2)
        return
    raise SystemExit("provide checkpoints, or use --smoke (real-data wiring: load "
                     "frozen encoder + AC predictor, build patient latents, call rollout_drift).")


if __name__ == "__main__":
    main()
