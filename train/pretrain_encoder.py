"""Stage-1 JEPA encoder pretraining (docs/13 §C.4).

Action-free, label-free. Cross-modal/temporal masking + collapse-prevention trio
(stop-grad target + EMA/static teacher + narrow predictor) + clinical loss weighting.
Every ablation axis is a CLI flag via `JMAWM.ablation`:
    --mask {random,cross_modal,cross_temporal,double_cross,cross_modal_temporal}
    --teacher {ema,static}   --clinical_weighting {on,off}   --anatomical_pe {off,on}
    --cube_size {96,128}
Monitors per-strategy L1 loss and z_std (collapse alarm), saves a checkpoint whose
`config.ablation` records the exact run settings.

CPU smoke (no data):  python -m JMAWM.train.pretrain_encoder --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from JMAWM.ablation import add_ablation_args
from JMAWM.common.config import apply_yaml_overrides, build_config
from JMAWM.data import build_clip_loader, synthetic_clip_batch
from JMAWM.masking import TriIndex, build_mask_plan
from JMAWM.models.encoder import build_jepa_encoder, gather_tokens
from JMAWM.models.predictor_aux import build_predictor_aux

# clinical loss weighting over [T1, T1C, T2, FLAIR] (docs/13 §C.3); T1C/FLAIR up-weighted
CLINICAL_W = torch.tensor([0.5, 2.0, 1.0, 2.0])


def weighted_jepa_loss(pred, target, tgt_modalities, seq_available_flat, clinical_weighting):
    """Smooth-L1 over targets, weighted per modality (clinical) and masked to available
    sequences only (a held-out *missing* sequence carries no learnable signal)."""
    per_tok = F.smooth_l1_loss(pred, target, reduction="none").mean(-1)   # [B,n_tgt]
    w = torch.ones_like(per_tok)
    if clinical_weighting == "on":
        cw = CLINICAL_W.to(pred.device)[tgt_modalities]                   # [n_tgt]
        w = w * cw.unsqueeze(0)
    w = w * seq_available_flat                                            # [B,n_tgt] mask missing
    return (per_tok * w).sum() / w.sum().clamp(min=1.0)


def train(cfg, loader_fn, device, args):
    abl = cfg["ablation"]
    S = abl["cube_size"] if not args.smoke else args.smoke_size
    enc = build_jepa_encoder(args.model, img_size=S, patch_size=args.patch_size,
                             n_modalities=4, teacher=abl["teacher"],
                             anatomical_pe=(abl["anatomical_pe"] == "on")).to(device)
    pred = build_predictor_aux(enc, predictor_embed_dim=args.pred_dim, depth=args.pred_depth).to(device)
    params = list(enc.context_encoder.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)

    tri = TriIndex.build(args.clip_len, 4, enc.Nsp)
    rng = np.random.default_rng(args.seed)
    enc.train(); pred.train()
    hist = {"loss": [], "z_std": [], "by_strategy": {}}

    gstep = 0
    for epoch in range(args.epochs):
        for batch in loader_fn():
            x = batch["mri"].to(device).float()                # [B,T,M,S,S,S]
            avail = batch["seq_available"].to(device)          # [B,T,M]
            dt = batch["delta_t"].to(device)                   # [B,T]

            plan = build_mask_plan(abl["mask"], tri, rng)
            ctx_idx, tgt_idx = plan.ctx_idx, plan.tgt_idx
            tgt_t, tgt_m = plan.tgt_tm                           # numpy [n_tgt]

            z_ctx = enc.encode_context(x, avail, dt, ctx_idx)
            targets = enc.encode_targets(x, avail, dt, tgt_idx)
            predv = pred(z_ctx, ctx_idx, tgt_idx, tri, dt)

            # per-target availability: seq_available[b, t_j, m_j]
            avail_flat = avail[:, torch.as_tensor(tgt_t, device=device), torch.as_tensor(tgt_m, device=device)]
            tgt_m_t = torch.as_tensor(tgt_m, device=device, dtype=torch.long)
            loss = weighted_jepa_loss(predv, targets.detach(), tgt_m_t, avail_flat, abl["clinical_weighting"])

            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            enc.update_target()

            z_std = z_ctx.detach().reshape(-1, z_ctx.shape[-1]).std(0).mean().item()
            hist["loss"].append(loss.item()); hist["z_std"].append(z_std)
            hist["by_strategy"].setdefault(plan.strategy, []).append(loss.item())
            if gstep % args.log_every == 0:
                print(f"epoch {epoch} step {gstep:6d} | {plan.strategy:14s} loss {loss.item():.4f} | z_std {z_std:.3f}", flush=True)
            if z_std < args.zstd_alarm:
                print(f"[ALARM] z_std={z_std:.3f} < {args.zstd_alarm} — possible collapse", flush=True)
            gstep += 1
            if args.steps and gstep >= args.steps:
                return enc, pred, hist

    return enc, pred, hist


def main():
    ap = argparse.ArgumentParser(description="JMAWM stage-1 encoder pretraining")
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-dir", default="../数据集/pretrain_pool/yale_128_f16")
    ap.add_argument("--model", default="vit_base")
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--clip-len", type=int, default=2)
    ap.add_argument("--pred-dim", type=int, default=384)
    ap.add_argument("--pred-depth", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--wd", type=float, default=0.04)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--steps", type=int, default=0, help="global step cap across epochs (0 = unlimited)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--zstd-alarm", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/jmawm/encoder")
    ap.add_argument("--smoke", action="store_true", help="run a few synthetic steps on CPU")
    ap.add_argument("--smoke-size", type=int, default=32)
    add_ablation_args(ap, stage="encoder")
    args = ap.parse_args()
    cfg = build_config(args, stage="encoder")
    apply_yaml_overrides(args, cfg, ap)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    print("[ablation]", json.dumps(cfg["ablation"], ensure_ascii=False))

    if args.smoke:
        args.model = "vit_small"; args.clip_len = 2; args.steps = args.steps or 3
        def loader_fn():
            for _ in range(args.steps):
                yield synthetic_clip_batch(B=2, T=args.clip_len, M=4, S=args.smoke_size)
    else:
        def loader_fn():
            return build_clip_loader(args.data_dir, clip_len=args.clip_len,
                                     batch_size=args.batch_size)

    enc, pred, hist = train(cfg, loader_fn, device, args)
    os.makedirs(args.out, exist_ok=True)
    torch.save({"encoder": enc.context_encoder.state_dict(),
                "target_encoder": enc.target_encoder.state_dict(),
                "config": cfg}, os.path.join(args.out, "checkpoint-latest.pth"))
    json.dump({"final_loss": hist["loss"][-1], "final_z_std": hist["z_std"][-1],
               "ablation": cfg["ablation"]},
              open(os.path.join(args.out, "metrics.json"), "w"), ensure_ascii=False, indent=2)
    print(f"[ok] saved encoder + metrics to {args.out}")


if __name__ == "__main__":
    main()
