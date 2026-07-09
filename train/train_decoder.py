"""Stage-1 Flow-Matching decoder training (docs/13 §C.5). Encoder frozen throughout.

Trains v_θ to render the frozen per-token latent E(x) back to the MRI volume via
conditional flow matching. (Decoupled, post-hoc — not in the decision loop.) The
later latent-noise-augmentation and ẑ_post fine-tuning phases (docs/13 §C.5) reuse
this same objective with perturbed / predicted latents.

CPU smoke (no data):  python -m JMAWM.train.train_decoder --smoke
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from JMAWM.ablation import add_ablation_args
from JMAWM.common.config import apply_yaml_overrides, build_config
from JMAWM.data import build_clip_loader, synthetic_clip_batch
from JMAWM.models.decoder_fm import build_decoder_fm
from JMAWM.models.encoder import build_jepa_encoder, load_frozen_encoder


def train(enc, loader_fn, device, args):
    dec = build_decoder_fm(enc, out_chans=4).to(device)
    opt = torch.optim.AdamW(dec.parameters(), lr=args.lr, weight_decay=args.wd)
    enc.eval(); dec.train()
    hist = []
    gstep = 0
    for epoch in range(args.epochs):
        for batch in loader_fn():
            x = batch["mri"].to(device).float()                # [B,T,M,S,S,S]
            avail = batch["seq_available"].to(device)
            dt = batch["delta_t"].to(device)
            B, T = x.shape[:2]
            # decode a random timepoint's E(x): seq-weighted patient latent per (b,t)
            t = np.random.randint(0, T)
            with torch.no_grad():
                tok = enc.target_encoder(x[:, t:t + 1], avail[:, t:t + 1], dt[:, t:t + 1])  # [B,M*Nsp,D]
                M = x.shape[2]; Nsp = tok.shape[1] // M
                tok = tok.reshape(B, M, Nsp, tok.shape[-1])
                w = avail[:, t].view(B, M, 1, 1)
                z = (tok * w).sum(1) / w.sum(1).clamp(min=1.0)                           # [B,Nsp,D]
            loss = dec.flow_loss(x[:, t], z, avail[:, t])
            opt.zero_grad(); loss.backward(); opt.step()
            hist.append(loss.item())
            if gstep % args.log_every == 0:
                print(f"epoch {epoch} step {gstep:6d} | flow_loss {loss.item():.4f}", flush=True)
            gstep += 1
            if args.steps and gstep >= args.steps:
                return dec, hist
    return dec, hist


def main():
    ap = argparse.ArgumentParser(description="JMAWM stage-1 Flow-Matching decoder")
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-dir", default="../数据集/pretrain_pool/yale_128_f16")
    ap.add_argument("--encoder-ckpt", default=None, help="frozen stage-1 encoder checkpoint")
    ap.add_argument("--model", default="vit_base")
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--clip-len", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--steps", type=int, default=0, help="global step cap across epochs (0 = unlimited)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/jmawm/decoder")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-size", type=int, default=32)
    add_ablation_args(ap, stage="global")
    args = ap.parse_args()
    cfg = build_config(args, stage="global")
    apply_yaml_overrides(args, cfg, ap)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")

    if args.smoke:
        S = args.smoke_size; args.steps = args.steps or 3; args.clip_len = 1
        enc = build_jepa_encoder("vit_small", img_size=S, patch_size=16).to(device)
        for p in enc.parameters():
            p.requires_grad_(False)

        def loader_fn():
            for _ in range(args.steps):
                yield synthetic_clip_batch(B=2, T=1, M=4, S=S)
    else:
        assert args.encoder_ckpt, "--encoder-ckpt required (or use --smoke)"
        enc = load_frozen_encoder(args.encoder_ckpt, args.model, patch_size=args.patch_size, device=device)

        def loader_fn():
            return build_clip_loader(args.data_dir, clip_len=args.clip_len, batch_size=args.batch_size)

    dec, hist = train(enc, loader_fn, device, args)
    os.makedirs(args.out, exist_ok=True)
    torch.save({"decoder": dec.state_dict(), "config": cfg}, os.path.join(args.out, "checkpoint-latest.pth"))
    json.dump({"final_flow_loss": hist[-1]}, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    print(f"[ok] saved decoder to {args.out}")


if __name__ == "__main__":
    main()
