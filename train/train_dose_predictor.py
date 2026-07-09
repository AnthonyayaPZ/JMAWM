"""Dose Predictor training (创新点 2 upstream). Supervised on the real PROTEAS RTP dose.

Learns (lesion masks + structured prescription) -> spatial dose field [1,S,S,S] (Gy),
the upstream spatial-action source that SADA injects into the Dynamic Model. Loss is a
voxel reconstruction of the real RTP dose with optional in-tumour up-weighting (the
clinically important high-dose region), supervised only on samples that actually carry
a delivered dose field (`dose_available`).

CPU smoke (no data):  python -m JMAWM.train.train_dose_predictor --smoke
Real:  python -m JMAWM.train.train_dose_predictor --data-dir ../数据集/processed_proteas_patient_128_f16
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from JMAWM.common.config import apply_yaml_overrides, build_config
from JMAWM.data import ProteasDoseDataset, synthetic_dose_batch
from JMAWM.eval.dose_eval import evaluate_dose
from JMAWM.models.dose_predictor import build_dose_predictor


def dose_loss(pred, target, lesion, tumor_weight: float = 5.0):
    """Voxel L1, up-weighting the GTV core (channel 0) where dose accuracy matters most."""
    w = 1.0 + tumor_weight * lesion[:, :1]                 # [B,1,S,S,S]
    return (w * (pred - target).abs()).sum() / w.sum()


def train(loader_fn, device, args):
    net = build_dose_predictor(in_ch=3, base_ch=args.base_ch).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    net.train()
    hist, gstep = [], 0
    for epoch in range(args.epochs):
        for batch in loader_fn():
            b = {k: v.to(device) for k, v in batch.items()}
            avail = b["dose_available"].view(-1) > 0.5
            if avail.sum() < 1:
                continue
            pred = net(b["lesion"].float(), b["treatment_type"], b["cont_params"].float())
            loss = dose_loss(pred[avail], b["dose_map"][avail].float(), b["lesion"][avail].float(),
                             tumor_weight=args.tumor_weight)
            opt.zero_grad(); loss.backward(); opt.step()
            hist.append(loss.item())
            if gstep % args.log_every == 0:
                print(f"epoch {epoch} step {gstep:5d} | dose_l1 {loss.item():.4f} "
                      f"(avail {int(avail.sum())}/{len(avail)})", flush=True)
            gstep += 1
            if args.steps and gstep >= args.steps:
                return net, hist
    return net, hist


@torch.no_grad()
def evaluate(net, loader_fn, device, rx_dose: float):
    """Report mean DVH errors + γ pass rate over the dataset (real eval only)."""
    net.eval()
    agg = {}
    n = 0
    for batch in loader_fn():
        b = {k: v.to(device) for k, v in batch.items()}
        if b["dose_available"].view(-1)[0] < 0.5:
            continue
        pred = net(b["lesion"].float(), b["treatment_type"], b["cont_params"].float())
        for i in range(pred.shape[0]):
            gtv = b["lesion"][i, 0].cpu().numpy()
            m = evaluate_dose(pred[i, 0].cpu().numpy(), b["dose_map"][i, 0].cpu().numpy(),
                              gtv, rx_dose=rx_dose)
            for k, v in m.items():
                agg[k] = agg.get(k, 0.0) + v
            n += 1
    return {k: v / max(n, 1) for k, v in agg.items()} | {"n_eval": n}


def main():
    ap = argparse.ArgumentParser(description="JMAWM Dose Predictor training")
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-dir", default="../数据集/processed_proteas_patient_128_f16")
    ap.add_argument("--clinical-xlsx", default=None)
    ap.add_argument("--require-clinical", action="store_true")
    ap.add_argument("--tp-filter", default="baseline", choices=["baseline", "all"])
    ap.add_argument("--base-ch", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--tumor-weight", type=float, default=5.0)
    ap.add_argument("--rx-dose", type=float, default=20.0, help="prescription dose for V100/DVH")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=None,
                    help="patient-level CV test fold; training uses all other folds")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=0,
                    help="seed for patient-fold assignment; --seed remains the training seed")
    ap.add_argument("--eval", action="store_true", help="run DVH/γ eval after training")
    ap.add_argument("--out", default="outputs/jmawm/dose_predictor")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-size", type=int, default=32)
    args = ap.parse_args()
    cfg = build_config(args, stage="global")
    apply_yaml_overrides(args, cfg, ap)
    cfg["cv"] = {"fold": args.fold, "n_folds": args.n_folds, "fold_seed": args.fold_seed}
    cfg["seed"] = args.seed
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")

    if args.smoke:
        S = args.smoke_size; args.steps = args.steps or 3

        def loader_fn():
            for i in range(args.steps):
                yield synthetic_dose_batch(B=2, S=S, seed=i)
    else:
        def loader_fn():
            ds = ProteasDoseDataset(args.data_dir, clinical_xlsx=args.clinical_xlsx,
                                    require_clinical=args.require_clinical, tp_filter=args.tp_filter,
                                    split="train", fold=args.fold,
                                    n_folds=args.n_folds, fold_seed=args.fold_seed)
            return torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                               num_workers=2)

    net, hist = train(loader_fn, device, args)
    os.makedirs(args.out, exist_ok=True)
    torch.save({"dose_predictor": net.state_dict(), "config": cfg},
               os.path.join(args.out, "checkpoint-latest.pth"))
    metrics = {"final_dose_l1": hist[-1] if hist else None}
    if args.eval and not args.smoke:
        metrics |= evaluate(net, loader_fn, device, args.rx_dose)
        print("[dose eval]", json.dumps(metrics, ensure_ascii=False, indent=2))
    json.dump(metrics, open(os.path.join(args.out, "metrics.json"), "w"), ensure_ascii=False, indent=2)
    print(f"[ok] saved dose predictor to {args.out}")


if __name__ == "__main__":
    main()
