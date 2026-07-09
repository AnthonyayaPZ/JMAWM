"""Stage-2 action-conditioned predictor training (docs/13 §C.7). Encoder frozen (or LoRA).

Trains on **per-patient trajectories** (baseline..fu5) with real follow-up Δt + RT
action + survival from the clinical xlsx (see JMAWM.data.ProteasTrajectoryDataset). The
dual loss is genuine multi-step supervision (V-JEPA-2-AC):
  - teacher-forcing  : predict z_{T_k} from the REAL z_{T_{k-1}} at every step
  - rollout          : free-run from z_{T_0}, each predicted step supervised against
                       the REAL z_{T_k} (not just step 1)
  - survival         : Cox + Brier on (z_0, z_last); **skipped per-sample when the
                       clinical label is absent** (has_survival=0) — never faked.

Ablations (JMAWM.ablation): --loss {tf_only,tf_rollout} · --dose {none,scalar,spatial_map}
· --encoder_adapt {frozen,lora} · --rollout_steps N (cap) · epochs via --epochs.

CPU smoke (no data):  python -m JMAWM.train.train_ac_predictor --smoke
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from JMAWM.ablation import add_ablation_args
from JMAWM.common.config import apply_yaml_overrides, build_config
from JMAWM.data import ProteasTrajectoryDataset, synthetic_trajectory_batch
from JMAWM.models.action_encoder import ActionEncoder
from JMAWM.models.encoder import build_jepa_encoder, load_frozen_encoder
from JMAWM.models.predictor_ac import build_ac_predictor, patient_latent
from JMAWM.models.predictor_aux import build_volume_rano_head
from JMAWM.models.survival_head import SurvivalHead, brier_1y, cox_ph_loss


def _scalarize_dose(cont_params, dose_map, mode):
    """For --dose scalar, fold a dose summary (mean dose) into the continuous params."""
    if mode != "scalar":
        return cont_params
    s = dose_map.flatten(1).mean(1, keepdim=True)               # [B,1]
    return torch.cat([cont_params[:, :-1], s], dim=1)


def _flush_survival(risks, s1ys, times, events, has):
    """Cox + Brier over the *accumulated* micro-batch (so the Cox risk set is non-trivial,
    fixing the batch=1 degeneracy). Returns (loss, label-fraction)."""
    if not risks:
        return torch.zeros(()), 0.0
    risk = torch.cat(risks); s1y = torch.cat(s1ys)
    t = torch.cat(times); e = torch.cat(events); h = torch.cat(has)
    mask = h > 0.5
    if mask.sum() < 1:
        return torch.zeros((), device=risk.device), 0.0
    r, s, tt, ee = risk[mask], s1y[mask], t[mask], e[mask]
    # Cox needs ≥2 comparable samples to be non-degenerate; Brier always usable.
    cox = cox_ph_loss(r, tt, ee) if mask.sum() >= 2 else torch.zeros((), device=risk.device)
    return cox + brier_1y(s, tt, ee), float(mask.float().mean())


def train(enc, loader_fn, device, args, abl):
    D = enc.embed_dim
    S = args.smoke_size if args.smoke else abl["cube_size"]
    ae = ActionEncoder(embed_dim=D, n_treatment_types=3, dose=abl["dose"],
                       img_size=S, patch_size=args.patch_size).to(device)
    acp = build_ac_predictor(enc, depth=args.pred_depth,
                             sada_radius=int(abl.get("sada_radius", 1))).to(device)
    sh = SurvivalHead(embed_dim=D).to(device)
    vh = build_volume_rano_head(enc).to(device)            # volume / RANO-BM head
    params = (list(ae.parameters()) + list(acp.parameters())
              + list(sh.parameters()) + list(vh.parameters()))
    if abl["encoder_adapt"] == "lora":
        # LoRA hook: unfreeze a tiny subset (placeholder — real LoRA adapters TODO).
        for n, p in enc.context_encoder.named_parameters():
            if "blocks.0" in n:
                p.requires_grad_(True); params.append(p)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    cap = max(1, int(abl["rollout_steps"]))
    accum = max(1, int(args.accum))
    hist = {"tf": [], "rollout": [], "surv": [], "vol": [], "drift": [], "surv_frac": []}

    gstep = 0
    opt.zero_grad()
    buf = {"tf": [], "ro": [], "vol": [], "risk": [], "s1y": [], "time": [], "event": [], "has": []}
    drift_log = [0.0]

    def flush():
        nonlocal gstep
        if not buf["tf"]:
            return
        tf_m = torch.stack(buf["tf"]).mean()
        ro_m = torch.stack(buf["ro"]).mean()
        vol_m = torch.stack(buf["vol"]).mean()
        surv, sfrac = _flush_survival(buf["risk"], buf["s1y"], buf["time"], buf["event"], buf["has"])
        loss = tf_m + ro_m + args.surv_weight * surv + args.vol_weight * vol_m
        loss.backward(); opt.step(); opt.zero_grad()
        hist["tf"].append(float(tf_m)); hist["rollout"].append(float(ro_m))
        hist["surv"].append(float(surv)); hist["vol"].append(float(vol_m))
        hist["drift"].append(drift_log[-1]); hist["surv_frac"].append(sfrac)
        if gstep % args.log_every == 0:
            print(f"epoch ? step {gstep:5d} | tf {float(tf_m):.4f} | rollout {float(ro_m):.4f} "
                  f"| surv {float(surv):.4f} (frac {sfrac:.2f}) | vol {float(vol_m):.4f} "
                  f"| drift {drift_log[-1]:.4f}", flush=True)
        gstep += 1
        for v in buf.values():
            v.clear()

    for epoch in range(args.epochs):
        for batch in loader_fn():
            b = {k: v.to(device) for k, v in batch.items()}
            x_seq, seq_avail, deltas = b["x_seq"], b["seq_avail"], b["deltas"]  # [B,T,M,..],[B,T,M],[B,T]
            B, T = x_seq.shape[0], x_seq.shape[1]
            # Two horizons, deliberately distinct (fixes the survival/volume horizon
            # mismatch): the rollout/TF *loss* is capped at Hloss for stability, but the
            # clinical heads + volume target are read at the LAST timepoint Hfull, which
            # is exactly where the survival label `time` is measured from. So train and
            # eval (which also reads the last timepoint) reference one horizon.
            Hloss = min(T - 1, cap)
            Hfull = T - 1
            if Hfull < 1:
                continue
            # frozen per-timepoint patient latents (seq-weighted)
            z = [patient_latent(enc, x_seq[:, t], seq_avail[:, t]) for t in range(T)]

            cont = _scalarize_dose(b["cont_params"], b["dose_map"], abl["dose"])
            dose_in = b["dose_map"] if abl["dose"] in ("spatial_map", "spatial_global") else None
            dav = torch.ones(B, device=device)
            # full RT action (delivered once, at the baseline→fu1 transition); later
            # follow-up transitions are natural evolution under a neutral action (#3).
            g, dose_tok = ae(b["treatment_type"], cont, b["clinical"], dose_in, dav, b.get("systemic"))
            g_evolve = ae.evolution_action(g)

            def act(k):
                return (g, dose_tok) if k == 1 else (g_evolve, None)

            # teacher-forcing: each step from the REAL previous latent (capped horizon)
            tf_loss = sum(F.smooth_l1_loss(acp.step(z[k - 1], *act(k), deltas[:, k]), z[k])
                          for k in range(1, Hloss + 1)) / Hloss

            # free-run trajectory to the LAST timepoint (its end-state feeds the heads, #1)
            zc, traj = z[0], [z[0]]
            for k in range(1, Hfull + 1):
                zc = acp.step(zc, *act(k), deltas[:, k])
                traj.append(zc)
            z_hat_last = traj[Hfull]                           # PREDICTED post-treatment latent
            if abl["loss"] == "tf_rollout":
                # rollout loss only on the stable (capped) horizon
                ro_loss = sum(F.smooth_l1_loss(traj[k], z[k]) for k in range(1, Hloss + 1)) / Hloss
                drift_log.append(float(np.mean([(traj[i] - traj[i - 1]).abs().mean().item()
                                                for i in range(1, len(traj))])))
            else:
                ro_loss = torch.zeros((), device=device)

            # clinical heads consume the PREDICTED last-timepoint latent (train==inference, #1);
            # volume target + survival label now share that last-timepoint horizon.
            risk, s1y = sh(z[0], z_hat_last)
            vol_loss = torch.zeros((), device=device)
            if "tumor_vol" in b:
                vol = b["tumor_vol"]
                v0, vT = vol[:, 0].clamp(min=1.0), vol[:, Hfull]
                vol_target = ((vT - v0) / v0).clamp(-0.99, 0.99)
                vol_loss = F.smooth_l1_loss(vh(z[0], z_hat_last), vol_target)

            buf["tf"].append(tf_loss); buf["ro"].append(ro_loss); buf["vol"].append(vol_loss)
            buf["risk"].append(risk); buf["s1y"].append(s1y)
            buf["time"].append(b["time"]); buf["event"].append(b["event"]); buf["has"].append(b["has_survival"])

            if len(buf["tf"]) >= accum:
                flush()
                if args.steps and gstep >= args.steps:
                    return ae, acp, sh, vh, hist
    flush()  # trailing partial accumulation
    return ae, acp, sh, vh, hist


def main():
    ap = argparse.ArgumentParser(description="JMAWM stage-2 AC predictor")
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-dir", default="../数据集/processed_proteas_patient_128_f16")
    ap.add_argument("--clinical-xlsx", default=None, help="defaults to <data-dir>/PROTEAS-Clinical_and_demographic_data.xlsx")
    ap.add_argument("--require-clinical", action="store_true", help="error (not warn) if clinical xlsx missing")
    ap.add_argument("--encoder-ckpt", default=None)
    ap.add_argument("--model", default="vit_base")
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--pred-depth", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=1, help="trajectory mode: 1 (episodes vary in length)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--surv-weight", type=float, default=0.5)
    ap.add_argument("--vol-weight", type=float, default=0.5, help="volume/RANO head loss weight")
    ap.add_argument("--accum", type=int, default=8,
                    help="gradient-accumulation / survival batch (Cox risk set needs >1 sample)")
    ap.add_argument("--steps", type=int, default=0, help="global step cap (0 = unlimited)")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=None,
                    help="patient-level CV test fold; training uses all other folds")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=0,
                    help="seed for patient-fold assignment; --seed remains the training seed")
    ap.add_argument("--out", default="outputs/jmawm/ac_predictor")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--smoke-size", type=int, default=32)
    ap.add_argument("--random-encoder", action="store_true",
                    help="'w/o JEPA' ablation: train on a random (un-pretrained) frozen "
                         "encoder and save it in the checkpoint for matched evaluation")
    add_ablation_args(ap, stage="ac_predictor")
    args = ap.parse_args()
    cfg = build_config(args, stage="ac_predictor")
    apply_yaml_overrides(args, cfg, ap)
    cfg["cv"] = {"fold": args.fold, "n_folds": args.n_folds, "fold_seed": args.fold_seed}
    cfg["seed"] = args.seed
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    abl = cfg["ablation"]
    print("[ablation]", json.dumps(abl, ensure_ascii=False))

    if args.smoke:
        S = args.smoke_size; args.steps = args.steps or 3
        enc = build_jepa_encoder("vit_small", img_size=S, patch_size=16).to(device)
        for p in enc.parameters():
            p.requires_grad_(False)

        def loader_fn():
            for i in range(args.steps):
                yield synthetic_trajectory_batch(B=2, T=3, M=4, S=S, seed=i)
    elif args.random_encoder:
        # 'w/o JEPA' ablation: a randomly-initialized (un-pretrained) frozen encoder.
        # The AC predictor + heads are trained ON THIS latent space, and the encoder
        # weights are saved into the checkpoint so evaluation uses the *same* random
        # latent space (no train/eval mismatch).
        S = abl["cube_size"]
        enc = build_jepa_encoder(args.model, img_size=S, patch_size=args.patch_size).to(device)
        for p in enc.parameters():
            p.requires_grad_(False)

        def loader_fn():
            ds = ProteasTrajectoryDataset(args.data_dir, clinical_xlsx=args.clinical_xlsx,
                                          require_clinical=args.require_clinical,
                                          split="train", fold=args.fold,
                                          n_folds=args.n_folds, fold_seed=args.fold_seed)
            return torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                               num_workers=2)
    else:
        assert args.encoder_ckpt, "--encoder-ckpt required (or use --smoke / --random-encoder)"
        enc = load_frozen_encoder(args.encoder_ckpt, args.model, patch_size=args.patch_size, device=device)

        def loader_fn():
            ds = ProteasTrajectoryDataset(args.data_dir, clinical_xlsx=args.clinical_xlsx,
                                          require_clinical=args.require_clinical,
                                          split="train", fold=args.fold,
                                          n_folds=args.n_folds, fold_seed=args.fold_seed)
            return torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                                               num_workers=2)

    ae, acp, sh, vh, hist = train(enc, loader_fn, device, args, abl)
    os.makedirs(args.out, exist_ok=True)
    ckpt = {"action_encoder": ae.state_dict(), "ac_predictor": acp.state_dict(),
            "survival_head": sh.state_dict(), "volume_rano_head": vh.state_dict(),
            "config": cfg, "random_encoder": bool(args.random_encoder)}
    if args.random_encoder:                 # persist the random latent space for eval
        ckpt["encoder"] = enc.state_dict()
    torch.save(ckpt, os.path.join(args.out, "checkpoint-latest.pth"))
    json.dump({k: (v[-1] if v else None) for k, v in hist.items()} | {"ablation": abl},
              open(os.path.join(args.out, "metrics.json"), "w"), ensure_ascii=False, indent=2)
    print(f"[ok] saved AC predictor to {args.out}")


if __name__ == "__main__":
    main()
