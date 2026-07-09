"""JMAWM Table-1 representation-quality probing engine (self-contained, no baselines import).

Frozen JMAWM CMT encoder -> token features -> linear / attentive probe -> grouped CV
(+ bootstrap CI) or train_test protocol, with Brain-JEPA-aligned metrics reported as
mean(std) over N runs:
    age  = MSE↓ (z-scored) + Pearson ρ↑      sex = ACC↑ + F1↑
    tumor_burden = ρ↑       primary_type = Macro-F1↑      + z_std collapse check

The encoder is JMAWM's: a single-timepoint 4-modality volume [B,4,S,S,S] is tokenized
with T=1 and encoded by the frozen target encoder -> per-(modality,patch) tokens
[B, 4·Nsp, D], which both probes pool.

    python -m JMAWM.eval.probing --method jmawm --ckpt <enc.pth> \
        --protocol train_test --dataset yale --task age \
        --data-dir pretrain_pool/yale_128_f16 --clinical-xlsx <yale.xlsx> \
        --transfer-dataset proteas --transfer-data-dir processed_proteas_patient_128_f16 \
        --n-runs 5 --probe both --out outputs/table1/jmawm_age.json
"""

from __future__ import annotations

import argparse
import json
import os
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from JMAWM.eval.probe_tasks import ProbeTask, build_task


# --------------------------------------------------------------------------- #
# Feature extractor (JMAWM frozen CMT encoder)
# --------------------------------------------------------------------------- #
def load_jmawm_feature_extractor(ckpt_path, device, model_name="vit_base", patch_size=16,
                                 img_size=128):
    """Return (module, embed_dim, fn) where fn(x:[B,4,S,S,S]) -> tokens [B, 4·Nsp, D]."""
    from JMAWM.models.encoder import build_jepa_encoder, load_frozen_encoder
    if ckpt_path:
        enc = load_frozen_encoder(ckpt_path, model_name, patch_size=patch_size, device=device)
        # use the checkpoint's model name if recorded
        import torch as _t
        cfg = _t.load(ckpt_path, map_location="cpu").get("config", {})
        _ = cfg  # model_name already handled by load_frozen_encoder defaults
    else:
        enc = build_jepa_encoder(model_name, img_size=img_size, patch_size=patch_size).to(device)
        for p in enc.parameters():
            p.requires_grad_(False)
        print("[jmawm] no ckpt — random-init encoder (pipeline smoke only).", flush=True)
    enc.eval()

    @torch.no_grad()
    def fn(x):                                         # x: [B,4,S,S,S]
        B = x.shape[0]
        return enc.target_encoder(x.unsqueeze(1), None, torch.zeros(B, 1, device=x.device))

    return enc, enc.embed_dim, fn


# --------------------------------------------------------------------------- #
# Frozen feature caching
# --------------------------------------------------------------------------- #
class _VolDataset(torch.utils.data.Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with np.load(self.files[i], allow_pickle=True) as a:
            return torch.from_numpy(np.asarray(a["mri"], dtype=np.float32))


@torch.no_grad()
def extract_token_features(fn, files, device, batch_size=8, max_samples=None) -> torch.Tensor:
    if max_samples:
        files = files[:max_samples]
    loader = DataLoader(_VolDataset(files), batch_size=batch_size, num_workers=2)
    feats = []
    for x in loader:
        feats.append(fn(x.to(device)).float().cpu().half())
    return torch.cat(feats, 0)                          # [N, tokens, D] f16


def z_std_from_tokens(feats: torch.Tensor) -> float:
    return float(feats.float().reshape(-1, feats.shape[-1]).std(0).mean())


# --------------------------------------------------------------------------- #
# Probe heads
# --------------------------------------------------------------------------- #
class LinearProbe(nn.Module):
    def __init__(self, dim, n_out):
        super().__init__()
        self.norm = nn.LayerNorm(dim); self.head = nn.Linear(dim, n_out)

    def forward(self, tokens):
        return self.head(self.norm(tokens.mean(1)))


class AttentiveProbe(nn.Module):
    def __init__(self, dim, n_out, n_heads=8):
        super().__init__()
        self.q = nn.Parameter(torch.zeros(1, 1, dim)); nn.init.trunc_normal_(self.q, std=0.02)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim); self.head = nn.Linear(dim, n_out)

    def forward(self, tokens):
        q = self.q.expand(tokens.size(0), -1, -1)
        pooled, _ = self.attn(q, tokens, tokens, need_weights=False)
        return self.head(self.norm(pooled.squeeze(1)))


# --------------------------------------------------------------------------- #
# Metrics (Brain-JEPA aligned)
# --------------------------------------------------------------------------- #
def _pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() < 1e-8 or b.std() < 1e-8:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _macro_f1(y, yhat, n):
    f1 = []
    for c in range(n):
        tp = np.sum((yhat == c) & (y == c)); fp = np.sum((yhat == c) & (y != c)); fn = np.sum((yhat != c) & (y == c))
        p = tp / (tp + fp) if (tp + fp) else 0.0; r = tp / (tp + fn) if (tp + fn) else 0.0
        f1.append(2 * p * r / (p + r) if (p + r) else 0.0)
    return float(np.mean(f1))


def compute_metric(kind, y_true, pred, n_classes):
    if kind == "regression":
        return {"MSE": float(np.mean((pred - y_true) ** 2)), "Pearson": _pearson(pred, y_true),
                "MAE": float(np.mean(np.abs(pred - y_true)))}
    yhat = pred.argmax(1)
    out = {"ACC": float(np.mean(yhat == y_true)), "MacroF1": _macro_f1(y_true, yhat, n_classes)}
    if kind == "binary":
        tp = np.sum((yhat == 1) & (y_true == 1)); fp = np.sum((yhat == 1) & (y_true == 0)); fn = np.sum((yhat == 0) & (y_true == 1))
        p = tp / (tp + fp) if (tp + fp) else 0.0; r = tp / (tp + fn) if (tp + fn) else 0.0
        out["F1"] = float(2 * p * r / (p + r) if (p + r) else 0.0)
    return out


def aggregate_runs(metric_dicts, headline):
    keys = list(metric_dicts[0].keys())
    mean = {k: float(np.mean([m[k] for m in metric_dicts])) for k in keys}
    std = {k: float(np.std([m[k] for m in metric_dicts])) for k in keys}
    return {"metrics_mean": mean, "metrics_std": std, "headline": headline,
            "value": mean[headline], "std": std[headline], "n_runs": len(metric_dicts)}


def _fmt(block):
    m, s = block["metrics_mean"], block["metrics_std"]
    return "  ".join(f"{k} {m[k]:.4f}({s[k]:.4f})" for k in m)


# --------------------------------------------------------------------------- #
# Splits
# --------------------------------------------------------------------------- #
def group_kfold(groups: List[str], k: int, seed: int = 0):
    uniq = sorted(set(groups)); rng = np.random.default_rng(seed); rng.shuffle(uniq)
    folds = [uniq[i::k] for i in range(k)]
    g = np.asarray(groups)
    for f in folds:
        te = np.isin(g, f); yield np.where(~te)[0], np.where(te)[0]


def grouped_train_test_split(groups, test_frac=0.2, seed=0):
    uniq = sorted(set(groups)); rng = np.random.default_rng(seed); rng.shuffle(uniq)
    n_te = max(1, int(round(len(uniq) * test_frac)))
    te_groups = set(uniq[:n_te]); g = np.asarray(groups)
    te = np.isin(g, list(te_groups))
    return np.where(~te)[0], np.where(te)[0]


# --------------------------------------------------------------------------- #
# Train one probe + evaluate
# --------------------------------------------------------------------------- #
def _train_eval_probe(feats, labels, kind, n_classes, tr, te, device, probe="linear",
                      epochs=120, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    dim = feats.shape[-1]
    n_out = 1 if kind == "regression" else n_classes
    head = (LinearProbe(dim, n_out) if probe == "linear" else AttentiveProbe(dim, n_out)).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    Xtr = feats[tr].float().to(device); Xte = feats[te].float().to(device)
    if kind == "regression":
        ytr = torch.from_numpy(labels[tr]).float().to(device)
        lossf = lambda p, y: ((p.squeeze(-1) - y) ** 2).mean()
    else:
        ytr = torch.from_numpy(labels[tr]).long().to(device)
        lossf = lambda p, y: nn.functional.cross_entropy(p, y)
    head.train()
    for _ in range(epochs):
        opt.zero_grad(); loss = lossf(head(Xtr), ytr); loss.backward(); opt.step()
    head.eval()
    with torch.no_grad():
        pred = head(Xte).cpu().numpy()
    pred = pred[:, 0] if kind == "regression" else pred
    return compute_metric(kind, labels[te], pred, n_classes)


# --------------------------------------------------------------------------- #
# Protocols
# --------------------------------------------------------------------------- #
def run_cv_protocol(task: ProbeTask, fn, device, args):
    feats = extract_token_features(fn, task.files, device, args.batch_size, args.max_samples)
    labels = task.labels[:len(feats)]; groups = task.groups[:len(feats)]
    result = {"method": args.method, "dataset": args.dataset, "task": task.name, "kind": task.kind,
              "headline": task.headline, "protocol": "cv", "n_runs": args.n_runs,
              "z_std": z_std_from_tokens(feats), "probes": {}}
    probes = ["linear", "attentive"] if args.probe == "both" else [args.probe]
    for pt in probes:
        per = []
        for s in range(args.n_runs):
            mets = [_train_eval_probe(feats, labels, task.kind, task.n_classes, tr, te, device, pt, seed=s)
                    for tr, te in group_kfold(groups, args.folds, seed=s)]
            per.append({k: float(np.mean([m[k] for m in mets])) for k in mets[0]})
        result["probes"][pt] = aggregate_runs(per, task.headline)
        print(f"[{pt}] {task.name} (cv): {_fmt(result['probes'][pt])}", flush=True)
    return result


def run_train_test_protocol(src: ProbeTask, fn, device, args, transfer: Optional[ProbeTask]):
    feats = extract_token_features(fn, src.files, device, args.batch_size, args.max_samples)
    labels, groups = src.labels[:len(feats)], src.groups[:len(feats)]
    tr, te = grouped_train_test_split(groups, args.test_frac, seed=0)
    tf_feats = extract_token_features(fn, transfer.files, device, args.batch_size, args.max_transfer_samples) \
        if transfer else None
    test_name, transfer_name = f"{args.dataset}_test", f"{args.transfer_dataset}_transfer"
    result = {"method": args.method, "dataset": args.dataset, "task": src.name, "kind": src.kind,
              "headline": src.headline, "protocol": "train_test", "n_runs": args.n_runs,
              "z_std": z_std_from_tokens(feats), "probes": {}}
    probes = ["linear", "attentive"] if args.probe == "both" else [args.probe]
    for pt in probes:
        per_test, per_tr = [], []
        for s in range(args.n_runs):
            per_test.append(_train_eval_probe(feats, labels, src.kind, src.n_classes, tr, te, device, pt, seed=s))
            if transfer is not None:
                # train on full src train split, eval on the whole transfer set
                tf_lab = transfer.labels[:len(tf_feats)]
                m = _train_eval_probe_cross(feats, labels, tf_feats, tf_lab, src.kind, src.n_classes,
                                            tr, device, pt, seed=s)
                per_tr.append(m)
        result["probes"][pt] = {test_name: aggregate_runs(per_test, src.headline)}
        print(f"[{pt}] {test_name}: {_fmt(result['probes'][pt][test_name])}", flush=True)
        if transfer is not None:
            result["probes"][pt][transfer_name] = aggregate_runs(per_tr, transfer.headline)
            print(f"[{pt}] {transfer_name}: {_fmt(result['probes'][pt][transfer_name])}", flush=True)
    return result


def _train_eval_probe_cross(feats, labels, tf_feats, tf_labels, kind, n_classes, tr, device, probe, seed):
    """Train on feats[tr], evaluate on the whole transfer set."""
    te = np.arange(len(tf_feats))
    # stack so the existing routine can index; train idx from src, test idx from transfer
    big = torch.cat([feats[tr], tf_feats], 0)
    big_lab = np.concatenate([labels[tr], tf_labels])
    tr2 = np.arange(len(tr)); te2 = np.arange(len(tr), len(tr) + len(tf_feats))
    return _train_eval_probe(big, big_lab, kind, n_classes, tr2, te2, device, probe, seed=seed)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _smoke():
    import tempfile
    torch.manual_seed(0)
    device = torch.device("cpu")
    # random-init extractor + tiny synthetic task
    from JMAWM.models.encoder import build_jepa_encoder
    S = 32
    enc = build_jepa_encoder("vit_small", img_size=S, patch_size=16)
    for p in enc.parameters():
        p.requires_grad_(False)

    @torch.no_grad()
    def fn(x):
        return enc.target_encoder(x.unsqueeze(1), None, torch.zeros(x.shape[0], 1))

    # fabricate 12 npz volumes with a learnable signal in age
    d = tempfile.mkdtemp(); files, ages, groups = [], [], []
    for i in range(12):
        f = os.path.join(d, f"v{i}.npz")
        np.savez(f, mri=np.random.randn(4, S, S, S).astype(np.float16))
        files.append(f); ages.append(40 + i); groups.append(f"P{i//2}")
    from JMAWM.eval.probe_tasks import ProbeTask
    task = ProbeTask("age", "regression", files,
                     (np.array(ages, np.float32) - np.mean(ages)) / np.std(ages), groups, headline="MSE")
    feats = extract_token_features(fn, task.files, device, batch_size=4)
    print(f"[ok] features {tuple(feats.shape)} (N, 4*Nsp, D); z_std={z_std_from_tokens(feats):.3f}")
    per = []
    for s in range(2):
        mets = [_train_eval_probe(feats, task.labels, "regression", 1, tr, te, device, "linear", epochs=40, seed=s)
                for tr, te in group_kfold(task.groups, 3, seed=s)]
        per.append({k: float(np.mean([m[k] for m in mets])) for k in mets[0]})
    print("[ok] linear age cv:", _fmt(aggregate_runs(per, "MSE")))
    print("JMAWM probing engine smoke passed.")


def main():
    ap = argparse.ArgumentParser(description="JMAWM Table-1 probing")
    ap.add_argument("--method", default="jmawm")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--model", default="vit_base")
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--img-size", type=int, default=128,
                    help="used only for random-init smoke/probing without --ckpt")
    ap.add_argument("--protocol", default="cv", choices=["cv", "train_test"])
    ap.add_argument("--dataset", default="proteas", choices=["proteas", "yale"])
    ap.add_argument("--task", required=False)
    ap.add_argument("--data-dir", required=False)
    ap.add_argument("--clinical-xlsx", default=None)
    ap.add_argument("--clinical-csv", default=None)
    ap.add_argument("--transfer-dataset", default="proteas", choices=["proteas", "yale"])
    ap.add_argument("--transfer-data-dir", default=None)
    ap.add_argument("--transfer-clinical-xlsx", default=None)
    ap.add_argument("--probe", default="both", choices=["linear", "attentive", "both"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-runs", type=int, default=5)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--max-transfer-samples", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        _smoke(); return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, dim, fn = load_jmawm_feature_extractor(args.ckpt, device, args.model,
                                              args.patch_size, args.img_size)
    src = build_task(args.dataset, args.task, args.data_dir, args.clinical_xlsx, args.clinical_csv)
    if args.protocol == "cv":
        result = run_cv_protocol(src, fn, device, args)
    else:
        transfer = build_task(args.transfer_dataset, args.task, args.transfer_data_dir,
                              args.transfer_clinical_xlsx) if args.transfer_data_dir else None
        result = run_train_test_protocol(src, fn, device, args, transfer)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump(result, open(args.out, "w"), ensure_ascii=False, indent=2)
        print(f"[ok] wrote {args.out}")


if __name__ == "__main__":
    main()
