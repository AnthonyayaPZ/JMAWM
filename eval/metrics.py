"""Self-contained metric primitives shared by the eval scripts (no heavy deps).

Implemented in numpy so the suite runs without lifelines/sklearn; the survival
script will prefer lifelines for the log-rank p-value when available.
"""

from __future__ import annotations

import numpy as np


def harrell_cindex(risk: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    """Harrell's concordance index. Higher risk should mean shorter survival."""
    risk, time, event = map(lambda a: np.asarray(a, float), (risk, time, event))
    num = den = 0.0
    n = len(time)
    for i in range(n):
        if event[i] != 1:
            continue
        for j in range(n):
            if time[j] > time[i]:                 # i had the event first => comparable
                den += 1
                num += 1.0 if risk[i] > risk[j] else (0.5 if risk[i] == risk[j] else 0.0)
    return float(num / den) if den else 0.5


# --------------------------------------------------------------------------- #
# Decision-consistency primitives (Table A): classification / regression / set
# --------------------------------------------------------------------------- #
def accuracy(pred, true) -> float:
    pred, true = list(pred), list(true)
    return float(np.mean([p == t for p, t in zip(pred, true)])) if pred else 0.0


def macro_f1(pred, true, classes=None) -> float:
    """Macro-averaged F1 over the label set (multiclass, e.g. SRS/FSRT)."""
    pred, true = list(pred), list(true)
    classes = classes or sorted(set(true) | set(pred))
    f1s = []
    for c in classes:
        tp = sum(p == c and t == c for p, t in zip(pred, true))
        fp = sum(p == c and t != c for p, t in zip(pred, true))
        fn = sum(p != c and t == c for p, t in zip(pred, true))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def mae(pred, true) -> float:
    pred, true = np.asarray(pred, float), np.asarray(true, float)
    return float(np.mean(np.abs(pred - true))) if len(pred) else 0.0


def set_prf_jaccard(pred_sets, true_sets) -> dict:
    """Micro Precision/Recall/F1/Jaccard over multi-label sets (systemic-therapy classes)."""
    tp = fp = fn = inter = union = 0
    for p, t in zip(pred_sets, true_sets):
        p, t = set(p), set(t)
        tp += len(p & t); fp += len(p - t); fn += len(t - p)
        inter += len(p & t); union += len(p | t)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    jac = inter / union if union else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "jaccard": jac}


def cohort_displacement(z_t0: np.ndarray, z_t1: np.ndarray) -> np.ndarray:
    """Per-sample net latent displacement vectors z(t1)-z(t0); inputs [N, D]."""
    return np.asarray(z_t1, float) - np.asarray(z_t0, float)


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Standardized mean difference between two 1-D samples."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 1e-8 else 0.0


def displacement_ratio(disp_resp: np.ndarray, disp_prog: np.ndarray) -> float:
    """Ratio of mean displacement magnitude (progressor / responder) — Clin-JEPA 5.3.
    >1 means progressors move more in latent space than responders."""
    mr = np.linalg.norm(disp_resp, axis=1).mean() if len(disp_resp) else 0.0
    mp = np.linalg.norm(disp_prog, axis=1).mean() if len(disp_prog) else 0.0
    return float(mp / mr) if mr > 1e-8 else 0.0
