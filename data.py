"""Datasets for JMAWM.

Stage 1 (encoder/decoder, action-free) consumes **clips** of `clip_len` consecutive
timepoints per patient from the pretraining pool (Yale etc.):
    mri [T, M, S, S, S], seq_available [T, M], delta_t [T]  (days from the clip start)
clip_len=1 gives single-timepoint samples (only cross-modal α applies); clip_len≥2
enables cross-temporal β / double-cross γ.

Stage 2 (AC predictor / survival) consumes PROTEAS patient data with **real** labels
read directly from the clinical xlsx shipped next to the volumes (see JMAWM.clinical):
  - `ProteasPairDataset`      : (pre, post) pairs + real Δt / RT action / survival
  - `ProteasTrajectoryDataset`: full per-patient timepoint trajectory (for multi-step
                                rollout supervision against real future states)
The spatial dose field comes from the npz (real, 0–25 Gy). When the clinical xlsx is
absent the survival/action fields are flagged (`has_survival=0`) so the trainer can
**skip** the survival branch rather than train on fabricated labels.

Synthetic batch builders are provided for CPU smoke tests (no data needed).
"""

from __future__ import annotations

import csv
import os
from collections import defaultdict
from datetime import datetime
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from JMAWM.clinical import (
    N_CLINICAL, N_CONT, N_SYSTEMIC, canonical, clinical_vector, parse_clinical_json, parse_clinical_xlsx,
    records_for_episode, rt_featurize, systemic_vector, tp_order, treatment_index,
)

MODALITIES = ["t1", "t1c", "t2", "fla"]
CLINICAL_XLSX_NAME = "PROTEAS-Clinical_and_demographic_data.xlsx"
CLINICAL_JSON_NAME = "clinical_cfb.json"  # external cohorts (e.g. CFB-GBM): pre-built records


def _split_label(info: dict) -> str:
    """Stratification label for patient-level folds.

    PROTEAS is primarily stratified by RT modality. For CFB-GBM, treatment_type alone
    can be identical across regimens, so dose/fractionation is included to separate
    60 Gy/30 fx from 40.05 Gy/15 fx.
    """
    cont = np.asarray(info.get("cont_params", np.zeros(N_CONT)), dtype=np.float32)
    total = round(float(cont[0]), 2) if cont.size else 0.0
    nfx = round(float(cont[1]), 2) if cont.size > 1 else 0.0
    return f"{int(info.get('treatment_type', 0))}:{total}:{nfx}"


def _patient_level_split(items: List,
                         episode_fn: Callable,
                         info_fn: Callable,
                         split: str = "all",
                         fold: Optional[int] = None,
                         n_folds: int = 5,
                         fold_seed: int = 0) -> List:
    """Filter episode-level items by canonical-patient folds.

    The paper reports patient-level 5-fold CV repeated over seeds. This helper keeps
    every episode, transition, dose sample, and follow-up from a patient in one fold.
    Stratification is done at the patient level by RT modality/regimen.
    """
    if split == "all" or fold is None:
        return list(items)
    if split not in {"train", "test", "val"}:
        raise ValueError("split must be one of: all, train, test, val")
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")

    patient_labels: Dict[str, str] = {}
    for item in items:
        pid = canonical(episode_fn(item))
        patient_labels.setdefault(pid, _split_label(info_fn(item)))

    buckets: Dict[str, List[str]] = defaultdict(list)
    for pid, label in patient_labels.items():
        buckets[label].append(pid)

    rng = np.random.default_rng(fold_seed)
    folds = [set() for _ in range(n_folds)]
    for label in sorted(buckets):
        patients = sorted(buckets[label])
        rng.shuffle(patients)
        for i, pid in enumerate(patients):
            folds[i % n_folds].add(pid)

    fold = int(fold) % n_folds
    if split == "test":
        keep = folds[fold]
    elif split == "val":
        keep = folds[(fold + 1) % n_folds]
    else:
        keep = set(patient_labels) - folds[fold]
    return [item for item in items if canonical(episode_fn(item)) in keep]


def _days(d0: str, d1: str) -> float:
    try:
        return (datetime.fromisoformat(d1[:10]) - datetime.fromisoformat(d0[:10])).days
    except Exception:
        return 0.0


# --------------------------------------------------------------------------- #
# Stage 1: pretraining-pool clips
# --------------------------------------------------------------------------- #
class PretrainClipDataset(Dataset):
    def __init__(self, pool_dir: str, clip_len: int = 2, load_dtype: str = "float16"):
        self.pool_dir = pool_dir.rstrip("/")
        self.root = os.path.dirname(self.pool_dir)
        self.clip_len = clip_len
        self.np_dtype = {"float16": np.float16, "float32": np.float32}[load_dtype]
        index = os.path.join(self.pool_dir, "metadata", "index.csv")
        by_patient: Dict[str, list] = defaultdict(list)
        for r in csv.DictReader(open(index)):
            by_patient[r["case"]].append(r)
        self.clips: List[list] = []
        for case, rows in by_patient.items():
            rows = sorted(rows, key=lambda r: int(r["patient_time_order"]))
            if len(rows) >= clip_len:
                self.clips.append(rows)
        if not self.clips:
            raise RuntimeError(f"no patient has >= {clip_len} timepoints in {index}")

    def __len__(self):
        return len(self.clips)

    def _resolve(self, vp: str) -> str:
        p = os.path.join(self.root, vp)
        return p if os.path.exists(p) else os.path.join(self.pool_dir, "volumes", os.path.basename(vp))

    def __getitem__(self, i):
        rows = self.clips[i]
        start = np.random.randint(0, len(rows) - self.clip_len + 1)
        window = rows[start:start + self.clip_len]
        mri, avail, dates = [], [], []
        for r in window:
            with np.load(self._resolve(r["volume_path"]), allow_pickle=True) as a:
                mri.append(np.asarray(a["mri"], dtype=self.np_dtype))
                avail.append(np.asarray(a["seq_available"], dtype=np.float32))
            dates.append(r["datetime"])
        delta = np.array([_days(dates[0], d) for d in dates], dtype=np.float32)
        return {"mri": torch.from_numpy(np.stack(mri)),
                "seq_available": torch.from_numpy(np.stack(avail)),
                "delta_t": torch.from_numpy(delta)}


def build_clip_loader(pool_dir, clip_len=2, batch_size=4, num_workers=4, shuffle=True,
                      load_dtype="float16"):
    ds = PretrainClipDataset(pool_dir, clip_len, load_dtype)
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                                       num_workers=num_workers, pin_memory=False, drop_last=True)


# --------------------------------------------------------------------------- #
# Stage 2: PROTEAS clinical join (shared by pair & trajectory datasets)
# --------------------------------------------------------------------------- #
def _resolve_clinical(patient_dir: str, clinical_xlsx: Optional[str],
                      require_clinical: bool):
    """Locate + parse the clinical xlsx. Returns (clinical_dict|None, has_clinical)."""
    path = clinical_xlsx or os.path.join(patient_dir, CLINICAL_XLSX_NAME)
    if os.path.exists(path):
        return parse_clinical_xlsx(path), True
    # External cohorts (CFB-GBM) ship pre-built records as metadata/clinical_cfb.json.
    json_path = os.path.join(patient_dir, "metadata", CLINICAL_JSON_NAME)
    if clinical_xlsx is None and os.path.exists(json_path):
        return parse_clinical_json(json_path), True
    msg = (f"[WARN] clinical xlsx not found at {path} → survival branch will be SKIPPED "
           f"(surv_weight=0) and Δt falls back to ordinal. This is NOT a valid stage-2 "
           f"survival/world-model run; place {CLINICAL_XLSX_NAME} next to the volumes.")
    if require_clinical:
        raise FileNotFoundError(msg.replace("[WARN]", "[ERROR]") + " (--require-clinical set)")
    print(msg, flush=True)
    return None, False


def _episode_clinical(episode: str, clinical: Optional[Dict[str, dict]]):
    """Merge clinical record(s) for an episode into flat action/clinical/survival.
    Returns dict with treatment_type, cont_params, clinical, survival(os,event,rt_start),
    tp_dates, has_survival."""
    recs = records_for_episode(episode, clinical) if clinical else []
    if not recs:
        return {"treatment_type": 0,
                "cont_params": np.zeros(N_CONT, np.float32),
                "clinical": np.zeros(N_CLINICAL, np.float32),
                "systemic": np.zeros(N_SYSTEMIC, np.float32),
                "os_days": None, "event": 0, "rt_start": None,
                "tp_dates": [None] * 6, "has_survival": False}
    rec = recs[0]  # survival/context patient-level; take first sub-record
    rt = rec["rt"]
    surv = rec["survival"]
    return {"treatment_type": treatment_index(rt),
            "cont_params": rt_featurize(rt),
            "clinical": clinical_vector(rec["context"]),
            "systemic": systemic_vector(rec["context"]),
            "os_days": surv["os_days"], "event": surv["event"], "rt_start": surv["rt_start"],
            "tp_dates": rec["tp_dates"], "has_survival": surv["os_days"] is not None}


def _survival_from_post(info: dict, tp_date) -> Optional[float]:
    """survival_from_post = os_days − (tp_date − rt_start).days (CLARITY convention)."""
    if info["os_days"] is None:
        return None
    if tp_date is None or info["rt_start"] is None:
        return float(info["os_days"])
    try:
        rt0 = datetime.fromisoformat(info["rt_start"]).date()
        gap = (tp_date - rt0).days
        return float(info["os_days"] - gap)
    except Exception:
        return float(info["os_days"])


def _tp_date(info: dict, tp: str):
    idx = tp_order(tp)
    dates = info["tp_dates"]
    return dates[idx] if idx < len(dates) else None


# --------------------------------------------------------------------------- #
# Stage 2: PROTEAS (pre, post) pairs
# --------------------------------------------------------------------------- #
class ProteasPairDataset(Dataset):
    def __init__(self, patient_dir: str, pairs: str = "allpairs", load_dtype: str = "float16",
                 clinical_xlsx: Optional[str] = None, require_clinical: bool = False,
                 split: str = "all", fold: Optional[int] = None,
                 n_folds: int = 5, fold_seed: int = 0):
        self.dir = patient_dir.rstrip("/")
        self.np_dtype = {"float16": np.float16, "float32": np.float32}[load_dtype]
        self.clinical, self.has_clinical = _resolve_clinical(self.dir, clinical_xlsx, require_clinical)

        rows = list(csv.DictReader(open(os.path.join(self.dir, "metadata", "volumes_index.csv"))))
        by_ep: Dict[str, list] = defaultdict(list)
        for r in rows:
            by_ep[r["episode"]].append(r)
        self.pairs = []
        for ep, rs in by_ep.items():
            rs = sorted(rs, key=lambda r: tp_order(r["tp"]))
            info = _episode_clinical(ep, self.clinical)
            idxs = range(len(rs))
            combos = [(i, j) for i in idxs for j in idxs if i < j] if pairs == "allpairs" \
                else [(i, i + 1) for i in range(len(rs) - 1)]
            for i, j in combos:
                self.pairs.append((rs[i], rs[j], info))
        self.pairs = _patient_level_split(
            self.pairs,
            episode_fn=lambda item: item[0]["episode"],
            info_fn=lambda item: item[2],
            split=split, fold=fold, n_folds=n_folds, fold_seed=fold_seed,
        )

    def __len__(self):
        return len(self.pairs)

    def _load(self, r):
        with np.load(os.path.join(self.dir, r["volume_path"]), allow_pickle=True) as a:
            mri = np.asarray(a["mri"], dtype=self.np_dtype)
            # PROTEAS patient volumes carry all 4 sequences (verified 186/186). External
            # cohorts (CFB-GBM) store a real per-sequence `seq_available` mask so the
            # encoder swaps missing channels for its learnable seq_mask_token.
            seq = np.asarray(a["seq_available"], np.float32) if "seq_available" in a.files \
                else np.ones(mri.shape[0], np.float32)
            dose = np.asarray(a["dose_map"], dtype=self.np_dtype) if "dose_map" in a.files \
                else np.zeros((1,) + mri.shape[1:], self.np_dtype)
        return mri, seq, dose

    def __getitem__(self, k):
        rpre, rpost, info = self.pairs[k]
        mpre, spre, _ = self._load(rpre)
        mpost, spost, dpost = self._load(rpost)
        # real Δt (days) from imaging dates; ordinal fallback if a date is missing
        dpre_date, dpost_date = _tp_date(info, rpre["tp"]), _tp_date(info, rpost["tp"])
        if dpre_date is not None and dpost_date is not None:
            delta_t = float((dpost_date - dpre_date).days)
        else:
            delta_t = float((tp_order(rpost["tp"]) - tp_order(rpre["tp"])) * 42)  # ~6wk steps
        sfp = _survival_from_post(info, dpost_date)
        has_surv = info["has_survival"] and sfp is not None
        return {"x_pre": torch.from_numpy(mpre), "x_post": torch.from_numpy(mpost),
                "seq_pre": torch.from_numpy(spre), "seq_post": torch.from_numpy(spost),
                "dose_map": torch.from_numpy(np.asarray(dpost, np.float32)),
                "dose_available": torch.tensor(float(rpost.get("dose_available", 0)) or 0.0),
                "treatment_type": torch.tensor(info["treatment_type"], dtype=torch.long),
                "cont_params": torch.from_numpy(info["cont_params"]),
                "clinical": torch.from_numpy(info["clinical"]),
                "delta_t": torch.tensor(delta_t, dtype=torch.float32),
                "time": torch.tensor(float(sfp) if sfp is not None else 0.0),
                "event": torch.tensor(float(info["event"])),
                "has_survival": torch.tensor(1.0 if has_surv else 0.0)}


# --------------------------------------------------------------------------- #
# Stage 2: PROTEAS per-patient trajectory (for real multi-step rollout supervision)
# --------------------------------------------------------------------------- #
class ProteasTrajectoryDataset(Dataset):
    """One episode's ordered timepoints (baseline..fu5) with real consecutive Δt and the
    episode-level RT action + survival. Enables supervising each rollout step against the
    real future state. Episodes with a single timepoint degrade to a single-step pair."""

    def __init__(self, patient_dir: str, load_dtype: str = "float16",
                 clinical_xlsx: Optional[str] = None, require_clinical: bool = False,
                 min_len: int = 2, split: str = "all", fold: Optional[int] = None,
                 n_folds: int = 5, fold_seed: int = 0):
        self.dir = patient_dir.rstrip("/")
        self.np_dtype = {"float16": np.float16, "float32": np.float32}[load_dtype]
        self.clinical, self.has_clinical = _resolve_clinical(self.dir, clinical_xlsx, require_clinical)
        rows = list(csv.DictReader(open(os.path.join(self.dir, "metadata", "volumes_index.csv"))))
        by_ep: Dict[str, list] = defaultdict(list)
        for r in rows:
            by_ep[r["episode"]].append(r)
        self.episodes = []
        for ep, rs in by_ep.items():
            rs = sorted(rs, key=lambda r: tp_order(r["tp"]))
            if len(rs) >= min_len:
                self.episodes.append((ep, rs, _episode_clinical(ep, self.clinical)))
        self.episodes = _patient_level_split(
            self.episodes,
            episode_fn=lambda item: item[0],
            info_fn=lambda item: item[2],
            split=split, fold=fold, n_folds=n_folds, fold_seed=fold_seed,
        )
        if not self.episodes:
            raise RuntimeError(f"no episode with >= {min_len} timepoints in {self.dir} for split={split}, fold={fold}")

    def __len__(self):
        return len(self.episodes)

    def _load(self, r):
        with np.load(os.path.join(self.dir, r["volume_path"]), allow_pickle=True) as a:
            mri = np.asarray(a["mri"], dtype=self.np_dtype)
            seq = np.asarray(a["seq_available"], np.float32) if "seq_available" in a.files \
                else np.ones(mri.shape[0], np.float32)
            dose = np.asarray(a["dose_map"], dtype=self.np_dtype) if "dose_map" in a.files \
                else np.zeros((1,) + mri.shape[1:], self.np_dtype)
            # tumour volume (voxel count of enhancing/whole tumour) for volume/RANO labels
            if "masks" in a.files:
                m = np.asarray(a["masks"], dtype=np.float32)
                vol = float(np.clip(m[0] + m[1], 0, 1).sum())     # GTV core
            elif "tumor_mask" in a.files:
                vol = float((np.asarray(a["tumor_mask"]) > 0).sum())
            else:
                vol = 0.0
        return mri, seq, dose, vol

    def __getitem__(self, k):
        ep, rs, info = self.episodes[k]
        xs, seqs, doses, dates, vols = [], [], [], [], []
        for r in rs:
            mri, seq, dose, vol = self._load(r)
            xs.append(mri); seqs.append(seq); doses.append(dose)
            vols.append(vol); dates.append(_tp_date(info, r["tp"]))
        T = len(rs)
        # consecutive Δt (days), ordinal fallback
        deltas = [0.0]
        for t in range(1, T):
            if dates[t] is not None and dates[t - 1] is not None:
                deltas.append(float((dates[t] - dates[t - 1]).days))
            else:
                deltas.append(float((tp_order(rs[t]["tp"]) - tp_order(rs[t - 1]["tp"])) * 42))
        sfp = _survival_from_post(info, dates[-1])
        has_surv = info["has_survival"] and sfp is not None
        return {"x_seq": torch.from_numpy(np.stack(xs)),                 # [T,M,S,S,S]
                "seq_avail": torch.from_numpy(np.stack(seqs)),           # [T,M]
                "dose_map": torch.from_numpy(np.asarray(doses[-1], np.float32)),  # [1,S,S,S] (post RT field)
                "tumor_vol": torch.tensor(vols, dtype=torch.float32),    # [T] voxel-count volume
                "deltas": torch.tensor(deltas, dtype=torch.float32),     # [T]
                "treatment_type": torch.tensor(info["treatment_type"], dtype=torch.long),
                "cont_params": torch.from_numpy(info["cont_params"]),
                "clinical": torch.from_numpy(info["clinical"]),
                "systemic": torch.from_numpy(info["systemic"]),
                "time": torch.tensor(float(sfp) if sfp is not None else 0.0),
                "event": torch.tensor(float(info["event"])),
                "has_survival": torch.tensor(1.0 if has_surv else 0.0)}


# --------------------------------------------------------------------------- #
# Dose Predictor: lesion mask + prescription -> real RTP dose field (创新点 2 upstream)
# --------------------------------------------------------------------------- #
class ProteasDoseDataset(Dataset):
    """Supervise the Dose Predictor against the **real** PROTEAS RTP dose field.

    Each sample is a treatment-planning state: lesion masks (GTV core + whole tumour)
    and brain mask as the spatial input, the structured prescription (total_dose,
    n_fractions, dose/fx, BED10, EQD2, RT type) as the global condition, and the real
    `dose_map` [1,S,S,S] (Gy) as the regression target. By default only the baseline
    (pre-RT) timepoint is used, where the lesion mask aligns with the delivered plan.
    """

    def __init__(self, patient_dir: str, load_dtype: str = "float16",
                 clinical_xlsx: Optional[str] = None, require_clinical: bool = False,
                 tp_filter: str = "baseline", dose_eps: float = 1.0,
                 split: str = "all", fold: Optional[int] = None,
                 n_folds: int = 5, fold_seed: int = 0):
        self.dir = patient_dir.rstrip("/")
        self.np_dtype = {"float16": np.float16, "float32": np.float32}[load_dtype]
        self.clinical, self.has_clinical = _resolve_clinical(self.dir, clinical_xlsx, require_clinical)
        rows = list(csv.DictReader(open(os.path.join(self.dir, "metadata", "volumes_index.csv"))))
        by_ep: Dict[str, list] = defaultdict(list)
        for r in rows:
            by_ep[r["episode"]].append(r)
        self.samples = []
        for ep, rs in by_ep.items():
            rs = sorted(rs, key=lambda r: tp_order(r["tp"]))
            info = _episode_clinical(ep, self.clinical)
            cand = [r for r in rs if "base" in r["tp"].lower()] if tp_filter == "baseline" else rs
            cand = cand or rs[:1]
            for r in cand:
                self.samples.append((r, info))
        self.samples = _patient_level_split(
            self.samples,
            episode_fn=lambda item: item[0]["episode"],
            info_fn=lambda item: item[1],
            split=split, fold=fold, n_folds=n_folds, fold_seed=fold_seed,
        )
        if not self.samples:
            raise RuntimeError(f"no dose-planning volume found in {self.dir} for split={split}, fold={fold}")
        self.dose_eps = dose_eps

    def __len__(self):
        return len(self.samples)

    def _lesion_inputs(self, a):
        """3-channel spatial input: [GTV core, whole tumour, brain] on the patch grid."""
        S = a["dose_map"].shape[1:]
        if "masks" in a.files:
            m = np.asarray(a["masks"], dtype=np.float32)          # [4,S,S,S] nec/enh/edema/whole
            core = np.clip(m[0] + m[1], 0, 1)                     # necrosis|enhancing = GTV core
            whole = m[3] if m.shape[0] > 3 else np.clip(m.sum(0), 0, 1)
        else:
            tm = np.asarray(a["tumor_mask"], dtype=np.float32)
            core = (tm >= 2).astype(np.float32); whole = (tm > 0).astype(np.float32)
        brain = np.asarray(a["brain_mask"], dtype=np.float32) if "brain_mask" in a.files \
            else np.ones(S, np.float32)
        return np.stack([core, whole, brain])                    # [3,S,S,S]

    def __getitem__(self, k):
        r, info = self.samples[k]
        with np.load(os.path.join(self.dir, r["volume_path"]), allow_pickle=True) as a:
            lesion = self._lesion_inputs(a)
            dose = np.asarray(a["dose_map"], dtype=np.float32)    # [1,S,S,S] Gy
        has_dose = float(dose.max() > self.dose_eps)
        return {"lesion": torch.from_numpy(lesion),               # [3,S,S,S]
                "dose_map": torch.from_numpy(dose),               # [1,S,S,S]
                "treatment_type": torch.tensor(info["treatment_type"], dtype=torch.long),
                "cont_params": torch.from_numpy(info["cont_params"]),
                "dose_available": torch.tensor(has_dose)}


# --------------------------------------------------------------------------- #
# Synthetic batches for CPU smoke (no data required)
# --------------------------------------------------------------------------- #
def synthetic_dose_batch(B=2, S=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    lesion = (torch.rand(B, 3, S, S, S, generator=g) > 0.7).float()
    dose = lesion[:, :1] * torch.rand(B, 1, S, S, S, generator=g) * 20.0
    cont = torch.zeros(B, N_CONT); cont[:, 0] = 20.0; cont[:, 1] = 1.0; cont[:, 2] = 20.0
    return {"lesion": lesion, "dose_map": dose,
            "treatment_type": torch.randint(0, 3, (B,), generator=g),
            "cont_params": cont, "dose_available": torch.ones(B)}



def synthetic_clip_batch(B=2, T=2, M=4, S=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    avail = (torch.rand(B, T, M, generator=g) > 0.2).float()
    avail[:, :, 0] = 1.0
    return {"mri": torch.randn(B, T, M, S, S, S, generator=g),
            "seq_available": avail,
            "delta_t": torch.arange(T).float().unsqueeze(0).repeat(B, 1) * 30.0}


def synthetic_pair_batch(B=2, M=4, S=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x_pre": torch.randn(B, M, S, S, S, generator=g),
            "x_post": torch.randn(B, M, S, S, S, generator=g),
            "seq_pre": torch.ones(B, M), "seq_post": torch.ones(B, M),
            "dose_map": torch.rand(B, 1, S, S, S, generator=g),
            "dose_available": torch.ones(B),
            "treatment_type": torch.randint(0, 3, (B,), generator=g),
            "cont_params": torch.randn(B, N_CONT, generator=g),
            "clinical": torch.randn(B, N_CLINICAL, generator=g),
            "delta_t": torch.full((B,), 60.0),
            "time": torch.tensor([200.0, 400.0])[:B], "event": torch.tensor([1.0, 0.0])[:B],
            "has_survival": torch.ones(B)}


def synthetic_trajectory_batch(B=2, T=3, M=4, S=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {"x_seq": torch.randn(B, T, M, S, S, S, generator=g),
            "seq_avail": torch.ones(B, T, M),
            "dose_map": torch.rand(B, 1, S, S, S, generator=g),
            "tumor_vol": (torch.rand(B, T, generator=g) * 500 + 100),
            "deltas": torch.tensor([0.0, 42.0, 90.0])[:T].unsqueeze(0).repeat(B, 1),
            "treatment_type": torch.randint(0, 3, (B,), generator=g),
            "cont_params": torch.randn(B, N_CONT, generator=g),
            "clinical": torch.randn(B, N_CLINICAL, generator=g),
            "systemic": (torch.rand(B, N_SYSTEMIC, generator=g) > 0.5).float(),
            "time": torch.tensor([200.0, 400.0])[:B], "event": torch.tensor([1.0, 0.0])[:B],
            "has_survival": torch.ones(B)}
