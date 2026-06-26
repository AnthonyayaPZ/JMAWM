"""Table-1 probing tasks & labels for JMAWM (self-contained, no baselines import).

A `ProbeTask` bundles the npz file list, labels, patient groups (grouped CV), task
kind and headline metric. Tasks are orthogonal to treatment evolution by design:
  - PROTEAS : tumor_burden (whole_tumor_voxels)  -> regression (Pearson ρ)
              primary_type (histology)           -> multiclass (Macro-F1)
              age / sex (clinical xlsx)           -> regression (MSE) / binary (ACC)
  - Yale    : age / sex (clinical xlsx)           -> regression (MSE) / binary (ACC)

Metrics are aligned to Brain-JEPA: age is z-scored so MSE is on the standardized
scale (MSE≈1−ρ²); ρ is also reported. Labels are patient-level and broadcast to a
patient's timepoints; grouped CV groups by canonical patient id (no leakage).
"""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from JMAWM.clinical import canonical, parse_clinical_xlsx

METRIC_BY_KIND = {"regression": "MSE", "binary": "ACC", "multiclass": "MacroF1"}


def _zscore(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, np.float32)
    sd = labels.std()
    return (labels - labels.mean()) / (sd if sd > 1e-6 else 1.0)


@dataclass
class ProbeTask:
    name: str
    kind: str                      # regression | binary | multiclass
    files: List[str]
    labels: np.ndarray
    groups: List[str]
    class_names: List[str] = field(default_factory=list)
    headline: str = ""

    def __post_init__(self):
        self.headline = self.headline or METRIC_BY_KIND[self.kind]
        assert len(self.files) == len(self.labels) == len(self.groups), "ragged task"

    @property
    def n_classes(self) -> int:
        return len(self.class_names) if self.kind != "regression" else 1


# --------------------------------------------------------------------------- #
# PROTEAS
# --------------------------------------------------------------------------- #
def _proteas_clinical(data_dir, clinical_xlsx):
    path = clinical_xlsx or os.path.join(data_dir, "PROTEAS-Clinical_and_demographic_data.xlsx")
    if not os.path.exists(path):
        raise FileNotFoundError(f"PROTEAS clinical xlsx not found: {path}")
    return parse_clinical_xlsx(path)


def _episode_record(clin: Dict[str, dict], episode: str):
    if episode in clin:
        return clin[episode]
    subs = [v for k, v in clin.items() if k[:-1] == episode and k[-1:].isalpha()]
    return subs[0] if subs else None


def build_proteas_task(task: str, data_dir: str, clinical_xlsx: Optional[str] = None) -> ProbeTask:
    rows = list(csv.DictReader(open(os.path.join(data_dir, "metadata", "volumes_index.csv"))))
    files = [os.path.join(data_dir, r["volume_path"]) for r in rows]
    eps = [r["episode"] for r in rows]
    groups = [canonical(e) for e in eps]

    if task == "tumor_burden":
        labels = np.array([float(r["whole_tumor_voxels"]) for r in rows], np.float32)
        return ProbeTask("tumor_burden", "regression", files, labels, groups, headline="Pearson")

    clin = _proteas_clinical(data_dir, clinical_xlsx)
    recs = [_episode_record(clin, e) for e in eps]

    if task == "age":
        keep = [i for i, r in enumerate(recs) if r and r["context"]["age"] is not None]
        labels = _zscore(np.array([recs[i]["context"]["age"] for i in keep], np.float32))
        return ProbeTask("age", "regression", [files[i] for i in keep], labels,
                         [groups[i] for i in keep], headline="MSE")
    if task == "sex":
        keep = [i for i, r in enumerate(recs) if r and r["context"].get("sex_raw") in ("male", "female")
                or (r and r["context"]["sex"] in (0, 1))]
        cls = ["female", "male"]
        labels = np.array([recs[i]["context"]["sex"] for i in keep], np.int64)
        return ProbeTask("sex", "binary", [files[i] for i in keep], labels,
                         [groups[i] for i in keep], class_names=cls)
    if task == "primary_type":
        keep = [i for i, r in enumerate(recs) if r and r["context"].get("histology")]
        cls = sorted({recs[i]["context"]["histology"] for i in keep})
        labels = np.array([cls.index(recs[i]["context"]["histology"]) for i in keep], np.int64)
        return ProbeTask("primary_type", "multiclass", [files[i] for i in keep], labels,
                         [groups[i] for i in keep], class_names=cls)
    raise ValueError(f"unknown PROTEAS task: {task}")


# --------------------------------------------------------------------------- #
# Yale (pretraining pool): age/sex from a clinical table.
# Accepts the official xlsx (sheet 'Clinical_data': patient_id/study_datetime/age/sex)
# or a simple CSV (case,age,sex).
# --------------------------------------------------------------------------- #
def _norm_sex(v):
    s = str(v).strip().lower()
    return 1 if s in ("male", "m", "1") else (0 if s in ("female", "f", "0") else None)


def _read_yale_clinical(path: str):
    """Return (age_by_case, sex_by_case). xlsx or csv."""
    age_by_c: Dict[str, list] = {}
    sex_by_c: Dict[str, int] = {}
    if path.lower().endswith((".xlsx", ".xls")):
        import pandas as pd
        xl = pd.ExcelFile(path)
        sheet = next((s for s in xl.sheet_names if s.lower().replace(" ", "_") == "clinical_data"),
                     xl.sheet_names[0])
        df = pd.read_excel(path, sheet_name=sheet)
        cols = {str(c).strip().lower(): c for c in df.columns}

        def find(*keys):
            for k in keys:
                for low, orig in cols.items():
                    if k in low:
                        return orig
            return None
        c_id, c_age, c_sex = find("patient_id", "case"), find("age"), find("sex", "gender")
        for _, r in df.iterrows():
            case = str(r[c_id]).strip()
            if not case or case.lower() == "nan":
                continue
            if c_age is not None and not pd.isna(r[c_age]):
                a = float(r[c_age])
                if 0 < a <= 120:
                    age_by_c.setdefault(case, []).append(a)
            if c_sex is not None:
                s = _norm_sex(r[c_sex])
                if s is not None:
                    sex_by_c[case] = s
    else:
        for r in csv.DictReader(open(path)):
            case = r["case"].strip()
            if r.get("age", "").strip():
                age_by_c.setdefault(case, []).append(float(r["age"]))
            s = _norm_sex(r.get("sex", ""))
            if s is not None:
                sex_by_c[case] = s
    return age_by_c, sex_by_c


def build_yale_task(task: str, pool_dir: str, clinical_xlsx: Optional[str] = None,
                    clinical_csv: Optional[str] = None) -> ProbeTask:
    path = clinical_xlsx or clinical_csv
    if not path:
        raise ValueError("Yale tasks need --clinical-xlsx or --clinical-csv")
    age_by_c, sex_by_c = _read_yale_clinical(path)
    rows = list(csv.DictReader(open(os.path.join(pool_dir, "metadata", "index.csv"))))
    files, labels, groups = [], [], []
    for r in rows:
        case = r["case"].strip()
        vp = r["volume_path"]
        fp = os.path.join(os.path.dirname(pool_dir.rstrip("/")), vp)
        if not os.path.exists(fp):
            fp = os.path.join(pool_dir, "volumes", os.path.basename(vp))
        if task == "age":
            lst = age_by_c.get(case)
            if not lst:
                continue
            labels.append(float(np.mean(lst)))
        elif task == "sex":
            if case not in sex_by_c:
                continue
            labels.append(sex_by_c[case])
        else:
            raise ValueError(f"unknown Yale task: {task}")
        files.append(fp); groups.append(case)
    if not files:
        raise RuntimeError(f"Yale {task}: 0 samples matched clinical labels")
    if task == "age":
        return ProbeTask("age", "regression", files, _zscore(np.array(labels, np.float32)),
                         groups, headline="MSE")
    return ProbeTask("sex", "binary", files, np.array(labels, np.int64), groups,
                     class_names=["female", "male"])


def build_task(dataset: str, task: str, data_dir: str,
               clinical_xlsx: Optional[str] = None, clinical_csv: Optional[str] = None) -> ProbeTask:
    if dataset == "proteas":
        return build_proteas_task(task, data_dir, clinical_xlsx)
    if dataset == "yale":
        return build_yale_task(task, data_dir, clinical_xlsx, clinical_csv)
    raise ValueError(f"unknown dataset: {dataset}")
