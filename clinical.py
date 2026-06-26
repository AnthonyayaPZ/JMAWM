"""Self-contained PROTEAS clinical-table parser for JMAWM stage 2.

Reads `PROTEAS-Clinical_and_demographic_data.xlsx` (the file shipped next to the
patient volumes) directly — no dependency on the private data-prep pipeline — so the
action-conditioned survival world model trains on **real** labels:

  - per-timepoint imaging dates  (cols 2..7: baseline / 6wk / 3mo / 6mo / 9mo / 12mo)
                                  -> real Δt between follow-ups, trajectory ordering
  - survival                     (OS days from RT + alive flag + RT start date)
  - factorized RT action         (type ∈ {SRS,FSRT,WBRT}, fractions, dose/fx, Rx dose
                                  -> total dose, BED10, EQD2)
  - clinical context             (age, sex, KPS, WHO PS, num metastases, #systemic)

The 64-column index map (`COL`) mirrors the proven mapping used by the dataset build;
the table has one row per patient/RT course (`header=1`). Merged episodes (P31 ↔
P31a/P31b) combine their RT courses. Requires `pandas` + `openpyxl` (stage 2 only).
"""

from __future__ import annotations

import datetime as _dt
import math
import re
from typing import Dict, List, Optional

import numpy as np

# RT modalities actually delivered in PROTEAS (clinical "Name of intervention").
TREATMENT_VOCAB = ["SRS", "FSRT", "WBRT"]

# Column-index map for the 64-column sheet read with header=1.
COL = {
    "pid": 0, "histology": 1, "baseline_img": 2,
    "age": 8, "gender": 9, "race": 10,
    "alive": 11, "death_date": 12, "last_fu": 13, "os_days": 14,
    "rt_name": 16, "rt_start": 17, "rt_end": 18,
    "rt_fractions": 19, "rt_dose_per_fraction": 20, "rt_rx_dose": 21,
    "who_ps": 25, "karnofsky": 26, "num_mets": 29,
}
# imaging-date columns in timepoint order: index 0 = baseline, 1 = fu1 ... 5 = fu5
TP_DATE_COLS = [2, 3, 4, 5, 6, 7]
SYSTEMIC_NAME_COLS = list(range(31, 64, 3))

N_CONT = 15        # action_encoder continuous-param width
N_CLINICAL = 8     # action_encoder clinical-context width
N_SYSTEMIC = 5     # systemic-therapy action width: [chemo,immuno,targeted,hormonal, line/intensity]
SYSTEMIC_CLASSES = ["chemo", "immuno", "targeted", "hormonal"]


# --------------------------------------------------------------------------- #
# Small parse helpers (vendored, no pandas types leaked outside)
# --------------------------------------------------------------------------- #
def parse_date(value) -> Optional[_dt.date]:
    import pandas as pd
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.date()
    if isinstance(value, _dt.datetime):
        return value.date()
    if isinstance(value, _dt.date):
        return value
    s = str(value).strip()
    if not s or s.lower() in {"nan", "nat"}:
        return None
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y", "%d-%m-%Y"):
        try:
            return _dt.datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    try:
        return pd.to_datetime(s).date()
    except Exception:
        return None


def _num(value) -> Optional[float]:
    """Parse a number from a cell that may be '20', 20.0, or '20 Gy'."""
    import pandas as pd
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (int, float)):
        return float(value)
    m = re.search(r"[-+]?\d*\.?\d+", str(value))
    return float(m.group()) if m else None


# Systemic-therapy drug-name -> category (创新点3 §3.2: chemo/immuno/targeted/hormonal).
# Keyword map (lowercased substrings); extend as needed for the cohort's drug list.
DRUG_CLASS_KEYWORDS = {
    "immuno":   ["pembro", "nivol", "ipilim", "atezo", "durval", "immun", "pd-1", "pd1", "pd-l1"],
    "targeted": ["osimert", "erlotin", "gefitin", "afatin", "alectin", "crizotin", "lorlat",
                 "trastuzu", "herceptin", "pertuzu", "lapatin", "tucatin", "t-dm1", "bevaci",
                 "tki", "mab", "nib"],
    "hormonal": ["tamoxif", "letrozol", "anastrozol", "exemestan", "fulvestr", "hormon", "endocrine"],
    "chemo":    ["cisplat", "carbopl", "pemetrex", "paclitax", "docetax", "gemcit", "vinorel",
                 "etopos", "capecitab", "doxorub", "cyclophosph", "chemo", "platin", "taxel"],
}


def systemic_classes_from_names(names) -> set:
    """Map a list of drug-name strings to the categorical action set {chemo,immuno,targeted,hormonal}."""
    out = set()
    for nm in names:
        s = str(nm).strip().lower()
        if not s or s in ("nan", "nat"):
            continue
        for cls, kws in DRUG_CLASS_KEYWORDS.items():
            if any(k in s for k in kws):
                out.add(cls)
    return out


def normalize_rt_type(name) -> Optional[str]:
    if name is None:
        return None
    s = str(name).strip().upper().replace(" ", "")
    if not s or s == "NAN":
        return None
    if "WBR" in s:
        return "WBRT"
    if "FSRT" in s or "FRACTION" in s:
        return "FSRT"
    if "SRS" in s or "RADIOSURGERY" in s:
        return "SRS"
    return None   # unknown -> caller falls back


def canonical(pid: str) -> str:
    m = re.match(r"^(P\d+)", str(pid))
    return m.group(1) if m else str(pid)


# --------------------------------------------------------------------------- #
# Feature builders (shared by pair & trajectory datasets)
# --------------------------------------------------------------------------- #
def rt_featurize(rt: dict) -> np.ndarray:
    """Continuous RT params -> [N_CONT] (zero-padded): total_dose, n_fractions,
    dose/fx, BED10, EQD2 (α/β=10). Missing fields -> 0."""
    total = rt.get("total_dose_gy")
    nfx = rt.get("n_fractions")
    dpf = rt.get("dose_per_fraction")
    if total is None and nfx and dpf:
        total = nfx * dpf
    if dpf is None and total and nfx:
        dpf = total / nfx
    bed10 = eqd2 = None
    if total and dpf:
        bed10 = total * (1.0 + dpf / 10.0)
        eqd2 = total * (dpf + 10.0) / (2.0 + 10.0)
    vec = np.zeros(N_CONT, dtype=np.float32)
    for i, v in enumerate([total, nfx, dpf, bed10, eqd2]):
        vec[i] = float(v) if v is not None else 0.0
    return vec


def clinical_vector(ctx: dict) -> np.ndarray:
    """Clinical context -> [N_CLINICAL] (normalized): age/100, sex(0/1), KPS/100,
    WHO/5, num_mets/10, #systemic/5, 0, 0."""
    vec = np.zeros(N_CLINICAL, dtype=np.float32)
    vals = [
        (ctx.get("age") or 0) / 100.0,
        float(ctx.get("sex") or 0),
        (ctx.get("karnofsky") or 0) / 100.0,
        (ctx.get("who_ps") or 0) / 5.0,
        (ctx.get("num_mets") or 0) / 10.0,
        (ctx.get("n_systemic") or 0) / 5.0,
    ]
    vec[:len(vals)] = vals
    return vec


def systemic_vector(ctx: dict) -> np.ndarray:
    """Systemic-therapy categorical action -> [N_SYSTEMIC] (创新点1 §6.4): multi-hot over
    {chemo,immuno,targeted,hormonal} + normalized line/intensity (n_systemic/5). This is
    the factorized systemic action subspace fed to the Dynamic Model as a global token."""
    vec = np.zeros(N_SYSTEMIC, dtype=np.float32)
    classes = set(ctx.get("systemic_classes") or [])
    for i, c in enumerate(SYSTEMIC_CLASSES):
        vec[i] = 1.0 if c in classes else 0.0
    vec[4] = min((ctx.get("n_systemic") or 0) / 5.0, 1.0)
    return vec


def treatment_index(rt: dict) -> int:
    t = rt.get("rt_type")
    return TREATMENT_VOCAB.index(t) if t in TREATMENT_VOCAB else 0   # unknown -> SRS slot


# --------------------------------------------------------------------------- #
# The parser
# --------------------------------------------------------------------------- #
def parse_clinical_xlsx(path: str) -> Dict[str, dict]:
    """Return {clinical_pid: record}. record has keys: survival, rt, context, tp_dates.
    tp_dates is [date|None] indexed by timepoint order (0=baseline,1=fu1,...,5=fu5)."""
    import pandas as pd
    df = pd.read_excel(path, header=1)
    cols = list(df.columns)
    out: Dict[str, dict] = {}
    for _, row in df.iterrows():
        pid = row[cols[COL["pid"]]]
        if not isinstance(pid, str) or not re.match(r"^P\d", pid):
            continue
        pid = pid.strip()
        alive = str(row[cols[COL["alive"]]]).strip().upper()
        event = 1 if alive == "NO" else 0
        os_days = _num(row[cols[COL["os_days"]]])
        rt_start = parse_date(row[cols[COL["rt_start"]]])
        systemic_names = [row[cols[c]] for c in SYSTEMIC_NAME_COLS
                          if c < len(cols) and not pd.isna(row[cols[c]])]
        n_systemic = len(systemic_names)
        systemic_classes = systemic_classes_from_names(systemic_names)
        out[pid] = {
            "survival": {
                "os_days": int(os_days) if os_days is not None else None,
                "event": event,
                "rt_start": rt_start.isoformat() if rt_start else None,
            },
            "rt": {
                "rt_type": normalize_rt_type(row[cols[COL["rt_name"]]]),
                "n_fractions": _num(row[cols[COL["rt_fractions"]]]),
                "dose_per_fraction": _num(row[cols[COL["rt_dose_per_fraction"]]]),
                "total_dose_gy": _num(row[cols[COL["rt_rx_dose"]]]),
            },
            "context": {
                "age": _num(row[cols[COL["age"]]]),
                "sex": 1 if str(row[cols[COL["gender"]]]).strip().lower().startswith("m") else 0,
                "karnofsky": _num(row[cols[COL["karnofsky"]]]),
                "who_ps": _num(row[cols[COL["who_ps"]]]),
                "num_mets": _num(row[cols[COL["num_mets"]]]),
                "n_systemic": n_systemic,
                "systemic_classes": sorted(systemic_classes),
                "histology": (str(row[cols[COL["histology"]]]).strip()
                              if not pd.isna(row[cols[COL["histology"]]]) else None),
                "sex_raw": str(row[cols[COL["gender"]]]).strip().lower(),
            },
            "tp_dates": [parse_date(row[cols[c]]) for c in TP_DATE_COLS],
        }
    return out


def parse_clinical_json(path: str) -> Dict[str, dict]:
    """Load a pre-built clinical record dict (e.g. CFB-GBM `clinical_cfb.json`).

    The JSON already follows the `parse_clinical_xlsx` record schema (survival / rt /
    context / tp_dates); here we only revive `tp_dates` from ISO strings to `date` so the
    datasets' Δt / survival-from-post arithmetic works unchanged.
    """
    import json
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    out: Dict[str, dict] = {}
    for ep, rec in raw.items():
        rec = dict(rec)
        rec["tp_dates"] = [parse_date(d) if d else None for d in rec.get("tp_dates", [])]
        out[ep] = rec
    return out


def records_for_episode(episode: str, clinical: Dict[str, dict]) -> List[dict]:
    """Imaging episode -> clinical record(s). Direct (P01) or merged (P31 -> P31a,b)."""
    if episode in clinical:
        return [clinical[episode]]
    subs = [v for k, v in clinical.items() if k[:-1] == episode and k[-1:].isalpha()]
    return subs


def tp_order(tp: str) -> int:
    """'baseline'->0, 'fu1'->1, ... (matches TP_DATE_COLS index)."""
    if "base" in str(tp).lower():
        return 0
    m = re.search(r"(\d+)", str(tp))
    return int(m.group(1)) if m else 0
