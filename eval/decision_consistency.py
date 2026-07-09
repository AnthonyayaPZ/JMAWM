"""Table A — treatment-decision consistency (创新点3 §4.1, 对标 MeWM).

Compares the Policy Model's **recommended** plan against the **actually-delivered**
plan from the PROTEAS clinical table, along three factorized action axes:

  - RT modality  : SRS / FSRT          -> Accuracy + macro-F1
  - dose / frac. : total dose, tier     -> MAE + tier-accuracy + BED10 error
  - systemic     : {chemo,immuno,targeted,hormonal} -> set Precision/Recall/F1/Jaccard

This is a *consistency* metric (does the policy reproduce clinical practice), not an
*optimality* metric — the honest reading (创新点3 §4.5): low consistency ≠ bad decision
(the model may have chosen another reasonable plan; pair with Table C outcome quality).

Ground-truth actions come from `JMAWM.clinical.parse_clinical_xlsx`; predicted actions
from running `decision_loop` per patient. Offline (EchoBackend) the systemic axis is
empty (no systemic agent output) — use a real LLM backend to populate it.

    python -m JMAWM.eval.decision_consistency \
        --clinical-xlsx ../数据集/processed_proteas_patient_128_f16/PROTEAS-Clinical_and_demographic_data.xlsx
    python -m JMAWM.eval.decision_consistency --smoke      # synthetic cohort, no data
"""

from __future__ import annotations

import argparse
import json
from typing import Callable, Dict, List, Optional

from JMAWM.agents.mdagents_tumor import Case
from JMAWM.agents.policy_board import PolicyBoard, StructuredPrescription
from JMAWM.agents.world_model_loop import decision_loop, stub_rollout
from JMAWM.clinical import TREATMENT_VOCAB
from JMAWM.eval.metrics import accuracy, macro_f1, mae, set_prf_jaccard


def _bed10(total_dose: float, n_fx: float) -> float:
    if total_dose and n_fx:
        dpf = total_dose / max(n_fx, 1)
        return total_dose * (1.0 + dpf / 10.0)
    return 0.0


def _dose_tier(total_dose: float) -> int:
    """Discretize total dose into 5 Gy tiers (doses are highly discrete in PROTEAS)."""
    return int(round(total_dose / 5.0))


def consistency_table(records: List[Dict], board: Optional[PolicyBoard] = None,
                      rollout_fn: Callable = stub_rollout, k_rounds: int = 3) -> Dict:
    """records: list of {case, true_modality, true_total_dose, true_n_fx, true_systemic}."""
    board = board or PolicyBoard()
    pm, tm = [], []                 # modality pred/true (only where true modality known)
    pdoses, tdoses = [], []         # total dose
    pbed, tbed = [], []
    ptier, ttier = [], []
    psys, tsys = [], []             # systemic class sets
    for rec in records:
        out = decision_loop(rec["case"], board, rollout_fn=rollout_fn, k_rounds=k_rounds)
        rx: StructuredPrescription = out["best"]["prescription"]
        if rec.get("true_modality"):
            pm.append(rx.rt_modality); tm.append(rec["true_modality"])
        if rec.get("true_total_dose"):
            pdoses.append(rx.total_dose); tdoses.append(rec["true_total_dose"])
            ptier.append(_dose_tier(rx.total_dose)); ttier.append(_dose_tier(rec["true_total_dose"]))
            pbed.append(_bed10(rx.total_dose, rx.n_fractions))
            tbed.append(_bed10(rec["true_total_dose"], rec.get("true_n_fx", 1)))
        psys.append(set(filter(None, [rx.systemic_class])))
        tsys.append(set(rec.get("true_systemic", [])))
    sysm = set_prf_jaccard(psys, tsys)
    return {
        "rt_modality": {"accuracy": accuracy(pm, tm), "macro_f1": macro_f1(pm, tm, TREATMENT_VOCAB[:2]),
                        "n": len(tm)},
        "dose": {"mae": mae(pdoses, tdoses), "tier_accuracy": accuracy(ptier, ttier),
                 "bed10_err": mae(pbed, tbed), "n": len(tdoses)},
        "systemic": {"precision": sysm["precision"], "recall": sysm["recall"],
                     "f1": sysm["f1"], "jaccard": sysm["jaccard"], "n": len(tsys)},
    }


def records_from_clinical(clinical_xlsx: str) -> List[Dict]:
    """Build (case, ground-truth action) records from the PROTEAS clinical xlsx."""
    from JMAWM.clinical import parse_clinical_xlsx
    clin = parse_clinical_xlsx(clinical_xlsx)
    recs = []
    for pid, r in clin.items():
        rt, ctx = r["rt"], r["context"]
        total = rt.get("total_dose_gy") or ((rt.get("n_fractions") or 0) * (rt.get("dose_per_fraction") or 0))
        case = Case(n_lesions=int(ctx.get("num_mets") or 1),
                    kps=int(ctx.get("karnofsky") or 80),
                    extra={"delta_t": 90.0})
        recs.append({"case": case,
                     "true_modality": rt.get("rt_type"),
                     "true_total_dose": float(total) if total else None,
                     "true_n_fx": float(rt.get("n_fractions") or 1),
                     "true_systemic": ctx.get("systemic_classes", [])})
    return recs


def _smoke_records() -> List[Dict]:
    return [
        {"case": Case(n_lesions=1, kps=90), "true_modality": "SRS",
         "true_total_dose": 20.0, "true_n_fx": 1, "true_systemic": ["targeted"]},
        {"case": Case(n_lesions=3, kps=70), "true_modality": "FSRT",
         "true_total_dose": 35.0, "true_n_fx": 7, "true_systemic": ["chemo", "immuno"]},
        {"case": Case(n_lesions=2, kps=80), "true_modality": "FSRT",
         "true_total_dose": 35.0, "true_n_fx": 7, "true_systemic": []},
    ]


def main():
    ap = argparse.ArgumentParser(description="JMAWM Table A — decision consistency")
    ap.add_argument("--clinical-xlsx", default=None)
    ap.add_argument("--agents", default="full_board", choices=["single", "fixed_board", "full_board"])
    ap.add_argument("--k-rounds", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    recs = _smoke_records() if (args.smoke or not args.clinical_xlsx) \
        else records_from_clinical(args.clinical_xlsx)
    table = consistency_table(recs, board=PolicyBoard(agents=args.agents), k_rounds=args.k_rounds)
    print("[Table A · decision consistency]", json.dumps(table, ensure_ascii=False, indent=2))
    if args.out:
        json.dump(table, open(args.out, "w"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
