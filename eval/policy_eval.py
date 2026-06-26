"""Policy outcome quality — Table C (创新点3 §4.3, world-model-only, the core亮点).

Unlike Table A (decision consistency vs the real plan) and Table B (dose-field quality),
Table C measures whether the multi-agent + world-model policy makes *good* decisions —
something only a world model can score:

  - recommend_vs_actual : for each patient, the recommended plan's predicted survival
                          vs the actually-delivered plan's predicted survival. Reports
                          the fraction where the recommendation is non-inferior (model
                          chose an outcome no worse than real practice).
  - ranking_consistency : given candidate plans + their world-model risks, does the
                          model's ranking agree with the true-outcome ranking? (inverse
                          hit-rate, à la MeWM inverse / CLARITY Table 6).
  - guardrail_violation : fraction of proposed plans the safety (Ω) agent flags unsafe.

Works with `stub_rollout` (smoke) or a real `make_world_model_rollout(...)` per patient.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

from JMAWM.agents.mdagents_tumor import Case
from JMAWM.agents.policy_board import PolicyBoard, StructuredPrescription
from JMAWM.agents.world_model_loop import decision_loop, stub_rollout


def recommend_vs_actual(cases: List[Case], actual_rx: List[StructuredPrescription],
                        rollout_fn: Callable = stub_rollout,
                        board: Optional[PolicyBoard] = None,
                        k_rounds: int = 3) -> Dict:
    """Fraction of patients where the recommended plan's predicted survival is
    non-inferior (risk ≤) the actually-delivered plan's predicted survival."""
    board = board or PolicyBoard()
    non_inferior, better = 0, 0
    for case, rx_actual in zip(cases, actual_rx):
        out = decision_loop(case, board, rollout_fn=rollout_fn, k_rounds=k_rounds)
        rec_risk = out["best"]["wm"]["risk"]
        act_risk = rollout_fn(rx_actual, case)["risk"]
        non_inferior += int(rec_risk <= act_risk + 1e-6)
        better += int(rec_risk < act_risk - 1e-6)
    n = max(len(cases), 1)
    return {"non_inferior_rate": non_inferior / n, "strictly_better_rate": better / n, "n": n}


def ranking_consistency(case: Case, candidates: List[StructuredPrescription],
                        true_outcome: List[float], rollout_fn: Callable = stub_rollout) -> Dict:
    """Inverse hit-rate + rank agreement between world-model risk and true outcome.
    `true_outcome` is the real survival/benefit per candidate (higher = better)."""
    risks = [rollout_fn(rx, case)["risk"] for rx in candidates]      # lower risk = better
    model_best = min(range(len(risks)), key=lambda i: risks[i])
    true_best = max(range(len(true_outcome)), key=lambda i: true_outcome[i])
    # Spearman-free rank agreement: concordant pairs / total pairs
    conc = tot = 0
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            tot += 1
            # model prefers i over j (risk_i<risk_j) and truth agrees (outcome_i>outcome_j)
            conc += int((risks[i] < risks[j]) == (true_outcome[i] > true_outcome[j]))
    return {"inverse_hit": int(model_best == true_best),
            "rank_agreement": conc / max(tot, 1)}


def guardrail_violation_rate(cases: List[Case], board: Optional[PolicyBoard] = None) -> Dict:
    """Fraction of single-pass proposals the safety agent flags as unsafe (Ω violation)."""
    board = board or PolicyBoard()
    unsafe = sum(0 if board.propose(c)["safe"] else 1 for c in cases)
    n = max(len(cases), 1)
    return {"guardrail_violation_rate": unsafe / n, "n": n}


def _smoke():
    cases = [Case(n_lesions=1, kps=90), Case(n_lesions=3, near_eloquent=True, kps=70),
             Case(n_lesions=2, kps=80)]
    actual = [StructuredPrescription("FSRT", 7, 5.0), StructuredPrescription("SRS", 1, 20.0),
              StructuredPrescription("FSRT", 7, 5.0)]
    print("recommend_vs_actual:", recommend_vs_actual(cases, actual))
    cand = [StructuredPrescription("SRS", 1, 20.0), StructuredPrescription("FSRT", 7, 5.0)]
    print("ranking_consistency:", ranking_consistency(cases[0], cand, true_outcome=[0.9, 0.4]))
    print("guardrail_violation:", guardrail_violation_rate(cases))


if __name__ == "__main__":
    _smoke()
    print("policy eval smoke passed.")
