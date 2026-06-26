"""World-model closed loop (创新点 3 核心闭环, `Context/创新点3` §2.2).

The mechanism that distinguishes JMAWM from MeWM / CLARITY single-agent loops:

    multidisciplinary propose (static board)
      -> structured prescription -> Dose Predictor -> dose map
      -> SADA injects dose map into the Dynamic Model -> multi-step latent rollout
      -> volume / RANO-BM / survival trajectory
      -> closed-loop agent condenses to structured feedback
      -> safety gate (Ω) -> attending refines  (K rounds, early stop)

The **judge is the Dynamic Model**, not agent debate (grounded vs ungrounded decision).
`--feedback_loop off` runs a single propose pass (ablation); `on` iterates K rounds and
keeps the safe plan with the best predicted outcome (lowest survival risk).

The world-model evaluation is a `rollout_fn(prescription, case) -> dict` so the loop is
testable with `stub_rollout` and swappable for `make_world_model_rollout(...)`, which
wires the real frozen encoder + Dose Predictor + ActionEncoder + AC predictor (SADA) +
survival head.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional

from JMAWM.agents.mdagents_tumor import Case
from JMAWM.agents.policy_board import PolicyBoard, StructuredPrescription, structured_feedback


def stub_rollout(prescription: StructuredPrescription, case: Case) -> Dict:
    """Deterministic stand-in Dynamic-Model evaluation (no models needed): SRS on few
    small lesions scores best. Returns a trajectory-level feedback dict."""
    risk = 1.0
    if prescription.rt_modality == "SRS":
        risk -= 0.3
    risk += 0.1 * max(0, case.n_lesions - 1)
    risk = max(0.0, min(1.5, risk))
    return {"trajectory": [{"horizon": "3mo", "volume_change": -0.2 if risk < 0.6 else 0.1,
                            "rano": "PR" if risk < 0.6 else "SD", "survival_risk": risk}],
            "risk": float(risk), "survival_1y": float(max(0.0, 1.0 - risk)),
            "advantages": ["focal high-dose"] if prescription.rt_modality == "SRS" else [],
            "concerns": ["multi-lesion burden"] if case.n_lesions > 1 else [],
            "safety_flags": []}


def make_world_model_rollout(encoder, dose_predictor, action_encoder, ac_predictor,
                             survival_head, z_pre, lesion_inputs, volume_rano_head=None,
                             device="cpu", n_steps: int = 2
                             ) -> Callable[[StructuredPrescription, Case], Dict]:
    """Build a real rollout_fn closing over loaded models and the patient's pre-treatment
    latent `z_pre` [1,N,D] and lesion inputs [1,3,S,S,S] (for the Dose Predictor).

    prescription -> Dose Predictor -> dose map -> ActionEncoder(BED+SADA tokens, systemic)
                 -> AC predictor rollout (SADA; RT once at step 0, natural evolution after,
                    per-step Δt to match training) -> volume/RANO + survival heads
                 -> trajectory-level clinical feedback dict (创新点1 §11.2).
    """
    import torch
    from JMAWM.clinical import N_CLINICAL, N_CONT, N_SYSTEMIC, SYSTEMIC_CLASSES
    from JMAWM.models.predictor_aux import derive_rano

    def rollout_fn(rx: StructuredPrescription, case: Case) -> Dict:
        with torch.no_grad():
            ttype = torch.tensor([0 if rx.rt_modality == "SRS" else 1], device=device)
            cont = torch.zeros(1, N_CONT, device=device)
            cont[0, 0] = rx.total_dose; cont[0, 1] = rx.n_fractions; cont[0, 2] = rx.dose_per_fraction
            clinical = torch.zeros(1, N_CLINICAL, device=device)
            clinical[0, 2] = case.kps / 100.0; clinical[0, 4] = case.n_lesions / 10.0
            systemic = torch.zeros(1, N_SYSTEMIC, device=device)               # systemic action (#5)
            for cls in rx.systemic_classes:                                    # multi-label regimen
                if cls in SYSTEMIC_CLASSES:
                    systemic[0, SYSTEMIC_CLASSES.index(cls)] = 1.0
            systemic[0, 4] = min(rx.line_of_therapy / 5.0, 1.0)
            dose_map = dose_predictor(lesion_inputs.to(device), ttype, cont)   # [1,1,S,S,S]
            g, dose_tok = action_encoder(ttype, cont, clinical, dose_map,
                                         torch.ones(1, device=device), systemic)
            g_evolve = action_encoder.evolution_action(g)
            z0 = z_pre.to(device)
            z, traj = z0, []
            for k in range(n_steps):
                # RT delivered once at step 0; later steps are natural evolution (#3).
                gk, dk = (g, dose_tok) if k == 0 else (g_evolve, None)
                dt = torch.tensor([rx.delta_t], device=device)                 # per-step Δt (#7)
                z = ac_predictor.step(z, gk, dk, dt)
                traj.append(z)
            if survival_head is not None:
                risk, s1y = survival_head(z0, traj[-1])
            else:
                risk, s1y = torch.zeros(1), torch.ones(1)
        # trajectory-level clinical feedback: per-step volume change + RANO-BM (#6)
        steps = []
        for k in range(len(traj)):
            step = {"horizon": f"{int(rx.delta_t * (k + 1))}d",
                    "latent_shift": float((traj[k] - z0).abs().mean())}
            if volume_rano_head is not None:
                dv = volume_rano_head(z0, traj[k])
                step["volume_change"] = float(dv.reshape(-1)[0])
                step["rano"] = derive_rano(step["volume_change"])
            steps.append(step)
        return {"trajectory": steps, "risk": float(risk.reshape(-1)[0]),
                "survival_1y": float(s1y.reshape(-1)[0]),
                "advantages": [], "concerns": [], "safety_flags": []}

    return rollout_fn


def decision_loop(case: Case, board: Optional[PolicyBoard] = None,
                  rollout_fn: Callable[[StructuredPrescription, Case], Dict] = stub_rollout,
                  feedback_loop: str = "on", k_rounds: int = 3,
                  early_stop_eps: float = 1e-3) -> Dict:
    """Run propose -> world-model rollout -> structured feedback -> refine for K rounds.
    Returns the best safe plan + full history (the trajectory-level audit)."""
    board = board or PolicyBoard()
    history: List[Dict] = []
    best, feedback, dose_summary, prev_risk = None, "", "", None
    rounds = 1 if feedback_loop == "off" else k_rounds
    for r in range(rounds):
        prop = board.propose(case, feedback=feedback, dose_summary=dose_summary)
        rx = prop["prescription"]
        wm = rollout_fn(rx, case) if prop["safe"] else {"risk": 1e9, "survival_1y": 0.0, "trajectory": []}
        fb = structured_feedback(rx, wm)
        rec = {"round": r, **prop, "wm": wm, "feedback": fb}
        history.append(rec)
        if prop["safe"] and (best is None or wm["risk"] < best["wm"]["risk"]):
            best = rec
        # closed-loop: feed structured feedback back to the attending next round, and the
        # rolled-out dose-field outcome to the radiation-physics agent (创新点3 §2.2)
        feedback = (f"risk={wm.get('risk'):.2f}; concerns={fb.get('concerns')}; "
                    f"flags={fb.get('safety_flags')}")
        dose_summary = (f"{rx.rt_modality} {rx.total_dose:.0f}Gy/{rx.n_fractions}fx; "
                        f"rolled-out trajectory={wm.get('trajectory')}")
        # early stop: world-model risk converged (vs CLARITY K=3 saturation)
        if prev_risk is not None and abs(wm.get("risk", 0.0) - prev_risk) < early_stop_eps:
            break
        prev_risk = wm.get("risk", 0.0)
    total_api = sum(h["api_calls"] for h in history)
    return {"best": best or history[-1], "history": history, "rounds": len(history),
            "total_api_calls": total_api, "feedback_loop": feedback_loop}
