"""Static layered multi-agent Policy Model (创新点 3, `Context/创新点3` §2).

JMAWM replaces MeWM's single GPT policy and CLARITY's single self-refining MLLM with a
**static, layered multi-agent board** whose judge is the Dynamic Model (world model),
not agent debate. The structure is fixed for every case (simple, reproducible, ablatable):

  Fixed 3 agents
    - imaging      影像分析 Agent  (neuroradiology): reads multi-sequence MRI → lesion
                   features (count/size/location/enhancement/edema), RANO-BM, pseudo-
                   progression flags.
    - attending    主治整合 Agent  (MDT chair): synthesizes all opinions into graded
                   conservative→aggressive candidate plans.
    - safety       安全审核 Agent  (safety gate): Ω constraints (dose caps, SRS volume
                   cap, OAR, drug compatibility); flags "needs surgical review" etc.

  Multidisciplinary 3 agents (orthogonal axes)
    - rad_onc      放射肿瘤科 Agent : SRS/FSRT modality, total dose, fractions, targets.
    - rad_phys     放射物理 Agent   : reviews the Dose Predictor's spatial dose field
                   (OAR constraints, dose-volume, spatial coverage) — the SADA hook.
    - med_onc      肿瘤内科 Agent   : systemic-therapy class + line + BBB + RT timing.

  Output + loop
    - structured_output 结构化输出 Agent : decision → structured RT prescription →
                   Dose Predictor → dose map → SADA → Dynamic Model. (The LLM never
                   emits a dense 128³ dose map.)
    - closed_loop  闭环 Agent : condenses the Dynamic Model rollout (volume/RANO/
                   survival trajectory) into structured feedback for the attending.

The `--agents` ablation selects the recruitment scope:
  single      : attending only (≈ CLARITY single-agent baseline)
  fixed_board : the 3 fixed agents
  full_board  : full 3 fixed + 3 multidisciplinary board (main design)

Agents exchange **structured messages** (parsed plans / verdicts), never free-form
debate (avoids the MAPoRL / CoMMa critiques). The K-round loop has a convergence /
early-stop test (vs CLARITY's K=3 saturation).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional
import re

from JMAWM.agents.llm_backend import EchoBackend, LLMBackend
from JMAWM.agents.mdagents_tumor import Case, SafetyConstraints, parse_plan
from JMAWM.clinical import SYSTEMIC_CLASSES


def parse_systemic_classes(text: str) -> List[str]:
    """Extract the systemic-therapy class *set* from agent text (e.g. an explicit
    'systemic=chemo+immuno' field, or free-text mentions). 'none' yields []."""
    import re
    classes: List[str] = []
    m = re.search(r"systemic\s*=\s*([a-zA-Z+,/ ]+)", text)
    field = m.group(1).lower() if m else text.lower()
    for cls in SYSTEMIC_CLASSES:
        if cls in field and cls not in classes:
            classes.append(cls)
    return classes

# Static role rosters per --agents scope.
FIXED_ROLES = ["imaging", "attending", "safety"]
MULTIDISC_ROLES = ["rad_onc", "rad_phys", "med_onc"]
ROLE_SCOPES = {
    "single":      ["attending"],
    "fixed_board": FIXED_ROLES,
    "full_board":  FIXED_ROLES[:1] + MULTIDISC_ROLES + FIXED_ROLES[1:],  # imaging→MDT→attending→safety
}

ROLE_SYSTEM = {
    "imaging":  "You are the neuroradiology (影像分析) agent of a brain-metastasis tumor board. "
                "Describe lesions (count/size/location/enhancement/edema), RANO-BM, pseudo-progression.",
    "rad_onc":  "You are the radiation-oncology (放射肿瘤科) agent. Choose SRS/FSRT, total dose, "
                "fractions and target lesions. Reply as 'PLAN: type=..; dose=..; fractions=..'.",
    "rad_phys": "You are the radiation-physics (放射物理) agent. Review the spatial dose field for "
                "OAR constraints, dose-volume and spatial coverage. Flag any physical concerns.",
    "med_onc":  "You are the medical-oncology (肿瘤内科) agent. Decide systemic-therapy class(es) "
                "(any of chemo/immuno/targeted/hormonal, a regimen may combine several), line, "
                "blood-brain-barrier penetration and RT timing. State 'systemic=<a+b|none>'.",
    "attending":"You are the attending / MDT chair (主治整合) agent. Synthesize all opinions into a "
                "graded conservative→aggressive plan. Reply as 'PLAN: type=..; dose=..; "
                "fractions=..; systemic=<none|chemo+immuno|...>'.",
    "safety":   "You are the safety-review (安全审核) agent enforcing Ω constraints (dose caps, SRS "
                "volume cap, OAR, drug compatibility). Approve or flag the plan.",
}


@dataclass
class StructuredPrescription:
    """The structured-output agent's product → Dose Predictor input (not a dose map)."""
    rt_modality: str = "SRS"               # SRS / FSRT
    n_fractions: int = 1
    dose_per_fraction: float = 20.0
    target_lesions: List[int] = field(default_factory=list)
    systemic_class: Optional[str] = None   # back-compat: the primary systemic class
    line_of_therapy: int = 1
    delta_t: float = 90.0
    # systemic therapy is a *set* of classes (a regimen can be chemo+immuno, ...). The
    # set is the source of truth; `systemic_class` mirrors its first element so older
    # callers keep working. Provide either at construction.
    systemic_classes: List[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.systemic_classes and self.systemic_class:
            self.systemic_classes = [self.systemic_class]
        if self.systemic_classes and not self.systemic_class:
            self.systemic_class = self.systemic_classes[0]

    def systemic_set(self) -> set:
        return set(self.systemic_classes)

    @property
    def total_dose(self) -> float:
        return self.n_fractions * self.dose_per_fraction


def plan_to_prescription(plan: Dict, case: Case) -> StructuredPrescription:
    """Map a parsed agent PLAN dict to the structured prescription (创新点3 §2.4)."""
    modality = str(plan.get("type", "SRS")).upper()
    if modality not in ("SRS", "FSRT"):
        modality = "SRS"
    nfx = _safe_int(plan.get("fractions"), default=1, minimum=1)
    total = _safe_float(plan.get("dose"), default=20.0)
    dpf = total / max(nfx, 1)
    # systemic may arrive as an explicit list, a single class, or a raw 'systemic=a+b'
    # string captured by parse_plan — accept all and resolve to the class *set*.
    if plan.get("systemic_classes"):
        raw = plan["systemic_classes"]
        sysc = [c for c in (raw if isinstance(raw, (list, tuple)) else [raw]) if c in SYSTEMIC_CLASSES]
    else:
        sysc = parse_systemic_classes(str(plan.get("systemic") or plan.get("systemic_class") or ""))
    return StructuredPrescription(
        rt_modality=modality, n_fractions=nfx, dose_per_fraction=dpf,
        target_lesions=list(range(case.n_lesions)),
        systemic_classes=sysc,
        line_of_therapy=_safe_int(plan.get("line"), default=1, minimum=1),
        delta_t=float(case.extra.get("delta_t", 90.0)))


def _safe_float(value, default: float) -> float:
    """Read numeric model fields while ignoring copied prompt placeholders."""
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or re.fullmatch(r"<[^>]+>", text):
        return default
    match = re.search(r"[-+]?\d*\.?\d+", text)
    return float(match.group(0)) if match else default


def _safe_int(value, default: int, minimum: Optional[int] = None) -> int:
    out = int(round(_safe_float(value, float(default))))
    return max(out, minimum) if minimum is not None else out


class PolicyBoard:
    """Static layered board. `propose` runs imaging→multidisciplinary→attending→safety
    once; `decision_loop` iterates propose → world-model rollout → closed-loop feedback
    for K rounds with early stopping (the world model is the judge)."""

    def __init__(self, backend: Optional[LLMBackend] = None,
                 safety: Optional[SafetyConstraints] = None, agents: str = "full_board"):
        self.backend = backend or EchoBackend()
        self.safety = safety or SafetyConstraints()
        self.agents = agents if agents in ROLE_SCOPES else "full_board"

    def _case_prompt(self, case: Case) -> str:
        base = (f"Case: n_lesions={case.n_lesions}, near_eloquent={case.near_eloquent}, "
                f"kps={case.kps}, prior_treatment={case.prior_treatment}. "
                f"Reply as 'PLAN: type=SRS|FSRT; dose=<Gy>; fractions=<n>; systemic=<none|a+b>'.")
        # the full clinical card (age/histology/systemic lines/…) — same context the MLLM
        # baselines receive, so the comparison is on equal footing.
        card = case.extra.get("card_text")
        return base + (f"\nClinical card:\n{card}" if card else "")

    def propose(self, case: Case, feedback: str = "", dose_summary: str = "") -> Dict:
        """Layered collaboration with *structured message passing* (创新点3 §2.2):
        imaging readout → multidisciplinary opinions (rad_phys sees the dose-field
        summary) → attending synthesizes ALL opinions → safety reviews the chosen plan.
        Agents exchange field-typed messages, not free-form debate."""
        roles = ROLE_SCOPES[self.agents]
        base = self._case_prompt(case) + (f" Prior world-model feedback: {feedback}" if feedback else "")
        drafts: Dict[str, str] = {}

        # 1) imaging readout first, fed to the downstream agents. The neuroradiology
        #    agent reads the multi-sequence MRI montages directly (vision backend);
        #    EchoBackend ignores the images but the interface is identical.
        images = case.extra.get("images")
        if "imaging" in roles:
            drafts["imaging"] = self.backend(ROLE_SYSTEM["imaging"], base, images=images)
        img = f" Imaging readout: {drafts['imaging']}" if "imaging" in drafts else ""

        # 2) multidisciplinary opinions (parallel), conditioned on the imaging readout;
        #    the radiation-physics agent additionally reviews the spatial dose field.
        for role in ("rad_onc", "rad_phys", "med_onc"):
            if role not in roles:
                continue
            ctx = base + img
            if role == "rad_phys":
                ctx += (f" Dose-field summary to review: "
                        f"{dose_summary or 'pending — review after dose prediction this round'}.")
            drafts[role] = self.backend(ROLE_SYSTEM[role], ctx)

        # 3) attending synthesizes the structured opinions into one plan
        if "attending" in roles:
            opinions = "; ".join(f"{r}=[{drafts[r]}]" for r in ("imaging", "rad_onc", "rad_phys", "med_onc")
                                 if r in drafts)
            syn = base + (f" Multidisciplinary opinions: {opinions}. Synthesize into one PLAN." if opinions else "")
            drafts["attending"] = self.backend(ROLE_SYSTEM["attending"], syn)

        chosen = drafts.get("attending") or drafts.get("rad_onc") or next(iter(drafts.values()))
        plan = parse_plan(chosen)
        # systemic decision is the medical-oncology agent's remit: if the synthesized
        # plan did not surface a systemic field, take the med_onc agent's class set so
        # the prescription (and downstream world-model action) is not silently RT-only.
        if not plan.get("systemic") and not plan.get("systemic_classes") and "med_onc" in drafts:
            sysc = parse_systemic_classes(drafts["med_onc"])
            if sysc:
                plan["systemic_classes"] = sysc
        rx = plan_to_prescription(plan, case)

        # 4) safety agent reviews the chosen plan (LLM flag) + rule-based Ω gate
        if "safety" in roles:
            drafts["safety"] = self.backend(ROLE_SYSTEM["safety"], base + f" Proposed plan: {chosen}. Approve or flag.")
        ok, reason = self.safety.filter(plan, case)
        return {"agents": self.agents, "roles": roles, "plan": plan, "prescription": rx,
                "safe": ok, "safety_reason": reason, "api_calls": len(drafts), "drafts": drafts}


def structured_feedback(prescription: StructuredPrescription, wm: Dict) -> str:
    """Closed-loop agent: condense a Dynamic Model rollout into structured feedback JSON
    (the trajectory-integration product, `Context/创新点1` §8.3)."""
    traj = wm.get("trajectory", [])
    return {
        "candidate": f"{prescription.rt_modality}/{prescription.n_fractions}fx/"
                     f"{prescription.total_dose:.0f}Gy",
        "trajectory": traj,
        "survival_risk": wm.get("risk"),
        "survival_1y": wm.get("survival_1y"),
        "advantages": wm.get("advantages", []),
        "concerns": wm.get("concerns", []),
        "safety_flags": wm.get("safety_flags", []),
    }
