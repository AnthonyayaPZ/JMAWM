"""Adaptive multi-agent tumor board (创新点 3, docs/13 §C.9).

Reframes MDAgents' diagnostic complexity-adaptivity as **SRS/FSRT treatment-planning**
complexity-adaptivity:
    low      -> single radiation-oncology agent      (MDAgents PCC)
    moderate -> multidisciplinary team (MDT)          (radiology + med-onc + rad-onc + surgery)
    high     -> integrated care team (ICT) + coordinator synthesis

The LLM backend is pluggable (`LLMBackend`); a deterministic `EchoBackend` lets the
whole orchestration + the world-model feedback loop run in CI / smoke without any
API key. Swap in a real backend (OpenAI/Anthropic/Qwen-VL) for experiments.

The `--agents {single,fixed_mdt,adaptive}` ablation selects the recruitment policy;
`single`/`fixed_mdt` bypass the complexity check (for the multi-agent ablation table).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional
import re

# ----------------------------- LLM backend ------------------------------ #
class LLMBackend:
    """Interface: __call__(system, prompt) -> str. Subclass for a real provider."""
    def __call__(self, system: str, prompt: str) -> str:
        raise NotImplementedError


class EchoBackend(LLMBackend):
    """Deterministic stand-in: returns a canned structured plan so orchestration,
    safety filtering and the feedback loop are testable without an API key."""
    def __call__(self, system: str, prompt: str) -> str:
        # naive heuristic so the smoke produces a plausible, varied plan
        plan = "SRS" if "single" in prompt.lower() or "n_lesions=1" in prompt else "FSRT"
        return f"PLAN: type={plan}; dose=20; fractions={'1' if plan=='SRS' else '5'}; rationale=echo"


# ----------------------------- case / complexity ------------------------ #
@dataclass
class Case:
    n_lesions: int = 1
    near_eloquent: bool = False          # near eloquent cortex / brainstem
    kps: int = 90
    prior_treatment: bool = False
    extra: Dict = field(default_factory=dict)


def assess_complexity(case: Case) -> str:
    """low / moderate / high from lesion count, location, KPS, prior treatment."""
    score = 0
    score += 2 if case.n_lesions >= 4 else (1 if case.n_lesions >= 2 else 0)
    score += 1 if case.near_eloquent else 0
    score += 1 if case.kps < 70 else 0
    score += 1 if case.prior_treatment else 0
    return "high" if score >= 3 else ("moderate" if score >= 1 else "low")


# ----------------------------- recruitment ------------------------------ #
ROLE_SETS = {
    "low":      ["radiation_oncology"],                                              # PCC
    "moderate": ["radiology", "medical_oncology", "radiation_oncology", "surgery"],  # MDT
    "high":     ["radiology", "medical_oncology", "radiation_oncology", "surgery", "coordinator"],  # ICT
}


def recruit(case: Case, policy: str) -> (str, List[str]):
    """Return (complexity_tier_used, role list) honoring the --agents ablation."""
    if policy == "single":
        return "low", ROLE_SETS["low"]
    if policy == "fixed_mdt":
        return "moderate", ROLE_SETS["moderate"]
    tier = assess_complexity(case)        # adaptive
    return tier, ROLE_SETS[tier]


# ----------------------------- safety constraints Ω --------------------- #
@dataclass
class SafetyConstraints:
    max_srs_dose: float = 24.0           # Gy single-fraction upper bound
    max_srs_diameter_mm: float = 30.0    # SRS lesion size ceiling -> prefer FSRT/surgery

    def filter(self, plan: Dict, case: Case) -> (bool, str):
        if plan.get("type") == "SRS" and float(plan.get("dose", 0)) > self.max_srs_dose:
            return False, f"SRS dose {plan['dose']}>{self.max_srs_dose} Gy"
        if plan.get("type") == "SRS" and case.extra.get("max_diameter_mm", 0) > self.max_srs_diameter_mm:
            return False, "lesion too large for single-fraction SRS"
        return True, "ok"


# ----------------------------- orchestration ---------------------------- #
def parse_plan(text: str) -> Dict:
    """Parse 'PLAN: type=..; dose=..; fractions=..' into a dict (robust to noise)."""
    out: Dict = {}
    if "PLAN:" in text:
        body = text.split("PLAN:", 1)[1]
        for kv in body.split(";"):
            if "=" in kv:
                k, v = kv.split("=", 1)
                out[k.strip()] = v.strip()
    for num in ("dose", "fractions"):
        if num in out:
            value = _parse_numeric_field(out[num])
            if value is not None:
                out[num] = value
            else:
                out.pop(num, None)
    return out


def _parse_numeric_field(value) -> Optional[float]:
    """Parse numeric PLAN fields while rejecting prompt placeholders like '<n>'."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text or re.fullmatch(r"<[^>]+>", text):
        return None
    match = re.search(r"[-+]?\d*\.?\d+", text)
    return float(match.group(0)) if match else None


class TumorBoard:
    def __init__(self, backend: Optional[LLMBackend] = None,
                 safety: Optional[SafetyConstraints] = None, policy: str = "adaptive"):
        self.backend = backend or EchoBackend()
        self.safety = safety or SafetyConstraints()
        self.policy = policy

    def propose(self, case: Case) -> Dict:
        """One proposal pass: recruit -> each role drafts -> moderator synthesizes."""
        tier, roles = recruit(case, self.policy)
        drafts = []
        for role in roles:
            sys = f"You are the {role} member of a brain-metastasis tumor board."
            prompt = (f"Case: n_lesions={case.n_lesions}, near_eloquent={case.near_eloquent}, "
                      f"kps={case.kps}, prior_treatment={case.prior_treatment}. "
                      f"Propose an SRS/FSRT/surgery/observation plan as 'PLAN: type=..; dose=..; fractions=..'.")
            drafts.append((role, self.backend(sys, prompt)))
        # moderator: pick the radiation-oncology draft if present, else first
        chosen = next((d for r, d in drafts if r == "radiation_oncology"), drafts[0][1])
        plan = parse_plan(chosen)
        ok, reason = self.safety.filter(plan, case)
        api_calls = len(roles)
        return {"tier": tier, "roles": roles, "plan": plan, "safe": ok, "safety_reason": reason,
                "api_calls": api_calls, "drafts": drafts}
