"""Cross-modal / cross-temporal masking — the core load-bearing novelty (创新点 1)."""
from JMAWM.masking.cross_modal_temporal import (
    MaskPlan, TriIndex, build_mask_plan, MASK_STRATEGIES,
)

__all__ = ["MaskPlan", "TriIndex", "build_mask_plan", "MASK_STRATEGIES"]
