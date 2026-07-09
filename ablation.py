"""Central ablation registry — the single entry point for every ablation axis.

docs/13 §E mandates that *all* ablatable dimensions be CLI switches:
    --mask --teacher --loss --dose --encoder_adapt --cube_size --pairs
plus the clinical-weighting and decision-layer toggles from docs/14 §5.7.

This module is the single source of truth for those axes. Train/eval scripts call
`add_ablation_args(parser)` to expose them uniformly, and `ablation_config(args)`
to fold the choices into a config dict (which is also logged into every checkpoint
and metrics JSON, so a run is always traceable to its ablation settings).

Design intent ("留好消融实验的入口"): adding a new ablation axis is a one-line edit
to `ABLATION_AXES`; it then automatically appears in every script's `--help`, gets
validated, and is recorded in outputs. No script-by-script plumbing.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass(frozen=True)
class AblationAxis:
    name: str                       # CLI flag (without --) and config key
    choices: Optional[List[str]]    # None => free value (int/float/str)
    default: Any
    stage: str                      # which stage this axis belongs to
    help: str
    type: Callable = str            # used only when choices is None
    paper: str = ""                 # which figure/table/ablation it backs


# --------------------------------------------------------------------------- #
# The registry. One row per ablation axis from docs/13 §E + docs/14 §5.7.
# --------------------------------------------------------------------------- #
ABLATION_AXES: List[AblationAxis] = [
    # ---- Stage 1 encoder ----
    AblationAxis("mask", ["random", "cross_modal", "cross_temporal", "double_cross",
                          "cross_modal_temporal"], "cross_modal_temporal", "encoder",
                 "masking strategy; cross_modal_temporal = α+β+γ mixed (main novelty)",
                 paper="缺序列鲁棒性图 / 掩码消融"),
    AblationAxis("teacher", ["ema", "static"], "ema", "encoder",
                 "target encoder: EMA momentum teacher vs static frozen (US-JEPA SALT)",
                 paper="防坍缩 / 小数据稳定性消融"),
    AblationAxis("clinical_weighting", ["on", "off"], "on", "encoder",
                 "per-sequence clinical loss weighting (T1C/FLAIR up-weighted) vs equal",
                 paper="临床加权消融"),
    AblationAxis("anatomical_pe", ["off", "on"], "off", "encoder",
                 "anatomical positional encoding hook (supporting innovation, optional)",
                 paper="位置编码消融"),
    # ---- Stage 2 AC predictor ----
    AblationAxis("loss", ["tf_only", "tf_rollout"], "tf_rollout", "ac_predictor",
                 "teacher-forcing only vs teacher-forcing + multi-step rollout (V-JEPA-2-AC)",
                 paper="rollout drift / 双损失消融"),
    AblationAxis("dose", ["none", "scalar", "spatial_global", "spatial_map"], "spatial_map", "ac_predictor",
                 "dose action: none / scalar BED / spatial field global-inject (no SADA) / "
                 "spatial field + SADA local windows (main novelty)",
                 paper="dose map 消融表"),
    AblationAxis("encoder_adapt", ["frozen", "lora"], "frozen", "ac_predictor",
                 "keep stage-1 encoder frozen vs LoRA-adapt during stage 2",
                 paper="编码器适配消融"),
    AblationAxis("rollout_steps", None, 2, "ac_predictor",
                 "max rollout horizon T for the rollout loss (conservative on 40 PROTEAS pts)",
                 type=int, paper="rollout drift 曲线"),
    AblationAxis("sada_radius", None, 1, "ac_predictor",
                 "SADA hard-window radius r (|W|=(2r+1)^3); the finite spatial reach of dose",
                 type=int, paper="SADA 半径消融"),
    # ---- Decision layer (static layered multi-agent policy) ----
    AblationAxis("agents", ["single", "fixed_board", "full_board"], "full_board", "decision",
                 "single agent / fixed 3-agent board / full 3+3 static board (创新点3)",
                 paper="多智能体消融 + 效率权衡"),
    AblationAxis("feedback_loop", ["off", "on"], "on", "decision",
                 "world-model rollout + survival feedback refinement loop on/off",
                 paper="反馈闭环 on/off"),
    # ---- Global data / space ----
    AblationAxis("cube_size", [96, 128], 128, "global",
                 "unified volume resolution used by the paper (128^3; patch 16 -> 8^3 tokens)",
                 type=int, paper="—"),
    AblationAxis("pairs", ["allpairs", "adjacent"], "allpairs", "global",
                 "stage-2 supervision pairing: all (pre,post) pairs vs adjacent only",
                 paper="配对策略消融"),
]

AXES_BY_NAME: Dict[str, AblationAxis] = {a.name: a for a in ABLATION_AXES}


def axes_for_stage(stage: str) -> List[AblationAxis]:
    """Axes relevant to a stage ('encoder' | 'ac_predictor' | 'decision' | 'global').
    'global' axes are always included."""
    return [a for a in ABLATION_AXES if a.stage in (stage, "global")]


def add_ablation_args(parser: argparse.ArgumentParser, stage: Optional[str] = None) -> argparse.ArgumentParser:
    """Add the ablation flags (optionally only those for one stage) to a parser.
    Defaults are None here so an explicit CLI value overrides the yaml config;
    fall back to the registry default via `ablation_config`."""
    axes = ABLATION_AXES if stage is None else axes_for_stage(stage)
    grp = parser.add_argument_group("ablations (docs/13 §E)")
    for a in axes:
        kw: Dict[str, Any] = {"default": None, "help": f"{a.help} [default: {a.default}]"}
        if a.choices is not None:
            kw["choices"] = a.choices
            kw["type"] = type(a.default)
        else:
            kw["type"] = a.type
        grp.add_argument(f"--{a.name}", **kw)
    return parser


def ablation_config(args: argparse.Namespace, base: Optional[Dict[str, Any]] = None,
                    stage: Optional[str] = None) -> Dict[str, Any]:
    """Resolve ablation values with precedence: CLI > yaml `base` > registry default.
    Returns a flat dict recorded into checkpoints / metrics for traceability."""
    base = base or {}
    axes = ABLATION_AXES if stage is None else axes_for_stage(stage)
    cfg: Dict[str, Any] = {}
    for a in axes:
        cli_val = getattr(args, a.name, None)
        cfg[a.name] = cli_val if cli_val is not None else base.get(a.name, a.default)
    return cfg


def describe() -> str:
    """Human-readable table of all axes (used by `python -m JMAWM.ablation`)."""
    rows = [("axis", "stage", "choices", "default", "paper")]
    for a in ABLATION_AXES:
        ch = "/".join(map(str, a.choices)) if a.choices else f"<{a.type.__name__}>"
        rows.append((a.name, a.stage, ch, str(a.default), a.paper))
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    out = []
    for i, r in enumerate(rows):
        out.append("  ".join(c.ljust(w[j]) for j, c in enumerate(r)))
        if i == 0:
            out.append("  ".join("-" * w[j] for j in range(len(r))))
    return "\n".join(out)


if __name__ == "__main__":
    print("BrainMet-WM ablation axes (docs/13 §E, docs/14 §5.7)\n")
    print(describe())
