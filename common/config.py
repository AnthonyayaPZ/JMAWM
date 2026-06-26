"""Minimal yaml config loader + ablation folding.

Kept dependency-light: yaml is imported lazily so unit/sandbox tests can build a
config dict directly without PyYAML installed (same pattern as the baselines).
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, Optional

from JMAWM.ablation import ablation_config


def load_yaml(path: str) -> Dict[str, Any]:
    import yaml  # lazy: only needed when a yaml path is actually given
    with open(path) as f:
        return yaml.safe_load(f)


def build_config(args: argparse.Namespace, stage: str) -> Dict[str, Any]:
    """Compose the run config: yaml (if --config given) overlaid with the resolved
    ablation choices (CLI > yaml > registry default). The returned dict is what
    gets saved into checkpoints and metrics for full traceability."""
    base: Dict[str, Any] = {}
    if getattr(args, "config", None):
        base = load_yaml(args.config)
    abl = ablation_config(args, base.get("ablation", {}), stage=stage)
    base["ablation"] = abl
    return base


def apply_yaml_overrides(args: argparse.Namespace, cfg: Dict[str, Any],
                         parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Fold non-ablation top-level yaml keys back into `args` so plain training
    hyper-params (lr, batch_size, data_dir, clip_len, epochs, model, ...) are honored.

    Precedence CLI > yaml > argparse-default: a yaml key overrides `args.<dest>` only
    when the arg still holds its parser default (i.e. the user did NOT pass it on the
    CLI). Argparse normalizes dashes to underscores, so 'data-dir' yaml key also maps
    to args.data_dir (we try both forms). Ablation block is handled separately."""
    for key, val in cfg.items():
        if key == "ablation" or not isinstance(val, (int, float, str, bool)):
            continue
        dest = key.replace("-", "_")
        if not hasattr(args, dest):
            continue
        if getattr(args, dest) == parser.get_default(dest):   # untouched on CLI -> take yaml
            setattr(args, dest, val)
    return args
