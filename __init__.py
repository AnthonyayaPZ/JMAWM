"""BrainMet-WM (JMAWM) — a JEPA medical world model for brain-metastasis SRS/FSRT planning.

Three stages + a decision layer (see docs/13, docs/14):
  Stage 1  encoder (JEPA, cross-modal/temporal masking) + decoder (flow matching), action-free
  Stage 2  action-conditioned latent predictor (factorized action incl. spatial dose map) + survival
  Decision adaptive multi-agent tumor board (MDAgents reframed) closed-looped with rollout

Every ablation axis from docs/13 §E is a first-class CLI/config switch, registered
centrally in `JMAWM.ablation` so experiments stay reproducible and discoverable.
"""

__version__ = "0.1.0"
