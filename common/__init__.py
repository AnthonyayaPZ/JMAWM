"""Shared low-level pieces for JMAWM. The generic 3D ViT transformer block,
attention, MLP and 3D sin-cos pos-embed are reused from the representation
baselines (`baselines.representation.common.backbone_vit3d`) so the *ours* method
and the JEPA-vanilla baseline share an identical transformer core — the only
differences are the JMAWM-specific tokenizer, masking, positional scheme, and the
stage-2/decision machinery, which is exactly where the novelty lives."""
