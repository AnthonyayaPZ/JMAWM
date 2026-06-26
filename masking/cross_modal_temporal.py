"""Cross-modal / cross-temporal masking (创新点 1, docs/13 §C.3).

Longitudinal multi-sequence brain MRI is organised along two *heterogeneous* axes:
the imaging-**modality** axis [T1, T1C, T2, FLAIR] (physiologically complementary)
and the **time** axis (disease evolution, sparse & irregular). Random masking lets
the model cheat via "same-sequence, neighbouring-timepoint" interpolation. We
decompose the masking target into three families that force genuine structure:

  α  cross_modal     : hide whole modalities, predict them from the others
                       (T1C↔enhancement, FLAIR↔edema → inter-sequence physiology;
                        also yields native robustness to missing sequences).
  β  cross_temporal  : hide a timepoint, predict it from the others
                       (the "action-free warm-up" of disease-evolution prediction;
                        must be conditioned on Δt — handled in the predictor).
  γ  double_cross    : hide (some times × some modalities), predict from the
                       complementary times AND modalities (joint generalisation;
                        the "a sequence wasn't scanned at that follow-up" case).

This module is **pure index math** — it returns, per batch, a `MaskPlan` of global
token indices (context vs target). The tokenizer/encoder owns the Conv3d and the
embeddings; the predictor uses the plan's target tri-index to place predictions.

Token layout (row-major): global index g = ((t*M) + m) * Nsp + s
for time t∈[0,T), modality m∈[0,M), spatial patch s∈[0,Nsp).

Masks are **batch-shared** (one partition per forward, I-JEPA-collator style) so
tensor shapes stay regular; per-sample sequence availability is applied later as a
loss-validity mask, and unavailable context tokens are replaced by a mask token.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

MASK_STRATEGIES = ["random", "cross_modal", "cross_temporal", "double_cross", "cross_modal_temporal"]


@dataclass
class TriIndex:
    """Per-global-token (time, modality, spatial) indices for a (T, M, Nsp) grid."""
    T: int
    M: int
    Nsp: int
    t_of: np.ndarray   # [N] time index of each token
    m_of: np.ndarray   # [N] modality index
    s_of: np.ndarray   # [N] spatial index

    @property
    def n_tokens(self) -> int:
        return self.T * self.M * self.Nsp

    @staticmethod
    def build(T: int, M: int, Nsp: int) -> "TriIndex":
        g = np.arange(T * M * Nsp)
        s_of = g % Nsp
        tm = g // Nsp
        m_of = tm % M
        t_of = tm // M
        return TriIndex(T, M, Nsp, t_of, m_of, s_of)

    def block_tokens(self, t: int, m: int, spatial: Optional[Sequence[int]] = None) -> np.ndarray:
        base = (t * self.M + m) * self.Nsp
        if spatial is None:
            return base + np.arange(self.Nsp)
        return base + np.asarray(spatial, dtype=int)


@dataclass
class MaskPlan:
    ctx_idx: np.ndarray     # [n_ctx] global token indices visible to the context encoder
    tgt_idx: np.ndarray     # [n_tgt] global token indices to be predicted
    strategy: str           # the concrete family used this forward (resolves the mix)
    tri: TriIndex

    @property
    def tgt_tm(self):
        """(time_idx[n_tgt], modality_idx[n_tgt]) of the prediction targets."""
        return self.tri.t_of[self.tgt_idx], self.tri.m_of[self.tgt_idx]


def _choose(rng: np.random.Generator, n: int, k_min: int, k_max: int) -> np.ndarray:
    k = int(rng.integers(k_min, k_max + 1))
    k = max(1, min(k, n))
    return np.sort(rng.choice(n, size=k, replace=False))


def _spatial_subset(rng: np.random.Generator, Nsp: int, ratio: float) -> np.ndarray:
    if ratio >= 1.0:
        return None  # keep all spatial tokens
    k = max(1, int(round(Nsp * ratio)))
    return np.sort(rng.choice(Nsp, size=k, replace=False))


def build_mask_plan(strategy: str, tri: TriIndex, rng: np.random.Generator,
                    n_target_modalities=(1, 2), n_target_times=(1, 1),
                    tgt_spatial_ratio: float = 1.0,
                    random_mask_ratio: float = 0.6) -> MaskPlan:
    """Return a batch-shared context/target token partition for one forward.

    n_target_modalities / n_target_times : (min,max) blocks to hide for α/β/γ.
    tgt_spatial_ratio : fraction of spatial patches hidden within a target block
                        (<1 makes targets blocks rather than whole planes, à la
                        Brain-JEPA Cross-ROI). random_mask_ratio is for `random`.
    """
    T, M, Nsp = tri.T, tri.M, tri.Nsp
    if strategy == "cross_modal_temporal":
        # mix α/β/γ; β/γ need ≥2 timepoints to have a "held-out" time
        pool = ["cross_modal"] + (["cross_temporal", "double_cross"] if T >= 2 else [])
        strategy = pool[int(rng.integers(len(pool)))]

    all_tok = np.arange(tri.n_tokens)

    if strategy == "random":
        n_tgt = max(1, int(round(tri.n_tokens * random_mask_ratio)))
        perm = rng.permutation(tri.n_tokens)
        tgt = np.sort(perm[:n_tgt]); ctx = np.sort(perm[n_tgt:])
        return MaskPlan(ctx, tgt, strategy, tri)

    if strategy == "cross_modal":
        tgt_m = _choose(rng, M, *n_target_modalities)
        sp = _spatial_subset(rng, Nsp, tgt_spatial_ratio)
        tgt = np.concatenate([tri.block_tokens(t, m, sp) for t in range(T) for m in tgt_m])
        tgt_set = set(tgt.tolist())
        ctx = np.array([g for g in all_tok if tri.m_of[g] not in set(tgt_m.tolist())], dtype=int)
        return MaskPlan(np.sort(ctx), np.sort(tgt), strategy, tri)

    if strategy == "cross_temporal":
        tgt_t = _choose(rng, T, *n_target_times)
        sp = _spatial_subset(rng, Nsp, tgt_spatial_ratio)
        tgt = np.concatenate([tri.block_tokens(t, m, sp) for t in tgt_t for m in range(M)])
        ctx = np.array([g for g in all_tok if tri.t_of[g] not in set(tgt_t.tolist())], dtype=int)
        return MaskPlan(np.sort(ctx), np.sort(tgt), strategy, tri)

    if strategy == "double_cross":
        tgt_t = _choose(rng, T, *n_target_times)
        tgt_m = _choose(rng, M, *n_target_modalities)
        sp = _spatial_subset(rng, Nsp, tgt_spatial_ratio)
        tgt = np.concatenate([tri.block_tokens(t, m, sp) for t in tgt_t for m in tgt_m])
        tset, mset = set(tgt_t.tolist()), set(tgt_m.tolist())
        # context = complementary on BOTH axes (other times AND other modalities)
        ctx = np.array([g for g in all_tok
                        if tri.t_of[g] not in tset and tri.m_of[g] not in mset], dtype=int)
        if ctx.size == 0:  # degenerate (e.g. M or T == 1); fall back to cross_modal
            return build_mask_plan("cross_modal", tri, rng, n_target_modalities,
                                   n_target_times, tgt_spatial_ratio, random_mask_ratio)
        return MaskPlan(np.sort(ctx), np.sort(tgt), strategy, tri)

    raise ValueError(f"unknown mask strategy: {strategy} (choices: {MASK_STRATEGIES})")
