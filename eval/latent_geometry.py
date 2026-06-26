"""Latent-geometry diagnostics (docs/13 §B.4, Clin-JEPA §5.3).

Given pre/post latents split into treatment-responder vs progressor cohorts, compute
the cohort displacement-ratio, the net-displacement Cohen's d, and (optionally) a
UMAP embedding for the trajectory/density panels. Reported as a figure of latent
separation that *grows with follow-up span* (the discriminative-power-growth claim).
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from JMAWM.eval.metrics import cohens_d, cohort_displacement, displacement_ratio


def geometry_report(z_pre, z_post, responder_mask) -> dict:
    """z_pre,z_post: [N,D]; responder_mask: bool[N]. Returns the diagnostic scalars."""
    z_pre, z_post = np.asarray(z_pre, float), np.asarray(z_post, float)
    responder_mask = np.asarray(responder_mask, bool)
    disp = cohort_displacement(z_pre, z_post)                 # [N,D]
    dr = disp[responder_mask]; dp = disp[~responder_mask]
    mag = np.linalg.norm(disp, axis=1)
    return {"displacement_ratio_prog_over_resp": displacement_ratio(dr, dp),
            "cohens_d_displacement_magnitude": cohens_d(mag[~responder_mask], mag[responder_mask]),
            "n_responder": int(responder_mask.sum()), "n_progressor": int((~responder_mask).sum())}


def _smoke():
    rng = np.random.default_rng(0)
    N, D = 40, 16
    z_pre = rng.normal(size=(N, D))
    resp = rng.random(N) < 0.5
    # progressors move more in latent space than responders
    step = np.where(resp[:, None], 0.2, 1.0) * rng.normal(size=(N, D))
    z_post = z_pre + step
    rep = geometry_report(z_pre, z_post, resp)
    print(json.dumps(rep, indent=2))
    return rep


def main():
    ap = argparse.ArgumentParser(description="latent geometry diagnostics")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.smoke:
        rep = _smoke()
        if args.out:
            json.dump(rep, open(args.out, "w"), indent=2)
        return
    raise SystemExit("provide latents + responder labels, or use --smoke.")


if __name__ == "__main__":
    main()
