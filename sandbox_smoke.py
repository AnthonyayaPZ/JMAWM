"""End-to-end CPU smoke for the whole BrainMet-WM pipeline (no data, no GPU, no API key).

Exercises, in one pass, every stage and the ablation switches:
  Stage 1  encoder + cross-modal/temporal masking + EMA target + aux predictor + z_std
  Stage 1  Flow-Matching decoder (flow loss + one-step decode)
  Stage 2  action encoder (spatial dose) + AC predictor (tf + rollout dual loss) + survival
  Decision adaptive multi-agent tumor board + world-model feedback loop
  Eval     rollout drift / latent geometry / survival / efficiency / probing bridge

Run:  python -m JMAWM.sandbox_smoke
This is the fast guard that the modules fit together; real training/eval use the
train/ and eval/ entry points with the configs in JMAWM/configs/.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from JMAWM.ablation import describe
from JMAWM.data import synthetic_clip_batch, synthetic_pair_batch
from JMAWM.masking import TriIndex, build_mask_plan, MASK_STRATEGIES
from JMAWM.models.encoder import build_jepa_encoder
from JMAWM.models.predictor_aux import build_predictor_aux
from JMAWM.models.action_encoder import ActionEncoder
from JMAWM.models.predictor_ac import build_ac_predictor, patient_latent
from JMAWM.models.decoder_fm import build_decoder_fm
from JMAWM.models.survival_head import SurvivalHead, cox_ph_loss, brier_1y
from JMAWM.agents.mdagents_tumor import Case
from JMAWM.agents.policy_board import PolicyBoard
from JMAWM.agents.world_model_loop import decision_loop
from JMAWM.eval.rollout_drift import rollout_drift
from JMAWM.eval.latent_geometry import geometry_report
from JMAWM.eval.survival_eval import survival_report


def section(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)


def main():
    torch.manual_seed(0); np.random.seed(0)
    S, M = 32, 4
    enc = build_jepa_encoder("vit_small", img_size=S, patch_size=16, n_modalities=M, teacher="ema")

    # ---------------- Stage 1: encoder + masking ----------------
    section("Stage 1 · encoder + cross-modal/temporal masking")
    clip_len = 2
    pred = build_predictor_aux(enc, predictor_embed_dim=192, depth=2)
    tri = TriIndex.build(clip_len, M, enc.Nsp)
    rng = np.random.default_rng(0)
    batch = synthetic_clip_batch(B=2, T=clip_len, M=M, S=S)
    x, avail, dt = batch["mri"], batch["seq_available"], batch["delta_t"]
    for strat in MASK_STRATEGIES:
        plan = build_mask_plan(strat, tri, rng)
        z_ctx = enc.encode_context(x, avail, dt, plan.ctx_idx)
        targets = enc.encode_targets(x, avail, dt, plan.tgt_idx)
        predv = pred(z_ctx, plan.ctx_idx, plan.tgt_idx, tri, dt)
        loss = F.smooth_l1_loss(predv, targets.detach())
        zs = z_ctx.detach().reshape(-1, z_ctx.shape[-1]).std(0).mean().item()
        print(f"  {strat:22s}->{plan.strategy:14s} ctx={len(plan.ctx_idx):3d} "
              f"tgt={len(plan.tgt_idx):3d} loss={loss.item():.4f} z_std={zs:.3f}")
    enc.update_target()

    # ---------------- Stage 1: decoder ----------------
    section("Stage 1 · Flow-Matching decoder")
    for p in enc.parameters():
        p.requires_grad_(False)
    dec = build_decoder_fm(enc, out_chans=M)
    z0 = patient_latent(enc, x[:, 0], avail[:, 0])
    fl = dec.flow_loss(x[:, 0], z0, avail[:, 0])
    samp = dec.sample(z0, steps=1)
    print(f"  flow_loss={fl.item():.4f}  one-step decode -> {tuple(samp.shape)}")

    # ---------------- Stage 2: AC predictor + survival ----------------
    section("Stage 2 · action(dose) + AC predictor (tf+rollout) + survival")
    pb = synthetic_pair_batch(B=2, M=M, S=S)
    z_pre = patient_latent(enc, pb["x_pre"], pb["seq_pre"])
    z_post = patient_latent(enc, pb["x_post"], pb["seq_post"])
    ae = ActionEncoder(embed_dim=enc.embed_dim, dose="spatial_map", img_size=S, patch_size=16)
    acp = build_ac_predictor(enc, depth=2)
    sh = SurvivalHead(embed_dim=enc.embed_dim)
    g, dose_tok = ae(pb["treatment_type"], pb["cont_params"], pb["clinical"],
                     pb["dose_map"], pb["dose_available"])
    tf = F.smooth_l1_loss(acp.step(z_pre, g, dose_tok, pb["delta_t"]), z_post)
    ro = acp.rollout(z_pre, [g, g], [dose_tok, dose_tok], [pb["delta_t"]] * 2)
    ro_loss = sum(F.smooth_l1_loss(p, z_post) for p in ro) / len(ro)
    risk, s1y = sh(z_pre, z_post)
    surv = cox_ph_loss(risk, pb["time"], pb["event"]) + brier_1y(s1y, pb["time"], pb["event"])
    print(f"  tf_loss={tf.item():.4f}  rollout_loss={ro_loss.item():.4f}  surv={surv.item():.4f}")

    # ---------------- Decision: static 3+3 policy board + WM loop ----------------
    section("Decision · static layered multi-agent policy board + WM feedback loop")
    for desc, case in [("simple", Case(n_lesions=1, kps=90)),
                       ("high", Case(n_lesions=5, near_eloquent=True, kps=60, prior_treatment=True))]:
        out = decision_loop(case, PolicyBoard(agents="full_board"), feedback_loop="on", k_rounds=3)
        b = out["best"]
        rx = b["prescription"]
        print(f"  {desc:7s} agents={b['agents']:11s} roles={len(b['roles'])} "
              f"rx={rx.rt_modality}/{rx.n_fractions}fx safe={b['safe']} "
              f"risk={b['wm']['risk']:.2f} api={out['total_api_calls']}")

    # ---------------- Eval ----------------
    section("Eval · rollout drift / latent geometry / survival")
    drift = rollout_drift(acp, z_pre, [g] * 4, [dose_tok] * 4, [pb["delta_t"]] * 4)
    print("  rollout drift:", [f"{d:.3f}" for d in drift])
    zp = z_pre.mean(1).detach().numpy(); zq = z_post.mean(1).detach().numpy()
    rep = geometry_report(zp, zq, np.array([True, False]))
    print("  latent geometry:", {k: round(v, 3) if isinstance(v, float) else v for k, v in rep.items()})
    sr = survival_report(np.random.randn(40), np.random.rand(40) * 400 + 1, (np.random.rand(40) < .7).astype(float))
    print(f"  survival: c_index={sr['c_index']:.3f} logrank_p={sr['logrank_p']:.3g}")

    section("Ablation axes (all wired as CLI/config switches)")
    print(describe())
    print("\nJMAWM end-to-end smoke PASSED ✓")


if __name__ == "__main__":
    main()
