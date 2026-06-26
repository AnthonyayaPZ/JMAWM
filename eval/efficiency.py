"""Efficiency measurement (docs/13 §B.6, docs/14 §5.6): latency / peak memory / params,
and one-step vs multi-step decode cost — the compute-efficient main line vs MeWM/CLARITY.
"""

from __future__ import annotations

import argparse
import json
import time

import torch


def count_params(module) -> int:
    return sum(p.numel() for p in module.parameters())


@torch.no_grad()
def time_forward(fn, *inputs, warmup=2, iters=10):
    dev = inputs[0].device if inputs and torch.is_tensor(inputs[0]) else torch.device("cpu")
    for _ in range(warmup):
        fn(*inputs)
    if dev.type == "cuda":
        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(*inputs)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    peak = torch.cuda.max_memory_allocated() / 1e9 if dev.type == "cuda" else 0.0
    return {"latency_s": dt, "peak_mem_gb": peak}


def decode_cost_comparison(decoder, z, steps_list=(1, 4, 50)) -> dict:
    """One-step vs multi-step Flow-Matching decode latency on the same latent."""
    out = {}
    for s in steps_list:
        out[f"steps_{s}"] = time_forward(lambda zz: decoder.sample(zz, steps=s), z, warmup=1, iters=3)
    return out


def _smoke():
    from JMAWM.models.encoder import build_jepa_encoder
    from JMAWM.models.decoder_fm import build_decoder_fm
    torch.manual_seed(0)
    S = 32
    enc = build_jepa_encoder("vit_small", img_size=S, patch_size=16)
    dec = build_decoder_fm(enc, out_chans=4)
    z = torch.randn(1, enc.Nsp, enc.embed_dim)
    rep = {"encoder_params_M": count_params(enc.context_encoder) / 1e6,
           "decoder_params_M": count_params(dec) / 1e6,
           "decode_cost": decode_cost_comparison(dec, z, steps_list=(1, 4))}
    print(json.dumps(rep, indent=2))
    return rep


def main():
    ap = argparse.ArgumentParser(description="efficiency report")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.smoke:
        rep = _smoke()
        if args.out:
            json.dump(rep, open(args.out, "w"), indent=2)
        return
    raise SystemExit("wire real modules/inputs, or use --smoke.")


if __name__ == "__main__":
    main()
