"""Survival evaluation: C-index + log-rank + KM split (docs/13 §B.3, §5.2).

Uses the numpy Harrell C-index from JMAWM.eval.metrics; prefers `lifelines` for the
log-rank p-value and KM curves when installed, else falls back to a median-risk
two-group split with a numpy log-rank statistic.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from JMAWM.eval.metrics import harrell_cindex


def logrank_p(risk, time, event):
    """Log-rank p-value for a median-risk split. Uses lifelines if available."""
    risk, time, event = map(lambda a: np.asarray(a, float), (risk, time, event))
    hi = risk >= np.median(risk)
    try:
        from lifelines.statistics import logrank_test
        res = logrank_test(time[hi], time[~hi], event[hi], event[~hi])
        return float(res.p_value), float(res.test_statistic)
    except Exception:
        # numpy fallback: Mantel-Haenszel statistic over event times
        order = np.argsort(time)
        t, e, g = time[order], event[order], hi[order].astype(float)
        O1 = E1 = V = 0.0
        for ut in np.unique(t[e == 1]):
            at_risk = t >= ut
            n, n1 = at_risk.sum(), (at_risk & (g == 1)).sum()
            d = ((t == ut) & (e == 1)).sum()
            d1 = ((t == ut) & (e == 1) & (g == 1)).sum()
            if n > 1:
                E1 += d * n1 / n
                V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
                O1 += d1
        chi = (O1 - E1) ** 2 / V if V > 0 else 0.0
        # chi-square(1) survival function ~ erfc(sqrt(chi/2))
        from math import erfc, sqrt
        return float(erfc(sqrt(chi / 2))), float(chi)


def survival_report(risk, time, event) -> dict:
    c = harrell_cindex(risk, time, event)
    p, stat = logrank_p(risk, time, event)
    return {"c_index": c, "logrank_p": p, "logrank_stat": stat,
            "n": int(len(time)), "n_events": int(np.sum(event))}


def _smoke():
    rng = np.random.default_rng(0)
    n = 60
    risk = rng.normal(size=n)
    time = np.maximum(1.0, 400 - 80 * risk + rng.normal(scale=40, size=n))  # higher risk -> shorter
    event = (rng.random(n) < 0.7).astype(float)
    rep = survival_report(risk, time, event)
    print(json.dumps(rep, indent=2))
    return rep


def main():
    ap = argparse.ArgumentParser(description="survival evaluation")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.smoke:
        rep = _smoke()
        if args.out:
            json.dump(rep, open(args.out, "w"), indent=2)
        return
    raise SystemExit("provide risk/time/event (from survival.csv + survival_head), or use --smoke.")


if __name__ == "__main__":
    main()
