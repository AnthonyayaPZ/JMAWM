"""Assemble the JMAWM Table-1 main table from per-(method,dataset,task) probing JSONs.

Self-contained (no baselines import). Aggregation keys on
(method, dataset-role, task, **source**) so blocks of different provenance never
overwrite each other:
  - train_test JSON -> `<ds>_test` => source 'test'; `<transfer>_transfer` => 'transfer'
  - cv JSON         -> source 'cv'
Each column reads ONE explicit source: Yale age/sex <- test, PROTEAS age/sex <-
transfer (Yale-trained probe transferred), PROTEAS primary/burden <- cv. Metrics are
Brain-JEPA aligned (Age MSE↓ + ρ↑, Sex ACC↑ + F1↑); each cell is mean(std) over N runs.

    python -m JMAWM.eval.aggregate_table1 --in-dir outputs/table1 --probe attentive
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict

COLS = [
    (("yale", "age", "test"), "MSE", "Age MSE↓ (Yale)"),
    (("yale", "age", "test"), "Pearson", "Age ρ↑ (Yale)"),
    (("yale", "sex", "test"), "ACC", "Sex ACC↑ (Yale)"),
    (("yale", "sex", "test"), "F1", "Sex F1↑ (Yale)"),
    (("proteas", "age", "transfer"), "MSE", "Age MSE↓ (PRO)"),
    (("proteas", "age", "transfer"), "Pearson", "Age ρ↑ (PRO)"),
    (("proteas", "sex", "transfer"), "ACC", "Sex ACC↑ (PRO)"),
    (("proteas", "sex", "transfer"), "F1", "Sex F1↑ (PRO)"),
    (("proteas", "primary_type", "cv"), "MacroF1", "原发型 F1↑"),
    (("proteas", "tumor_burden", "cv"), "Pearson", "肿瘤负荷 ρ↑"),
]


def resolve_block(method_cell, role, task, source, probe):
    blk = method_cell.get((role, task, source), {}).get(probe)
    if blk is not None:
        return blk
    for (r2, t2, s2), pmap in method_cell.items():
        if r2 == role and t2 == task and probe in pmap:
            print(f"[warn] ({role},{task}) no '{source}' source; falling back to '{s2}'.")
            return pmap[probe]
    return None


def fmt_cell(block, metric):
    if not block or metric not in block.get("metrics_mean", {}):
        return "—"
    return f"{block['metrics_mean'][metric]:.3f} ({block['metrics_std'].get(metric, 0.0):.3f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--probe", default="attentive", choices=["linear", "attentive"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cell = defaultdict(lambda: defaultdict(dict))
    meta = defaultdict(lambda: {"zstd": []})
    for fp in sorted(glob.glob(os.path.join(args.in_dir, "*.json"))):
        r = json.load(open(fp))
        method, task = r["method"], r["task"]
        for pt, pblock in r.get("probes", {}).items():
            if r.get("protocol") == "train_test":
                for name, block in pblock.items():
                    role, source = name.rsplit("_", 1)
                    cell[method][(role, task, source)][pt] = block
            else:
                cell[method][(r.get("dataset", "?"), task, "cv")][pt] = pblock
        if "z_std" in r:
            meta[method]["zstd"].append(r["z_std"])

    header = ["Method"] + [c[2] for c in COLS] + ["z_std"]
    rows = []
    for method in sorted(cell):
        row = [method]
        for (role, task, source), metric, _ in COLS:
            row.append(fmt_cell(resolve_block(cell[method], role, task, source, args.probe), metric))
        zs = meta[method]["zstd"]; row.append(f"{zs[0]:.3f}" if zs else "—")
        rows.append(row)

    md = "| " + " | ".join(header) + " |\n" + "|" + "|".join(["---"] * len(header)) + "|\n"
    for row in rows:
        md += "| " + " | ".join(row) + " |\n"
    print(md)
    print(f"(probe = {args.probe}; cells = mean (std) over N runs; Age MSE on standardized age)")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        open(args.out + ".md", "w").write(md)
        with open(args.out + ".csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(header); w.writerows(rows)
        print(f"[ok] wrote {args.out}.md / .csv")


if __name__ == "__main__":
    main()
