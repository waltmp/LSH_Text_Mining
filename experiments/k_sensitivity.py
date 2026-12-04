"""Sensitivity analysis for the shingle length k.

Part 1 (always): representation quality per k without LSH noise - pair completeness
         at fixed comparison budgets (exact Jaccard), on the TRAINING and on the TEST
         products of every bootstrap. k is chosen on the training results.
Part 2 (always): LSH only (PQ, PC, F1* per (b, r)) on the test products, per k.
Part 3 (--with-msm): LSH + MSM (F1 per (b, r)) for the k values in --msm-ks.

    python k_sensitivity.py --with-msm --bootstraps 5  # as in run_all.sh: k = 3..12, with MSM
    python k_sensitivity.py --ks 4 6 8 --with-msm     # other k values, with MSM
"""
import argparse
import copy
import csv
import os

import numpy as np
from common import BOOTSTRAP_SEED, RESULTS, gold_suffix, parse_args
from exact_jaccard import BUDGETS, pc_at_budgets

import run_lsh
import run_lsh_msm
from src.data import load_products
from src.evaluation import make_splits, true_pairs
from src.lsh import represent
from src.pipeline import DATA


def extra(p: argparse.ArgumentParser):
    p.add_argument("--ks", type=int, nargs="+", default=[3, 4, 5, 6, 7, 8, 9, 10, 12],
                   help="shingle lengths to compare")
    p.add_argument("--with-msm", action="store_true", help="also run LSH + MSM (slower)")
    p.add_argument("--msm-ks", type=int, nargs="+", default=[3, 5, 7],
                   help="k values for the LSH + MSM part")


def main():
    args = parse_args(__doc__, extra)
    products = load_products(DATA)
    N = len(products)
    shops = [p.shop for p in products]
    splits = make_splits(products, args.bootstraps, BOOTSTRAP_SEED)

    # ---- part 1: exact Jaccard, train and test
    rows = []
    for k in args.ks:
        sets = [represent(p, "words", k) for p in products]
        for bs, (train, test) in enumerate(splits):
            for part, idx in (("train", train), ("test", test)):
                pcs = pc_at_budgets(sets, idx, shops, true_pairs(products, idx), N)
                rows.append({"k": k, "bootstrap": bs, "set": part,
                             **{f"PC@{f:g}": v for f, v in pcs.items()}})
    with open(os.path.join(RESULTS, f"k_sensitivity_exact{gold_suffix()}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("Part 1 - PC at a fixed share of compared pairs (exact Jaccard, mean over bootstraps)")
    print("   k  set    " + "  ".join(f"{100 * f:>5.1f}%" for f in BUDGETS))
    for part in ("train", "test"):
        for k in args.ks:
            sub = [r for r in rows if r["k"] == k and r["set"] == part]
            print(f"  {k:2d}  {part:5s}  " + "  ".join(
                f"{np.mean([r[f'PC@{f:g}'] for r in sub]):6.3f}" for f in BUDGETS))
    score = {k: np.mean([np.mean([r[f"PC@{f:g}"] for f in BUDGETS])
                         for r in rows if r["k"] == k and r["set"] == "train"]) for k in args.ks}
    best = max(score, key=score.get)
    near = [k for k in args.ks if score[best] - score[k] <= 0.005]
    print("  mean PC over the budgets on the training sets: "
          + ", ".join(f"k={k}: {score[k]:.3f}" for k in args.ks))
    print(f"  best k on the training sets: {best}; within 0.005 of the best: {near}\n")

    # ---- part 2: LSH per k
    print("Part 2 - LSH only, per k (test sets): files results/lsh_words_k<k>.csv")
    for k in args.ks:
        a = copy.copy(args); a.rep, a.k = "words", k
        run_lsh.run(a, verbose=False)
    print("  done\n")

    # ---- part 3: LSH + MSM per k
    if args.with_msm:
        print("Part 3 - LSH + MSM, per k: files results/lsh_msm_words_k<k>.csv")
        for k in args.msm_ks:
            a = copy.copy(args); a.rep, a.k = "words", k
            run_lsh_msm.run(a)


if __name__ == "__main__":
    main()
