"""Statistics of the bootstrap splits: listings and duplicate pairs in train and test.

Writes <results>/bootstrap_stats.csv with one row per bootstrap for the bootstrap in use
(--bootstrap, default stratified) and, with --compare, also for the other one.

    python bootstrap_stats.py --compare
"""
import csv
import os

import numpy as np
from common import BOOTSTRAP_SEED, RESULTS, parse_args

from src.evaluation import BOOTSTRAP_MODES, gold_label, make_splits, n_pairs, true_pairs
from src.pipeline import load


def stats(products, splits, mode):
    rows = []
    for bs, (train, test) in enumerate(splits):
        row = {"bootstrap_method": mode, "bootstrap": bs}
        for part, idx in (("train", train), ("test", test)):
            d = len(true_pairs(products, idx))
            row.update({f"{part}_listings": len(idx),
                        f"{part}_products": len({gold_label(products[i].model_id) for i in idx}),
                        f"{part}_dup_pairs": d,
                        f"{part}_dup_fraction": d / n_pairs(len(idx))})
        rows.append(row)
    return rows


def extra(p):
    p.add_argument("--compare", action="store_true", help="also the other bootstrap method")


def main():
    args = parse_args(__doc__, extra)
    products = load()[0]
    modes = BOOTSTRAP_MODES if args.compare else (args.bootstrap,)
    rows = []
    for mode in modes:
        rows += stats(products, make_splits(products, args.bootstraps, BOOTSTRAP_SEED, mode), mode)
    path = os.path.join(RESULTS, "bootstrap_stats.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for mode in modes:
        sub = [r for r in rows if r["bootstrap_method"] == mode]
        print(f"{mode:10s} " + "  ".join(
            f"{c} {np.mean([r[c] for r in sub]):.4g} (sd {np.std([r[c] for r in sub]):.3g})"
            for c in ("train_listings", "test_listings", "train_dup_pairs", "test_dup_pairs",
                      "test_dup_fraction")))
    print("->", path)


if __name__ == "__main__":
    main()
