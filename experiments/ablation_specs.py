"""Ablation: should the key-value pairs (specs) go into the LSH representation?

Compares, with exact Jaccard (no LSH noise), the pair completeness at fixed budgets
for word shingles of: the title only (ours), the spec values only, and both.

    python ablation_specs.py --k 7
"""
import csv
import os

import numpy as np
from common import BOOTSTRAP_SEED, RESULTS, gold_suffix, parse_args
from exact_jaccard import BUDGETS, pc_at_budgets

from src.data import load_products
from src.evaluation import make_splits, true_pairs
from src.lsh import word_shingles
from src.pipeline import DATA


def main():
    args = parse_args(__doc__)
    products = load_products(DATA)
    N = len(products)
    shops = [p.shop for p in products]
    values = lambda p: " ".join(p.cfeatures.values())
    variants = {
        "title only": [word_shingles(p.ctitle, args.k) for p in products],
        "spec values only": [word_shingles(values(p), args.k) for p in products],
        "title + spec values": [word_shingles(p.ctitle, args.k) | word_shingles(values(p), args.k)
                                for p in products],
    }
    splits = make_splits(products, args.bootstraps, BOOTSTRAP_SEED)
    rows = []
    for name, sets in variants.items():
        for bs, (train, _) in enumerate(splits):
            pcs = pc_at_budgets(sets, train, shops, true_pairs(products, train), N)
            rows.append({"variant": name, "bootstrap": bs, **{f"PC@{f:g}": v for f, v in pcs.items()}})
    with open(os.path.join(RESULTS, f"ablation_specs{gold_suffix()}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"PC at a fixed share of compared pairs (k = {args.k}, training sets, exact Jaccard)")
    print("  variant                " + "  ".join(f"{100 * f:>5.1f}%" for f in BUDGETS))
    for name in variants:
        sub = [r for r in rows if r["variant"] == name]
        print(f"  {name:22s} " + "  ".join(f"{np.mean([r[f'PC@{f:g}'] for r in sub]):6.3f}" for f in BUDGETS))


if __name__ == "__main__":
    main()
