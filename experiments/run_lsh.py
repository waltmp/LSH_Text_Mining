"""LSH only. PQ, PC, F1* and fraction of comparisons per (b, r).

Measured on the test products of every bootstrap.

    python run_lsh.py --rep words --k auto                    # shingles, k per bootstrap
    python run_lsh.py --rep words --k auto --df-filter auto   # with the DF filter
    python run_lsh.py --rep msmp                              # MSMP
    python run_lsh.py --rep msmpplus                          # MSMP+
"""
import csv
import os

import numpy as np
from common import RESULTS, parse_args, settings_for, splits_for, tag
import lsh_setup
from lsh_setup import candidates, representation_per_bootstrap, signatures_for

from src.evaluation import lsh_metrics, true_pairs
from src.lsh import threshold
from src.pipeline import load


def run(args, verbose=True):
    products = load()[0]
    splits = splits_for(products, args)
    reps = representation_per_bootstrap(products, splits, args)   # (k, θ) per bootstrap
    settings = settings_for(args, "targets")
    rows, sig, last = [], None, None
    for bs, (train, test) in enumerate(splits):
        k, theta = reps[bs]
        if sig is None or theta is not None or (k, theta) != last:
            # the DF filter is fitted on the training listings of this bootstrap
            sig = signatures_for(products, args.rep, k, args.n, train, theta)
            last = (k, theta)
        gold = true_pairs(products, test)
        for b, r in settings:
            m = lsh_metrics(candidates(sig, test, b, r, products), gold, len(test))
            m["n_lsh_candidates"] = lsh_setup.LAST["n_lsh"]   # before --sig-check / --constraint-lsh
            rows.append({"representation": tag(args), "bootstrap": bs, "k": k,
                         "theta": "" if theta is None else theta, "b": b, "r": r,
                         "t": threshold(b, r), "unused_rows": args.n - b * r, **m})
    path = os.path.join(RESULTS, f"lsh_{tag(args)}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    if verbose:
        print(f"LSH, representation {tag(args)}, {args.bootstraps} bootstraps -> {path}")
        print("    b    r     t   fraction     PQ     PC    F1*")
        for b, r in settings:
            sub = [x for x in rows if x["b"] == b and x["r"] == r]
            avg = {c: np.mean([x[c] for x in sub]) for c in ("fraction", "PQ", "PC", "F1star")}
            print(f"  {b:3d}  {r:3d}  {threshold(b, r):.2f}   {avg['fraction']:.4f}  {avg['PQ']:.3f}  "
                  f"{avg['PC']:.3f}  {avg['F1star']:.3f}")
    return rows


if __name__ == "__main__":
    run(parse_args(__doc__))
