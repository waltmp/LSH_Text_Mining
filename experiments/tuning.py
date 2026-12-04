"""Representation settings tuned per bootstrap on that bootstrap's TRAINING listings only.

With --k auto (shingles only) and/or --df-filter auto, the shingle length k and the DF
threshold θ are chosen for every bootstrap separately: the (k, θ) whose exact-Jaccard ranking
of the training pairs gives the highest pair completeness, averaged over budgets of 0.5, 1,
2.5 and 5% of the pairs (the region where LSH + MSM operates). Test listings never influence
the choice. The choices are written to <results>/tuning_<tag>.csv.

Exact Jaccard isolates the representation from MinHash / banding noise, so the choice does not
depend on the (b, r) setting.
"""
import csv
import os
from multiprocessing import Pool

import numpy as np
from exact_jaccard import pc_at_budgets

from src.evaluation import true_pairs
from src.lsh import represent_all
from src.rules import apply_df_filter

K_GRID = (5, 6, 7, 8, 9)
THETA_GRID = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
BUDGETS = (0.005, 0.01, 0.025, 0.05)

_S = {}


def _init(products):
    _S["products"] = products


def _one(job):
    bs, train, rep, ks, thetas = job
    P = _S["products"]
    N = len(P)
    shops = [p.shop for p in P]
    gold = true_pairs(P, train)
    best = None
    for k in ks:
        base = represent_all(P, rep, k)
        for th in thetas:
            sets = base if th is None else apply_df_filter(base, train, th)
            pc = pc_at_budgets(sets, train, shops, gold, N, BUDGETS)
            score = float(np.mean(list(pc.values())))
            if best is None or score > best["score"] + 1e-12:
                best = {"bootstrap": bs, "k": k, "theta": th, "score": score,
                        **{f"PC@{b}": v for b, v in pc.items()}}
    return best


def per_bootstrap(products, splits, rep, k_arg, theta_arg, workers, out_path=None):
    """[(k, θ)] per bootstrap. k_arg: int or 'auto'; theta_arg: float, None or 'auto'."""
    ks = K_GRID if (k_arg == "auto" and rep == "words") else (7 if k_arg == "auto" else int(k_arg),)
    thetas = THETA_GRID if theta_arg == "auto" else (theta_arg,)
    if len(ks) == 1 and len(thetas) == 1:
        return [(ks[0], thetas[0])] * len(splits)
    # cached: every variant with the same representation and splits uses the same choices
    if out_path and os.path.exists(out_path):
        with open(out_path) as f:
            rows = list(csv.DictReader(f))
        if len(rows) == len(splits):
            print(f"tuned (k, theta) per bootstrap <- {out_path} (cached)", flush=True)
            return [(int(r["k"]), None if r["theta"] in ("", "None") else float(r["theta"]))
                    for r in rows]
    jobs = [(bs, tr, rep, ks, thetas) for bs, (tr, _) in enumerate(splits)]
    with Pool(workers, initializer=_init, initargs=(products,)) as pool:
        rows = pool.map(_one, jobs)
    if out_path:
        with open(out_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print(f"tuned (k, theta) per bootstrap -> {out_path}: " +
              ", ".join(f"{r['k']}/{r['theta']}" for r in rows), flush=True)
    return [(r["k"], r["theta"]) for r in rows]
