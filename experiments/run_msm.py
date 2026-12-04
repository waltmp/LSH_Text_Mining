"""MSM without LSH (all pairs compared, fraction of comparisons = 1).

Protocol of the MSM paper: bootstraps with ~63% training data, a grid search on the
training products (maximising F1) over gamma, alpha, mu and epsilon (beta = 0 fixed), and
evaluation on the out-of-sample test products.

    python run_msm.py                     # 20 bootstraps -> results/msm.csv
    python run_msm.py --conflict ignore   # paper's TMWM: conflict -> titleSim -1 (title ignored)
                                          #   -> results/msm_conflict_ignore.csv
    python run_msm.py --cleaning basic    # only the MSM paper's cleaning (no diag removal,
                                          #   no unit normalisation) -> results/msm_cleaning_basic.csv
"""
import csv
import os
from multiprocessing import Pool

import numpy as np
from common import RESULTS, gold_suffix, parse_args, splits_for

from src.evaluation import true_pairs
from src.pipeline import all_components, load, run_msm, tune_msm

_S = {}


def _configure(conflict, cleaning):
    """Set the MSM variant (called in the main process and in every worker)."""
    import src.data as data
    import src.msm as msm
    msm.CONFLICT_TITLE_SIM = -1.0 if conflict == "ignore" else 0.0
    if cleaning == "basic":
        data.CLEANING.update(drop_diag=False, norm_units=False)


def out_name(args):
    name = "msm"
    if args.conflict != "zero":
        name += f"_conflict_{args.conflict}"
    if args.cleaning != "full":
        name += f"_cleaning_{args.cleaning}"
    return name + gold_suffix() + ".csv"


def extra(p):
    p.add_argument("--conflict", choices=["zero", "ignore"], default="zero",
                   help="titleSim for conflicting title model words: zero (ours) or "
                        "ignore (-1, title ignored, as in the MSM paper)")
    p.add_argument("--cleaning", choices=["full", "basic"], default="full",
                   help="full (ours: + diag removal and unit normalisation) or basic "
                        "(MSM paper only: lower case, commas/slashes, white space)")


def _init(conflict="zero", cleaning="full"):
    _configure(conflict, cleaning)
    products, valid, keys = load()
    _S.update(products=products, valid=valid, keys=keys, comps=all_components(products, valid))


def one_bootstrap(job):
    bs, train, test = job
    P, valid, keys, comps = _S["products"], _S["valid"], _S["keys"], _S["comps"]
    g_train, g_test = true_pairs(P, train), true_pairs(P, test)
    f1_train, params = tune_msm(P, valid, keys, comps, train, g_train)
    res = run_msm(len(P), valid, keys, comps, test, g_test, params)
    print(f"  bootstrap {bs}: train F1 {f1_train:.3f} | test F1 {res['F1']:.3f} "
          f"(P {res['precision']:.3f}, R {res['recall']:.3f})", flush=True)
    return {"bootstrap": bs, **{k: float(v) for k, v in params.items()},
            "train_F1": f1_train, **res, "fraction": 1.0}


def main():
    args = parse_args(__doc__, extra)
    _init(args.conflict, args.cleaning)  # fills the component cache once before the workers start
    N = len(_S["products"])
    jobs = [(bs, tr, te) for bs, (tr, te) in enumerate(splits_for(_S["products"], args))]
    print(f"MSM on all pairs, {args.bootstraps} bootstraps, conflict={args.conflict}, "
          f"cleaning={args.cleaning}")
    with Pool(args.workers, initializer=_init, initargs=(args.conflict, args.cleaning)) as pool:
        rows = sorted(pool.map(one_bootstrap, jobs), key=lambda r: r["bootstrap"])
    f1 = [r["F1"] for r in rows]
    print(f"MSM test F1 = {np.mean(f1):.3f} +/- {np.std(f1):.3f} | train F1 = "
          f"{np.mean([r['train_F1'] for r in rows]):.3f}")
    path = os.path.join(RESULTS, out_name(args))
    print("->", path)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
