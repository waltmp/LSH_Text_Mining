"""LSH preselection followed by MSM. F1 (and PQ, PC, F1*) per (b, r).

For every bootstrap and every (b, r): LSH is applied to the training products,
MSM's parameters are tuned on the resulting candidate pairs (LSH_GRID), and the
tuned method is evaluated on the test products (LSH on the test products, then MSM).
Non-candidate pairs get infinite distance in MSM.

    python run_lsh_msm.py --rep words --k auto                    # shingles, k per bootstrap
    python run_lsh_msm.py --rep words --k auto --df-filter auto   # with the DF filter
    python run_lsh_msm.py --rep words --k auto --df-filter auto --sig-check
    python run_lsh_msm.py --rep msmp                              # MSMP
    python run_lsh_msm.py --rep msmpplus                          # MSMP+
    python run_lsh_msm.py --rep words --k auto --df-filter tune   # θ tuned on training F1 (not used in the results)

With --df-filter tune the DF threshold θ is one more tuning parameter: for every bootstrap and
(b, r), LSH + MSM is tuned on the training listings for every θ in THETA_F1_GRID, and the θ
(with its MSM parameters) of the highest training F1 is evaluated on the test listings. The
LSH measures at the chosen θ are also written to lsh_<tag>.csv (16 settings, b * r = n).
"""
import csv
import os
from multiprocessing import Pool

import numpy as np
from common import RESULTS, parse_args, settings_for, splits_for, tag
import lsh_setup
from lsh_setup import candidates, representation_per_bootstrap, signatures_for

from src.evaluation import lsh_metrics, true_pairs
from src.lsh import threshold
from src.pipeline import LSH_GRID, all_components, load, run_msm, tune_msm

_S = {}
THETA_F1_GRID = (0.02, 0.03, 0.05, 0.10, 0.15, 0.20, 0.30)


def _init(rep, k, n):
    products, valid, keys = load()
    _S.update(products=products, valid=valid, keys=keys,
              comps=all_components(products, valid, LSH_GRID["gamma"]),
              rep=rep, n=n, sigs={})


def _sig(bs, train, k, theta):
    """Signatures for this bootstrap's (k, θ); the DF filter is fitted on its training listings.
    Only the last signatures are kept (the jobs come bootstrap by bootstrap)."""
    key = (k, theta) if theta is None else (bs, k, theta)
    if key not in _S["sigs"]:
        _S["sigs"] = {key: signatures_for(_S["products"], _S["rep"], k, _S["n"], train, theta)}
    return _S["sigs"][key]


def _sigs_tune(bs, train, k):
    """Signatures for every θ of THETA_F1_GRID (DF filter fitted on this bootstrap's training)."""
    key = ("tune", bs, k)
    if key not in _S["sigs"]:
        _S["sigs"] = {key: {th: signatures_for(_S["products"], _S["rep"], k, _S["n"], train, th)
                            for th in THETA_F1_GRID}}
    return _S["sigs"][key]


def one_job(job):
    bs, b, r, train, test, k, theta = job
    P, valid, keys, comps = _S["products"], _S["valid"], _S["keys"], _S["comps"]
    N = len(P)
    g_train, g_test = true_pairs(P, train), true_pairs(P, test)
    per_theta = ""
    if theta == "tune":
        # θ is tuned like the MSM parameters: highest training F1, training listings only
        best = None
        for th, sig_th in _sigs_tune(bs, train, k).items():
            c_tr = np.fromiter(candidates(sig_th, train, b, r, P), dtype=np.int64)
            f1_th, params_th = tune_msm(P, valid, keys, comps, train, g_train, c_tr, LSH_GRID)
            per_theta += f"{th:g}:{f1_th:.4f};"
            if best is None or f1_th > best[0]:
                best = (f1_th, params_th, th)
        f1_train, params, theta = best
        sig = _sigs_tune(bs, train, k)[theta]
        c_test_set = candidates(sig, test, b, r, P)
        n_lsh = lsh_setup.LAST["n_lsh"]
    else:
        sig = _sig(bs, train, k, theta)
        c_train = np.fromiter(candidates(sig, train, b, r, P), dtype=np.int64)
        c_test_set = candidates(sig, test, b, r, P)
        n_lsh = lsh_setup.LAST["n_lsh"]   # before --sig-check / --constraint-lsh
        f1_train, params = tune_msm(P, valid, keys, comps, train, g_train, c_train, LSH_GRID)
    res = run_msm(N, valid, keys, comps, test, g_test, params,
                  np.fromiter(c_test_set, dtype=np.int64))
    lm = lsh_metrics(c_test_set, g_test, len(test))
    lm["n_lsh_candidates"] = n_lsh
    return {"bootstrap": bs, "k": k, "theta": "" if theta is None else theta,
            "b": b, "r": r, "t": threshold(b, r), "unused_rows": sig.shape[0] - b * r,
            **{k_: float(v) for k_, v in params.items()},
            "train_F1": f1_train, "train_F1_per_theta": per_theta, **res, **lm}


def run(args, verbose=True):
    products, _, _ = load()
    N = len(products)
    splits = splits_for(products, args)
    settings = settings_for(args, "exact")
    reps = representation_per_bootstrap(products, splits, args)   # (k, θ) per bootstrap
    jobs = [(bs, b, r, tr, te, *reps[bs])
            for bs, (tr, te) in enumerate(splits) for b, r in settings]
    if verbose:
        print(f"LSH + MSM, representation {tag(args)}, {args.bootstraps} bootstraps, "
              f"{len(settings)} (b, r) settings")
    with Pool(args.workers, initializer=_init, initargs=(args.rep, args.k, args.n)) as pool:
        rows = pool.map(one_job, jobs)
    for row in rows:
        row["representation"] = tag(args)
    path = os.path.join(RESULTS, f"lsh_msm_{tag(args)}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    if rows[0]["train_F1_per_theta"]:
        # LSH measures at the θ chosen per bootstrap and (b, r), for the PC / PQ / F1* panels
        cols = ["representation", "bootstrap", "k", "theta", "b", "r", "t", "unused_rows",
                "PQ", "PC", "F1star", "fraction", "n_candidates", "n_lsh_candidates"]
        with open(os.path.join(RESULTS, f"lsh_{tag(args)}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader(); w.writerows(rows)
    if verbose:
        print("    b    r     t   fraction     PC     F1   -> " + path)
        for b, r in settings:
            sub = [x for x in rows if x["b"] == b and x["r"] == r]
            print(f"  {b:3d}  {r:3d}  {threshold(b, r):.2f}   {np.mean([x['fraction'] for x in sub]):.4f}  "
                  f"{np.mean([x['PC'] for x in sub]):.3f}  {np.mean([x['F1'] for x in sub]):.3f}")
    return rows


if __name__ == "__main__":
    run(parse_args(__doc__))
