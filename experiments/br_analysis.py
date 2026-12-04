"""Failure / sensitivity analysis of LSH + MSM per (b, r).

For every representation, bootstrap (test products) and (b, r) setting, every true
duplicate pair (same gold label, see src.evaluation.gold_label) is put in exactly one
category:

  found          - LSH candidate and clustered by MSM
  MSM miss       - LSH candidate, but MSM did not put the two products in one cluster
  LSH miss, J>=t - not a candidate although its exact Jaccard similarity is at least the
                   LSH threshold t = (1/b)^(1/r): bad luck in the banding (the S-curve
                   is not a step function)
  LSH miss, J<t  - not a candidate, and its Jaccard similarity is below t: the
                   representation makes the two listings look too different for this t
  same shop      - both listings come from the same shop; MSM gives the pair infinite
                   distance, so it is never clustered (it may still be an LSH candidate)

LSH false positives (candidate pairs that are not duplicates) and MSM false positives
(clustered pairs that are not duplicates) are counted as well.

Nothing is re-tuned: MSM uses the parameters that run_lsh_msm.py selected on the
training products for the same bootstrap and (b, r) (results/lsh_msm_<rep>.csv), so
run run_lsh_msm.py for every representation first. The F1 recomputed here is checked
against that file.

Also written: the empirical share of pairs that became candidates per Jaccard bin
(bootstrap 0), to compare with the theoretical S-curve 1 - (1 - s^r)^b, and the
Jaccard distribution of duplicate and non-duplicate cross-shop pairs.

    python br_analysis.py                         # shingles (k = 7, and with the DF filter), MSMP, MSMP+
    python br_analysis.py --reps words msmpplus   # a subset

words_dfauto = shingles with the DF filter, k and θ per bootstrap as in the main results
(results/tuning_words_kauto_dfauto_*.csv, MSM parameters from lsh_msm_words_kauto_dfauto.csv);
its signatures and exact Jaccard similarities are computed per bootstrap. Its Jaccard
distribution is pooled over the bootstraps (the filter depends on the training listings).
Also written: br_jaccard_stats.csv (median Jaccard of duplicate / non-duplicate cross-shop pairs,
share of non-duplicate pairs with Jaccard 0).
"""
import csv
from multiprocessing import Pool
import os

import numpy as np
from common import BOOTSTRAP_SEED, RESULTS, gold_suffix, parse_args, settings_for
from lsh_setup import candidates, signatures_for
from scipy import sparse

from src.evaluation import make_splits, clusters_to_pairs, f1_score, gold_label, true_pairs
from src.lsh import represent_all, s_curve, threshold
from src.msm import cluster, msm_similarity
from src.pipeline import _selection, all_components, load

CATEGORIES = ["found", "MSM miss", "LSH miss, J>=t", "LSH miss, J<t", "same shop"]
BINS = np.linspace(0, 1, 21)  # Jaccard bins of width 0.05


def extra(p):
    p.add_argument("--reps", nargs="+", default=["words", "words_dfauto", "msmp", "msmpplus"],
                   help="representations to analyse (default: words, words_dfauto, msmp, msmpplus)")


DF_TAG = "words_kauto_dfauto"


def df_tuning(n_bootstraps):
    """(k, θ) per bootstrap of the DF variant, as chosen in the main results."""
    from src.evaluation import bootstrap_mode
    path = os.path.join(RESULTS, f"tuning_{DF_TAG}_{bootstrap_mode()}_{n_bootstraps}bs.csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run  python run_lsh_msm.py --rep words --k auto "
                         f"--df-filter auto  first")
    with open(path) as fh:
        return [(int(r["k"]), float(r["theta"])) for r in csv.DictReader(fh)]


def df_sets(P, train, k, theta):
    from src.rules import apply_df_filter
    return apply_df_filter(represent_all(P, "words", k), train, theta)


def jaccard_matrix(sets):
    """Exact Jaccard similarity of every pair of products (dense N x N)."""
    vocab = {t: i for i, t in enumerate(sorted(set().union(*sets)))}
    rows = np.repeat(np.arange(len(sets)), [len(s) for s in sets])
    cols = np.fromiter((vocab[t] for s in sets for t in s), dtype=np.int64)
    X = sparse.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(sets), len(vocab)))
    inter = (X @ X.T).toarray()
    size = np.asarray(X.sum(axis=1)).ravel()
    return inter / (size[:, None] + size[None, :] - inter)


def tag_of(rep, k):
    if rep == "words_dfauto":
        return DF_TAG + gold_suffix()
    return (rep if rep in ("msmp", "msmpplus") else f"{rep}_k{k}") + gold_suffix()


def tuned_params(rep_tag):
    path = os.path.join(RESULTS, f"lsh_msm_{rep_tag}.csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run  python run_lsh_msm.py --rep ...  first")
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            out[(int(row["bootstrap"]), int(row["b"]), int(row["r"]))] = row
    return out


_S = {}


def _init(rep, k, n, bootstraps):
    """Worker state: data, MSM components, signatures, exact Jaccard and tuned parameters."""
    P, valid, keys = load()
    rep_tag = tag_of(rep, k)
    params = tuned_params(rep_tag)
    _S.update(P=P, valid=valid, keys=keys, shops=np.array([p.shop for p in P]), rep_tag=rep_tag,
              params=params, n=n, rep=rep, per_bs={},
              comps=all_components(P, valid, sorted({float(v["gamma"]) for v in params.values()})))
    if rep == "words_dfauto":   # per bootstrap, see _bootstrap_state
        _S.update(tuning=df_tuning(bootstraps),
                  splits=make_splits(P, bootstraps, BOOTSTRAP_SEED))
    else:
        _S.update(sig=signatures_for(P, rep, k, n), J=jaccard_matrix(represent_all(P, rep, k)))


def _bootstrap_state(bs):
    """Signatures and exact Jaccard of this bootstrap (DF variant: filter fitted on its
    training listings with its k and θ); the last bootstrap is cached."""
    if _S["rep"] != "words_dfauto":
        return _S["sig"], _S["J"]
    if bs not in _S["per_bs"]:
        from common import MINHASH_SEED
        from src.lsh import MinHasher
        k, theta = _S["tuning"][bs]
        sets = df_sets(_S["P"], _S["splits"][bs][0], k, theta)
        _S["per_bs"] = {bs: (MinHasher(_S["n"], MINHASH_SEED).signatures(sets), jaccard_matrix(sets))}
    return _S["per_bs"][bs]


def one_job(job):
    """Failure categories of one (b, r) on the test set of one bootstrap (+ S-curve if bs == 0)."""
    bs, b, r, test = job
    P, valid, keys, shops = _S["P"], _S["valid"], _S["keys"], _S["shops"]
    sig, J = _bootstrap_state(bs)
    N, t = len(P), threshold(b, r)
    gold = true_pairs(P, test)
    cand = candidates(sig, test, b, r, P)
    p = _S["params"][(bs, b, r)]
    # MSM on the candidate pairs with the parameters tuned on the training set
    sel = _selection(N, valid, keys, test, np.fromiter(cand, dtype=np.int64))
    dist = 1 - msm_similarity(_S["comps"][float(p["gamma"])], float(p["mu"]),
                              float(p["alpha"]), float(p["beta"]), sel)
    clusters = cluster(valid[sel, 0], valid[sel, 1], dist, set(keys[sel].tolist()), N,
                       float(p["epsilon"]))
    pred = clusters_to_pairs(clusters, N)
    f1 = f1_score(pred, gold)["F1"]

    count = dict.fromkeys(CATEGORIES, 0)
    for g in gold:
        i, j = divmod(g, N)
        if shops[i] == shops[j]:
            count["same shop"] += 1
        elif g not in cand:
            count["LSH miss, J>=t" if J[i, j] >= t else "LSH miss, J<t"] += 1
        elif g in pred:
            count["found"] += 1
        else:
            count["MSM miss"] += 1   # includes pairs separated by the different-brand rule
    n_test = len(test)
    row = {"representation": _S["rep_tag"], "bootstrap": bs, "b": b, "r": r, "t": t,
           "unused_rows": _S["n"] - b * r,
           # denominator: all n_test * (n_test - 1) / 2 pairs of test products
           "fraction": len(cand) / (n_test * (n_test - 1) // 2),
           "n_duplicates": len(gold), **{f"n {c}": v for c, v in count.items()},
           "lsh_candidates": len(cand), "lsh_fp": len(cand - gold),
           "msm_predicted": len(pred), "msm_fp": len(pred - gold), "F1": f1}

    # empirical S-curve on bootstrap 0: share of cross-shop test pairs that
    # became candidates, per exact-Jaccard bin
    curve = []
    if bs == 0:
        t_idx = np.asarray(test)
        a, c_ = np.triu_indices(len(t_idx), 1)
        pi, pj = t_idx[a], t_idx[c_]
        keep = shops[pi] != shops[pj]
        pi, pj = pi[keep], pj[keep]
        is_cand = np.isin(np.minimum(pi, pj) * N + np.maximum(pi, pj),
                          np.fromiter(cand, dtype=np.int64))
        which = np.clip(np.digitize(J[pi, pj], BINS) - 1, 0, len(BINS) - 2)
        for k_bin in range(len(BINS) - 1):
            m = which == k_bin
            if m.sum():
                mid = (BINS[k_bin] + BINS[k_bin + 1]) / 2
                curve.append({"representation": _S["rep_tag"], "b": b, "r": r,
                              "bin_mid": round(mid, 3), "pairs": int(m.sum()),
                              "empirical": is_cand[m].mean(),
                              "theory": float(s_curve(mid, b, r))})
    return row, curve, abs(f1 - float(p["F1"]))


def main():
    args = parse_args(__doc__, extra)
    P, valid, keys = load()
    N = len(P)
    shops = np.array([p.shop for p in P])
    splits = make_splits(P, args.bootstraps, BOOTSTRAP_SEED)
    settings = settings_for(args, "exact")

    rows, curve_rows, dist_rows, stat_rows = [], [], [], []
    ii, jj = np.triu_indices(N, 1)
    cross = shops[ii] != shops[jj]
    lab = [gold_label(p.model_id) for p in P]
    dup = np.array([lab[i] == lab[j] for i, j in zip(ii[cross], jj[cross])])
    for rep in args.reps:
        rep_tag = tag_of(rep, args.k)
        tuned_params(rep_tag)                       # fail early if the LSH + MSM results are missing

        # Jaccard distribution of all cross-shop pairs of the whole data set (DF variant: pooled
        # over the bootstraps, each with the filter fitted on its own training listings)
        if rep == "words_dfauto":
            tuning = df_tuning(args.bootstraps)
            js_all = [jaccard_matrix(df_sets(P, tr, *tuning[bs]))[ii[cross], jj[cross]]
                      for bs, (tr, _) in enumerate(splits)]
        else:
            js_all = [jaccard_matrix(represent_all(P, rep, args.k))[ii[cross], jj[cross]]]
        for label, mask in (("duplicate", dup), ("non-duplicate", ~dup)):
            vals = np.concatenate([js[mask] for js in js_all])
            counts, _ = np.histogram(vals, BINS)
            for lo, c in zip(BINS[:-1], counts):
                dist_rows.append({"representation": rep_tag, "pairs": label, "bin_low": round(lo, 2),
                                  "count": int(c), "share": c / len(vals)})
            stat_rows.append({"representation": rep_tag, "pairs": label, "n_pairs": int(mask.sum()),
                              "median_jaccard": float(np.median(vals)),
                              "mean_jaccard": float(np.mean(vals)),
                              "share_jaccard_0": float(np.mean(vals == 0))})

        # every (b, r, bootstrap) is an independent job: run them in parallel (bootstrap by
        # bootstrap, so a worker can reuse the per-bootstrap signatures of the DF variant)
        jobs = [(bs, b, r, test) for bs, (_, test) in enumerate(splits) for b, r in settings]
        with Pool(args.workers, initializer=_init,
                  initargs=(rep, args.k, args.n, args.bootstraps)) as pool:
            results = pool.map(one_job, jobs)
        max_f1_diff = max(x[2] for x in results)
        rep_rows = [x[0] for x in results]
        rows += rep_rows
        curve_rows += [c for x in results for c in x[1]]

        print(f"\n{rep_tag}: per (b, r), mean over {args.bootstraps} test sets "
              f"(shares of the true duplicate pairs)")
        print("    b   r unused    t   fraction | " + " | ".join(f"{c:>14s}" for c in CATEGORIES)
              + " |  LSH FP   MSM FP     F1")
        for b, r in settings:
            per_bs = [x for x in rep_rows if x["b"] == b and x["r"] == r]
            t = threshold(b, r)
            tot = sum(x["n_duplicates"] for x in per_bs)
            shares = [sum(x[f"n {c}"] for x in per_bs) / tot for c in CATEGORIES]
            mean = lambda c: np.mean([x[c] for x in per_bs])
            print(f"  {b:3d} {r:3d}   {args.n - b * r:3d}   {t:.2f}   {mean('fraction'):.4f}  | "
                  + " | ".join(f"{s:14.3f}" for s in shares)
                  + f" | {mean('lsh_fp'):7.0f}  {mean('msm_fp'):6.1f}  {mean('F1'):.3f}", flush=True)
        print(f"  check: largest |F1 here - F1 in lsh_msm_{rep_tag}.csv| = {max_f1_diff:.2e}")

    def write(name, data):
        name = name.replace(".csv", f"{gold_suffix()}.csv")
        with open(os.path.join(RESULTS, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader(); w.writerows(data)

    write("br_failure.csv", rows)
    write("br_scurve.csv", curve_rows)
    write("br_jaccard.csv", dist_rows)
    write("br_jaccard_stats.csv", stat_rows)

    # summary: shares of the duplicate pairs per category, mean over the bootstraps
    summary = []
    for rep in args.reps:
        rep_tag = tag_of(rep, args.k)
        for b, r in settings:
            sub = [x for x in rows if x["representation"] == rep_tag and x["b"] == b and x["r"] == r]
            tot = sum(x["n_duplicates"] for x in sub)
            summary.append({"representation": rep_tag, "b": b, "r": r, "t": sub[0]["t"],
                            "unused_rows": sub[0]["unused_rows"],
                            "fraction": np.mean([x["fraction"] for x in sub]),
                            **{c: sum(x[f"n {c}"] for x in sub) / tot for c in CATEGORIES},
                            "lsh_fp": np.mean([x["lsh_fp"] for x in sub]),
                            "msm_fp": np.mean([x["msm_fp"] for x in sub]),
                            "F1": np.mean([x["F1"] for x in sub])})
    write("br_failure_summary.csv", summary)

    # LaTeX table (booktabs)
    os.makedirs(os.path.join(os.path.dirname(RESULTS), "tables"), exist_ok=True)
    names = {f"words_k7{gold_suffix()}": "LSH (shingles)", f"msmpplus{gold_suffix()}": "MSMP+",
             f"msmp{gold_suffix()}": "MSMP", f"{DF_TAG}{gold_suffix()}": "LSH (shingles, DF)"}
    lines = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
             r"Method & $(b,r)$ & $t$ & Fraction & Found & MSM miss & LSH miss $J\geq t$ "
             r"& LSH miss $J<t$ & Same shop & $F_1$ \\", r"\midrule"]
    for k, s in enumerate(summary):
        if k > 0 and s["representation"] != summary[k - 1]["representation"]:
            lines.append(r"\midrule")   # one block per representation
        lines.append(f"{names.get(s['representation'], s['representation'])} & ({s['b']}, {s['r']}) & "
                     f"{s['t']:.2f} & {s['fraction']:.4f} & "
                     + " & ".join(f"{s[c]:.2f}" for c in CATEGORIES) + f" & {s['F1']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(os.path.dirname(RESULTS), "tables", f"br_failure{gold_suffix()}.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nwritten: results/br_failure.csv, br_failure_summary.csv, br_scurve.csv, "
          "br_jaccard.csv, tables/br_failure.tex")


if __name__ == "__main__":
    main()
