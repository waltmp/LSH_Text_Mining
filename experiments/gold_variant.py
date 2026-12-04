"""Gold standard comparison: exact modelIDs vs normalised modelIDs (the primary gold standard).

normalised: modelIDs equal after lower-casing and removing all non-alphanumeric characters
            (LC-60LE550U = LC60LE550U); suffix variants (UN46EH5300 vs UN46EH5300FXZA) stay
            different. exact: verbatim modelIDs. modelIDs are used for evaluation/tuning only.

Needs both result sets: the default files (normalised gold) and the *_goldexact.csv files
(run the experiments with --gold exact). Each run is tuned AND evaluated on its own gold.

1. Table tables/gold_standard.tex: test F1 under both gold standards for MSM on all pairs,
   each method's best TRAIN-selected (b, r), and matched fractions ~0.5/1/2.5/5%.
2. Dash/case pairs (exact labels differ, normalised labels equal, different shops): how many
   occur in the test sets and how many each method finds at its train-selected setting
   (normalised run, stored tuned parameters; no re-tuning).

    python gold_variant.py
"""
import collections
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd
from common import BOOTSTRAP_SEED, N_BOOTSTRAPS, RESULTS, ROOT

METHODS = [("LSH (shingles)", "words", "lsh_msm_words_k7"), ("MSMP", "msmp", "lsh_msm_msmp"),
           ("MSMP+", "msmpplus", "lsh_msm_msmpplus")]
TARGETS = (0.005, 0.01, 0.025, 0.05)
S = {}


def se(x):
    return np.std(x, ddof=1) / np.sqrt(len(x))


def read(name, gold):
    return pd.read_csv(os.path.join(RESULTS, name + ("_goldexact" if gold == "exact" else "") + ".csv"))


def best_train(d):
    g = d.groupby(["b", "r"]).agg(train=("train_F1", "mean"), test=("F1", "mean"), frac=("fraction", "mean"))
    return g["train"].idxmax(), g


def closest(g, target):
    return (np.log(g["frac"]) - np.log(target)).abs().idxmin()


def cell(d, br, msm):
    sub = d[(d.b == br[0]) & (d.r == br[1])].set_index("bootstrap")
    diff = (sub["F1"] - msm.set_index("bootstrap")["F1"]).dropna()
    return {"br": f"({br[0]}, {br[1]})", "frac": sub["fraction"].mean(), "F1": sub["F1"].mean(),
            "se": se(sub["F1"]), "diff": diff.mean(), "diff_se": se(diff), "wins": int((diff > 0).sum())}


def table():
    rows = []
    msm = {g: read("msm", g) for g in ("exact", "normalised")}
    rows.append({"row": "MSM, all pairs", "method": "MSM", **{
        f"{g}_{k}": v for g in msm for k, v in
        {"br": "-", "frac": 1.0, "F1": msm[g]["F1"].mean(), "se": se(msm[g]["F1"]),
         "diff": 0.0, "diff_se": 0.0, "wins": 0}.items()}})
    for label, _, f in METHODS:
        for sel in ["train"] + list(TARGETS):
            row = {"row": "best on train" if sel == "train" else f"~{sel:.1%}", "method": label}
            for g in ("exact", "normalised"):
                d = read(f, g)
                br, grid = best_train(d)
                if sel != "train":
                    br = closest(grid, sel)
                row.update({f"{g}_{k}": v for k, v in cell(d, br, msm[g]).items()})
            rows.append(row)
    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(t.round(4).to_string(index=False))

    lines = [r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r" & & \multicolumn{3}{c}{Exact modelID} & \multicolumn{3}{c}{Normalised modelID} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
             r"Method & Setting & $(b,r)$ & Fraction & F1 (s.e.) & $(b,r)$ & Fraction & F1 (s.e.) \\",
             r"\midrule"]
    last = None
    for _, x in t.iterrows():
        if last is not None and x["method"] != last:
            lines.append(r"\midrule")
        last = x["method"]
        cells = [f"{x[f'{g}_br']} & {x[f'{g}_frac']:.4f} & {x[f'{g}_F1']:.3f} ({x[f'{g}_se']:.3f})"
                 for g in ("exact", "normalised")]
        lines.append(f"{x['method']} & {x['row'].replace('%', chr(92) + '%')} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
    with open(os.path.join(ROOT, "tables", "gold_standard.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    t.to_csv(os.path.join(RESULTS, "gold_standard.csv"), index=False)
    print("-> tables/gold_standard.tex, results/gold_standard.csv")


# ------------------------------------------------------------------ dash/case pairs
def _init():
    from lsh_setup import signatures_for
    from src.evaluation import make_splits
    from src.pipeline import all_components, load
    P, valid, keys = load()
    S.update(P=P, valid=valid, keys=keys, splits=make_splits(P, N_BOOTSTRAPS, BOOTSTRAP_SEED),
             comps=all_components(P, valid, [0.5, 0.6, 0.7, 0.8, 0.9]),
             sigs={rep: signatures_for(P, rep, 7, 600) for _, rep, _ in METHODS})


def _job(args):
    from lsh_setup import candidates
    from src.evaluation import clusters_to_pairs, gold_label, true_pairs
    from src.msm import cluster, msm_similarity
    from src.pipeline import _selection
    name, rep, br, bs, p = args
    P, valid, keys = S["P"], S["valid"], S["keys"]
    N = len(P)
    test = S["splits"][bs][1]
    cand = None if rep is None else np.fromiter(candidates(S["sigs"][rep], test, br[0], br[1], P), dtype=np.int64)
    sel = _selection(N, valid, keys, test, cand)
    dist = 1 - msm_similarity(S["comps"][p["gamma"]], p["mu"], p["alpha"], p["beta"], sel)
    pred = clusters_to_pairs(cluster(valid[sel, 0], valid[sel, 1], dist, set(keys[sel].tolist()), N,
                                     p["epsilon"]), N)
    norm, exact = true_pairs(P, test, "normalised"), true_pairs(P, test, "exact")
    shops = [x.shop for x in P]
    dash = {k for k in norm - exact if shops[k // N] != shops[k % N]}
    return {"method": name, "bootstrap": bs, "dash_case_pairs": len(dash), "found": len(pred & dash),
            "candidates": len(dash) if cand is None else len(dash & set(cand.tolist())),
            "F1_norm": _f1(pred, norm), "F1_exact_same_pred": _f1(pred, exact), "F1_stored": p["F1"]}


def _f1(pred, gold):
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def dash_pairs():
    jobs = []
    msm = read("msm", "normalised")
    for _, x in msm.iterrows():
        jobs.append(("MSM, all pairs", None, None, int(x.bootstrap), x.to_dict()))
    for label, rep, f in METHODS:
        d = read(f, "normalised")
        br, _ = best_train(d)
        for _, x in d[(d.b == br[0]) & (d.r == br[1])].iterrows():
            jobs.append((f"{label} {br}", rep, br, int(x.bootstrap), x.to_dict()))
    with Pool(int(os.environ.get("TV_WORKERS", os.cpu_count())), initializer=_init) as pool:
        res = pd.DataFrame(pool.map(_job, jobs))
    assert (res.F1_norm - res.F1_stored).abs().max() < 1e-9, "recomputed F1 differs from stored F1"
    g = res.groupby("method", sort=False).agg(dash_case_pairs=("dash_case_pairs", "sum"),
                                               LSH_candidates=("candidates", "sum"), found=("found", "sum"),
                                               F1_norm=("F1_norm", "mean"),
                                               F1_exact_same_pred=("F1_exact_same_pred", "mean"))
    print("\nDash/case pairs in the 20 test sets (normalised run, train-selected settings):")
    print(g.round(4).to_string())
    g.to_csv(os.path.join(RESULTS, "gold_dash_case_pairs.csv"))


if __name__ == "__main__":
    table()
    dash_pairs()
