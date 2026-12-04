"""All numbers for the paper text in one place (prints them; writes results/paper_numbers.txt).

Uses the result files of the final runs (stratified bootstraps, k and θ tuned per bootstrap on
training PC). Every choice is made on training data: the (b, r) of a method is chosen per
bootstrap on training F1 (selected_results.py).

    python paper_numbers.py
"""
import io
import os
import sys
from collections import Counter
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BOOTSTRAP_SEED, RESULTS, ROOT  # noqa: E402
from exact_jaccard import pc_at_budgets  # noqa: E402

from src.evaluation import gold_label, make_splits, n_pairs, true_pairs  # noqa: E402
from src.lsh import represent_all  # noqa: E402
from src.pipeline import _base_valid, load  # noqa: E402
from src.rules import apply_df_filter, diag_conflicts  # noqa: E402

LSH = [("words_kauto", "LSH (shingles)"), ("words_kauto_dfauto", "LSH (shingles, DF)"),
       ("msmp", "MSMP"), ("msmp_dfauto", "MSMP (DF)"), ("msmpplus", "MSMP+"),
       ("msmpplus_dfauto", "MSMP+ (DF)"), ("words_kauto_sc", "LSH (shingles, SC)")]
TUNING = {"words": "tuning_words_kauto_dfauto_stratified_20bs.csv",
          "msmp": "tuning_msmp_dfauto_stratified_20bs.csv",
          "msmpplus": "tuning_msmpplus_dfauto_stratified_20bs.csv"}


def res(name):
    p = os.path.join(RESULTS, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def se(x):
    x = np.asarray(x, float)
    return x.std(ddof=1) / np.sqrt(len(x))


def interp_pc(d, target):
    """PC at a fraction of comparisons, per bootstrap linear interpolation in log(fraction)."""
    out = []
    for _, g in d.groupby("bootstrap"):
        g = g.sort_values("fraction")
        g = g[g.fraction > 0]
        out.append(np.interp(np.log(target), np.log(g.fraction), g.PC))
    return np.mean(out), se(out)


def main():
    P, valid, keys = load()
    N = len(P)
    splits = make_splits(P, 20, BOOTSTRAP_SEED)

    print("== data")
    gold_all = true_pairs(P, range(N))
    same_shop = sum(P[k // N].shop == P[k % N].shop for k in gold_all)
    print(f"listings {N}, duplicate pairs (normalised gold) {len(gold_all)}, all pairs {n_pairs(N)}")
    print(f"duplicate pairs within the same shop: {same_shop} ({same_shop / len(gold_all):.1%})")
    exact = true_pairs(P, range(N), "exact")
    print(f"gold standard: verbatim modelIDs {len(exact)} duplicate pairs, normalised {len(gold_all)}; "
          f"pairs that become duplicates only after normalising: {len(gold_all - exact)}, "
          f"lost: {len(exact - gold_all)}")
    sizes = Counter(Counter(gold_label(p.model_id) for p in P).values())
    print(f"cluster sizes (normalised): {dict(sorted(sizes.items()))}")

    print("\n== MSM on all pairs")
    msm = res("msm.csv")
    print(f"F1 {msm.F1.mean():.3f} (s.e. {se(msm.F1):.3f}), precision {msm.precision.mean():.3f}, "
          f"recall {msm.recall.mean():.3f}, {len(msm)} bootstraps; beta chosen: {sorted(set(msm.beta))}")

    print("\n== bootstrap statistics (test set)")
    bst = res("bootstrap_stats.csv")
    if bst is not None:
        for m, g in bst.groupby("bootstrap_method"):
            print(f"{m:10s} test dup pairs {g.test_dup_pairs.mean():.1f} (sd {g.test_dup_pairs.std(ddof=0):.1f}), "
                  f"dup fraction {g.test_dup_fraction.mean():.2e} (sd {g.test_dup_fraction.std(ddof=0):.2e})")

    print("\n== tuned k and θ (per bootstrap, training PC)")
    for name in ["tuning_words_kauto_stratified_20bs.csv"] + list(TUNING.values()):
        t = res(name)
        if t is not None:
            th = t.theta.astype(str).value_counts().to_dict()
            print(f"{name}: k {t.k.value_counts().to_dict()}, θ {th}")

    print("\n== DF filter: listings that keep their unfiltered set (θ chosen per bootstrap)")
    for rep, name in TUNING.items():
        t = res(name)
        if t is None:
            continue
        sets = represent_all(P, rep, 7)
        shares = []
        for bs, (train, test) in enumerate(splits):
            th = float(t.theta[bs])
            filt = apply_df_filter(sets, train, th)
            # apply_df_filter keeps the original set when the filtered one is empty
            from collections import Counter as C
            df = C()
            for i in train:
                df.update(sets[i])
            common = {f for f, c in df.items() if c > th * len(train)}
            shares.append(np.mean([not (sets[i] - common) for i in range(N)]))
        print(f"{rep}: {np.mean(shares):.2%} of the listings (range {min(shares):.2%}-{max(shares):.2%})")

    print("\n== exact-Jaccard PC at 1% and 2.5% of the pairs (TEST listings, mean over bootstraps)")
    shops = [p.shop for p in P]
    for rep, tname in [("words", None), ("words", TUNING["words"]), ("msmp", None),
                       ("msmp", TUNING["msmp"]), ("msmpplus", None), ("msmpplus", TUNING["msmpplus"])]:
        t = res(tname) if tname else None
        if tname and t is None:
            continue
        sets = represent_all(P, rep, 7)
        pcs = []
        for bs, (train, test) in enumerate(splits):
            s = sets if t is None else apply_df_filter(sets, train, float(t.theta[bs]))
            pcs.append(pc_at_budgets(s, test, shops, true_pairs(P, test), N, (0.01, 0.025)))
        print(f"{rep}{' + DF' if t is not None else '':6s} PC@1% {np.mean([p[0.01] for p in pcs]):.3f}  "
              f"PC@2.5% {np.mean([p[0.025] for p in pcs]):.3f}")

    print("\n== LSH: PC at ~1% and ~2.5% of the comparisons (interpolated, test), F1* peak")
    for tag, label in LSH:
        d = res(f"lsh_{tag}.csv")
        if d is None:
            continue
        p1, p25 = interp_pc(d, 0.01), interp_pc(d, 0.025)
        # F1* peak over the 16 settings with b * r = n (the points of fig_paper_f1star)
        dm = res(f"lsh_msm_{tag}.csv")
        g = (dm if dm is not None else d).groupby(["b", "r"]).agg(fraction=("fraction", "mean"),
                                                                  F1star=("F1star", "mean"))
        pk = g.loc[g.F1star.idxmax()]
        print(f"{label:22s} PC@1% {p1[0]:.3f} (s.e. {p1[1]:.3f})  PC@2.5% {p25[0]:.3f} (s.e. {p25[1]:.3f})  "
              f"F1* peak {pk.F1star:.3f} at fraction {pk.fraction:.5f}")

    print("\n== signature check: candidates before / after at the training-selected settings")
    sel = res("selected_per_bootstrap.csv")
    if sel is not None and "n_lsh_candidates" in sel:
        for tag in ("words_kauto_sc", "words_kauto_dfauto_sc", "msmp_sc", "msmpplus_sc"):
            s = sel[sel.tag == tag]
            if len(s):
                print(f"{tag}: kept {(s.n_candidates / s.n_lsh_candidates).mean():.1%} of the LSH candidates")

    print("\n== headline (b, r) chosen per bootstrap on training F1: see selected_results.csv")
    sr = res("selected_results.csv")
    if sr is not None:
        cols = [c for c in ["method", "F1", "F1_se", "precision", "recall", "PC", "fraction", "vs_msm",
                            "vs_msm_se", "vs_msm_better", "vs_shingles", "vs_shingles_se",
                            "vs_shingles_better", "br_chosen", "theta_chosen"] if c in sr]
        print(sr[cols].round(4).to_string(index=False))

    print("\n== failure analysis (br_failure_summary.csv): shares of the true duplicate pairs")
    fs = res("br_failure_summary.csv")
    if fs is not None:
        print(fs.round(3).to_string(index=False))

    print("\n== diagonal rule")
    base = _base_valid(P)
    diags = [p.diag for p in P]
    for tol in (0, 1):
        c = diag_conflicts(diags, base[:, 0], base[:, 1], tol)
        gold_conf = sum(1 for k in gold_all if diags[k // N] is not None and diags[k % N] is not None
                        and abs(diags[k // N] - diags[k % N]) > tol)
        print(f"tol {tol}: removes {c.sum()} of the {len(base)} pairs MSM compares (different shop, "
              f"no brand conflict) = {c.mean():.1%} ({c.sum() / n_pairs(N):.1%} of all pairs); "
              f"true duplicate pairs removed: {gold_conf}")
    print(f"listings with a diagonal: {np.mean([d is not None for d in diags]):.1%}")

    print("\n== gold standard comparison (gold_standard.csv)")
    gs = res("gold_standard.csv")
    if gs is not None:
        print(gs.round(4).to_string(index=False))


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    text = buf.getvalue()
    print(text)
    with open(os.path.join(RESULTS, "paper_numbers.txt"), "w", encoding="utf-8") as f:
        f.write(text)
