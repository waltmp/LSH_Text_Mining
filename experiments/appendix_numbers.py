"""Numbers for the appendix (stratified bootstraps, 20). Prints them and writes
results/appendix_numbers.txt.

    python appendix_numbers.py

Needs: msm.csv, msm_conflict_ignore.csv, msm_cleaning_basic.csv (run_msm.py with --conflict
ignore / --cleaning basic), ablation_specs.csv, hash_vs_perm_lsh.csv.
"""
import io
import os
import sys
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BOOTSTRAP_SEED, RESULTS  # noqa: E402
from exact_jaccard import pc_at_budgets  # noqa: E402

import src.data as data  # noqa: E402
from src.evaluation import make_splits, true_pairs  # noqa: E402
from src.lsh import exact_band_settings, represent_all, threshold  # noqa: E402
from src.msm import title_model_words, tmwm  # noqa: E402
from src.pipeline import DATA  # noqa: E402


def res(name):
    p = os.path.join(RESULTS, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def se(x):
    x = np.asarray(x, float)
    return x.std(ddof=1) / np.sqrt(len(x))


def paired(name, variant, base):
    a, b = variant.set_index("bootstrap").F1, base.set_index("bootstrap").F1
    d = a - b.loc[a.index]
    print(f"{name}: F1 {a.mean():.3f} (s.e. {se(a):.3f}) vs. ours {b.mean():.3f} (s.e. {se(b):.3f}); "
          f"difference {d.mean():+.3f} (s.e. {se(d):.3f}); ours better in {int((d < 0).sum())} of {len(d)}, "
          f"variant better in {int((d > 0).sum())}")


def conflict_share(cleaning):
    """Share of the true duplicate pairs whose titles have conflicting model words (TMWM)."""
    saved = dict(data.CLEANING)
    data.CLEANING.update(cleaning)
    try:
        P = data.load_products(DATA)
    finally:
        data.CLEANING.clear(); data.CLEANING.update(saved)
    gold = true_pairs(P, range(len(P)))
    N = len(P)
    n = 0
    for k in gold:
        a, b = P[k // N], P[k % N]
        _, conflict, _ = tmwm(a.ctitle.split(), b.ctitle.split(),
                              title_model_words(a.ctitle), title_model_words(b.ctitle))
        n += bool(conflict)
    return n, len(gold)


def main():
    print("== the 16 (b, r) settings with b * r = 600 (LSH + MSM)")
    print(", ".join(f"({b},{r}) t={threshold(b, r):.3f}" for b, r in exact_band_settings(600)))

    print("\n== MSM checks (MSM on all pairs, 20 stratified bootstraps)")
    msm = res("msm.csv")
    ign, basic = res("msm_conflict_ignore.csv"), res("msm_cleaning_basic.csv")
    if ign is not None:
        paired("titleSim -1 for a model-word conflict (paper) instead of 0 (ours)", ign, msm)
    if basic is not None:
        paired("basic cleaning (MSM paper only) instead of full cleaning (ours)", basic, msm)
    for name, cl in (("basic cleaning", {"drop_diag": False, "norm_units": False}),
                     ("full cleaning", {"drop_diag": True, "norm_units": True})):
        n, tot = conflict_share(cl)
        print(f"true duplicate pairs with a conflicting title model word, {name}: {n} of {tot} ({n / tot:.1%})")

    print("\n== exact-Jaccard PC at 1% of the pairs on TRAINING listings, by k (20 bootstraps)")
    from src.pipeline import load
    P = load()[0]
    N = len(P)
    shops = [p.shop for p in P]
    splits = make_splits(P, 20, BOOTSTRAP_SEED)
    for k in (6, 7, 8):
        sets = represent_all(P, "words", k)
        pcs = [pc_at_budgets(sets, tr, shops, true_pairs(P, tr), N, (0.01,))[0.01] for tr, _ in splits]
        print(f"k = {k}: PC@1% {np.mean(pcs):.3f} (s.e. {se(pcs):.3f})")

    print("\n== title only vs. adding attribute values (exact-Jaccard PC on training, ablation_specs.csv)")
    ab = res("ablation_specs.csv")
    if ab is not None:
        for v, g in ab.groupby("variant"):
            print(f"{v:22s} PC@1% {g['PC@0.01'].mean():.3f} (s.e. {se(g['PC@0.01']):.3f})  "
                  f"PC@0.5% {g['PC@0.005'].mean():.3f}  PC@5% {g['PC@0.05'].mean():.3f}  ({len(g)} bootstraps)")

    print("\n== hash functions vs. true random permutations (hash_vs_perm_lsh.csv)")
    h = res("hash_vs_perm_lsh.csv")
    if h is not None:
        for rep, g in h.groupby("rep"):
            per_setting = g.groupby(["b", "r"]).mean(numeric_only=True)
            dp = (per_setting.PC_permutation - per_setting.PC_hash)
            ds = (per_setting.PC_hash_seed2 - per_setting.PC_hash)
            print(f"{rep}: PC change per setting, permutations vs. hash functions: mean {dp.mean():+.4f}, "
                  f"mean absolute {dp.abs().mean():.4f}, max absolute {dp.abs().max():.4f}; "
                  f"redrawn hash functions: mean {ds.mean():+.4f}, mean absolute {ds.abs().mean():.4f}, "
                  f"max absolute {ds.abs().max():.4f}  ({g.bootstrap.nunique()} bootstraps, "
                  f"{len(per_setting)} settings)")


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        main()
    text = buf.getvalue()
    print(text)
    with open(os.path.join(RESULTS, "appendix_numbers.txt"), "w", encoding="utf-8") as f:
        f.write(text)
