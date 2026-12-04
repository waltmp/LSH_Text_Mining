"""Headline results with every choice made on training data.

For every LSH + MSM result file and every bootstrap, the (b, r) setting with the highest
TRAINING F1 (column train_F1: MSM tuned on the training candidates of that setting) is
selected; the test F1, precision, recall, PC and fraction of that setting are reported,
averaged over the bootstraps (s.e. over bootstraps). Paired differences per bootstrap against
MSM on all pairs and against plain shingles. Recall is over ALL test duplicate pairs.

Writes <results>/selected_results.csv (one row per method) and selected_per_bootstrap.csv.

    python selected_results.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS  # noqa: E402

# k and the DF threshold θ are tuned per bootstrap on training PC (experiments/tuning.py)
METHODS = [("words_kauto", "LSH (shingles)"),
           ("words_kauto_dfauto", "LSH (shingles, DF)"),
           ("words_kauto_sc", "LSH (shingles, SC)"),
           ("words_kauto_dfauto_sc", "LSH (shingles, DF, SC)"),
           ("msmp", "MSMP"), ("msmp_dfauto", "MSMP (DF)"), ("msmp_sc", "MSMP (SC)"),
           ("msmpplus", "MSMP+"), ("msmpplus_dfauto", "MSMP+ (DF)"), ("msmpplus_sc", "MSMP+ (SC)")]
REFERENCE = "words_kauto"


def se(x):
    x = np.asarray(x, dtype=float)
    return x.std(ddof=1) / np.sqrt(len(x))


def select(d):
    """Per bootstrap the row with the highest training F1 (ties: fewer comparisons)."""
    d = d.sort_values(["bootstrap", "train_F1", "fraction"], ascending=[True, False, True])
    return d.groupby("bootstrap", as_index=False).first().set_index("bootstrap")


def main():
    msm = pd.read_csv(os.path.join(RESULTS, "msm.csv")).set_index("bootstrap")
    rows, per_bs, chosen = [], [], {}
    rows.append({"method": "MSM, all pairs", "tag": "msm", "bootstraps": len(msm),
                 "F1": msm.F1.mean(), "F1_se": se(msm.F1), "precision": msm.precision.mean(),
                 "recall": msm.recall.mean(), "fraction": 1.0})
    for tag, label in METHODS:
        path = os.path.join(RESULTS, f"lsh_msm_{tag}.csv")
        if not os.path.exists(path):
            print(f"  (skipped {label}: {path} missing)")
            continue
        s = select(pd.read_csv(path))
        chosen[tag] = s
        vs_msm = s.F1 - msm.F1.loc[s.index]
        row = {"method": label, "tag": tag, "bootstraps": len(s),
               "F1": s.F1.mean(), "F1_se": se(s.F1), "precision": s.precision.mean(),
               "recall": s.recall.mean(), "PC": s.PC.mean(), "fraction": s.fraction.mean(),
               "fraction_se": se(s.fraction),
               "br_chosen": "; ".join(f"({b},{r}) x{n}" for (b, r), n in
                                      s.groupby(["b", "r"]).size().sort_values(ascending=False).items()),
               "vs_msm": vs_msm.mean(), "vs_msm_se": se(vs_msm), "vs_msm_better": int((vs_msm > 0).sum())}
        if "theta" in s and s.theta.notna().any() and str(s.theta.iloc[0]) != "":
            row["theta_chosen"] = "; ".join(f"{t:g} x{n}" for t, n in
                                            s.theta.astype(float).value_counts().sort_index().items())
        if "k" in s and tag.startswith("words"):
            row["k_chosen"] = "; ".join(f"{int(k)} x{n}" for k, n in s.k.value_counts().sort_index().items())
        if tag != REFERENCE and REFERENCE in chosen:
            ref = chosen[REFERENCE]
            d = s.F1 - ref.F1.loc[s.index]
            row.update(vs_shingles=d.mean(), vs_shingles_se=se(d), vs_shingles_better=int((d > 0).sum()))
        rows.append(row)
        per_bs.append(s.reset_index().assign(method=label, tag=tag))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS, "selected_results.csv"), index=False)
    pd.concat(per_bs).to_csv(os.path.join(RESULTS, "selected_per_bootstrap.csv"), index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    cols = [c for c in ["method", "F1", "F1_se", "precision", "recall", "PC", "fraction", "vs_msm",
                        "vs_msm_se", "vs_msm_better", "vs_shingles", "vs_shingles_se",
                        "vs_shingles_better"] if c in out]
    print(out[cols].round(4).to_string(index=False))
    for c in ("br_chosen", "theta_chosen", "k_chosen"):
        if c in out:
            print(f"\n{c}:")
            for _, r in out.dropna(subset=[c]).iterrows():
                print(f"  {r['method']}: {r[c]}")
    print("->", os.path.join(RESULTS, "selected_results.csv"))


if __name__ == "__main__":
    main()
