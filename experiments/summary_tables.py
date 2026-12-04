"""Tables for the paper, computed from the result CSVs (no new runs).

1. Table 1 (tables/selected_results.tex): per method, the results at the (b, r) chosen per
   bootstrap on training F1 (results/selected_results.csv, from selected_results.py): F1 (s.e.),
   precision, recall, fraction of comparisons, paired F1 difference with MSM on all pairs
   (s.e.) and the number of bootstraps in which the method is better.
2. Paired comparison with MSM on all pairs per (b, r) (results/paired_vs_msm.csv).
3. MSM variants: titleSim -1 for conflicts and basic cleaning (results/msm_variants.csv).
selected_fractions() writes a table at fixed fractions; it is not used for the paper.

    python summary_tables.py
"""
import os

import numpy as np
import pandas as pd
from common import RESULTS, ROOT

TABLES = os.path.join(ROOT, "tables")
# k and the DF threshold θ are tuned per bootstrap (auto); SC = signature check.
# words_k7 / _df0.1 / _df0.15: fixed k = 7 and fixed θ (sensitivity)
METHODS = [("words_kauto", "LSH (shingles)"), ("words_kauto_dfauto", "LSH (shingles, DF)"),
           ("words_kauto_sc", "LSH (shingles, SC)"), ("words_kauto_dfauto_sc", "LSH (shingles, DF, SC)"),
           ("words_k7", "LSH (shingles, k=7)"), ("words_k7_df0.1", "LSH (shingles, k=7, DF 0.10)"),
           ("words_k7_df0.15", "LSH (shingles, k=7, DF 0.15)"),
           ("msmp", "MSMP"), ("msmp_dfauto", "MSMP (DF)"), ("msmp_sc", "MSMP (SC)"),
           ("msmpplus", "MSMP+"), ("msmpplus_dfauto", "MSMP+ (DF)"), ("msmpplus_sc", "MSMP+ (SC)")]
TARGETS = (0.01, 0.02, 0.05, 0.20)
METRICS = ("PC", "PQ", "F1star", "F1")


def se(x):
    return x.std(ddof=1) / np.sqrt(len(x))


def load(name):
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    if "b" in d and "t" not in d:          # older result files
        d["t"] = (1 / d["b"]) ** (1 / d["r"])
    return d


def per_setting(d):
    g = d.groupby(["b", "r"])
    out = g[["t", "fraction", *METRICS]].mean()
    out["F1_se"] = g["F1"].apply(se)
    out["n_bootstraps"] = g["bootstrap"].nunique()
    return out.reset_index()


def selected_fractions(msm):
    rows = []
    for tag, label in METHODS:
        d = load(f"lsh_msm_{tag}.csv")
        if d is None:
            print(f"  (skipped {label}: lsh_msm_{tag}.csv missing)")
            continue
        s = per_setting(d)
        for target in TARGETS:
            best = s.iloc[(np.log(s["fraction"]) - np.log(target)).abs().argmin()]
            rows.append({"method": label, "target": target, **best.to_dict()})
    t = pd.DataFrame(rows)
    print("\nSelected fractions (LSH + MSM, test sets):")
    print(t[["method", "target", "b", "r", "t", "fraction", *METRICS, "F1_se", "n_bootstraps"]]
          .round(3).to_string(index=False))

    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r"Target & Method & $(b, r)$ & $t$ & Fraction & PC & PQ & F1$^*$ & F1 \\", r"\midrule"]
    for target in TARGETS:
        sub = t[t["target"] == target]
        for k, (_, x) in enumerate(sub.iterrows()):
            first = f"$\\approx${target:.0%}".replace("%", r"\%") if k == 0 else ""
            lines.append(f"{first} & {x['method']} & ({int(x['b'])}, {int(x['r'])}) & {x['t']:.2f} & "
                         f"{x['fraction']:.3f} & {x['PC']:.3f} & {x['PQ']:.3f} & {x['F1star']:.3f} & "
                         f"{x['F1']:.3f} ({x['F1_se']:.3f}) \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\midrule"
    lines.append(f"\\multicolumn{{2}}{{l}}{{MSM, all pairs}} & & & 1.000 & & & & "
                 f"{msm['F1'].mean():.3f} ({se(msm['F1']):.3f}) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(TABLES, exist_ok=True)
    with open(os.path.join(TABLES, "selected_fractions.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")


TABLE1 = [("msm", "MSM, all pairs"), ("words_kauto", "LSH (shingles)"),
          ("words_kauto_dfauto", "LSH (shingles, DF)"), ("msmp", "MSMP"),
          ("msmp_dfauto", "MSMP (DF)"), ("msmpplus", "MSMP+"), ("msmpplus_dfauto", "MSMP+ (DF)")]


def selected_results_table():
    """Table 1 of the paper (booktabs) from results/selected_results.csv."""
    sr = load("selected_results.csv")
    if sr is None:
        print("  (skipped Table 1: selected_results.csv missing, run selected_results.py)")
        return
    sr = sr.set_index("tag")
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"Method & F1 & Prec. & Rec. & Fraction & $\Delta$F1 vs.\ MSM & Better \\",
             r"\midrule"]
    for tag, label in TABLE1:
        if tag not in sr.index:
            continue
        r = sr.loc[tag]
        if tag == "msm":
            lines.append(f"{label} & {r.F1:.3f} ({r.F1_se:.3f}) & {r.precision:.3f} & "
                         f"{r.recall:.3f} & 1 & -- & -- " + r"\\")
        else:
            lines.append(f"{label} & {r.F1:.3f} ({r.F1_se:.3f}) & {r.precision:.3f} & "
                         f"{r.recall:.3f} & {r.fraction:.3f} & {r.vs_msm:+.3f} ({r.vs_msm_se:.3f}) & "
                         f"{int(r.vs_msm_better)}/{int(r.bootstraps)} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    os.makedirs(TABLES, exist_ok=True)
    with open(os.path.join(TABLES, "selected_results.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("-> tables/selected_results.tex")


def paired_vs_msm(msm):
    base = msm.set_index("bootstrap")["F1"]
    rows = []
    for tag, label in METHODS:
        d = load(f"lsh_msm_{tag}.csv")
        if d is None:
            continue
        for (b, r), g in d.groupby(["b", "r"]):
            diff = (g.set_index("bootstrap")["F1"] - base).dropna()
            rows.append({"method": label, "b": b, "r": r, "t": g["t"].mean(),
                         "fraction": g["fraction"].mean(), "F1": g["F1"].mean(),
                         "diff_mean": diff.mean(), "diff_se": se(diff),
                         "better": int((diff > 0).sum()), "n": len(diff)})
    p = pd.DataFrame(rows).sort_values(["method", "t"])
    p.to_csv(os.path.join(RESULTS, "paired_vs_msm.csv"), index=False)
    print("\nPaired F1 difference with MSM on all pairs (per bootstrap):")
    print(p.round(4).to_string(index=False))


def msm_variants(msm):
    rows = []
    base = msm.set_index("bootstrap")
    for name, label in (("msm_conflict_ignore.csv", "conflict -> -1 (paper)"),
                        ("msm_cleaning_basic.csv", "basic cleaning (paper)")):
        d = load(name)
        if d is None:
            print(f"  (skipped {label}: {name} missing)")
            continue
        d = d.set_index("bootstrap")
        row = {"variant": label}
        for col in ("train_F1", "F1", "precision", "recall"):
            diff = (base[col] - d[col]).dropna()
            row.update({f"{col}_ours": base[col].mean(), f"{col}_variant": d[col].mean(),
                        f"{col}_diff": diff.mean(), f"{col}_diff_se": se(diff)})
        row["ours_better_test"] = int(((base["F1"] - d["F1"]).dropna() > 0).sum())
        row["n"] = len(d)
        rows.append(row)
    if rows:
        v = pd.DataFrame(rows)
        v.to_csv(os.path.join(RESULTS, "msm_variants.csv"), index=False)
        print("\nMSM variants vs ours (diff = ours - variant):")
        print(v.round(4).T.to_string())


def main():
    msm = load("msm.csv")
    print(f"MSM on all pairs: F1 {msm['F1'].mean():.3f} (s.e. {se(msm['F1']):.3f}), "
          f"{msm['bootstrap'].nunique()} bootstraps")
    selected_results_table()
    paired_vs_msm(msm)
    msm_variants(msm)


if __name__ == "__main__":
    main()
