"""Paired test-F1 differences per bootstrap between the methods of Table 1, at the (b, r) chosen
per bootstrap on training F1 (results/selected_per_bootstrap.csv; MSM on all pairs from msm.csv).

    python paired_differences.py [out.csv]   (default: results/paired_differences.csv)
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get("TV_RESULTS", os.path.join(ROOT, "results"))

PAIRS = [  # (method a, method b): difference a - b
    ("words_kauto_dfauto", "msm"), ("words_kauto_dfauto", "msmp"), ("words_kauto_dfauto", "msmpplus"),
    ("words_kauto_dfauto", "words_kauto"), ("words_kauto", "msm"), ("words_kauto", "msmp"),
    ("words_kauto", "msmpplus"), ("msmp", "msm"), ("msmpplus", "msm"),
    # signature-check variants
    ("words_kauto_dfauto_sc", "msmp_sc"), ("words_kauto_dfauto_sc", "msmpplus_sc"),
    ("words_kauto_sc", "msmp_sc"), ("words_kauto_dfauto_sc", "words_kauto_dfauto"),
    ("words_kauto_sc", "words_kauto"), ("msmp_sc", "msmp"), ("msmpplus_sc", "msmpplus"),
    ("words_kauto_dfauto", "msmp_sc"),
    # DF variants of the baselines
    ("words_kauto_dfauto", "msmp_dfauto"), ("words_kauto_dfauto", "msmpplus_dfauto"),
]


def main(out):
    s = pd.read_csv(os.path.join(RES, "selected_per_bootstrap.csv"))
    F = s.pivot(index="bootstrap", columns="tag", values="F1")
    F["msm"] = pd.read_csv(os.path.join(RES, "msm.csv")).set_index("bootstrap")["F1"]
    names = dict(zip(s.tag, s.method)) | {"msm": "MSM, all pairs"}
    rows = []
    for a, b in PAIRS:
        d = (F[a] - F[b]).dropna()
        rows.append({"a": names[a], "b": names[b], "F1_a": F[a].mean(), "F1_b": F[b].mean(),
                     "diff": d.mean(), "diff_se": d.std(ddof=1) / np.sqrt(len(d)),
                     "a_better": int((d > 0).sum()), "b_better": int((d < 0).sum()),
                     "bootstraps": len(d)})
    t = pd.DataFrame(rows)
    t.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(t.round(4).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, "paired_differences.csv"))
