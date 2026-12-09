"""Figures and a summary table for the paper, made from the CSV files in results/.

    python plots/make_figures.py                     # ours = words_k7; baselines MSMP+ and MSMP
    python plots/make_figures.py --baselines msmp      # only MSMP in the comparison figures
    python plots/make_figures.py --baseline msmp       # MSMP in the S-curve / Jaccard figures

Figures (PNG + PDF in results/, or in TV_RESULTS):
  fig_main_2x2.pdf - main figure: (a) PC, (b) PQ, (c) F1* (LSH) and (d) F1 after MSM against the
                 fraction of comparisons, log x-axis, one LNCS text width; bands = +/- 1 s.e.;
                 dotted line in (d) = MSM on all pairs
  fig_paper_pc.png, fig_paper_pq.png, fig_paper_f1star.png, fig_paper_f1.png
               - PC, PQ, F1* (LSH) and F1 (after MSM) against the fraction of comparisons,
                 one panel each with linear axes, as in Hartveld et al. (MSMP+); the end
                 point at fraction 1 is MSM on all pairs; bands = +/- 1 standard error
                 (only with --singles; replaced by fig_main_2x2)
  fig_k.png    - sensitivity to the shingle length k
  fig_br_failure.png - per (b, r): where the true duplicates end up (found, lost in MSM,
                       lost in LSH with Jaccard >= t or < t, same shop)
  fig_br_scurve.png  - theoretical S-curve vs. measured share of candidates per Jaccard bin
  fig_br_jaccard.png - Jaccard distribution of duplicate / non-duplicate pairs with the t's
  (the fig_br_* figures need experiments/br_analysis.py to have run)
"""
import argparse
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.environ.get("TV_RESULTS", os.path.join(ROOT, "results"))
# categorical colours in fixed order (blue = ours, orange = MSMP+, aqua = MSMP, then yellow, grey)
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6b6b66"
BASE_NAMES = {"msmpplus": "MSMP+", "msmp": "MSMP"}
# colour and line style per baseline in the comparison figures
BASE_STYLE = {"msmpplus": (ORANGE, "--s"), "msmp": (AQUA, "-.^")}
BASE_LABEL = {"name": "MSMP+"}
EXTRA_STYLE = [("#7b3fb5", "-D"), (YELLOW, ":d")]   # extra variants of ours (purple, yellow)

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9a9a94", "axes.grid": True, "grid.color": "#e6e5e0",
                     "grid.linewidth": 0.6, "lines.linewidth": 2, "lines.markersize": 4.5})


def load(name):
    path = os.path.join(RES, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return list(csv.DictReader(f))


def by_setting(rows, cols):
    """Mean, standard deviation ('<col>_sd') and standard error of the mean ('<col>_se')
    of every column over the bootstraps,
    per (b, r), sorted by fraction."""
    groups = defaultdict(list)
    for r in rows:
        groups[(int(r["b"]), int(r["r"]))].append(r)
    out = []
    for rs in groups.values():
        d = {}
        for c in cols:
            v = [float(x[c]) for x in rs]
            d[c], d[c + "_sd"], d[c + "_se"] = np.mean(v), np.std(v), np.std(v) / np.sqrt(len(v))
        out.append(d)
    return sorted(out, key=lambda d: d["fraction"])


def line(ax, pts, col, color, label, style="-o", min_frac=1e-4, band=False):
    """Mean over the bootstraps; with band=True also a shaded +/- 1 standard-error band."""
    pts = [d for d in pts if d["fraction"] >= min_frac]
    x = np.array([d["fraction"] for d in pts]); y = np.array([d[col] for d in pts])
    ax.plot(x, y, style, color=color, label=label)
    if band:
        se = np.array([d[col + "_se"] for d in pts])
        ax.fill_between(x, y - se, y + se, color=color, alpha=0.15, linewidth=0)


def x_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1.05)
    ax.set_xlabel("Fraction of comparisons (log scale)")


# paper style: 7 pt text, 6.5 pt legends, TrueType fonts in the PDF, no titles in the files
PAPER_RC = {"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 7,
            "ytick.labelsize": 7, "legend.fontsize": 6.5, "lines.linewidth": 1.1,
            "lines.markersize": 2.5, "pdf.fonttype": 42, "ps.fonttype": 42}
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


def save(fig, name, rect=None, w_pad=None):
    """Vector PDF only."""
    fig.tight_layout(pad=0.2, rect=rect, w_pad=w_pad)
    fig.savefig(os.path.join(RES, f"{name}.pdf"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="words_k7")
    ap.add_argument("--br-ours", default="words_k7",
                    help="our representation in the failure-analysis figures (br_analysis uses k = 7)")
    ap.add_argument("--baseline", default="msmpplus",
                    help="baseline next to ours in the S-curve and Jaccard figures")
    ap.add_argument("--baselines", nargs="+", default=["msmpplus", "msmp"],
                    help="baselines drawn in the comparison figures (fig_main_2x2, fig_paper_*)")
    ap.add_argument("--suffix", default="",
                    help="option suffix of the result files, e.g. _diag_cl (see src/rules.py)")
    ap.add_argument("--extra", nargs="+", default=[], metavar="TAG=LABEL",
                    help="extra methods of ours in fig_main_2x2, e.g. 'words_k7_df0.1=LSH (shingles, DF)'")
    ap.add_argument("--lsh-grid", choices=["exact", "targets"], default="exact",
                    help="points of the PC / PQ / F1* figures: 'exact' = the 16 settings with "
                         "b * r = n (from the LSH + MSM runs, as in panel F1; default), 'targets' = "
                         "the LSH-only grid including b * r < n")
    ap.add_argument("--extra-figs", action="store_true",
                    help="also linear-axis variants (fig_paper_*_lin, fig_paper_f1_linear, _zoom)")
    ap.add_argument("--singles", action="store_true",
                    help="also the old one-panel figures fig_paper_* (linear axes)")
    args = ap.parse_args()
    BASE_LABEL.update(name=BASE_NAMES.get(args.baseline, args.baseline))
    cols = ["fraction", "PQ", "PC", "F1star"]
    sfx = args.suffix
    ours, base = load(f"lsh_{args.ours}{sfx}.csv"), load(f"lsh_{args.baseline}{sfx}.csv")
    ours_s, base_s = by_setting(ours, cols), by_setting(base, cols) if base else None
    # all baselines for the comparison figures: (key, label, colour, style, LSH rows, LSH+MSM rows)
    bases = []
    for b in args.baselines:
        rows = load(f"lsh_{b}{sfx}.csv")
        if rows:
            color, style = BASE_STYLE.get(b, (YELLOW, ":d"))
            bases.append((b, BASE_NAMES.get(b, b), color, style, rows,
                          load(f"lsh_msm_{b}{sfx}.csv") or load(f"lsh_msm_{b}.csv")))
    msm_rows = load(f"msm{sfx.split('_cl')[0].split('_df')[0]}.csv") or load("msm.csv")
    extras = []
    for i, spec in enumerate(args.extra):
        tag, label = spec.split("=", 1)
        color, style = EXTRA_STYLE[i % len(EXTRA_STYLE)]
        rows = load(f"lsh_{tag}{sfx}.csv") or load(f"lsh_{tag}.csv")
        if rows:
            extras.append((tag, label, color, style, rows,
                           load(f"lsh_msm_{tag}{sfx}.csv") or load(f"lsh_msm_{tag}.csv")))
    ours_lm_rows = load(f"lsh_msm_{args.ours}{sfx}.csv") or load(f"lsh_msm_{args.ours}.csv")
    # ---- the main panels PC, PQ, F1* and F1 in three versions each (fig_<metric>_<mode>.pdf,
    # 2.4 x 1.8 inch) and the same as one 2 x 2 figure (fig_main_2x2_<mode>.pdf). Every point
    # is the mean over the bootstraps of one of the 16 settings with b * r = n (from the LSH + MSM
    # runs), bands = +/- 1 s.e.; dotted line in F1 = MSM on all pairs.
    methods = [("LSH (shingles)", BLUE, "-o", ours_lm_rows)]
    for _, label, color, style, _, lm in extras + bases:
        methods.append((label, color, style, lm))
    msm_line = None
    if msm_rows:
        f1 = [float(r["F1"]) for r in msm_rows]
        msm_line = (np.mean(f1), np.std(f1, ddof=1) / np.sqrt(len(f1)))
    for mode in PANEL_MODES:
        for col, _ylabel in PANEL_METRICS:
            with plt.rc_context(PAPER_RC):
                fig, ax = plt.subplots(figsize=(2.4, 1.8))
                draw_panel(ax, col, mode, methods, msm_line)
                if col == "F1":
                    panel_legend(ax, mode)
                fig.tight_layout(pad=0.2)
                fig.savefig(os.path.join(RES, f"fig_{PANEL_FILE[col]}_{mode}{sfx}.pdf"))
                plt.close(fig)
        main_2x2(methods, msm_line, mode, f"fig_main_2x2_{mode}{sfx}")
    # F1* must peak and then fall: report where each method peaks
    for label, _, _, lm in methods:
        pts = by_setting(lm, cols) if lm else []
        if pts:
            pk = max(pts, key=lambda d: d["F1star"])
            print(f"F1* peak {label}: {pk['F1star']:.3f} at fraction {pk['fraction']:.5f}")

    lm_ours, lm_base, msm = load(f"lsh_msm_{args.ours}.csv"), load(f"lsh_msm_{args.baseline}.csv"), load("msm.csv")

    # ---- sensitivity to k (4.8 x 1.8 inch): left PC at fixed budgets with exact Jaccard per k
    # (training solid, test dotted), right PC of LSH per k (test, log x-axis)
    exact = load("k_sensitivity_exact.csv")
    if exact:
        with plt.rc_context(PAPER_RC):
            fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.8))
            ks = sorted({int(r["k"]) for r in exact})
            ax = axes[0]
            for budget, color in (("0.01", BLUE), ("0.02", ORANGE), ("0.05", AQUA)):
                for part, style in (("train", "-o"), ("test", ":")):
                    ys = [np.mean([float(r[f"PC@{budget}"]) for r in exact
                                   if int(r["k"]) == k and r["set"] == part]) for k in ks]
                    ax.plot(ks, ys, style, color=color,
                            label=f"{float(budget):.0%} of pairs" if part == "train" else None)
            ax.set_xlabel("Shingle length k"); ax.set_ylabel("PC (exact Jaccard)"); ax.set_xticks(ks)
            ax.set_ylim(0.55, 0.96)
            ax.legend(frameon=False, loc="lower left", handlelength=1.6)
            ax = axes[1]
            for k, color in ((3, YELLOW), (5, AQUA), (7, BLUE), (9, ORANGE)):
                rows = load(f"lsh_words_k{k}.csv")
                if rows:
                    line(ax, by_setting(rows, cols), "PC", color, f"k = {k}", min_frac=0)
            ax.set_xlim(0, 0.6); ax.set_ylim(0, 1.02)
            ax.set_xlabel("Fraction of comparisons"); ax.set_ylabel("PC (LSH)")
            ax.legend(frameon=False, loc="lower right", handlelength=1.6)
            save(fig, "fig_k", w_pad=1.0)

    br_figures(args.br_ours, args.baseline)
    hash_figure()

    # ---- summary table
    print(f"{'setting':>10} | {'LSH ' + args.ours:^34} | {'baseline ' + args.baseline:^34}")
    print(f"{'(b, r)':>10} | fraction    PC     PQ    F1*     F1 | fraction    PC     PQ    F1*     F1")
    f1o = {(int(r['b']), int(r['r'])): [] for r in (lm_ours or [])}
    for r in lm_ours or []:
        f1o[(int(r['b']), int(r['r']))].append(float(r["F1"]))
    f1b = {(int(r['b']), int(r['r'])): [] for r in (lm_base or [])}
    for r in lm_base or []:
        f1b[(int(r['b']), int(r['r']))].append(float(r["F1"]))
    groups_o, groups_b = defaultdict(list), defaultdict(list)
    for r in ours:
        groups_o[(int(r["b"]), int(r["r"]))].append(r)
    for r in base or []:
        groups_b[(int(r["b"]), int(r["r"]))].append(r)

    def cell(rs, f1s):
        if not rs:
            return " " * 34
        m = {c: np.mean([float(x[c]) for x in rs]) for c in cols}
        f1 = f"{np.mean(f1s):.3f}" if f1s else "  -  "
        return f"  {m['fraction']:.4f}  {m['PC']:.3f}  {m['PQ']:.3f}  {m['F1star']:.3f}  {f1}"

    for key in sorted(groups_o, key=lambda k: k[1]):
        print(f"{str(key):>10} |{cell(groups_o[key], f1o.get(key))} |{cell(groups_b.get(key), f1b.get(key))}")
    if msm:
        f1 = [float(r["F1"]) for r in msm]
        print(f"MSM on all pairs: F1 {np.mean(f1):.3f} +/- {np.std(f1):.3f} ({len(f1)} bootstraps)")


# ---- main panels: three versions per metric
PANEL_MODES = ("lin", "zoom", "log")
PANEL_METRICS = (("PC", "Pair completeness"), ("PQ", "Pair quality"), ("F1star", r"F1$^*$"),
                 ("F1", "F1"))
PANEL_FILE = {"PC": "pc", "PQ": "pq", "F1star": "f1star", "F1": "f1"}
PANEL_XLIM = {"lin": {"PC": (0, 0.6), "PQ": (0, 0.05), "F1star": (0, 0.05), "F1": (0, 0.6)},
              "zoom": {"PC": (0, 0.2), "PQ": (0, 0.002), "F1star": (0, 0.002), "F1": (0, 0.2)},
              "log": {c: (2e-5, 1.0) for c in ("PC", "PQ", "F1star", "F1")}}
LOG_TICKS = [1e-4, 1e-3, 1e-2, 1e-1, 1]
LOG_LABELS = ["0.0001", "0.001", "0.01", "0.1", "1"]


def draw_panel(ax, col, mode, methods, msm_line):
    """One main panel: metric col against the fraction of comparisons in the given mode."""
    xlim = PANEL_XLIM[mode][col]
    cols = ["fraction", "PQ", "PC", "F1star"] if col != "F1" else ["fraction", "F1"]
    for label, color, style, lm in methods:
        if lm:
            # lines without markers: keep only the line style ('-o' -> '-', '-.^' -> '-.')
            line(ax, by_setting(lm, cols), col, color, label, style.rstrip("osD^dv*"),
                 min_frac=1e-12 if mode == "log" else 0, band=True)   # log: no zero fractions
    if col == "F1" and msm_line:
        m, se = msm_line
        ax.axhline(m, color=GRAY, linestyle=":", linewidth=1.0, label=f"MSM, all pairs ({m:.3f})")
        ax.axhspan(m - se, m + se, color=GRAY, alpha=0.12, linewidth=0)
    if mode == "log":
        ax.set_xscale("log")
        ax.set_xlim(*xlim)
        ax.set_xticks(LOG_TICKS)
        ax.set_xticklabels(LOG_LABELS)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("Fraction of comparisons")
    else:
        ax.set_xlim(*xlim)
        if xlim[1] < 0.01:   # x-axis in units of 10^-3
            ticks = np.arange(0, xlim[1] + 1e-12, 0.0005)
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{t * 1000:.1f}" for t in ticks])
            ax.set_xlabel(r"Fraction of comparisons ($\times 10^{-3}$)")
        else:
            ax.set_xlabel("Fraction of comparisons")
    if col == "F1":
        ax.set_ylim(0.25, 0.55)
        ax.set_yticks(np.round(np.arange(0.25, 0.551, 0.05), 2))
    elif col == "PC":
        ax.set_ylim(0, 1.02)
    else:
        ax.set_ylim(0, None)
    ax.set_ylabel(dict(PANEL_METRICS)[col])


def legend_entries(ax):
    """Handles and labels in the fixed order: 4 methods, then the MSM line."""
    h, lab = ax.get_legend_handles_labels()
    order = ["LSH (shingles)", "LSH (shingles, DF)", "MSMP", "MSMP+"]
    idx = [lab.index(o) for o in order if o in lab]
    idx += [i for i, l in enumerate(lab) if l.startswith("MSM, all")]
    return [h[i] for i in idx], [lab[i] for i in idx]


def panel_legend(ax, mode):
    """Full legend in the F1 panels: compact, on a light background, lower right."""
    h, lab = legend_entries(ax)
    leg = ax.legend(h, lab, frameon=True, loc="lower right", handlelength=1.4, framealpha=0.85,
                    edgecolor="none", facecolor="white", borderpad=0.15, labelspacing=0.15,
                    borderaxespad=0.2)
    leg.set_zorder(5)


def main_2x2(methods, msm_line, mode, name):
    """The four main panels (a) PC, (b) PQ, (c) F1*, (d) F1 in one figure (4.8 x 3.9 inch), with
    the axes of the given mode and one shared legend below."""
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(2, 2, figsize=(4.8, 3.9))
        for ax, (col, _), letter in zip(axes.ravel(), PANEL_METRICS, "abcd"):
            draw_panel(ax, col, mode, methods, msm_line)
            ax.set_title(f"({letter})", loc="left")
        h, lab = legend_entries(axes[1, 1])
        fig.legend(h, lab, frameon=False, loc="lower center", ncol=3, handlelength=1.6)
        save(fig, name, rect=(0, 0.09, 1, 1))


def hash_figure():
    """fig_hash_vs_perm.pdf (4.8 x 1.8 inch): MinHash with universal hash functions (solid) vs.
    true random permutations (dashed), from experiments/hash_vs_perm.py. Left: mean absolute
    error of the Jaccard estimate (pairs with J >= 0.2) against the signature length n, with
    the theoretical value (grey, dotted); right: pair completeness against the fraction of
    comparisons (LSH-only settings, test sets, mean over the bootstraps)."""
    mae, lsh = load("hash_vs_perm_mae.csv"), load("hash_vs_perm_lsh.csv")
    if not (mae and lsh):
        return
    reps = [(r, n, c) for r, n, c in (("words", "shingles", BLUE), ("msmpplus", "MSMP+", ORANGE))
            if any(x["rep"] == r for x in mae)]
    with plt.rc_context(PAPER_RC):
        fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.8))
        for rep, name, color in reps:
            for kind, style in (("hash", "-o"), ("permutation", "--s")):
                pts = sorted((int(x["n"]), float(x["MAE"])) for x in mae
                             if x["rep"] == rep and x["kind"] == kind and x["pairs"] == "J >= 0.2")
                axes[0].plot(*zip(*pts), style, color=color, label=f"{name}, {kind}")
            theo = sorted((int(x["n"]), float(x["MAE_theory"])) for x in mae
                          if x["rep"] == rep and x["kind"] == "hash" and x["pairs"] == "J >= 0.2")
            axes[0].plot(*zip(*theo), ":", color=GRAY, linewidth=1.0,
                         label="theory" if rep == reps[0][0] else None)
            sub = [x for x in lsh if x["rep"] == rep]
            keys = sorted({(int(x["b"]), int(x["r"])) for x in sub})
            for kind, style in (("hash", "-o"), ("permutation", "--s")):
                pts = sorted((np.mean([float(x[f"fraction_{kind}"]) for x in sub
                                       if (int(x["b"]), int(x["r"])) == k]),
                              np.mean([float(x[f"PC_{kind}"]) for x in sub
                                       if (int(x["b"]), int(x["r"])) == k])) for k in keys)
                axes[1].plot(*zip(*pts), style, color=color)
        axes[0].set_xlabel("Signature length n"); axes[0].set_ylabel("MAE of Jaccard estimate")
        axes[0].set_ylim(0, None)
        axes[1].set_xlabel("Fraction of comparisons"); axes[1].set_ylabel("Pair completeness")
        axes[1].set_xlim(0, 0.6); axes[1].set_ylim(0, 1.02)
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, frameon=False, loc="center right", handlelength=1.6)
        save(fig, "fig_hash_vs_perm", rect=(0, 0, 0.74, 1), w_pad=1.0)


def br_figures(ours, baseline):
    """Figures of the (b, r) failure / sensitivity analysis (experiments/br_analysis.py), paper
    style (7 pt, vector PDF, no titles): fig_br_failure (shingles), fig_br_jaccard and
    fig_br_scurve (left shingles, right the baseline, MSMP+ by default)."""
    fail, curve, jac = load("br_failure_summary.csv"), load("br_scurve.csv"), load("br_jaccard.csv")
    if not (fail and curve and jac):
        return
    reps = [(ours, "shingles"), (baseline, BASE_LABEL["name"])]
    # five settings spread over the thresholds (closest to t = 0.2, 0.3, 0.4, 0.5, 0.7),
    # used in the S-curve and Jaccard figures
    grid = sorted({(int(r["b"]), int(r["r"]), float(r["t"])) for r in fail})
    shown = [min(grid, key=lambda g: abs(g[2] - t0))[:2] for t0 in (0.2, 0.3, 0.4, 0.5, 0.7)]
    shown_colors = [YELLOW, AQUA, BLUE, ORANGE, GRAY]

    with plt.rc_context(PAPER_RC):
        # ---- where the true duplicates end up, per (b, r) (4.8 x 2.0): left shingles without DF,
        # right shingles with the DF filter (k and θ per bootstrap, as in the main results)
        cats = [("found", AQUA, "found"),
                ("MSM miss", YELLOW, "not clustered by MSM"),
                ("LSH miss, J>=t", ORANGE, "missed by LSH, J \u2265 t"),
                ("LSH miss, J<t", BLUE, "missed by LSH, J < t"),
                ("same shop", GRAY, "same shop")]
        fail_reps = [(ours, "shingles"), ("words_kauto_dfauto", "shingles, DF")]
        fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.0), sharey=True)
        for ax, (rep, name) in zip(axes, fail_reps):
            rows = [r for r in fail if r["representation"] == rep]
            if not rows:
                continue
            x = np.arange(len(rows))
            bottom = np.zeros(len(rows))
            for key, color, label in cats:
                vals = np.array([float(r[key]) for r in rows])
                ax.bar(x, vals, bottom=bottom, color=color, width=0.75, label=label)
                bottom += vals
            ax.set_xticks(x[::3], [f"{float(r['t']):.2f}" for r in rows][::3])
            ax.set_xlabel(f"Threshold t ({name})")
            ax.set_ylim(0, 1); ax.grid(axis="x", visible=False)
        axes[0].set_ylabel("Share of duplicate pairs")
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h[::-1], lab[::-1], frameon=False, loc="center right", handlelength=1.2)
        save(fig, "fig_br_failure", rect=(0, 0, 0.72, 1), w_pad=0.8)

        # ---- theoretical S-curve vs. measured share of candidates per Jaccard bin (4.8 x 1.8)
        fig, axes = plt.subplots(1, 2, figsize=(4.8, 1.8), sharey=True)
        s_ = np.linspace(0, 1, 200)
        for ax, (rep, name) in zip(axes, reps):
            for (b_, r_), color in zip(shown, shown_colors):
                pts = [c for c in curve if c["representation"] == rep
                       and int(c["b"]) == b_ and int(c["r"]) == r_]
                if not pts:
                    continue
                ax.plot(s_, 1 - (1 - s_ ** r_) ** b_, color=color, linewidth=1.0,
                        label=f"b={b_}, r={r_} (t={(1 / b_) ** (1 / r_):.2f})")
                ax.plot([float(c["bin_mid"]) for c in pts], [float(c["empirical"]) for c in pts],
                        "o", color=color, markersize=2.2)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
            ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
            ax.set_xlabel(f"Jaccard similarity ({name})")
        axes[0].set_ylabel("P(candidate)")
        h, lab = axes[0].get_legend_handles_labels()
        fig.legend(h, lab, frameon=False, loc="center right", handlelength=1.2)
        save(fig, "fig_br_scurve", rect=(0, 0, 0.72, 1), w_pad=1.0)

        # ---- Jaccard distribution of duplicate and non-duplicate pairs (4.8 x 2.0): shingles,
        # shingles + DF (pooled over the bootstraps), MSMP+
        jac_reps = [(ours, "shingles"), ("words_kauto_dfauto", "shingles, DF"),
                    (baseline, BASE_LABEL["name"])]
        fig, axes = plt.subplots(1, 3, figsize=(4.8, 2.0), sharey=True)
        ts = sorted({(int(r["b"]), int(r["r"]), float(r["t"])) for r in fail}, key=lambda x: x[1])
        for ax, (rep, name) in zip(axes, jac_reps):
            for pairs, color, style in (("duplicate", BLUE, "-o"), ("non-duplicate", GRAY, "--s")):
                pts = [d for d in jac if d["representation"] == rep and d["pairs"] == pairs]
                pts = [d for d in pts if float(d["share"]) > 0]   # log scale: no empty bins
                ax.plot([float(d["bin_low"]) + 0.025 for d in pts], [float(d["share"]) for d in pts],
                        style, color=color, markersize=2.0, label=f"{pairs}")
            for i, (b_, r_, t_) in enumerate(t for t in ts if t[:2] in shown):
                ax.axvline(t_, color=ORANGE, linewidth=0.6, linestyle=":",
                           label="t of five settings" if i == 0 else None)
            ax.set_yscale("log"); ax.set_ylim(1e-6, 1); ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"])
            # mathtext sets exponents at ~70% of the label size: 8.6 pt labels -> 6 pt exponents
            ax.tick_params(axis="y", labelsize=8.6)
            ax.set_xlabel(f"Jaccard ({name})")
        axes[0].set_ylabel("Share of pairs")
        axes[0].legend(frameon=False, loc="lower left", handlelength=1.4)
        save(fig, "fig_br_jaccard", w_pad=0.6)


if __name__ == "__main__":
    main()
