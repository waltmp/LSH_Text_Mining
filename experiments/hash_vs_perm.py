"""Hash functions vs true random permutations for MinHash.

MinHash in src/lsh.py approximates random row permutations by universal hash functions
h(x) = (a*x + b) mod p. Here the same signatures are computed with true random
permutations of the shingle rows, and both are compared:

1. Jaccard estimate: for ALL product pairs, the fraction of agreeing signature rows vs the
   exact Jaccard similarity; mean absolute error (MAE) per signature length n, for all
   pairs, pairs with Jaccard >= 0.2 and the true duplicate pairs. The theoretical MAE of
   an unbiased estimator with binomial noise, E|N(0, J(1-J)/n)| = sqrt(2/pi) * sd, is
   given for reference.
2. LSH: PC, PQ and fraction of comparisons per (b, r) (the LSH-only target grid) on the
   test products of every bootstrap, with both kinds of signatures.
As a reference for the noise of one random draw, everything is also computed with the same
hash family and another seed ("hash_seed2"): hash vs permutation should differ about as
much as hash vs hash_seed2.

    python hash_vs_perm.py                    # words and msmpplus
    python hash_vs_perm.py --reps words
Writes results/hash_vs_perm_mae.csv and results/hash_vs_perm_lsh.csv; the figure
fig_hash_vs_perm.pdf is made by plots/make_figures.py.
"""
import csv
import os

import numpy as np
import scipy.sparse as sp
from common import BOOTSTRAP_SEED, MINHASH_SEED, RESULTS, gold_suffix, parse_args, settings_for

from src.evaluation import make_splits, gold_label, lsh_metrics, true_pairs
from src.lsh import MinHasher, lsh_candidates, represent_all, threshold
from src.pipeline import load

N_GRID = (25, 50, 100, 200, 300, 400, 600)
PERM_SEED = 11
LABELS = {"words": "LSH (shingles)", "msmpplus": "MSMP+", "msmp": "MSMP"}


def extra(p):
    p.add_argument("--reps", nargs="+", default=["words", "msmpplus"])


def perm_signatures(sets, n, seed=PERM_SEED):
    """MinHash with n true random permutations of the (sorted) shingle vocabulary."""
    vocab = {t: i for i, t in enumerate(sorted(set().union(*sets)))}
    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(len(vocab)) for _ in range(n)]).astype(np.int64)
    sig = np.empty((n, len(sets)), dtype=np.int64)
    for c, s in enumerate(sets):
        sig[:, c] = perms[:, [vocab[t] for t in s]].min(axis=1)
    return sig


def exact_jaccard(sets):
    vocab = {t: i for i, t in enumerate(sorted(set().union(*sets)))}
    rows = [c for c, s in enumerate(sets) for _ in s]
    cols = [vocab[t] for s in sets for t in s]
    M = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(sets), len(vocab)))
    inter = (M @ M.T).toarray()
    size = np.asarray(M.sum(axis=1)).ravel()
    ii, jj = np.triu_indices(len(sets), 1)
    return ii, jj, inter[ii, jj] / (size[ii] + size[jj] - inter[ii, jj])


def estimates(sig, n_grid):
    """Estimated Jaccard of all pairs (i < j) for every n in n_grid (first n rows)."""
    N = sig.shape[1]
    out = {n: [] for n in n_grid}
    for i in range(N - 1):
        cum = np.cumsum(sig[:, i:i + 1] == sig[:, i + 1:], axis=0)
        for n in n_grid:
            out[n].append(cum[n - 1] / n)
    return {n: np.concatenate(v) for n, v in out.items()}


def main():
    args = parse_args(__doc__, extra)
    P, _, _ = load()
    N = len(P)
    labels = np.array([gold_label(p.model_id) for p in P])
    n_grid = [n for n in N_GRID if n <= args.n]
    mae_rows, lsh_rows = [], []
    for rep in args.reps:
        sets = represent_all(P, rep, args.k)
        sigs = {"hash": MinHasher(args.n, MINHASH_SEED).signatures(sets),
                "permutation": perm_signatures(sets, args.n),
                # reference for the noise level: the same hash family with another seed
                "hash_seed2": MinHasher(args.n, MINHASH_SEED + 1).signatures(sets)}
        ii, jj, J = exact_jaccard(sets)
        masks = {"all pairs": np.ones(len(J), bool), "J >= 0.2": J >= 0.2,
                 "duplicates": labels[ii] == labels[jj]}
        for kind, sig in sigs.items():
            est = estimates(sig, n_grid)
            for n in n_grid:
                for mname, m in masks.items():
                    theo = np.sqrt(2 / np.pi) * np.sqrt(J[m] * (1 - J[m]) / n).mean()
                    mae_rows.append({"rep": rep, "kind": kind, "n": n, "pairs": mname,
                                     "n_pairs": int(m.sum()), "MAE": np.abs(est[n][m] - J[m]).mean(),
                                     "bias": (est[n][m] - J[m]).mean(), "MAE_theory": theo})
            print(f"{rep:9s} {kind:12s} MAE at n={args.n}: " + ", ".join(
                f"{r['pairs']} {r['MAE']:.4f} (theory {r['MAE_theory']:.4f})"
                for r in mae_rows if r["rep"] == rep and r["kind"] == kind and r["n"] == args.n),
                flush=True)

        settings = settings_for(args, "targets")
        for bs, (_, test) in enumerate(make_splits(P, args.bootstraps, BOOTSTRAP_SEED)):
            gold = true_pairs(P, test)
            for b, r in settings:
                row = {"rep": rep, "bootstrap": bs, "b": b, "r": r, "t": threshold(b, r)}
                for kind, sig in sigs.items():
                    m = lsh_metrics(lsh_candidates(sig, test, b, r, N), gold, len(test))
                    row.update({f"{c}_{kind}": m[c] for c in ("PC", "PQ", "F1star", "fraction")})
                lsh_rows.append(row)
        sub = [x for x in lsh_rows if x["rep"] == rep]
        for other in ("permutation", "hash_seed2"):
            for c in ("PC", "PQ", "fraction"):
                per = {}
                for x in sub:
                    per.setdefault((x["b"], x["r"]), []).append(x[f"{c}_hash"] - x[f"{c}_{other}"])
                d = np.array([np.mean(v) for v in per.values()])
                print(f"{rep:9s} LSH {c:8s} hash vs {other:11s}: mean |diff| over settings "
                      f"{np.abs(d).mean():.4f}, largest {np.abs(d).max():.4f}", flush=True)

    for name, rows in ((f"hash_vs_perm_mae{gold_suffix()}.csv", mae_rows),
                       (f"hash_vs_perm_lsh{gold_suffix()}.csv", lsh_rows)):
        with open(os.path.join(RESULTS, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    print("-> results/hash_vs_perm_mae.csv, hash_vs_perm_lsh.csv "
          "(figure: python plots/make_figures.py -> fig_hash_vs_perm.pdf)")


if __name__ == "__main__":
    main()
