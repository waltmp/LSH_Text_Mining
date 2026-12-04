"""Shared setup, MSM evaluation and the MSM grid search used by all experiments.

Parameter tuning follows the MSM paper (van Bezu et al. 2015): a grid search on
the training products maximising F1, after which the chosen parameters are
applied to the test products.
"""
import itertools
import os
import pickle
from collections import Counter

import numpy as np

from .brands import get_brand
from .data import cleaning_tag, load_products
from .evaluation import clusters_to_pairs, f1_score, gold_label, harmonic
from .msm import cluster, msm_similarity, precompute_components
from .rules import diag_conflicts, diag_tol, diagonal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "TVs-all-merged.json")
CACHE_DIR = os.path.join(ROOT, "results", "cache")

# Grids with step 0.1, as in the MSM paper. Ranges where the paper's optima
# (alpha 0.60, beta 0, gamma 0.76, epsilon 0.52, mu 0.65) cannot lie are cut to
# keep the search feasible; epsilon is cheap and searched in steps of 0.05.
GAMMA_GRID = [0.5, 0.6, 0.7, 0.8, 0.9]
ALPHA_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]   # 1.0 = cosine shortcut never fires
BETA_GRID = [0.0]   # beta (TMWM final threshold) fixed at 0, following van Bezu et al. (2015),
                    # where beta = 0 is always optimal; not tuned
MU_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
EPS_GRID = [round(x, 2) for x in np.arange(0.10, 0.901, 0.05)]

# Grid for MSM after LSH, which is tuned again for every (b, r) and bootstrap. To keep
# that feasible, gamma is restricted to the values the full grid search mostly selected
# for MSM on all pairs (0.7 or 0.8 in 14 of 20 bootstraps); alpha, mu and epsilon keep
# their full grids, beta = 0 as everywhere. A smaller grid can only lower the F1 of LSH + MSM.
FULL_GRID = {"gamma": GAMMA_GRID, "alpha": ALPHA_GRID, "beta": BETA_GRID, "mu": MU_GRID}
LSH_GRID = {"gamma": [0.7, 0.8], "alpha": ALPHA_GRID, "beta": BETA_GRID, "mu": MU_GRID}


def _base_valid(products):
    """Pairs MSM can compare: different shop and no conflicting known brands."""
    N = len(products)
    ii, jj = np.triu_indices(N, 1)
    shop = np.array([p.shop for p in products])
    brand = np.array([p.brand or "" for p in products])
    ok = (shop[ii] != shop[jj]) & ~((brand[ii] != "") & (brand[jj] != "") & (brand[ii] != brand[jj]))
    return np.stack([ii[ok], jj[ok]], axis=1)


def load():
    """Products and the finite-distance pairs of MSM (as index pairs and keys i * N + j).
    With the diagonal rule (src/rules.py) pairs with different diagonals are dropped too."""
    products = load_products(DATA)
    for p in products:
        p.brand = get_brand(p)
        p.diag = diagonal(p)
    N = len(products)
    valid = _base_valid(products)
    tol = diag_tol()
    if tol is not None:
        valid = valid[~diag_conflicts([p.diag for p in products], valid[:, 0], valid[:, 1], tol)]
    keys = valid[:, 0].astype(np.int64) * N + valid[:, 1]
    return products, valid, keys


def components(products, valid, gamma):
    """MSM components of the pairs `valid` for one gamma. Computed once for all base pairs
    (_base_valid) and cached on disk; a subset (diagonal rule) is taken from that."""
    # the cleaning settings are part of the name, so changing them never reuses a stale cache
    path = os.path.join(CACHE_DIR, f"msm_components_{cleaning_tag()}_gamma{gamma:.2f}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            comp = pickle.load(f)
    else:
        comp = precompute_components(products, _base_valid(products), gamma)
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(comp, f)
    base = _base_valid(products)
    if len(base) == len(valid):
        return comp
    N = len(products)
    pos = np.searchsorted(base[:, 0].astype(np.int64) * N + base[:, 1],
                          valid[:, 0].astype(np.int64) * N + valid[:, 1])
    return {k: v[pos] for k, v in comp.items()}


def all_components(products, valid, gammas=None):
    return {g: components(products, valid, g) for g in (gammas or GAMMA_GRID)}


def _selection(N, valid, keys, idx, candidates):
    inside = np.zeros(N, dtype=bool)
    inside[idx] = True
    sel = inside[valid[:, 0]] & inside[valid[:, 1]]
    if candidates is not None:
        sel &= np.isin(keys, candidates)
    return np.flatnonzero(sel)


def run_msm(N, valid, keys, comps, idx, gold, params, candidates=None):
    """Run MSM on the products idx with params = dict(gamma, alpha, beta, mu, epsilon).
    If candidates (pair keys) is given, non-candidate pairs get infinite distance."""
    sel = _selection(N, valid, keys, idx, candidates)
    comp = comps[params["gamma"]]
    dist = 1 - msm_similarity(comp, params["mu"], params["alpha"], params["beta"], sel)
    clusters = cluster(valid[sel, 0], valid[sel, 1], dist, set(keys[sel].tolist()), N,
                       params["epsilon"])
    res = f1_score(clusters_to_pairs(clusters, N), gold)
    res["n_msm_comparisons"] = len(sel)
    return res


def _f1_path(pi, pj, dist, finite_keys, N, labels, n_gold, eps_grid):
    """F1 of MSM's clustering for every epsilon in eps_grid, in one pass.

    Single linkage merges in order of increasing distance, so the clustering at a
    larger epsilon extends the clustering at a smaller one. Used for tuning only;
    labels (modelIDs) are used to count true positives, never to cluster.
    Produces exactly the same clusters as cluster() for each epsilon.
    """
    order = np.argsort(dist, kind="stable")
    parent, members, lab = {}, {}, {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    pred = tp = 0
    out = []
    e = 0
    for eps in eps_grid:
        while e < len(order) and dist[order[e]] < eps:
            k = order[e]; e += 1
            a, b = int(pi[k]), int(pj[k])
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            ma, mb = members.get(ra, [ra]), members.get(rb, [rb])
            if all((min(x, y) * N + max(x, y)) in finite_keys for x in ma for y in mb):
                la, lb = lab.get(ra, Counter({labels[ra]: 1})), lab.get(rb, Counter({labels[rb]: 1}))
                pred += len(ma) * len(mb)
                tp += sum(c * lb[m] for m, c in la.items() if m in lb)
                parent[rb] = ra
                members[ra] = ma + mb; members.pop(rb, None)
                lab[ra] = la + lb; lab.pop(rb, None)
        p = tp / pred if pred else 0.0
        r = tp / n_gold if n_gold else 0.0
        out.append(harmonic(p, r))
    return out


def tune_msm(products, valid, keys, comps, idx, gold, candidates=None, grid=None):
    """Grid search over (gamma, alpha, beta, mu, epsilon) maximising F1 on idx.
    grid: dict with lists for gamma, alpha, beta, mu (default FULL_GRID)."""
    grid = grid or FULL_GRID
    N = len(products)
    labels = [gold_label(p.model_id) for p in products]   # same gold standard as true_pairs
    sel = _selection(N, valid, keys, idx, candidates)
    pi, pj = valid[sel, 0], valid[sel, 1]
    finite = set(keys[sel].tolist())
    best_f1, best = -1.0, None
    for gamma in grid["gamma"]:
        comp = comps[gamma]
        for alpha, beta, mu in itertools.product(grid["alpha"], grid["beta"], grid["mu"]):
            dist = 1 - msm_similarity(comp, mu, alpha, beta, sel)
            for eps, f1 in zip(EPS_GRID, _f1_path(pi, pj, dist, finite, N, labels, len(gold), EPS_GRID)):
                if f1 > best_f1:
                    best_f1 = f1
                    best = {"gamma": gamma, "alpha": alpha, "beta": beta, "mu": mu, "epsilon": eps}
    return best_f1, best
