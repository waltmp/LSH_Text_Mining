"""Representation quality without LSH noise: rank the comparable pairs by their
exact Jaccard similarity and measure pair completeness when only the top x% of
all pairs is compared. This is the best any LSH setting on that representation
can do at that budget, so it isolates the representation from MinHash/banding.
"""
import numpy as np
import scipy.sparse as sp

BUDGETS = (0.005, 0.01, 0.02, 0.05, 0.10)


def pc_at_budgets(sets, idx, shops, gold, N, budgets=BUDGETS):
    """PC when the top `budget` fraction of all pairs in idx (cross-shop pairs,
    ranked by exact Jaccard) is compared. gold = set of pair keys i * N + j."""
    idx = np.asarray(idx)
    vocab, rows, cols = {}, [], []
    for c, i in enumerate(idx):
        for t in sets[i]:
            rows.append(c)
            cols.append(vocab.setdefault(t, len(vocab)))
    M = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(idx), len(vocab)))
    inter = (M @ M.T).toarray()
    size = np.asarray(M.sum(axis=1)).ravel()
    a, b = np.triu_indices(len(idx), 1)
    shop = np.asarray(shops)[idx]
    keep = shop[a] != shop[b]
    a, b = a[keep], b[keep]
    jac = inter[a, b] / np.maximum(size[a] + size[b] - inter[a, b], 1)
    keys = idx[a].astype(np.int64) * N + idx[b]
    is_gold = np.isin(keys, np.fromiter(gold, dtype=np.int64)) if gold else np.zeros(len(keys), bool)
    order = np.argsort(-jac, kind="stable")
    found = np.cumsum(is_gold[order])
    total_pairs = len(idx) * (len(idx) - 1) // 2
    out = {}
    for f in budgets:
        n = min(int(f * total_pairs), len(order))
        out[f] = found[n - 1] / len(gold) if n > 0 and gold else 0.0
    return out
