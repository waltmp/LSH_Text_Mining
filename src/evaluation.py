"""Bootstrapping, ground truth and evaluation measures.

All measures are computed on pairs of products. A pair is encoded as one
integer key i * N + j with i < j, where N is the total number of products.
"""
import os
import re
from collections import Counter

import numpy as np

_NON_ALNUM = re.compile(r"[^a-z0-9]")


def pair_key(i, j, N):
    i, j = np.minimum(i, j), np.maximum(i, j)
    return i.astype(np.int64) * N + j


BOOTSTRAP_MODES = ("stratified", "plain", "cluster")


def bootstrap_mode() -> str:
    """'stratified' (default), 'plain' or 'cluster' (see bootstrap_split), set by --bootstrap."""
    mode = os.environ.get("TV_BOOTSTRAP", "stratified")
    if mode not in BOOTSTRAP_MODES:
        raise ValueError(f"TV_BOOTSTRAP must be one of {BOOTSTRAP_MODES}, got {mode!r}")
    return mode


def bootstrap_split(products, rng: np.random.Generator, mode: str | None = None):
    """One bootstrap split into (train, test) listing indices.

    stratified (default): every listing belongs to the stratum of its cluster size (the number
      of listings with the same verbatim (exact) modelID: 1, 2, 3 or 4; used only for
      splitting and evaluation, never as a method input). Within every stratum of m listings,
      m listings are drawn with replacement; the distinct drawn listings (~63%) form the
      training set, the never-drawn listings the test set. As in van Dam et al. (2016), a product
      can be split between train and test, but every stratum keeps its share of listings.
    plain: N listings drawn with replacement, no strata (the protocol of MSMP / MSMP+).
    cluster: whole products drawn with replacement per cluster-size stratum; all listings of a
      drawn product go to train, so a product is never split between train and test.
    """
    N = len(products)
    mode = mode or bootstrap_mode()
    if mode == "plain":
        drawn = np.unique(rng.integers(0, N, N))
        return drawn, np.setdiff1d(np.arange(N), drawn)
    if mode == "stratified":
        # strata always use the exact modelID, also with --gold normalised: the splits are
        # then identical for both gold standards, so their results can be compared per bootstrap
        size = Counter(gold_label(p.model_id, "exact") for p in products)
        stratum = np.array([size[gold_label(p.model_id, "exact")] for p in products])
        drawn = []
        for s_ in sorted(set(stratum.tolist())):
            members = np.flatnonzero(stratum == s_)
            drawn.append(members[rng.integers(0, len(members), len(members))])
        drawn = np.unique(np.concatenate(drawn))
        return drawn, np.setdiff1d(np.arange(N), drawn)
    groups = {}
    for i, p in enumerate(products):
        groups.setdefault(gold_label(p.model_id, "exact"), []).append(i)
    strata = {}
    for label in sorted(groups):                       # deterministic order
        strata.setdefault(len(groups[label]), []).append(groups[label])
    train = []
    for size in sorted(strata):
        clusters = strata[size]
        for c in np.unique(rng.integers(0, len(clusters), len(clusters))):
            train.extend(clusters[c])
    train = np.array(sorted(train), dtype=np.int64)
    return train, np.setdiff1d(np.arange(N), train)


def make_splits(products, n_bootstraps: int, seed: int, mode: str | None = None):
    """The bootstrap splits of a run (identical for every script and method)."""
    rng = np.random.default_rng(seed)
    return [bootstrap_split(products, rng, mode) for _ in range(n_bootstraps)]


GOLD_MODES = ("exact", "normalised")


def gold_mode() -> str:
    """Gold standard in use: 'exact' (default) or 'normalised' (set by --gold; read from the
    environment so that worker processes use the same mode)."""
    mode = os.environ.get("TV_GOLD", "exact")
    if mode not in GOLD_MODES:
        raise ValueError(f"TV_GOLD must be one of {GOLD_MODES}, got {mode!r}")
    return mode


def gold_label(model_id: str, mode: str | None = None) -> str:
    """Label that defines the gold standard (evaluation and tuning only, never a method input).
    normalised: modelIDs equal after lower-casing and removing all non-alphanumeric characters
    ('LC-60LE550U' = 'LC60LE550U', 'E470i-A0' = 'E470I-A0'); suffix variants such as
    'UN46EH5300' vs 'UN46EH5300FXZA' stay different. exact: the modelID verbatim."""
    if (mode or gold_mode()) == "exact":
        return model_id
    return _NON_ALNUM.sub("", model_id.lower())


def true_pairs(products, idx, mode: str | None = None) -> set:
    """Gold duplicate pairs within idx: equal gold labels (see gold_label)."""
    N = len(products)
    by_model = {}
    for i in idx:
        by_model.setdefault(gold_label(products[i].model_id, mode), []).append(int(i))
    out = set()
    for members in by_model.values():
        for a in range(len(members)):
            for b in range(a + 1, len(members)):
                i, j = sorted((members[a], members[b]))
                out.add(i * N + j)
    return out


def n_pairs(n: int) -> int:
    return n * (n - 1) // 2


def harmonic(a, b):
    return 0.0 if a + b == 0 else 2 * a * b / (a + b)


def lsh_metrics(candidates: set, gold: set, n: int) -> dict:
    """Pair quality, pair completeness, F1* and fraction of comparisons."""
    found = len(candidates & gold)
    pq = found / len(candidates) if candidates else 0.0
    pc = found / len(gold) if gold else 0.0
    return {"PQ": pq, "PC": pc, "F1star": harmonic(pq, pc),
            "fraction": len(candidates) / n_pairs(n), "n_candidates": len(candidates)}


def clusters_to_pairs(clusters, N) -> set:
    out = set()
    for c in clusters:
        c = sorted(c)
        for a in range(len(c)):
            for b in range(a + 1, len(c)):
                out.add(c[a] * N + c[b])
    return out


def f1_score(pred: set, gold: set) -> dict:
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold) if gold else 0.0
    return {"precision": p, "recall": r, "F1": harmonic(p, r)}
