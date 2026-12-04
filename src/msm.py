"""Multi-component Similarity Method (MSM), van Bezu et al. (SAC 2015).

The pairwise similarity combines three components:
  * avgSim  - similarity of key-value pairs whose keys match (q-grams, q=3, key threshold gamma)
  * mwPerc  - share of model words in the values of the non-matching key-value pairs
  * titleSim- Title Model Words Method (TMWM), adapted to return a similarity, or -1 when
    the title gives no evidence (cosine threshold alpha, final threshold beta); conflicting
    model words give 0 (see CONFLICT_TITLE_SIM)
Products from the same shop or with different brands get infinite distance.
Clustering is single linkage where a merge is forbidden if any cross pair has
infinite distance; merging stops when the smallest distance exceeds epsilon.

Only gamma changes the pairwise components; alpha, beta, mu and epsilon do not.
The components are therefore computed once per gamma (precompute_components)
and combined cheaply for every other parameter setting.
"""
import re
from collections import Counter

import numpy as np
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist

# ---------------------------------------------------------------- q-grams
Q = 3


def qgrams(s: str, q: int = Q) -> Counter:
    s = "#" * (q - 1) + s + "#" * (q - 1)
    return Counter(s[k:k + q] for k in range(len(s) - q + 1))


def qgram_sim(a: Counter, b: Counter) -> float:
    """(n1 + n2 - qgramDistance) / (n1 + n2), as in the MSM paper."""
    n1, n2 = sum(a.values()), sum(b.values())
    dist = sum(((a - b) + (b - a)).values())
    return (n1 + n2 - dist) / (n1 + n2)


# ---------------------------------------------------------------- model words
# Title model words: tokens with at least two of {letters, digits, special characters}
TITLE_MW = re.compile(r"[a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*")
# Value model words (HSM, de Bakker et al. 2013): a (decimal) number, optionally
# followed by letters; only the numeric part is kept.
VALUE_MW = re.compile(r"^(\d+(?:\.\d+)?)[a-z\"]*$")


def title_model_words(title: str) -> list:
    return [w for w in title.split() if TITLE_MW.fullmatch(w)]


def value_model_words(values) -> set:
    out = set()
    for v in values:
        for tok in v.split():
            m = VALUE_MW.match(tok)
            if m:
                out.add(m.group(1))
    return out


def _split_numeric(w: str):
    num = "".join(ch for ch in w if ch.isdigit() or ch == ".")
    non = "".join(ch for ch in w if not (ch.isdigit() or ch == "."))
    return non, num


# ---------------------------------------------------------------- TMWM
DELTA = 0.5     # weight of model-word similarity in the updated name similarity
NAME_W = 0.5    # weight of cosine vs. average Levenshtein similarity
LV_THRESHOLD = 0.5


def _avg_lv_sim(xs, ys) -> float:
    """Average normalised Levenshtein similarity, weighted by word lengths."""
    if not xs or not ys:
        return 0.0
    sim = cdist(xs, ys, scorer=Levenshtein.normalized_similarity)
    w = np.add.outer([len(x) for x in xs], [len(y) for y in ys])
    return float((sim * w).sum() / w.sum())


def tmwm(words_a, words_b, mw_a, mw_b):
    """Title Model Words Method, adapted for MSM, split into parameter-free parts.

    Returns (cos, conflict, name_sim):
      cos      - cosine similarity of the title word sets
      conflict - True if two model words have (approximately) the same
                 non-numeric part but a different numeric part
      name_sim - the final name similarity (cosine/Levenshtein mix, updated with
                 the model-word similarity when similar model words exist)
    title_sim() turns these into the TMWM output for given alpha and beta.
    """
    sa, sb = set(words_a), set(words_b)
    if not sa or not sb:
        return 0.0, False, 0.0
    cos = len(sa & sb) / np.sqrt(len(sa) * len(sb))
    pairs = []
    for x in mw_a:
        nx, dx = _split_numeric(x)
        for y in mw_b:
            ny, dy = _split_numeric(y)
            if Levenshtein.normalized_similarity(nx, ny) > LV_THRESHOLD:
                if dx != dy:
                    return cos, True, 0.0
                pairs.append((x, y))
    name_sim = NAME_W * cos + (1 - NAME_W) * _avg_lv_sim(words_a, words_b)
    if pairs:
        mw_sim = float(np.mean([Levenshtein.normalized_similarity(x, y) for x, y in pairs]))
        name_sim = DELTA * mw_sim + (1 - DELTA) * name_sim
    return cos, False, name_sim


# titleSim for conflicting model words: 0 (evidence against a match, weight mu).
# The paper's TMWM returns -1 (title ignored); set to -1.0 to get that variant
# (run_msm.py --conflict ignore).
CONFLICT_TITLE_SIM = 0.0


def title_sim(cos, conflict, name_sim, alpha, beta):
    """TMWM output for given alpha (cosine shortcut) and beta (final threshold):
    1 if cos > alpha; else CONFLICT_TITLE_SIM for conflicting model words (default 0:
    counted as evidence against a match, with weight mu); else name_sim if it exceeds
    beta; else -1 (no title evidence: MSM then ignores the title)."""
    return np.where(cos > alpha, 1.0,
                    np.where(conflict, CONFLICT_TITLE_SIM,
                             np.where(name_sim > beta, name_sim, -1.0)))


# ---------------------------------------------------------------- components
def precompute_components(products, valid_pairs, gamma):
    """Compute the parameter-free parts of MSM for every valid pair, for one gamma.

    valid_pairs: array of shape (P, 2) with i < j, already excluding pairs from
    the same shop or with different known brands.
    """
    # key neighbours: for every distinct key, the keys with q-gram similarity > gamma
    keys = sorted({k for p in products for k in p.cfeatures})
    kq = [qgrams(k) for k in keys]
    neighbours = {k: [] for k in keys}
    for a in range(len(keys)):
        for b in range(a, len(keys)):
            s = 1.0 if a == b else qgram_sim(kq[a], kq[b])
            if s > gamma:
                neighbours[keys[a]].append((keys[b], s))
                if a != b:
                    neighbours[keys[b]].append((keys[a], s))

    vq = {}
    def vgrams(v):
        if v not in vq:
            vq[v] = qgrams(v)
        return vq[v]
    vcache = {}
    def value_sim(v1, v2):
        key = (v1, v2) if v1 <= v2 else (v2, v1)
        if key not in vcache:
            vcache[key] = qgram_sim(vgrams(v1), vgrams(v2))
        return vcache[key]

    words = [p.ctitle.split() for p in products]
    mws = [title_model_words(p.ctitle) for p in products]

    P = len(valid_pairs)
    avg = np.zeros(P); mwp = np.zeros(P); mratio = np.zeros(P)
    cos = np.zeros(P); conflict = np.zeros(P, dtype=bool); name = np.zeros(P)
    for n, (i, j) in enumerate(valid_pairs):
        fi, fj = products[i].cfeatures, products[j].cfeatures
        sim = 0.0; wsum = 0.0; m = 0
        nmk_i, nmk_j = set(fi), set(fj)
        for q, vq_ in fi.items():
            for r, ks in neighbours[q]:
                if r in fj:
                    sim += ks * value_sim(vq_, fj[r])
                    wsum += ks
                    m += 1
                    nmk_i.discard(q); nmk_j.discard(r)
        avg[n] = sim / wsum if wsum > 0 else 0.0
        mw_i = value_model_words(fi[k] for k in nmk_i)
        mw_j = value_model_words(fj[k] for k in nmk_j)
        tot = len(mw_i) + len(mw_j)
        mwp[n] = 2 * len(mw_i & mw_j) / tot if tot else 0.0
        min_feat = min(len(fi), len(fj))
        mratio[n] = m / min_feat if min_feat else 0.0
        cos[n], conflict[n], name[n] = tmwm(words[i], words[j], mws[i], mws[j])
    return {"avg": avg, "mwp": mwp, "mratio": mratio, "cos": cos, "conflict": conflict, "name": name}


def msm_similarity(comp, mu: float, alpha: float, beta: float, sel=slice(None)) -> np.ndarray:
    """Combine the components into hSim (MSM Algorithm 1)."""
    avg, mwp, mr = comp["avg"][sel], comp["mwp"][sel], comp["mratio"][sel]
    tsim = title_sim(comp["cos"][sel], comp["conflict"][sel], comp["name"][sel], alpha, beta)
    no_title = tsim == -1
    theta1 = np.where(no_title, mr, (1 - mu) * mr)
    theta2 = np.where(no_title, 1 - theta1, 1 - mu - theta1)
    return theta1 * avg + theta2 * mwp + np.where(no_title, 0.0, mu * tsim)


# ---------------------------------------------------------------- clustering
def cluster(pair_i, pair_j, dist, finite_keys: set, N: int, epsilon: float):
    """Adapted single-linkage clustering.

    pair_i, pair_j, dist: the finite-distance pairs (all others are infinite).
    Two clusters may only merge if every cross pair is finite; merging stops
    when the smallest remaining distance is >= epsilon. Returns clusters (size >= 2).
    """
    order = np.argsort(dist, kind="stable")
    order = order[dist[order] < epsilon]
    parent = {}
    members = {}

    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    for e in order:
        a, b = int(pair_i[e]), int(pair_j[e])
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        ma, mb = members.get(ra, [ra]), members.get(rb, [rb])
        if all((min(x, y) * N + max(x, y)) in finite_keys for x in ma for y in mb):
            parent[rb] = ra
            members[ra] = ma + mb
            members.pop(rb, None)
    return [m for m in members.values() if len(m) > 1]
