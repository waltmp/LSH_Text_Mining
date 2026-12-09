"""Product representations, MinHash and banded LSH, implemented from scratch.

Representations (choose with represent(product, rep, k)):
  "words" (ours) - character k-shingles taken inside every word of the
                   cleaned title, after removing the shop names (and 'refurbished')
                   that shops add to their own titles. Each word is padded as ^word$, so a
                   word of at most k-2 characters becomes one shingle (the word
                   itself) and a long word (e.g. a product code) several
                   overlapping ones. Shingles never cross word boundaries, so
                   word order does not matter. Default k = 7.
  "msmp"         - baseline MSMP (van Dam et al. 2016): the title model words as
                   whole tokens (k is ignored).
  "msmpplus"     - baseline MSMP+ (Hartveld et al. 2018): title model words,
                   plus key-value model words (decimal numbers with an optional
                   alphabetic unit, of which only the number is kept), and a title
                   model word also counts when it occurs in the product's values
                   (Algorithm 1 of the paper). Whole tokens, k is ignored. The unit
                   normalisation of MSMP+ (inch / hz) is done in data.clean_text.
"""
import re

import numpy as np

from .msm import title_model_words

SHOP_WORDS = re.compile(r"newegg\.com|best buy|thenerds\.net|amazon\.com|refurbished:?")

PRIME = 2_147_483_647  # 2^31 - 1, larger than the number of distinct shingles


REPRESENTATIONS = ("words", "msmp", "msmpplus")

# MSMP+ key-value model words: ^\d+(\.\d+)?[a-zA-Z]+$|^\d+(\.\d+)?$ ; only the number is kept
KV_MODEL_WORD = re.compile(r"^(\d+(?:\.\d+)?)[a-zA-Z]+$|^(\d+(?:\.\d+)?)$")


def msmpplus_sets(products) -> list:
    """MSMP+ binary vectors of all products, each as the set of its 1-entries.

    Algorithm 1 of Hartveld et al.: MW = all title model words (MW_title) and all
    key-value model words (MW_value) of all products; b^p_mw = 1 if
    mw_title in title(p), or mw_title in values(p), or mw_value in values(p).
    'In values(p)' is taken as: equal to one of the (cleaned) value tokens of p.
    Only the numeric part of a key-value model word is kept ('20.8lbs' -> '20.8').
    """
    value_tokens = [[tok for v in p.cfeatures.values() for tok in v.split()] for p in products]
    title_mw = [set(title_model_words(p.ctitle)) for p in products]
    mw_title_all = set().union(*title_mw)
    out = []
    for p, tmw, vtok in zip(products, title_mw, value_tokens):
        value_mw = set()
        for t in vtok:
            m = KV_MODEL_WORD.match(t)
            if m:
                value_mw.add(m.group(1) or m.group(2))
        s = tmw | (set(vtok) & mw_title_all) | value_mw
        out.append(s or {f"^no-model-word-{p.pid}$"})
    return out


def word_shingles(title: str, k: int = 7) -> set:
    """Our representation: padded character k-shingles within each title word."""
    out = set()
    for w in SHOP_WORDS.sub(" ", title).split():
        if not re.search(r"[a-z0-9]", w):
            continue                       # skip pure punctuation such as '-'
        w = "^" + w + "$"
        out |= {w[i:i + k] for i in range(max(1, len(w) - k + 1))}
    return out or {"^$"}


def represent(product, rep: str = "words", k: int = 7) -> set:
    """The set of features of one product that goes into MinHash."""
    if rep == "words":
        return word_shingles(product.ctitle, k)
    if rep == "msmp":
        return set(title_model_words(product.ctitle)) or {f"^no-model-word-{product.pid}$"}
    if rep == "msmpplus":
        raise ValueError("msmpplus needs all products (global model-word set): use represent_all")
    raise ValueError(f"unknown representation {rep!r}; choose from {REPRESENTATIONS}")


def represent_all(products, rep: str = "words", k: int = 7) -> list:
    """Feature sets of all products (needed for MSMP+, which uses a global model-word set)."""
    if rep == "msmpplus":
        return msmpplus_sets(products)
    return [represent(p, rep, k) for p in products]


class MinHasher:
    """n hash functions h(x) = (a*x + b) mod p approximate random row permutations."""

    def __init__(self, n: int = 600, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.n = n
        self.a = rng.integers(1, PRIME, n, dtype=np.int64)
        self.b = rng.integers(0, PRIME, n, dtype=np.int64)

    def signatures(self, sets) -> np.ndarray:
        """Signature matrix M of shape (n, number of sets), computed row by row (the MinHash
        algorithm of the LSH lecture): M(i, c) starts at infinity (here p); for every row r
        (feature) h_i(r) is computed once for all i, and for every column c that has a 1 in
        row r, M(i, c) = min(M(i, c), h_i(r))."""
        # rows are numbered in sorted order, so that the row ids (and thus the signatures)
        # do not depend on Python's randomised string hashing / set iteration order
        vocab = {t: i for i, t in enumerate(sorted(set().union(*sets)))}
        cols_of_row = [[] for _ in vocab]     # the columns c with a 1 in row r
        for c, s in enumerate(sets):
            for t in s:
                cols_of_row[vocab[t]].append(c)
        sig = np.full((self.n, len(sets)), PRIME, dtype=np.int64)
        for r, cols in enumerate(cols_of_row):
            h = (self.a * r % PRIME + self.b) % PRIME          # h_i(r) for i = 1..n, once per row
            cols = np.array(cols, dtype=np.int64)
            sig[:, cols] = np.minimum(sig[:, cols], h[:, None])
        return sig


def lsh_candidates(sig: np.ndarray, idx, b: int, r: int, N: int) -> set:
    """Candidate pairs among the products idx: pairs that fall in the same
    bucket for at least one of the b bands of r rows (b * r <= n)."""
    idx = np.asarray(idx)
    found = np.empty(0, dtype=np.int64)   # unique candidate pair keys so far
    pending, n_pending = [], 0            # pair keys of recent bands, may contain duplicates
    for band in range(b):
        # a separate bucket table per band: equal values in different bands never collide
        rows = sig[band * r:(band + 1) * r][:, idx]
        buckets = {}
        for col, prod in enumerate(idx):
            buckets.setdefault(rows[:, col].tobytes(), []).append(int(prod))
        for members in buckets.values():
            if len(members) > 1:
                m = np.array(sorted(members), dtype=np.int64)
                ii, jj = np.triu_indices(len(m), 1)
                pending.append(m[ii] * N + m[jj]); n_pending += len(ii)
        # with many bands the same pairs come back in every band: remove duplicates
        # regularly, so memory stays bounded by the number of distinct candidates
        if n_pending > 2_000_000:
            found = np.unique(np.concatenate([found] + pending)); pending, n_pending = [], 0
    found = np.unique(np.concatenate([found] + pending))
    return set(found.tolist())


def s_curve(s, b: int, r: int):
    """Probability that a pair with Jaccard similarity s becomes a candidate."""
    return 1 - (1 - np.asarray(s) ** r) ** b


def threshold(b: int, r: int) -> float:
    """Similarity at which the S-curve rises most steeply: t = (1/b)^(1/r)."""
    return (1 / b) ** (1 / r)


def exact_band_settings(n: int, t_max: float = 0.96):
    """All (b, r) with b * r = n exactly (r a divisor of n), i.e. every setting uses the
    whole signature and has the full, steep S-curve; sorted by threshold, t <= t_max."""
    out = [(n // r, r) for r in range(1, n + 1) if n % r == 0 and threshold(n // r, r) <= t_max]
    return sorted(out, key=lambda br: threshold(*br))


HIGH_TARGETS = (0.97, 0.99)   # extra high thresholds: more points at the smallest fractions


def band_settings(n: int, t_step: float = 0.05, tol: float = 0.01, high=HIGH_TARGETS):
    """(b, r) chosen from target thresholds (pick t, then b and r).

    Targets t = t_step, 2*t_step, ..., < 1 (as in Hartveld et al.: t from 0 to 1 in steps
    of 0.05) and the extra high targets 0.97, 0.99, plus (b, r) = (n, 1) for t close to 0. For every target
    the (b, r) with b * r <= n whose threshold (1/b)^(1/r) is closest to it is taken;
    among all (b, r) within `tol` of the target, the one using the most signature rows
    (largest b * r, ideally = n) wins, because more rows give a steeper S-curve.
    The first b * r rows of the signature are used; n - b * r rows stay unused.
    Returned sorted by threshold, without duplicates."""
    options = [(b, r) for r in range(1, n + 1) for b in range(1, n // r + 1)]
    out = [(n, 1)]
    targets = [i * t_step for i in range(1, int(round(1 / t_step)))] + list(high)
    for target in targets:
        best = min(abs(threshold(b, r) - target) for b, r in options)
        near = [(b, r) for b, r in options if abs(threshold(b, r) - target) <= max(best, tol)]
        choice = max(near, key=lambda br: (br[0] * br[1], -abs(threshold(*br) - target)))
        if choice not in out:
            out.append(choice)
    return sorted(out, key=lambda br: threshold(*br))
