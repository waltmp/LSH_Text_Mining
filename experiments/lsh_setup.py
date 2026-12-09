"""Signatures and candidate pairs for the chosen representation (shared by the LSH scripts).

Options (src/rules.py): --df-filter makes the signatures depend on the training listings
(pass train), --constraint-lsh drops candidates that MSM gives infinite distance anyway."""
import numpy as np
from common import MINHASH_SEED

from src.lsh import MinHasher, lsh_candidates, represent_all
from src.lsh import threshold
from src.rules import apply_df_filter, constraint_lsh, df_filter, sig_check

_ALLOWED = {}
LAST = {"n_lsh": 0}   # LSH candidates of the last candidates() call, before the checks


_ENV = object()


def feature_sets(products, rep, k, train=None, theta=_ENV):
    """Feature sets of all listings; theta: DF threshold (default: the --df-filter option)."""
    sets = represent_all(products, rep, k)
    if theta is _ENV:
        theta = df_filter()
        if theta == "auto":
            raise ValueError("--df-filter auto: pass the tuned theta (experiments/tuning.py)")
    if theta is not None:
        if train is None:
            raise ValueError("--df-filter needs the training listings (pass train)")
        sets = apply_df_filter(sets, train, theta)
    return sets


def signatures_for(products, rep, k, n, train=None, theta=_ENV):
    return MinHasher(n, MINHASH_SEED).signatures(feature_sets(products, rep, k, train, theta))


def representation_per_bootstrap(products, splits, args):
    """(k, θ) per bootstrap: fixed values, or tuned on each training set (--k / --df-filter auto)."""
    import os
    from common import RESULTS, gold_tag, tag
    from tuning import per_bootstrap
    from src.evaluation import bootstrap_mode
    th = df_filter()
    if th == "tune":   # θ is chosen later on training F1 (run_lsh_msm.py); here only k
        th_k = None
        name = (f"tuning_{args.rep}" + (f"_k{args.k}" if args.rep == "words" else "")
                + f"_{bootstrap_mode()}_{len(splits)}bs{gold_tag()}.csv")
        ks = per_bootstrap(products, splits, args.rep, args.k, th_k, args.workers,
                           os.path.join(RESULTS, name))
        return [(k, "tune") for k, _ in ks]
    name = (f"tuning_{args.rep}" + (f"_k{args.k}" if args.rep == "words" else "")
            + ("" if th is None else ("_dfauto" if th == "auto" else f"_df{th:g}"))
            + f"_{bootstrap_mode()}_{len(splits)}bs{gold_tag()}.csv")   # independent of --sig-check etc.;
    # k and θ are tuned on training PC, which depends on the gold standard: one cache per gold
    return per_bootstrap(products, splits, args.rep, args.k, th, args.workers,
                         os.path.join(RESULTS, name))


def allowed_keys(products):
    """Sorted keys of the pairs MSM can compare (different shop and brand, diagonal rule)."""
    if "keys" not in _ALLOWED:
        from src.pipeline import load
        _ALLOWED["keys"] = load()[2]
    return _ALLOWED["keys"]


def signature_check(sig, cand, t, N, chunk=10_000):
    """Keep the candidate pairs whose signatures agree in at least a share t of all rows
    (the estimated Jaccard similarity, LSH slides: 'check that candidate pairs really do
    have similar signatures'). Done in chunks to bound memory."""
    keys = np.fromiter(cand, dtype=np.int64)
    keep = np.zeros(len(keys), dtype=bool)
    for s in range(0, len(keys), chunk):
        k = keys[s:s + chunk]
        agree = (sig[:, k // N] == sig[:, k % N]).mean(axis=0)
        keep[s:s + chunk] = agree >= t
    return set(keys[keep].tolist())


def candidates(sig, idx, b, r, products):
    """LSH candidate pairs among idx (pair keys i * N + j). As in the MSMP / MSMP+ papers,
    same-shop pairs are kept, so they count as comparisons; MSM gives them infinite distance.
    With --constraint-lsh those pairs (and other infinite-distance pairs) are dropped first."""
    cand = lsh_candidates(sig, idx, b, r, len(products))
    LAST["n_lsh"] = len(cand)
    if sig_check() and cand:
        cand = signature_check(sig, cand, threshold(b, r), len(products))
    if constraint_lsh() and cand:
        arr = np.fromiter(cand, dtype=np.int64)
        cand = set(arr[np.isin(arr, allowed_keys(products))].tolist())
    return cand
