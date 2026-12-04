"""Optional extra rules (all OFF by default, so earlier results stay reproducible).

Set through the command line (experiments/common.py) and passed to worker processes via
environment variables:

  TV_DIAG_RULE=<tol>  diagonal rule: two listings whose screen diagonals (whole inches) both
                      are known and differ by more than <tol> inch get infinite distance in
                      MSM, like same-shop and different-brand pairs.
  TV_CONSTRAINT_LSH=1 LSH candidates that MSM gives infinite distance anyway (same shop,
                      different brand, and with the diagonal rule a different diagonal) are
                      dropped BEFORE the comparisons are counted.
  TV_SIG_CHECK=1      signature check (LSH slides, "LSH summary"): a candidate pair is kept only
                      if its MinHash signatures agree in at least a share t = (1/b)^(1/r) of
                      all n rows, i.e. its estimated Jaccard similarity reaches the threshold.
  TV_DF_FILTER=<θ>    features (shingles / model words) that occur in more than a share θ of
                      the TRAINING listings are removed from every listing before MinHash; a
                      listing that becomes empty keeps its unfiltered set.
"""
import os
import re
from collections import Counter

# ------------------------------------------------------------------ configuration
def diag_tol():
    """Tolerance of the diagonal rule in inch, or None when the rule is off."""
    v = os.environ.get("TV_DIAG_RULE", "")
    return float(v) if v != "" else None


def constraint_lsh() -> bool:
    return os.environ.get("TV_CONSTRAINT_LSH", "") == "1"


def sig_check() -> bool:
    return os.environ.get("TV_SIG_CHECK", "") == "1"


def df_filter():
    """θ of the DF filter: a float, 'auto' (tuned per bootstrap on training PC), 'tune' (tuned
    per bootstrap and (b, r) on training F1 together with MSM) or None (off)."""
    v = os.environ.get("TV_DF_FILTER", "")
    return None if v == "" else (v if v in ("auto", "tune") else float(v))


def options_tag() -> str:
    """Suffix of result files for the active options ('' if all are off)."""
    out = ""
    if diag_tol() is not None:
        out += "_diag" if diag_tol() == 0 else f"_diag{diag_tol():g}"
    if constraint_lsh():
        out += "_cl"
    th = df_filter()
    if th is not None:
        out += f"_df{th}" if th in ("auto", "tune") else f"_df{th:g}"
    if sig_check():
        out += "_sc"
    return out


# ------------------------------------------------------------------ screen diagonal
# Parsed from the RAW text (cleaning removes slashes, needed for Best Buy's 28-1/2").
_NUM = r"(?<![\d.])(\d{1,3}(?:\.\d+)?)(?:\s*-\s*(\d)/(\d{1,2}))?"
_INCH = r"\s*(?:\"|”|''|-?\s*inch(?:es)?\b|-?\s*in\.?(?=[\s,)]|$))"
_TITLE_INCH = re.compile(_NUM + _INCH, re.I)
_ANY_NUM = re.compile(_NUM)
CLASS_KEYS = ("screen size class",)                         # the advertised size class
SIZE_KEYS = ("screen size", "screen size:", "diagonal size", "diagonal image size:")
MEASURED_KEYS = ("screen size (measured diagonally)",)      # e.g. 28-1/2" for a 29" class
MIN_INCH, MAX_INCH = 3, 120


def _to_inch(m):
    whole, num, den = m.group(1), m.group(2), m.group(3)
    v = float(whole)
    if num and den and float(den) > 0:
        v += float(num) / float(den)
    return v


def _plausible(v):
    return v is not None and MIN_INCH <= v <= MAX_INCH


def _first(regex, text):
    for m in regex.finditer(text):
        v = _to_inch(m)
        if _plausible(v):
            return v
    return None


def diagonal(product):
    """Screen diagonal in whole inches (rounded half up), or None.

    Order: the size in the title (first number followed by an inch unit; after the class),
    the 'Screen Size Class' field, a 'Screen Size' / 'Diagonal' field (first number = the
    class in '46" Class (45.9" Diag.)'), and last the measured diagonal (Best Buy writes
    it as 28-1/2", so it can be one inch below the class)."""
    feats = {k.strip().lower(): v for k, v in product.features.items()}
    v = _first(_TITLE_INCH, product.title)
    for keys in (CLASS_KEYS, SIZE_KEYS, MEASURED_KEYS):
        if v is not None:
            break
        for k in keys:
            if k in feats:
                v = _first(_ANY_NUM, feats[k])
                if v is not None:
                    break
    return None if v is None else int(v + 0.5)


def diag_conflicts(diags, i, j, tol):
    """Boolean array: True where both diagonals are known and differ by more than tol."""
    import numpy as np
    d = np.array([-1 if x is None else x for x in diags], dtype=float)
    di, dj = d[i], d[j]
    return (di >= 0) & (dj >= 0) & (np.abs(di - dj) > tol)


# ------------------------------------------------------------------ document-frequency filter
def apply_df_filter(sets, train, theta):
    """Remove features that occur in more than theta of the training listings."""
    df = Counter()
    for i in train:
        df.update(sets[i])
    limit = theta * len(train)
    common = {f for f, c in df.items() if c > limit}
    return [(s - common) or s for s in sets]
