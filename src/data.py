"""Loading the TV dataset and MSM-style text cleaning."""
import json
import re
from dataclasses import dataclass, field

_SPACES = re.compile(r"\s+")
_REMOVE = re.compile(r"[,/\\]")  # MSM: remove common characters such as commas and slashes

CLEANING = {"drop_diag": True, "norm_units": True}
#   drop_diag  - remove the diagonal measurement that shops add next to the size class, in all
#                titles and values, e.g. 'Class 45910" Diag.' (Best Buy, decimal point lost),
#                '(45.9" Diag.)', '(31.5" Measured Diagonally)', '(64.5-Inch diag)'. It repeats
#                the size and makes TMWM see 46" vs 45910" as a model-word conflict, also within
#                a single title.
#   norm_units - unit normalisation as in MSMP+ (Hartveld et al.): '"', 'inch', 'inches', '-inch',
#                'in.' -> 'inch'; 'hz', 'hertz', '-hz', ' hz' -> 'hz', attached to the number.
# Both are on in all experiments; run_msm.py --cleaning basic switches both off (only the MSM
# paper's cleaning: lower case, commas/slashes, white space).
_ABBR = {"drop_diag": "dd", "norm_units": "nu"}

_DIAG = re.compile(r'\(?\s*(?:\d+(?:\.\d+)?\s*(?:"|”|\'|-?\s*inch(?:es)?)?\s*(?:screen\s+)?(?:measured\s+)?'
                   r'diag(?:onal(?:ly)?|\.)?(?:\s+size)?|\(\s*diagonal)\s*\)?')
CLEANING_VERSION = 3   # bump when a cleaning regex changes, so cached MSM components are recomputed
_INCH = re.compile(r'(\d+(?:\.\d+)?)\s*-?\s*(?:"|”|inches\b|inch\b|in\.(?=\s|$))')
_HZ = re.compile(r'(\d+(?:\.\d+)?)\s*-?\s*(?:hertz|hz)\b')


def cleaning_tag() -> str:
    """Short name of the active cleaning settings, used in cache file names."""
    return ("-".join(_ABBR[k] for k, on in sorted(CLEANING.items()) if on) or "none") + f"_v{CLEANING_VERSION}"


def clean_text(s: str) -> str:
    """Cleaning of titles, keys and values: lower case, remove the repeated diagonal size,
    normalise units, remove commas/slashes, collapse white space."""
    s = s.lower()
    if CLEANING["drop_diag"]:
        s = _DIAG.sub(" ", s)                           # 46" class 45910" diag. -> 46" class
    if CLEANING["norm_units"]:
        s = _HZ.sub(r"\1hz", _INCH.sub(r"\1inch", s))  # 46" -> 46inch, 60 hz -> 60hz
    s = _REMOVE.sub(" ", s)
    return _SPACES.sub(" ", s).strip()


@dataclass
class Product:
    pid: int
    shop: str
    title: str                     # raw title
    model_id: str                  # gold label; NEVER used by the detection method
    features: dict                 # raw key-value pairs
    ctitle: str = ""               # cleaned title
    cfeatures: dict = field(default_factory=dict)  # cleaned key -> cleaned value
    brand: str | None = None


def load_products(path: str) -> list[Product]:
    """Flatten the JSON (grouped by modelID) into a list of products."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    products = []
    for model_id, items in raw.items():
        for it in items:
            p = Product(pid=len(products), shop=it["shop"], title=it["title"],
                        model_id=it["modelID"], features=it["featuresMap"])
            p.ctitle = clean_text(p.title)
            p.cfeatures = {clean_text(k): clean_text(v) for k, v in p.features.items()}
            products.append(p)
    return products
