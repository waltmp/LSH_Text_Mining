"""Shared experiment settings and command-line options.

Every experiment script accepts the same options, for example:

    python run_lsh_msm.py --rep words --k auto                      # k tuned per bootstrap (k = 7)
    python run_lsh_msm.py --rep words --k auto --df-filter auto --sig-check
    python run_lsh_msm.py --rep msmpplus
The default shingle length is k = 7 (SHINGLE_K); other values of k are only used in the
sensitivity analysis (k_sensitivity.py).
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# output folder; TV_RESULTS (or --out) redirects it, e.g. to a test folder
RESULTS = os.environ.get("TV_RESULTS", os.path.join(ROOT, "results"))
os.makedirs(RESULTS, exist_ok=True)
# LaTeX tables: tables/ of the repository, or <TV_RESULTS>/tables for a run in another folder
TABLES = (os.path.join(RESULTS, "tables") if "TV_RESULTS" in os.environ
          else os.path.join(ROOT, "tables"))

# ---- defaults (change here or on the command line) ----
N_BOOTSTRAPS = 20          # 20 bootstraps (the assignment asks for at least 5)
BOOTSTRAP_SEED = 2026      # seed of the bootstrap draws (same splits in every script)
MINHASH_SEED = 7           # seed of the MinHash functions
SIGNATURE_LENGTH = 600     # n = signature length (minhashes), the same for every representation
T_STEP = 0.05              # target LSH thresholds t = 0.05, 0.10, ..., 0.95 (+ t ~ 0);
                           # (b, r) per target: see src/lsh.py band_settings
SHINGLE_K = 7              # shingle length k (chosen on the training sets)
REPRESENTATION = "words"   # "words" (ours), "msmp" (MSMP) or "msmpplus" (MSMP+)


def _int_or_auto(s):
    return s if s == "auto" else int(s)


def _float_or_auto(s):
    return s if s in ("auto", "tune") else float(s)


def parse_args(description, extra=None):
    """Common options; extra(parser) may add script-specific ones."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--rep", default=REPRESENTATION, choices=["words", "msmp", "msmpplus"],
                   help="LSH representation: words (ours), msmp (MSMP) or msmpplus (MSMP+)")
    p.add_argument("--k", type=_int_or_auto, default=SHINGLE_K,
                   help="shingle length k (ignored for msmp and msmpplus); 'auto' = tuned per "
                        "bootstrap on its training listings (experiments/tuning.py)")
    p.add_argument("--bootstraps", type=int, default=N_BOOTSTRAPS, help="number of bootstraps")
    p.add_argument("--n", type=int, default=SIGNATURE_LENGTH, help="MinHash signature length")
    p.add_argument("--t-step", type=float, default=T_STEP,
                   help="step between the target LSH thresholds t")
    p.add_argument("--br-grid", choices=["targets", "exact"], default=None,
                   help="(b, r) settings: 'targets' = closest to t = 0.05, 0.10, ... (b*r <= n), "
                        "'exact' = all b*r = n; default: targets for LSH only, exact for "
                        "LSH + MSM (every setting uses the whole signature)")
    p.add_argument("--gold", choices=["exact", "normalised"], default="exact",
                   help="gold standard (evaluation and tuning only): exact = verbatim modelIDs "
                        "(default); normalised = modelIDs equal after lower-casing and removing "
                        "non-alphanumerics. Results of normalised runs get the suffix _goldnorm")
    p.add_argument("--workers", type=int, default=int(os.environ.get("TV_WORKERS", os.cpu_count())),
                   help="parallel processes (default: env TV_WORKERS or the number of CPUs)")
    p.add_argument("--bootstrap", choices=["stratified", "plain", "cluster"], default="stratified",
                   help="stratified (default): listings drawn per cluster-size stratum; plain: no "
                        "strata (files get _plain); cluster: whole products per stratum (_cluster)")
    # optional rules, all OFF by default (src/rules.py); active ones are added to file names
    p.add_argument("--diag-rule", type=float, nargs="?", const=0.0, default=None, metavar="TOL",
                   help="infinite MSM distance when the screen diagonals differ by more than TOL "
                        "inch (default TOL 0 = whole inches must be equal)")
    p.add_argument("--constraint-lsh", action="store_true",
                   help="drop LSH candidates that MSM gives infinite distance before counting")
    p.add_argument("--sig-check", action="store_true",
                   help="keep only candidates whose signatures agree in >= t = (1/b)^(1/r) of the rows")
    p.add_argument("--df-filter", type=_float_or_auto, default=None, metavar="THETA",
                   help="drop features occurring in more than THETA of the training listings; "
                        "'auto' = θ tuned per bootstrap on training PC; 'tune' = θ tuned per "
                        "bootstrap and (b, r) on training F1 together with MSM (run_lsh_msm.py)")
    if extra:
        extra(p)
    args = p.parse_args()
    # read by src.evaluation / src.rules, also in worker processes
    os.environ["TV_GOLD"] = args.gold
    os.environ["TV_BOOTSTRAP"] = args.bootstrap
    os.environ["TV_DIAG_RULE"] = "" if args.diag_rule is None else str(args.diag_rule)
    os.environ["TV_CONSTRAINT_LSH"] = "1" if args.constraint_lsh else ""
    os.environ["TV_DF_FILTER"] = "" if args.df_filter is None else str(args.df_filter)
    os.environ["TV_SIG_CHECK"] = "1" if args.sig_check else ""
    return args


def gold_tag() -> str:
    """'_goldnorm' for the normalised gold standard, '' for the default (exact modelIDs)."""
    from src.evaluation import gold_mode
    return "_goldnorm" if gold_mode() == "normalised" else ""


def gold_suffix() -> str:
    """Suffix of result files for the non-default settings: '_goldnorm' for the normalised gold
    standard, '_plain' for the unstratified bootstrap, plus the active options
    (src/rules.py: _diag, _cl, _df<θ>)."""
    from src.rules import options_tag
    s = gold_tag()
    b = os.environ.get("TV_BOOTSTRAP", "stratified")
    s += "" if b == "stratified" else f"_{b}"
    return options_tag() + s


def splits_for(products, args):
    """The bootstrap splits (identical in every script and for every method)."""
    from src.evaluation import make_splits
    return make_splits(products, args.bootstraps, BOOTSTRAP_SEED)


def settings_for(args, default):
    """The (b, r) settings of a run: args.br_grid if given, else `default`."""
    from src.lsh import band_settings, exact_band_settings
    grid = args.br_grid or default
    return exact_band_settings(args.n) if grid == "exact" else band_settings(args.n, args.t_step)


def tag(args):
    """Name used in result files, e.g. 'words_k7' or 'msmp'."""
    t = args.rep if args.rep in ("msmp", "msmpplus") else f"{args.rep}_k{args.k}"
    return t + gold_suffix()
