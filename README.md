# Scalable Product Duplicate Detection with Document-Frequency Filtered Shingles for LSH

Code for the paper. Duplicate TV listings from four web shops are detected with the
Multi-component Similarity Method (MSM); locality-sensitive hashing (LSH) on character shingles
of the title words, with a document-frequency (DF) filter, selects the pairs MSM compares.

**Result** (20 bootstraps, run of 9 December 2026): F1 rises from **0.426** for MSM on all
pairs to **0.492** with **1.4%** of the comparisons. The
baselines MSMP and MSMP+ reach **0.481** and **0.427**.

## Installation

Python 3.13 (3.10 or newer works).

```
git clone https://github.com/waltmp/lsh-df-shingles.git
cd lsh-df-shingles
pip install -r requirements.txt
```

## Data

`data/TVs-all-merged.json` (included, 2.4 MB): the 1,624 televisions from Amazon, Newegg,
Best Buy and TheNerds used by van Dam et al. (2016) and Hartveld et al. (2018), grouped by
modelID. The modelID is used only for the gold standard and the bootstrap strata (both use the
verbatim modelID),
never as an input of the method.

## Reproducing everything

```
cd experiments
TV_WORKERS=3 bash run_all.sh 2>&1 | tee ../results/run_all.log
```

Measured: 3 h 10 min on a laptop with 8 GB RAM and 3 worker processes (`TV_WORKERS=3`; each
worker needs about 300 MB, more during the signature check and `br_analysis.py`; with 8 GB, 4
workers ran out of memory, and `br_analysis.py` once ran out of memory with 3 workers and was rerun with `TV_WORKERS=2`). The first run also builds the MSM component cache (`results/cache/`, about 40 MB,
5 minutes). Results go to `results/`, LaTeX tables to `tables/`.

| step (from `experiments/`) | time |
|---|---|
| `python run_msm.py` (MSM on all pairs; also `--conflict ignore`, `--cleaning basic`) | 5 + 7 + 5 min |
| `python run_lsh.py ...` and `python run_lsh_msm.py ...` per method (see `run_all.sh`) | 5–17 min each, 12 runs; shingles with k tuned 39 min |
| `python br_analysis.py` | 6 min |
| `python k_sensitivity.py --with-msm --bootstraps 5` | 11 min |
| `python hash_vs_perm.py` | 11 min |
| `python selected_results.py`, `paired_differences.py`, `summary_tables.py`, `paper_numbers.py`, `appendix_numbers.py` | 1 min |
| `python plots/make_figures.py --ours words_kauto --extra "words_kauto_dfauto=LSH (shingles, DF)"` (from the root) | 1 min |

## Paper figures and tables

| paper | script | output |
|---|---|---|
| Fig. 1 (a) pair completeness | `plots/make_figures.py` | `results/fig_pc_{lin,zoom,log}.pdf` |
| Fig. 1 (b) pair quality | `plots/make_figures.py` | `results/fig_pq_{lin,zoom,log}.pdf` |
| Fig. 1 (c) F1* | `plots/make_figures.py` | `results/fig_f1star_{lin,zoom,log}.pdf` |
| Fig. 1 (d) F1 after MSM | `plots/make_figures.py` | `results/fig_f1_{lin,zoom,log}.pdf` |
| Fig. 1 as one figure | `plots/make_figures.py` | `results/fig_main_2x2_{lin,zoom,log}.pdf` |
| Appendix: failure analysis | `experiments/br_analysis.py`, `plots/make_figures.py` | `results/fig_br_failure.pdf`, `tables/br_failure.tex` |
| Appendix: Jaccard distributions | `experiments/br_analysis.py`, `plots/make_figures.py` | `results/fig_br_jaccard.pdf` |
| Appendix: shingle length k | `experiments/k_sensitivity.py`, `plots/make_figures.py` | `results/fig_k.pdf` |
| Appendix: S-curve | `experiments/br_analysis.py`, `plots/make_figures.py` | `results/fig_br_scurve.pdf` |
| Appendix: hash functions vs. permutations | `experiments/hash_vs_perm.py`, `plots/make_figures.py` | `results/fig_hash_vs_perm.pdf` |
| Table 1 | `experiments/selected_results.py`, `experiments/summary_tables.py` | `results/selected_results.csv`, `tables/selected_results.tex` |
| paired differences per bootstrap (incl. signature-check variants) | `experiments/paired_differences.py` | `results/paired_differences.csv` |
| MSM variants (titleSim −1, basic cleaning) | `experiments/run_msm.py --conflict ignore / --cleaning basic`, `experiments/appendix_numbers.py` | `results/msm_conflict_ignore.csv`, `results/msm_cleaning_basic.csv` |
| title vs. attribute values | `experiments/ablation_specs.py` | `results/ablation_specs.csv` |
| diagonal rule | `experiments/paper_numbers.py` | `results/paper_numbers.txt` |
| numbers in the text and appendix | `experiments/paper_numbers.py`, `experiments/appendix_numbers.py` | `results/paper_numbers.txt`, `results/appendix_numbers.txt` |

Versions of the Fig. 1 panels (2.4 × 1.8 inch each): `_lin` (x-axis 0–0.6 for PC and F1,
0–0.05 for PQ and F1*), `_zoom` (0–0.2 for PC and F1, 0–0.002 for PQ and F1*) and `_log`
(log x-axis from 2·10⁻⁵ to 1). Every point is the mean over the bootstraps of one of the 16
settings with b·r = 600; bands are ±1 standard error. The F1 panels carry the legend and a
dotted line for MSM on all pairs.

## Method

1. **Cleaning** (`src/data.py`): lower case; removal of the repeated measured diagonal
   (`46" Class 45.9" Diag.`); unit normalisation (`inch`, `hz`) as in MSMP+; removal of
   commas and slashes.
2. **Representation** (`src/lsh.py`): character k-shingles within the words of the cleaned
   title, after removing shop names; each word is padded as `^word$`, a word of at most k − 2
   characters is one shingle. **DF filter** (`src/rules.py`): shingles that occur in more than
   a share θ of the training listings are removed. k ∈ {5, …, 9} and θ ∈ {0.05, …, 0.50} are
   chosen per bootstrap on the training set (`experiments/tuning.py`); k = 7 is selected.
   Baselines: MSMP (title model words) and MSMP+ (title and key-value model words).
3. **MinHash and LSH** (`src/lsh.py`): n = 600 hash functions h(x) = (a·x + b) mod (2³¹ − 1);
   the 16 band settings with b·r = 600. **Signature check** (`--sig-check`,
   `experiments/lsh_setup.py`): a candidate is kept if its signatures agree in at least a share
   t = (1/b)^(1/r) of the rows.
4. **MSM** (`src/msm.py`, `src/pipeline.py`): Algorithm 1 of van Bezu et al. (2015) on the
   candidate pairs; same-shop pairs and pairs of different brands get infinite distance;
   conflicting title model words give titleSim = 0.

| lecture slides | technique | code |
|---|---|---|
| 13–14 | k-shingles | `src/lsh.py` `word_shingles` |
| 20–23 | Jaccard similarity | `experiments/exact_jaccard.py` |
| 30–37 | MinHash with hash functions instead of permutations | `src/lsh.py` `MinHasher`; check in `experiments/hash_vs_perm.py` |
| 46–50 | banding, one bucket table per band | `src/lsh.py` `lsh_candidates` |
| 62–68 | S-curve, threshold, b·r = n | `src/lsh.py` `s_curve`, `threshold`, `exact_band_settings` |
| 74 | signature check | `experiments/lsh_setup.py` `signature_check` |

## Evaluation protocol

- 20 bootstraps (seed 2026), identical for every method, stratified by cluster size (1–4
  listings with the same verbatim modelID): within every stratum of m listings, m listings are drawn with
  replacement; drawn listings (~63%) are the training set, the others the test set.
- Gold standard: verbatim (exact) modelIDs, the same definition as the strata (399 duplicate
  pairs). Option `--gold normalised` (not used in the paper): modelIDs equal after lower-casing
  and removing non-alphanumeric characters (result files get the suffix `_goldnorm`).
- All choices are made on the training set of each bootstrap: the MSM parameters (grid search
  on F1, β = 0 fixed), k, θ, and the (b, r) setting reported for a method (highest training F1,
  `experiments/selected_results.py`).
- Fraction of comparisons = compared pairs / all n(n−1)/2 test pairs; recall is computed over
  all test duplicate pairs.

## Results (`results/selected_results.csv`)

| method | F1 (s.e.) | precision | recall | fraction of comparisons |
|---|---|---|---|---|
| MSM, all pairs | 0.426 (0.013) | 0.324 | 0.639 | 1 |
| LSH (shingles) + MSM | 0.453 (0.014) | 0.381 | 0.566 | 0.027 |
| LSH (shingles, DF) + MSM | 0.492 (0.015) | 0.453 | 0.557 | 0.014 |
| LSH (shingles, DF, signature check) + MSM | 0.519 (0.014) | 0.509 | 0.550 | 0.0052 |
| MSMP + MSM | 0.481 (0.013) | 0.462 | 0.514 | 0.0070 |
| MSMP + MSM, signature check | 0.531 (0.011) | 0.539 | 0.528 | 0.0045 |
| MSMP+ + MSM | 0.427 (0.012) | 0.338 | 0.597 | 0.403 |

## Structure

```
data/          TVs-all-merged.json
src/           data.py, brands.py, evaluation.py, lsh.py, msm.py, pipeline.py, rules.py
experiments/   one script per result; common.py (options), run_all.sh (everything)
plots/         make_figures.py
results/       CSV results, figures (PDF), paper_numbers.txt, appendix_numbers.txt
tables/        LaTeX tables
```

Options of the experiment scripts (`experiments/common.py`): `--rep words|msmp|msmpplus`,
`--k K|auto`, `--df-filter THETA|auto`, `--sig-check`, `--bootstraps N`, `--bootstrap
stratified|plain|cluster`, `--gold exact|normalised`, `--workers N`; tested but not used in the
results: `--diag-rule TOL`, `--constraint-lsh`.

## References

- R. van Bezu et al. Multi-component similarity method for Web product duplicate detection. SAC 2015.
- I. van Dam et al. Duplicate detection in Web shops using LSH to reduce the number of computations. SAC 2016.
- A. Hartveld et al. An LSH-based model-words-driven product duplicate detection method. CAiSE 2018.
- J. Leskovec, A. Rajaraman, J. D. Ullman. Mining of Massive Datasets, Ch. 3.
