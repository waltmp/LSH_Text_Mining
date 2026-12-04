#!/usr/bin/env bash
# Reruns every experiment of the paper in the right order (20 stratified bootstraps).
#   cd experiments && bash run_all.sh 2>&1 | tee ../results/run_all.log
# Runtime about 3 hours with 4 worker processes (TV_WORKERS=4) on a laptop; the first run also
# builds the MSM component cache (results/cache, about 5 min).
set -e
PY=${PY:-python}
export PYTHONIOENCODING=utf-8
cd "$(dirname "$0")"
step() { echo; echo "=== $(date +%H:%M) $*"; }

step "bootstrap statistics";        $PY bootstrap_stats.py --compare

step "MSM on all pairs";            $PY run_msm.py
step "MSM, titleSim -1 (paper)";    $PY run_msm.py --conflict ignore
step "MSM, basic cleaning (paper)"; $PY run_msm.py --cleaning basic

# main methods: shingles (k tuned per bootstrap on training), MSMP, MSMP+
step "LSH + MSM: shingles";         $PY run_lsh.py --rep words --k auto; $PY run_lsh_msm.py --rep words --k auto
for rep in msmp msmpplus; do
  step "LSH + MSM: $rep";           $PY run_lsh.py --rep $rep; $PY run_lsh_msm.py --rep $rep
done
# DF filter (θ tuned per bootstrap on training) and signature check (SC)
for opts in "--df-filter auto" "--sig-check" "--df-filter auto --sig-check"; do
  step "shingles $opts";            $PY run_lsh.py --rep words --k auto $opts; $PY run_lsh_msm.py --rep words --k auto $opts
done
for rep in msmp msmpplus; do
  for opts in "--df-filter auto" "--sig-check"; do
    step "$rep $opts";              $PY run_lsh.py --rep $rep $opts; $PY run_lsh_msm.py --rep $rep $opts
  done
done
# shingles with fixed k = 7 (used by fig_k, br_analysis and gold_variant; k = 7 is also
# the value the per-bootstrap tuning selects)
step "shingles k = 7";              $PY run_lsh.py --rep words; $PY run_lsh_msm.py --rep words

# analyses
step "(b, r) failure analysis";     $PY br_analysis.py
step "title vs. attribute values";  $PY ablation_specs.py --k 7
# k_sensitivity writes lsh_words_k7.csv / lsh_msm_words_k7.csv with 5 bootstraps: run it in a
# separate folder and copy everything except the k = 7 files
step "k sensitivity"
KDIR=../results/k_run; mkdir -p $KDIR
TV_RESULTS=$KDIR $PY k_sensitivity.py --with-msm --bootstraps 5
for f in $KDIR/*.csv; do case "$(basename $f)" in *_k7.csv) ;; *) cp "$f" ../results/ ;; esac; done
rm -rf $KDIR
step "hash functions vs permutations"; $PY hash_vs_perm.py

# exact (verbatim) gold standard for the comparison table
step "exact gold: MSM";             $PY run_msm.py --gold exact
for rep in words msmp msmpplus; do
  step "exact gold: LSH + MSM $rep"; $PY run_lsh_msm.py --rep $rep --gold exact
done
step "gold standard comparison";    $PY gold_variant.py

# headline numbers (every choice on training data), tables, figures
step "selected results";            $PY selected_results.py
step "tables";                      $PY summary_tables.py
step "numbers for the text";        $PY paper_numbers.py; $PY appendix_numbers.py
step "figures"
(cd .. && $PY plots/make_figures.py --singles --ours words_kauto --extra "words_kauto_dfauto=LSH (shingles, DF)")
step "DONE"
