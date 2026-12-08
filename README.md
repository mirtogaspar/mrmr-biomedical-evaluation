# mRMR feature selection on biomedical data: revised experiments

Code and results for the revised manuscript

> M. M. Gasparinatou, A. Vrahatis, P. Vlamos. *Empirical Evaluation of mRMR Feature
> Selection Methods on Biomedical Data.* Submitted to the International Journal of
> Data Science and Analytics (JDSA), revision 2026.

The repository contains one implementation of the mRMR criteria compared in the paper,
the full evaluation protocol, the results reported in the revised manuscript, and the
script that turns those results into every table and figure of the paper.

## What is compared

| Criterion | Relevance | Redundancy | Combination |
|---|---|---|---|
| **MID** | mutual information I(x; y) | mean I(x; s) over selected features | difference |
| **MIQ** | mutual information I(x; y) | mean I(x; s) over selected features | quotient (with ε floor) |
| **FCQ** | ANOVA F-statistic | mean \|Pearson r\| over selected features | quotient (with ε floor) |
| **ALL** | baseline: all features, no selection | | |

Mutual information is estimated on a 3-state discretisation (mean ± sd/2) whose
thresholds are computed on the training data only (Ding & Peng, 2005; Berrendero et al., 2016).
The first greedy step selects the feature with maximal relevance.

Datasets: Parkinson's single-cell RNA-seq (E-MTAB-7303), Musk v2, Breast Cancer
Wisconsin (Diagnostic) and Parkinson's disease speech features. Classifiers: Random
Forest, XGBoost and SVM (RBF).

## Evaluation protocol

- **Nested cross-validation.** Outer loop: 5 folds × 3 repeats, used only for evaluation.
  Inner loop: 3 folds, selects the number of features *k* and a small hyperparameter
  grid. Feature selection, scaling and the gene variance filter are fitted inside each
  training fold.
- **Grouped splits** where samples are not independent: PD Speech by subject, Musk by
  molecule. Parkinson_SC is evaluated both with cell-level stratified CV and with
  leave-one-donor-out (`Parkinson_SC_LODO`).
- **Metrics:** weighted F1, balanced accuracy, MCC, AUROC, AUPRC, sensitivity, specificity.
- **Statistics:** Nadeau–Bengio corrected resampled t-test with Holm correction,
  Bayesian correlated t-test (ROPE ±0.01), Friedman test with post hoc tests and
  Nemenyi critical difference, effect sizes with confidence intervals, and Nogueira
  selection stability.
- **Synthetic experiment** with known relevant, redundant (positively and negatively
  correlated) and nonlinear features, to show when MI-based and F/correlation-based
  criteria differ.
- Fixed seed (42). Package versions are recorded in `results_revision/run_config.json`.

## Repository layout

| Path | Contents |
|---|---|
| `jdsa_mrmr.py` | mRMR (MID, MIQ, FCQ), data loading, nested CV, metrics, statistics, figures |
| `run_experiments.py` | Runs the whole protocol and writes all tables and figures |
| `make_paper_assets.py` | Builds the LaTeX tables and figures of the manuscript from the results (into `paper_assets/`) |
| `JDSA_revision_experiments.ipynb` | Notebook that runs the protocol and displays the outputs |
| `prepare_parkinson_sc.py` | Builds the Parkinson_SC matrix and labels from the raw E-MTAB-7303 files |
| `prepare_pd_speech.py` | Converts the UCI PD speech CSV to the ARFF file the loader expects |
| `data/` | Download instructions and checksums (datasets are not redistributed) |
| `results_revision/` | Results of the main run reported in the paper |
| `results_sensitivity_genes2000/` | Sensitivity analysis: Parkinson_SC with 2000 instead of 500 genes (Appendix A) |

## Reproducing the results

Tested with Python 3.13 on Linux (versions in `requirements.txt`).

```bash
pip install -r requirements.txt

# 1. Get the data (see data/README.md), then
python prepare_parkinson_sc.py
python prepare_pd_speech.py path/to/pd_speech_features.csv

# 2. Smoke test (Breast_Cancer + Parkinson_SC, 1 repeat, a few minutes)
python run_experiments.py --quick --jobs 4          # writes results_revision_quick/

# 3. Full run (about 1 hour on 4 cores; PD_Speech with XGBoost is the slowest block)
python run_experiments.py --jobs 4

# 4. Sensitivity analysis with 2000 genes (Appendix A)
python run_experiments.py --jobs 4 --genes 2000 \
    --datasets Parkinson_SC Parkinson_SC_LODO --out results_sensitivity_genes2000

# 5. Tables and figures of the manuscript
python make_paper_assets.py
```

Other options: `--no-tune` (default hyperparameters only), `--datasets`, `--out`.
Each dataset × classifier block is cached in `<out>/blocks/`, so an interrupted run
continues where it stopped. Delete that folder to start from scratch.

`make_paper_assets.py` reads only the CSV/JSON files in `results_revision/` and
`results_sensitivity_genes2000/`, so the tables of the paper can be rebuilt from this
repository without rerunning the experiments.

## Main output files

| File | Contents |
|---|---|
| `outer_fold_results.csv` | Every metric for every outer fold, dataset, classifier and method |
| `summary_nested_cv.csv` | Mean and SD over outer folds |
| `summary_leave_one_donor_out.csv` | Parkinson_SC leave-one-donor-out, pooled predictions |
| `vs_baseline_<metric>.csv` | Each method vs all features: corrected t-test, Holm, Bayesian ROPE, effect size |
| `friedman_<metric>.csv`, `posthoc_<metric>.csv`, `global_ranks_<metric>.json` | Rank-based comparisons |
| `stability_nogueira.csv`, `overlap_MIQ_FCQ.csv`, `selected_features.pkl` | Selection stability and overlap, selected features per fold |
| `synthetic_runs.csv`, `synthetic_summary.csv` | Synthetic experiment |
| `descriptive_curves.csv`, `figures/` | Performance vs *k* (descriptive only, not used for model selection) and all figures; `figures/FIGURE_INDEX.csv` maps file names to titles |
| `run_config.json` | Settings and package versions of the run |

## Changes from the originally submitted experiments

The revision replaces the notebooks used for the first submission. The main changes
(also described in the response to reviewers):

- one mRMR implementation for every dataset; previously, "MIQ" on Musk, Breast Cancer
  and PD Speech silently fell back to `SelectKBest(mutual_info_classif)`;
- FCQ uses the ANOVA F-statistic and the mean **absolute** Pearson correlation
  (previously `f_oneway(x, y)` and signed correlation);
- MI-based criteria use a discretised MI estimate with an ε floor on the denominator;
- nested instead of single-level CV, so *k* is no longer chosen on the test folds;
- grouped splits for repeated measurements, and the PD Speech `id` column is no longer
  used as a feature;
- the gene variance filter runs inside each training fold;
- corrected statistical tests with multiple-comparison correction.

## Citation

If you use this code, please cite the paper above (full reference will be added on
publication).

## License

Code: MIT (see `LICENSE`). The datasets keep the licenses and terms of their original
providers.
