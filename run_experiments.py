"""
run_experiments.py -- runs the full revised protocol and writes every table and figure.

Usage (from this folder):
    python run_experiments.py                      # full run, all datasets x RF/XGB/SVM
    python run_experiments.py --quick              # smoke test: Breast_Cancer + Parkinson_SC, 1 repeat
    python run_experiments.py --jobs 4             # run dataset x classifier blocks in parallel
    python run_experiments.py --genes 2000         # Parkinson_SC variance filter (default 500)
    python run_experiments.py --no-tune            # default hyperparameters only
    python run_experiments.py --genes 2000 --datasets Parkinson_SC Parkinson_SC_LODO \
        --out results_sensitivity_genes2000    # sensitivity analysis (supplementary table)

Each dataset x classifier block is cached in results_revision/blocks/ so an interrupted
run continues where it stopped. Delete that folder to start from scratch.
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import jdsa_mrmr as J

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
DATASETS = ["Parkinson_SC", "Parkinson_SC_LODO", "Musk", "Breast_Cancer", "PD_Speech"]
CLASSIFIERS = ["RF", "XGB", "SVM"]
SEED = 42


def run_block(name, clf, args, out_blocks):
    path = os.path.join(out_blocks, f"{name}__{clf}.pkl")
    if os.path.exists(path):
        return pd.read_pickle(path)
    ds = J.load_dataset(name, DATA, parkinson_genes=args.genes)
    logf = open(os.path.join(out_blocks, f"{name}__{clf}.log"), "w")

    def log(msg):
        logf.write(msg + "\n")
        logf.flush()

    t0 = time.time()
    res, sel, cur = J.run_nested(ds, clf, n_splits=5, n_repeats=args.repeats,
                                 inner_folds=3, tune=not args.no_tune, seed=SEED,
                                 curves=True, log=log)
    log(f"done in {time.time() - t0:.0f}s")
    logf.close()
    block = dict(results=res, selections=sel, curves=cur, notes=ds.notes)
    pd.to_pickle(block, path)
    return block


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--genes", type=int, default=500)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="subset of datasets, e.g. --datasets Parkinson_SC Parkinson_SC_LODO")
    ap.add_argument("--out", default=os.path.join(HERE, "results_revision"))
    args = ap.parse_args()

    datasets, classifiers = (args.datasets or DATASETS), CLASSIFIERS
    if args.quick:
        datasets, args.repeats = ["Breast_Cancer", "Parkinson_SC", "Parkinson_SC_LODO"], 1
        args.out = args.out + "_quick"
    out, out_blocks, out_fig = args.out, os.path.join(args.out, "blocks"), os.path.join(args.out, "figures")
    for d in (out, out_blocks, out_fig):
        os.makedirs(d, exist_ok=True)

    with open(os.path.join(out, "run_config.json"), "w") as fh:
        import sklearn, scipy, xgboost
        json.dump(dict(vars(args), datasets=datasets, classifiers=classifiers, seed=SEED,
                       outer="5-fold x repeats (StratifiedKFold / StratifiedGroupKFold) or leave-one-donor-out",
                       inner="3-fold (grouped when groups exist), selects k and hyperparameters by weighted F1",
                       grids={c: J.param_grid(c, not args.no_tune) for c in classifiers},
                       python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                       sklearn=sklearn.__version__, scipy=scipy.__version__, xgboost=xgboost.__version__),
                  fh, indent=2)

    jobs = [(d, c) for d in datasets for c in classifiers]
    blocks = Parallel(n_jobs=args.jobs, verbose=10)(
        delayed(run_block)(d, c, args, out_blocks) for d, c in jobs)

    results = pd.concat([b["results"] for b in blocks], ignore_index=True)
    curves = pd.concat([b["curves"] for b in blocks if len(b["curves"])], ignore_index=True)
    selections = [s for b in blocks for s in b["selections"]]
    results.to_csv(os.path.join(out, "outer_fold_results.csv"), index=False)
    curves.to_csv(os.path.join(out, "descriptive_curves.csv"), index=False)
    pd.to_pickle(selections, os.path.join(out, "selected_features.pkl"))

    # ---- summary table: mean +/- sd per dataset x classifier x method ----
    res_cv = results[(results.fold >= 0) & results.f1_weighted.notna()]
    pooled = results[results.fold < 0]           # leave-one-donor-out pooled rows
    summ = res_cv.groupby(["dataset", "classifier", "method"])[J.METRICS + ["k"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(os.path.join(out, "summary_nested_cv.csv"), index=False)
    if len(pooled):
        pooled.groupby(["dataset", "classifier", "method"])[J.METRICS + ["k"]].mean() \
              .reset_index().to_csv(os.path.join(out, "summary_leave_one_donor_out.csv"), index=False)

    # ---- statistics (fold-level comparisons only where folds exist) ----
    stats_files = {}
    for metric in ["f1_weighted", "balanced_accuracy", "mcc"]:
        cmp_ = J.compare_to_baseline(res_cv, metric)
        cmp_.to_csv(os.path.join(out, f"vs_baseline_{metric}.csv"), index=False)
        fr, ph = J.friedman_per_block(res_cv, metric)
        fr.to_csv(os.path.join(out, f"friedman_{metric}.csv"), index=False)
        ph.to_csv(os.path.join(out, f"posthoc_{metric}.csv"), index=False)
        ranks, info, means = J.global_ranks(res_cv, metric)
        with open(os.path.join(out, f"global_ranks_{metric}.json"), "w") as fh:
            json.dump(dict(avg_ranks=ranks.round(3).to_dict(), **{k: float(v) for k, v in info.items()}), fh, indent=2)
        stats_files[metric] = info

    st, ov = J.stability_table(selections)
    st.to_csv(os.path.join(out, "stability_nogueira.csv"), index=False)
    ov.to_csv(os.path.join(out, "overlap_MIQ_FCQ.csv"), index=False)

    # ---- synthetic experiment ----
    syn = J.run_synthetic(n_rep=10 if args.quick else 50)
    syn.to_csv(os.path.join(out, "synthetic_runs.csv"), index=False)
    ss = syn.drop(columns=["seed", "k"]).groupby("criterion").agg(["mean", "std"]).round(3)
    ss.columns = [f"{a}_{b}" for a, b in ss.columns]
    ss.reset_index().to_csv(os.path.join(out, "synthetic_summary.csv"), index=False)

    # ---- figures, with a caption index that comes from the same variables ----
    figs = []
    for metric in ["f1_weighted", "balanced_accuracy"]:
        figs += J.fig_performance(res_cv, metric, out_fig)
        if len(curves):
            figs += J.fig_curves(curves, metric, out_fig)
        ranks, info, _ = J.global_ranks(res_cv, metric)
        figs += J.fig_cd(ranks, info, metric, out_fig)
    pd.DataFrame(figs).to_csv(os.path.join(out_fig, "FIGURE_INDEX.csv"), index=False)
    print(f"\nDone. Tables in {out}\nFigures in {out_fig} (see FIGURE_INDEX.csv)")


if __name__ == "__main__":
    main()
