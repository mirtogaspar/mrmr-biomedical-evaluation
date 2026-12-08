"""
jdsa_mrmr.py -- revised experimental pipeline for the JDSA major revision of
"Empirical Evaluation of mRMR Feature Selection Methods on Biomedical Data".

What this module fixes compared with the submitted notebooks
(ALL_DATASETS_CORRECTED_reducedPDdataset_500cols_.ipynb, XGB_SVM_mRMR_evaluation.ipynb):

  * One mRMR implementation for every dataset (no skfda / mrmr_selection mix and
    no try/except that silently falls back to SelectKBest).
  * MID / MIQ use mutual information estimated on a 3-state discretisation
    (mean +/- sd/2), as in Ding & Peng (2005) and Berrendero et al. (2016).
    Discretisation thresholds are computed on the training data only.
  * FCQ / FCD use the ANOVA F-statistic (sklearn f_classif) for relevance and the
    mean ABSOLUTE Pearson correlation for redundancy (Ding & Peng 2005;
    Berrendero et al. 2016). Quotient criteria use a floor eps on the denominator.
  * First greedy step = feature with maximal relevance (stated explicitly).
  * Nested cross-validation: the inner loop chooses the number of features k and
    (optionally) a small classifier grid; the outer loop only evaluates.
  * Grouped outer/inner splits where samples are not independent
    (PD Speech: subject id; Musk: molecule; Parkinson_SC: donor, see below).
  * The PD Speech 'id' column is used as a group label, never as a feature.
  * Variance filtering of the Parkinson_SC genes happens inside each training fold.
  * Metrics: weighted F1, balanced accuracy, MCC, AUROC, AUPRC, sensitivity, specificity.
  * Statistics: Nadeau-Bengio corrected resampled t-test + Holm, Bayesian correlated
    t-test with a ROPE, Friedman test + post hoc, Nemenyi critical difference,
    effect sizes with confidence intervals, Nogueira selection stability.
  * Figures are labelled from the same variables that name the files.

Nothing in this file reads or writes the original notebooks or the manuscript.
"""
from __future__ import annotations

import itertools
import json
import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.io import arff
from sklearn.feature_selection import f_classif
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, matthews_corrcoef, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (LeaveOneGroupOut, StratifiedGroupKFold,
                                     StratifiedKFold)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ============================================================================
# 1. mRMR criteria
# ============================================================================

N_STATES = 3  # Ding & Peng (2005): three states, cut points mean +/- sd/2


def discretize_fit(X: np.ndarray):
    """Return (low, high) cut points per column: mean -/+ sd/2 (training data)."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    return mu - sd / 2.0, mu + sd / 2.0


def discretize_apply(X: np.ndarray, cuts) -> np.ndarray:
    low, high = cuts
    return (X > low).astype(np.int8) + (X > high).astype(np.int8)  # 0, 1, 2


def _onehot(codes: np.ndarray, n_levels: int) -> np.ndarray:
    out = np.zeros((codes.shape[0], n_levels), dtype=np.float64)
    out[np.arange(codes.shape[0]), codes] = 1.0
    return out


def mi_codes_vs_matrix(a: np.ndarray, D: np.ndarray, n_a: int) -> np.ndarray:
    """Plug-in mutual information (nats) between one discrete vector `a`
    (codes 0..n_a-1) and every column of the discrete matrix D (codes 0..2)."""
    n = a.shape[0]
    A = _onehot(a, n_a)                       # n x n_a
    pa = A.mean(axis=0)                       # n_a
    mi = np.zeros(D.shape[1])
    for b in range(N_STATES):
        Bb = (D == b).astype(np.float64)      # n x p
        pb = Bb.mean(axis=0)                  # p
        joint = (A.T @ Bb) / n                # n_a x p
        denom = pa[:, None] * pb[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            term = np.where(joint > 0, joint * np.log(joint / denom), 0.0)
        mi += term.sum(axis=0)
    return np.maximum(mi, 0.0)


@dataclass
class MRMR:
    """Greedy forward mRMR.

    criterion: 'MID' (MI difference), 'MIQ' (MI quotient),
               'FCD' (F-test / |corr| difference), 'FCQ' (F-test / |corr| quotient),
               'FCQ_signed' (signed Pearson; ONLY for the ablation that reproduces
               the submitted Parkinson_SC implementation -- not a method to report).
    eps: floor of the redundancy term in quotient criteria (as mrmr_selection's 0.001).
    """
    criterion: str
    k_max: int
    eps: float = 1e-3
    ranking_: np.ndarray = field(default=None, init=False)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MRMR":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        p = X.shape[1]
        k = min(self.k_max, p)
        crit = self.criterion.upper()

        if crit in ("MID", "MIQ"):
            D = discretize_apply(X, discretize_fit(X))
            classes, y_codes = np.unique(y, return_inverse=True)
            rel = mi_codes_vs_matrix(y_codes, D, len(classes))

            def red_of(j):
                return mi_codes_vs_matrix(D[:, j].astype(np.int64), D, N_STATES)
        elif crit in ("FCD", "FCQ", "FCQ_SIGNED"):
            sd = X.std(axis=0)
            Z = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
            Z[:, sd == 0] = 0.0
            rel = np.nan_to_num(f_classif(X, y)[0], nan=0.0, posinf=0.0)
            signed = crit == "FCQ_SIGNED"

            def red_of(j):
                r = (Z[:, j] @ Z) / Z.shape[0]
                return r if signed else np.abs(r)
        else:
            raise ValueError(f"unknown criterion {self.criterion}")

        quotient = crit.endswith("Q") or crit == "FCQ_SIGNED"
        selected = [int(np.argmax(rel))]           # step 1: maximal relevance
        red_sum = np.zeros(p)
        mask = np.ones(p, dtype=bool)
        mask[selected[0]] = False
        while len(selected) < k:
            red_sum += red_of(selected[-1])
            W = red_sum / len(selected)
            if quotient:
                if crit == "FCQ_SIGNED":
                    score = rel / W                # reproduces the submitted bug
                else:
                    score = rel / np.maximum(W, self.eps)
            else:
                score = rel - W
            score = np.where(mask, score, -np.inf)
            j = int(np.argmax(score))
            selected.append(j)
            mask[j] = False
        self.ranking_ = np.asarray(selected)
        return self


# ============================================================================
# 2. Data
# ============================================================================

def _read_arff(path):
    df = pd.DataFrame(arff.loadarff(path)[0])
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].apply(lambda v: v.decode() if isinstance(v, bytes) else v)
    return df


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: np.ndarray
    groups: np.ndarray | None
    k_grid: list
    cv: str                  # 'stratified', 'group' or 'logo_pooled'
    top_variance: int | None = None   # in-fold variance filter (Parkinson_SC)
    notes: str = ""


def load_dataset(name: str, data_dir: str, parkinson_genes: int = 500) -> Dataset:
    if name.startswith("Parkinson_SC"):
        expr = pd.read_pickle(os.path.join(data_dir, "Dataset_sc_Parkinson.pkl"))
        labels = pd.read_pickle(os.path.join(data_dir, "labels.pkl"))
        X = expr.T.astype(np.float64)                         # cells x genes
        y = np.asarray(labels).ravel().astype(int)
        if len(y) != X.shape[0]:
            raise ValueError("labels and cells do not align")
        design = pd.read_csv(os.path.join(data_dir, "parkinson_sc_raw",
                                          "ExpDesign-E-MTAB-7303.tsv"), sep="\t")
        donor = design.set_index("Assay")["Sample Characteristic[individual]"]
        groups = donor.reindex(X.index.astype(str)).to_numpy()
        if pd.isna(groups).any():
            raise ValueError("some cells have no donor in ExpDesign")
        cv = "logo_pooled" if name.endswith("_LODO") else "stratified"
        return Dataset(name, X, y, groups, list(range(10, 151, 20)), cv,
                       top_variance=parkinson_genes,
                       notes="119 cells from 5 donors; label = donor disease status")
    if name == "Musk":
        df = _read_arff(os.path.join(data_dir, "musk.arff"))
        groups = df["molecule_name"].to_numpy()
        y = df["class"].astype(float).astype(int).to_numpy()
        X = df.drop(columns=["ID", "molecule_name", "conformation_name", "class"])
        return Dataset(name, X.astype(np.float64), y, groups,
                       [10, 20, 40, 60, 80, 100, 130, 160], "group",
                       notes="6598 conformations of 102 molecules; grouped by molecule")
    if name == "Breast_Cancer":
        df = _read_arff(os.path.join(data_dir, "phpAmSP4g.arff"))
        y = (df["Class"].astype(str) == "2").astype(int).to_numpy()   # 2 = malignant
        X = df.drop(columns=["Class"])
        return Dataset(name, X.astype(np.float64), y, None,
                       [5, 10, 15, 20, 25], "stratified",
                       notes="grid stops below 30 so that a subset is always a real subset")
    if name == "PD_Speech":
        df = _read_arff(os.path.join(data_dir, "dataset_PD.arff"))
        groups = df["id"].astype(int).to_numpy()
        y = df["class"].astype(float).astype(int).to_numpy()
        X = df.drop(columns=["id", "class"])                  # id is NOT a feature
        return Dataset(name, X.astype(np.float64), y, groups,
                       [10, 20, 30, 40, 50, 60, 80, 100, 150, 200], "group",
                       notes="756 recordings of 252 subjects; grouped by subject")
    raise ValueError(name)


# ============================================================================
# 3. Classifiers
# ============================================================================

DEFAULT_PARAMS = {"RF": {}, "XGB": {}, "SVM": {}}
SMALL_GRIDS = {
    "RF": {"max_features": ["sqrt", 0.3]},
    "XGB": {"max_depth": [3, 6], "learning_rate": [0.1, 0.3]},
    "SVM": {"C": [0.1, 1.0, 10.0]},
}


def param_grid(clf: str, tune: bool):
    grid = SMALL_GRIDS[clf] if tune else DEFAULT_PARAMS[clf]
    if not grid:
        return [{}]
    keys = sorted(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(grid[k] for k in keys))]


def make_model(clf: str, params: dict, seed: int):
    if clf == "RF":
        from sklearn.ensemble import RandomForestClassifier
        m = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1, **params)
    elif clf == "XGB":
        from xgboost import XGBClassifier
        m = XGBClassifier(n_estimators=100, eval_metric="logloss", random_state=seed,
                          n_jobs=1, verbosity=0, **params)
    elif clf == "SVM":
        from sklearn.svm import SVC
        m = SVC(kernel="rbf", gamma="scale", **params)
    else:
        raise ValueError(clf)
    return make_pipeline(StandardScaler(), m)


def _scores(model, X):
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(X)[:, 1]
        except AttributeError:      # SVC without probability=True
            pass
    return model.decision_function(X)


# ============================================================================
# 4. Metrics
# ============================================================================

METRICS = ["f1_weighted", "balanced_accuracy", "mcc", "auroc", "auprc",
           "sensitivity", "specificity"]


def compute_metrics(y_true, y_pred, y_score) -> dict:
    out = {
        "f1_weighted": f1_score(y_true, y_pred, average="weighted"),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "sensitivity": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "specificity": recall_score(y_true, y_pred, pos_label=0, zero_division=0),
    }
    if len(np.unique(y_true)) == 2:
        out["auroc"] = roc_auc_score(y_true, y_score)
        out["auprc"] = average_precision_score(y_true, y_score)
    else:
        out["auroc"] = np.nan
        out["auprc"] = np.nan
    return out


# ============================================================================
# 5. Splits
# ============================================================================

def outer_splits(ds: Dataset, n_splits: int, n_repeats: int, seed: int):
    """Yield (repeat, fold, train_idx, test_idx)."""
    idx = np.arange(len(ds.y))
    for r in range(n_repeats):
        if ds.cv == "stratified":
            sp = StratifiedKFold(n_splits, shuffle=True, random_state=seed + r).split(idx, ds.y)
        elif ds.cv == "group":
            sp = StratifiedGroupKFold(n_splits, shuffle=True,
                                      random_state=seed + r).split(idx, ds.y, ds.groups)
        elif ds.cv == "logo_pooled":
            sp = LeaveOneGroupOut().split(idx, ds.y, ds.groups)
        else:
            raise ValueError(ds.cv)
        for f, (tr, te) in enumerate(sp):
            yield r, f, tr, te


def inner_splits(y, groups, cv: str, n_splits: int, seed: int):
    """Inner CV used only to choose k and hyperparameters.
    For the leave-one-donor-out design the outer training set holds only 4 donors
    (one or two of them PD), so a grouped inner split would leave folds with a single
    class; the inner split is therefore stratified at cell level there. The outer
    estimate stays donor-independent because the test donor is never seen."""
    idx = np.arange(len(y))
    if cv in ("stratified", "logo_pooled") or groups is None:
        return list(StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(idx, y))
    return list(StratifiedGroupKFold(n_splits, shuffle=True,
                                     random_state=seed).split(idx, y, groups))


# ============================================================================
# 6. Nested cross-validation for one dataset x classifier
# ============================================================================

def _variance_filter(X_tr: np.ndarray, n_keep: int | None):
    if n_keep is None or n_keep >= X_tr.shape[1]:
        return np.arange(X_tr.shape[1])
    return np.sort(np.argsort(X_tr.var(axis=0))[::-1][:n_keep])


def run_nested(ds: Dataset, clf: str, methods=("ALL", "MID", "MIQ", "FCQ"),
               n_splits=5, n_repeats=3, inner_folds=3, tune=True, seed=42,
               curves=True, inner_metric="f1_weighted", log=print):
    """Returns (fold_results DataFrame, selections list, curve DataFrame)."""
    X_all = ds.X.to_numpy(dtype=np.float64)
    names_all = np.asarray(ds.X.columns.astype(str))
    rows, selections, curve_rows = [], [], []
    pooled = {}   # for logo_pooled: (repeat, method) -> lists of y, pred, score
    hp_list = param_grid(clf, tune)

    for r, f, tr, te in outer_splits(ds, n_splits, n_repeats, seed):
        keep = _variance_filter(X_all[tr], ds.top_variance)
        Xtr, Xte = X_all[tr][:, keep], X_all[te][:, keep]
        ytr, yte = ds.y[tr], ds.y[te]
        gtr = ds.groups[tr] if ds.groups is not None else None
        names = names_all[keep]
        k_grid = [k for k in ds.k_grid if k < Xtr.shape[1]]
        inner = inner_splits(ytr, gtr, ds.cv, inner_folds, seed + 100 * r + f)

        for method in methods:
            t0 = time.time()
            # ---- inner loop: pooled out-of-fold predictions per (k, hp) ----
            ks = [None] if method == "ALL" else k_grid
            oof = {(k, j): np.empty(len(ytr), dtype=int) for k in ks for j in range(len(hp_list))}
            for itr, iva in inner:
                rank = None
                if method != "ALL":
                    rank = MRMR(method, max(ks)).fit(Xtr[itr], ytr[itr]).ranking_
                for k in ks:
                    cols = slice(None) if k is None else rank[:k]
                    for j, hp in enumerate(hp_list):
                        m = make_model(clf, hp, seed).fit(Xtr[itr][:, cols], ytr[itr])
                        oof[(k, j)][iva] = m.predict(Xtr[iva][:, cols])
            inner_scores = {key: compute_metrics(ytr, pred, pred)[inner_metric]
                            for key, pred in oof.items()}
            # best: highest score, ties -> smaller k, then first hp
            best = max(inner_scores, key=lambda kj: (round(inner_scores[kj], 10),
                                                     -(kj[0] or 0), -kj[1]))
            k_best, j_best = best
            # ---- refit on the whole outer-training set ----
            t1 = time.time()
            if method == "ALL":
                cols = np.arange(Xtr.shape[1])
                rank_full = None
            else:
                rank_full = MRMR(method, max(k_grid)).fit(Xtr, ytr).ranking_
                cols = rank_full[:k_best]
            fs_time = time.time() - t1
            model = make_model(clf, hp_list[j_best], seed).fit(Xtr[:, cols], ytr)
            pred = model.predict(Xte[:, cols])
            score = _scores(model, Xte[:, cols])
            row = dict(dataset=ds.name, classifier=clf, method=method, repeat=r, fold=f,
                       n_train=len(tr), n_test=len(te), k=(len(cols)),
                       params=json.dumps(hp_list[j_best]),
                       inner_score=inner_scores[best], fs_time=fs_time,
                       total_time=time.time() - t0)
            if ds.cv == "logo_pooled":
                acc = pooled.setdefault((r, method), {"y": [], "p": [], "s": [], "k": []})
                acc["y"].append(yte); acc["p"].append(pred); acc["s"].append(score)
                acc["k"].append(len(cols))
                row.update({m: np.nan for m in METRICS})
            else:
                row.update(compute_metrics(yte, pred, score))
            rows.append(row)
            if method != "ALL":
                selections.append(dict(dataset=ds.name, classifier=clf, method=method,
                                       repeat=r, fold=f, p=int(Xtr.shape[1]),
                                       features=list(names[cols])))
            # ---- descriptive curve: outer test score for every k (default params) ----
            if curves and method != "ALL" and ds.cv != "logo_pooled":
                for k in k_grid:
                    mk = make_model(clf, {}, seed).fit(Xtr[:, rank_full[:k]], ytr)
                    pk = mk.predict(Xte[:, rank_full[:k]])
                    curve_rows.append(dict(dataset=ds.name, classifier=clf, method=method,
                                           repeat=r, fold=f, k=k,
                                           **compute_metrics(yte, pk, _scores(mk, Xte[:, rank_full[:k]]))))
            if curves and method == "ALL" and ds.cv != "logo_pooled":
                mk = make_model(clf, {}, seed).fit(Xtr, ytr)
                pk = mk.predict(Xte)
                curve_rows.append(dict(dataset=ds.name, classifier=clf, method="ALL",
                                       repeat=r, fold=f, k=Xtr.shape[1],
                                       **compute_metrics(yte, pk, _scores(mk, Xte))))
            log(f"{ds.name:16s} {clf:3s} {method:4s} r{r} f{f}  k={len(cols):4d} "
                f"{json.dumps(hp_list[j_best])}  {time.time() - t0:6.1f}s")

    res = pd.DataFrame(rows)
    if ds.cv == "logo_pooled":
        pooled_rows = []
        for (r, method), acc in pooled.items():
            y = np.concatenate(acc["y"]); p = np.concatenate(acc["p"]); s = np.concatenate(acc["s"])
            pooled_rows.append(dict(dataset=ds.name, classifier=clf, method=method, repeat=r,
                                    fold=-1, n_train=np.nan, n_test=len(y),
                                    k=float(np.mean(acc["k"])), params="pooled",
                                    **compute_metrics(y, p, s)))
        res = pd.concat([res, pd.DataFrame(pooled_rows)], ignore_index=True)
    return res, selections, pd.DataFrame(curve_rows)


# ============================================================================
# 7. Statistics
# ============================================================================

def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    order = np.argsort(p[ok])
    m = ok.sum()
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[ok][i])
        adj[i] = min(running, 1.0)
    out[ok] = adj
    return out


def corrected_ttest(diff, n_train, n_test, alpha=0.05):
    """Nadeau & Bengio (2003) corrected resampled t-test on paired outer-fold differences."""
    d = np.asarray(diff, dtype=float)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return dict(mean=d.mean(), t=np.nan, p=np.nan, ci_low=d.mean(), ci_high=d.mean(), d_z=np.nan)
    se = np.sqrt((1.0 / J + n_test / n_train) * var)
    t = d.mean() / se
    p = 2 * stats.t.sf(abs(t), J - 1)
    h = stats.t.ppf(1 - alpha / 2, J - 1) * se
    return dict(mean=d.mean(), t=t, p=p, ci_low=d.mean() - h, ci_high=d.mean() + h,
                d_z=d.mean() / np.sqrt(var))


def bayesian_correlated_ttest(diff, n_train, n_test, rope=0.01):
    """Benavoli et al. (2017) correlated Bayesian t-test. Returns P(A<B), P(rope), P(A>B)
    for diff = method - baseline."""
    d = np.asarray(diff, dtype=float)
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        m = d.mean()
        return dict(p_worse=float(m < -rope), p_rope=float(abs(m) <= rope), p_better=float(m > rope))
    scale = np.sqrt((1.0 / J + n_test / n_train) * var)
    dist = stats.t(J - 1, loc=d.mean(), scale=scale)
    p_worse = dist.cdf(-rope)
    p_better = 1 - dist.cdf(rope)
    return dict(p_worse=p_worse, p_rope=1 - p_worse - p_better, p_better=p_better)


def compare_to_baseline(results: pd.DataFrame, metric="f1_weighted", rope=0.01):
    """Every method vs ALL within dataset x classifier, Holm across the whole table."""
    res = results[results.fold >= 0]
    rows = []
    for (ds, clf), g in res.groupby(["dataset", "classifier"]):
        base = g[g.method == "ALL"].set_index(["repeat", "fold"])
        for m in sorted(set(g.method) - {"ALL"}):
            cur = g[g.method == m].set_index(["repeat", "fold"])
            j = base.join(cur, lsuffix="_b", rsuffix="_m", how="inner")
            diff = (j[f"{metric}_m"] - j[f"{metric}_b"]).to_numpy()
            n_tr, n_te = j["n_train_b"].mean(), j["n_test_b"].mean()
            ct = corrected_ttest(diff, n_tr, n_te)
            bt = bayesian_correlated_ttest(diff, n_tr, n_te, rope)
            rows.append(dict(dataset=ds, classifier=clf, method=m, metric=metric,
                             baseline=j[f"{metric}_b"].mean(), value=j[f"{metric}_m"].mean(),
                             diff=ct["mean"], ci_low=ct["ci_low"], ci_high=ct["ci_high"],
                             t_corr=ct["t"], p_corr=ct["p"], d_z=ct["d_z"],
                             k_median=j["k_m"].median(), **bt))
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p_corr"].to_numpy())
    return out


def friedman_per_block(results: pd.DataFrame, metric="f1_weighted"):
    """Friedman test over methods within each dataset x classifier (blocks = outer folds),
    followed by pairwise corrected t-tests with Holm correction."""
    res = results[results.fold >= 0]
    fr, ph = [], []
    for (ds, clf), g in res.groupby(["dataset", "classifier"]):
        wide = g.pivot_table(index=["repeat", "fold"], columns="method", values=metric)
        wide = wide.dropna()
        if wide.shape[1] < 3:
            continue
        chi2, p = stats.friedmanchisquare(*[wide[c] for c in wide.columns])
        fr.append(dict(dataset=ds, classifier=clf, metric=metric, chi2=chi2, p=p,
                       **{f"rank_{c}": v for c, v in wide.rank(axis=1, ascending=False).mean().items()}))
        n_tr, n_te = g["n_train"].mean(), g["n_test"].mean()
        pairs = list(itertools.combinations(wide.columns, 2))
        tmp = []
        for a, b in pairs:
            ct = corrected_ttest(wide[b] - wide[a], n_tr, n_te)
            tmp.append(dict(dataset=ds, classifier=clf, metric=metric, a=a, b=b,
                            diff_b_minus_a=ct["mean"], ci_low=ct["ci_low"], ci_high=ct["ci_high"],
                            p_corr=ct["p"]))
        tmp = pd.DataFrame(tmp)
        tmp["p_holm"] = holm(tmp["p_corr"].to_numpy())
        ph.append(tmp)
    return pd.DataFrame(fr), (pd.concat(ph, ignore_index=True) if ph else pd.DataFrame())


Q_ALPHA_005 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850}  # Demsar (2006), Nemenyi


def global_ranks(results: pd.DataFrame, metric="f1_weighted"):
    """Average ranks over dataset x classifier blocks (mean over outer folds),
    Friedman test and Nemenyi critical difference (Demsar 2006)."""
    res = results[results.fold >= 0]
    means = res.groupby(["dataset", "classifier", "method"])[metric].mean().unstack()
    means = means.dropna()
    ranks = means.rank(axis=1, ascending=False)
    chi2, p = stats.friedmanchisquare(*[means[c] for c in means.columns])
    k, N = means.shape[1], means.shape[0]
    cd = Q_ALPHA_005[k] * np.sqrt(k * (k + 1) / (6.0 * N))
    return ranks.mean().sort_values(), dict(chi2=chi2, p=p, k=k, N=N, cd=cd), means


def nogueira_stability(feature_lists, p):
    """Nogueira, Sechidis & Brown (2018) stability estimator for M selections out of p."""
    M = len(feature_lists)
    if M < 2:
        return np.nan
    vocab = sorted(set().union(*map(set, feature_lists)))
    index = {f: i for i, f in enumerate(vocab)}
    Z = np.zeros((M, p))
    for i, fl in enumerate(feature_lists):
        Z[i, [index[f] for f in fl]] = 1
    pf = Z.mean(axis=0)
    s2 = M / (M - 1) * pf * (1 - pf)
    kbar = Z.sum(axis=1).mean()
    denom = (kbar / p) * (1 - kbar / p)
    return 1 - s2.mean() / denom if denom > 0 else np.nan


def stability_table(selections):
    df = pd.DataFrame(selections)
    rows = []
    for (ds, clf, m), g in df.groupby(["dataset", "classifier", "method"]):
        rows.append(dict(dataset=ds, classifier=clf, method=m,
                         stability=nogueira_stability(g.features.tolist(), int(g.p.max())),
                         k_mean=g.features.map(len).mean()))
    st = pd.DataFrame(rows)
    # overlap of MIQ and FCQ in the same outer fold
    ov = []
    for (ds, clf, r, f), g in df.groupby(["dataset", "classifier", "repeat", "fold"]):
        sets = {m: set(x) for m, x in zip(g.method, g.features)}
        if "MIQ" in sets and "FCQ" in sets:
            a, b = sets["MIQ"], sets["FCQ"]
            ov.append(dict(dataset=ds, classifier=clf, jaccard_MIQ_FCQ=len(a & b) / len(a | b)))
    ov = pd.DataFrame(ov).groupby(["dataset", "classifier"]).mean().reset_index() if ov else pd.DataFrame()
    return st, ov


# ============================================================================
# 8. Synthetic experiment (controlled relevance / redundancy / nonlinearity)
# ============================================================================

def make_synthetic(n=300, n_noise=50, noise_copy=0.3, seed=0):
    """6 true features: 4 linear (z1..z4) and 2 nonlinear (u1, u2 enter as u^2).
    Each linear feature has one positively and one NEGATIVELY correlated noisy copy.
    Returns X, y, names, truth (set of true feature names)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 4))
    u = rng.normal(size=(n, 2))
    logit = z.sum(axis=1) + 1.5 * (u ** 2 - 1).sum(axis=1)
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    cols, names = [z, u], [f"z{i+1}" for i in range(4)] + ["u1", "u2"]
    pos = z + noise_copy * rng.normal(size=z.shape)
    neg = -z + noise_copy * rng.normal(size=z.shape)
    cols += [pos, neg]
    names += [f"z{i+1}_copy+" for i in range(4)] + [f"z{i+1}_copy-" for i in range(4)]
    cols.append(rng.normal(size=(n, n_noise)))
    names += [f"noise{i+1}" for i in range(n_noise)]
    X = np.hstack(cols)
    return X, y, names, set(names[:6])


def run_synthetic(criteria=("MID", "MIQ", "FCD", "FCQ", "FCQ_signed"), n_rep=50, k=10, n=300):
    rows = []
    for s in range(n_rep):
        X, y, names, truth = make_synthetic(n=n, seed=s)
        for c in criteria:
            top = [names[i] for i in MRMR(c, k).fit(X, y).ranking_]
            latent = {t.split("_")[0] for t in top if not t.startswith("noise")}
            rows.append(dict(seed=s, criterion=c, k=k,
                             latent_factors_found=len(latent),           # out of 6
                             linear_found=len(latent & {"z1", "z2", "z3", "z4"}),  # out of 4
                             nonlinear_found=len(latent & {"u1", "u2"}),  # out of 2
                             redundant_copies=sum("copy" in t for t in top),
                             noise_selected=sum(t.startswith("noise") for t in top)))
    return pd.DataFrame(rows)


# ============================================================================
# 9. Figures (titles are built from the same variables as the file names)
# ============================================================================

METHOD_COLORS = {"ALL": "#7f7f7f", "MID": "#1f77b4", "MIQ": "#2ca02c", "FCQ": "#d62728"}


def fig_performance(results, metric, out_dir, classifiers=("RF", "XGB", "SVM")):
    import matplotlib.pyplot as plt
    res = results[results.fold >= 0]
    paths = []
    for clf in classifiers:
        g = res[res.classifier == clf]
        if g.empty:
            continue
        datasets = list(dict.fromkeys(g.dataset))
        methods = [m for m in METHOD_COLORS if m in set(g.method)]
        fig, ax = plt.subplots(figsize=(1.9 * len(datasets) + 2, 4))
        w = 0.8 / len(methods)
        for i, m in enumerate(methods):
            means, errs = [], []
            for ds in datasets:
                v = g[(g.dataset == ds) & (g.method == m)][metric]
                means.append(v.mean())
                errs.append(stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)
            ax.bar(np.arange(len(datasets)) + (i - (len(methods) - 1) / 2) * w, means, w,
                   yerr=errs, capsize=3, label=m, color=METHOD_COLORS[m])
        ax.set_xticks(np.arange(len(datasets)), datasets)
        ax.set_ylabel(metric.replace("_", " "))
        title = f"Nested-CV outer-test {metric.replace('_', ' ')} -- {clf}"
        ax.set_title(title)
        lo = np.nanmin(g.groupby(["dataset", "method"])[metric].mean()) - 0.1
        ax.set_ylim(max(0, lo), 1.0)
        ax.legend(ncol=len(methods), fontsize=8, loc="lower right")
        fig.tight_layout()
        path = os.path.join(out_dir, f"fig_{metric}_{clf}.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        paths.append(dict(file=os.path.basename(path), title=title))
    return paths


def fig_curves(curves, metric, out_dir):
    import matplotlib.pyplot as plt
    paths = []
    for (ds, clf), g in curves.groupby(["dataset", "classifier"]):
        fig, ax = plt.subplots(figsize=(5, 3.6))
        base = g[g.method == "ALL"][metric]
        if len(base):
            ax.axhline(base.mean(), color=METHOD_COLORS["ALL"], ls="--", label="ALL (mean)")
            ax.axhspan(base.mean() - base.std(), base.mean() + base.std(),
                       color=METHOD_COLORS["ALL"], alpha=0.15)
        for m in ["MID", "MIQ", "FCQ"]:
            gm = g[g.method == m].groupby("k")[metric]
            if gm.ngroups == 0:
                continue
            mu, sd = gm.mean(), gm.std()
            ax.plot(mu.index, mu.values, marker="o", ms=3, color=METHOD_COLORS[m], label=m)
            ax.fill_between(mu.index, mu - sd, mu + sd, color=METHOD_COLORS[m], alpha=0.12)
        title = f"{ds} -- {clf}: outer-test {metric.replace('_', ' ')} vs k (descriptive)"
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("number of selected features k")
        ax.set_ylabel(metric.replace("_", " "))
        ax.legend(fontsize=7)
        fig.tight_layout()
        path = os.path.join(out_dir, f"fig_curve_{ds}_{clf}_{metric}.png")
        fig.savefig(path, dpi=200)
        plt.close(fig)
        paths.append(dict(file=os.path.basename(path), title=title))
    return paths


def fig_cd(avg_ranks, info, metric, out_dir):
    """Critical-difference style plot (Demsar 2006)."""
    import matplotlib.pyplot as plt
    k = len(avg_ranks)
    fig, ax = plt.subplots(figsize=(6, 1.8 + 0.25 * k))
    ax.set_xlim(1, k)
    ax.set_ylim(0, k + 1)
    ax.invert_xaxis()
    ax.get_yaxis().set_visible(False)
    for i, (m, r) in enumerate(avg_ranks.items()):
        ax.plot([r, r], [0, k - i], color=METHOD_COLORS.get(m, "k"))
        ax.text(r, k - i + 0.15, f"{m} ({r:.2f})", ha="center", fontsize=8)
    ax.plot([1, 1 + info["cd"]], [k + 0.6, k + 0.6], color="k", lw=2)
    ax.text(1 + info["cd"] / 2, k + 0.75, f"CD = {info['cd']:.2f}", ha="center", fontsize=8)
    title = (f"Average rank by {metric.replace('_', ' ')} over {info['N']} dataset-classifier "
             f"blocks (Friedman p = {info['p']:.3g})")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("average rank (1 = best)")
    fig.tight_layout()
    path = os.path.join(out_dir, f"fig_cd_{metric}.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return [dict(file=os.path.basename(path), title=title)]
