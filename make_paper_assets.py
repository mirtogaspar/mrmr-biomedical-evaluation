"""Builds every figure and LaTeX table of the revised manuscript from results_revision/.
Numbers in the paper come only from here, so text, tables and figures cannot drift apart."""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_revision")
OUT = os.path.join(HERE, "paper_assets")
FIG, TAB = os.path.join(OUT, "figures"), os.path.join(OUT, "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

DS = ["Parkinson_SC", "Musk", "Breast_Cancer", "PD_Speech"]
DSN = {"Parkinson_SC": "Parkinson\\_SC", "Musk": "Musk", "Breast_Cancer": "Breast Cancer",
       "PD_Speech": "PD Speech", "Parkinson_SC_LODO": "Parkinson\\_SC (LODO)"}
DSP = {"Parkinson_SC": "Parkinson_SC", "Musk": "Musk", "Breast_Cancer": "Breast Cancer", "PD_Speech": "PD Speech"}
CL = ["RF", "XGB", "SVM"]
ME = ["ALL", "MID", "MIQ", "FCQ"]
COL = {"ALL": "#7f7f7f", "MID": "#1f77b4", "MIQ": "#2ca02c", "FCQ": "#d62728"}

r = pd.read_csv(os.path.join(RES, "outer_fold_results.csv"))
cv = r[(r.fold >= 0) & r.f1_weighted.notna()]
lodo = pd.read_csv(os.path.join(RES, "summary_leave_one_donor_out.csv"))
curves = pd.read_csv(os.path.join(RES, "descriptive_curves.csv"))
syn = pd.read_csv(os.path.join(RES, "synthetic_runs.csv"))
stab = pd.read_csv(os.path.join(RES, "stability_nogueira.csv"))
ov = pd.read_csv(os.path.join(RES, "overlap_MIQ_FCQ.csv"))

def ci95(v):
    v = np.asarray(v); return stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))

# ---------------- Figure 1: nested-CV F1 and balanced accuracy ----------------
fig, axes = plt.subplots(2, 3, figsize=(13, 6.4), sharey="row")
for row, metric, lab in [(0, "f1_weighted", "Weighted F1"), (1, "balanced_accuracy", "Balanced accuracy")]:
    for j, c in enumerate(CL):
        ax = axes[row, j]; w = 0.2
        for i, m in enumerate(ME):
            mu = [cv[(cv.dataset == d) & (cv.classifier == c) & (cv.method == m)][metric].mean() for d in DS]
            er = [ci95(cv[(cv.dataset == d) & (cv.classifier == c) & (cv.method == m)][metric]) for d in DS]
            ax.bar(np.arange(4) + (i - 1.5) * w, mu, w, yerr=er, capsize=2, color=COL[m],
                   label=m if (row == 0 and j == 0) else None, error_kw=dict(lw=.8))
        ax.set_xticks(np.arange(4), [DSP[d] for d in DS], fontsize=8)
        ax.set_ylim(0.5, 1.0)
        if row == 0: ax.set_title(c)
        if j == 0: ax.set_ylabel(lab)
fig.legend(loc="upper center", ncol=4, frameon=False)
fig.tight_layout(rect=(0, 0, 1, .95))
fig.savefig(os.path.join(FIG, "fig1_nested_cv_performance.png"), dpi=300); plt.close(fig)

# ---------------- Figure 2: critical difference (F1) ----------------
gr = json.load(open(os.path.join(RES, "global_ranks_f1_weighted.json")))
ranks = pd.Series(gr["avg_ranks"]).sort_values(); cd = gr["cd"]
fig, ax = plt.subplots(figsize=(6.5, 2.2))
ax.set_xlim(4.2, 0.8); ax.set_ylim(0, 5); ax.get_yaxis().set_visible(False)
for s in ["left", "right", "top"]: ax.spines[s].set_visible(False)
for i, (m, v) in enumerate(ranks.items()):
    ax.plot([v, v], [0, 3.6 - 0.7 * i], color=COL[m], lw=2)
    ax.text(v + (0.03 if i % 2 else -0.03), 3.7 - 0.7 * i, f"{m} {v:.2f}", ha="right" if i % 2 else "left",
            fontsize=9, color=COL[m])
ax.plot([ranks.min(), ranks.min() + cd], [4.5, 4.5], color="k", lw=2.5)
ax.text(ranks.min() + cd / 2, 4.65, f"CD = {cd:.2f}", ha="center", fontsize=9)
ax.set_xlabel("average rank over 12 dataset-classifier blocks (1 = best)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig2_critical_difference_f1.png"), dpi=300); plt.close(fig)

# ---------------- Figure 3: descriptive curves 4x3 ----------------
fig, axes = plt.subplots(4, 3, figsize=(12, 12.5))
for i, d in enumerate(DS):
    for j, c in enumerate(CL):
        ax = axes[i, j]; g = curves[(curves.dataset == d) & (curves.classifier == c)]
        b = g[g.method == "ALL"].f1_weighted
        ax.axhline(b.mean(), color=COL["ALL"], ls="--", lw=1, label="ALL")
        ax.axhspan(b.mean() - ci95(b), b.mean() + ci95(b), color=COL["ALL"], alpha=.15)
        for m in ["MID", "MIQ", "FCQ"]:
            gm = g[g.method == m].groupby("k").f1_weighted
            mu = gm.mean(); h = gm.apply(ci95)
            ax.plot(mu.index, mu.values, "-o", ms=2.5, lw=1.2, color=COL[m], label=m)
            ax.fill_between(mu.index, mu - h, mu + h, color=COL[m], alpha=.1)
        ax.set_title(f"{DSP[d]} - {c}", fontsize=9); ax.tick_params(labelsize=7)
        if j == 0: ax.set_ylabel("weighted F1", fontsize=8)
        if i == 3: ax.set_xlabel("number of selected features k", fontsize=8)
axes[0, 0].legend(fontsize=7, loc="lower right")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_descriptive_curves.png"), dpi=300); plt.close(fig)

# ---------------- Figure 4: synthetic ----------------
crit = ["MID", "MIQ", "FCD", "FCQ"]
cols = [("linear_found", "linear found (of 4)"), ("nonlinear_found", "nonlinear found (of 2)"),
        ("redundant_copies", "redundant copies"), ("noise_selected", "noise features")]
fig, ax = plt.subplots(figsize=(7.5, 3.4)); w = 0.2
cc = {"MID": COL["MID"], "MIQ": COL["MIQ"], "FCD": "#ff7f0e", "FCQ": COL["FCQ"]}
for i, c in enumerate(crit):
    g = syn[syn.criterion == c]
    ax.bar(np.arange(4) + (i - 1.5) * w, [g[k].mean() for k, _ in cols], w,
           yerr=[g[k].std() for k, _ in cols], capsize=2, color=cc[c], label=c, error_kw=dict(lw=.8))
ax.set_xticks(np.arange(4), [l for _, l in cols], fontsize=8)
ax.set_ylabel("count among top-10 features"); ax.legend(ncol=4, fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_synthetic.png"), dpi=300); plt.close(fig)

# ---------------- Tables ----------------
def f(x, n=3): return f"{x:.{n}f}"

# Table: datasets
rows = []
info = {"Parkinson_SC": ("scRNA-seq (E-MTAB-7303)", 119, "18,416 (500 by in-fold variance)", "86 / 33", "5 donors", "stratified 5-fold; leave-one-donor-out"),
        "Musk": ("molecular descriptors (UCI)", 6598, "166", "5,581 / 1,017", "102 molecules", "grouped by molecule"),
        "Breast_Cancer": ("cytology (WDBC)", 569, "30", "357 / 212", "--", "stratified 5-fold"),
        "PD_Speech": ("voice recordings (UCI)", 756, "753", "192 / 564", "252 subjects", "grouped by subject")}
t = ["\\begin{tabular}{llrlll}", "\\toprule",
     "Dataset & Domain & $n$ & $p$ & Classes (neg/pos) & Groups \\\\", "\\midrule"]
for d in DS:
    a = info[d]; t.append(f"{DSN[d]} & {a[0]} & {a[1]:,} & {a[2]} & {a[3]} & {a[4]} \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TAB, "tab_datasets.tex"), "w").write("\n".join(t))

# Table: nested CV results (F1 and BA)
t = ["\\begin{tabular}{ll" + "c" * 8 + "}", "\\toprule",
     " & & \\multicolumn{4}{c}{Weighted F1 (mean $\\pm$ SD)} & \\multicolumn{4}{c}{Balanced accuracy (mean)} \\\\",
     "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}",
     "Dataset & Clf. & ALL & MID & MIQ & FCQ & ALL & MID & MIQ & FCQ \\\\", "\\midrule"]
for d in DS:
    for c in CL:
        g = cv[(cv.dataset == d) & (cv.classifier == c)]
        f1 = {m: g[g.method == m].f1_weighted for m in ME}
        best = max(ME, key=lambda m: f1[m].mean())
        cells = []
        for m in ME:
            s = f"{f1[m].mean():.3f}$\\pm${f1[m].std():.3f}"
            cells.append("\\textbf{" + s + "}" if m == best else s)
        ba = [f(g[g.method == m].balanced_accuracy.mean()) for m in ME]
        t.append(f"{DSN[d] if c == 'RF' else ''} & {c} & " + " & ".join(cells + ba) + " \\\\")
    t.append("\\midrule" if d != DS[-1] else "\\bottomrule")
t.append("\\end{tabular}")
open(os.path.join(TAB, "tab_nested_cv.tex"), "w").write("\n".join(t))

# Table: chosen k
t = ["\\begin{tabular}{llccc}", "\\toprule", "Dataset ($p$) & Clf. & MID & MIQ & FCQ \\\\", "\\midrule"]
pp = {"Parkinson_SC": 500, "Musk": 166, "Breast_Cancer": 30, "PD_Speech": 753}
for d in DS:
    for c in CL:
        g = cv[(cv.dataset == d) & (cv.classifier == c)]
        ks = [f"{int(g[g.method == m].k.median())} [{int(g[g.method == m].k.min())}--{int(g[g.method == m].k.max())}]" for m in ["MID", "MIQ", "FCQ"]]
        t.append(f"{(DSN[d] + ' (' + str(pp[d]) + ')') if c == 'RF' else ''} & {c} & " + " & ".join(ks) + " \\\\")
    t.append("\\midrule" if d != DS[-1] else "\\bottomrule")
t.append("\\end{tabular}")
open(os.path.join(TAB, "tab_k.tex"), "w").write("\n".join(t))

# Table: vs baseline (F1)
vb = pd.read_csv(os.path.join(RES, "vs_baseline_f1_weighted.csv"))
t = ["\\begin{tabular}{lllcccccc}", "\\toprule",
     "Dataset & Clf. & Method & $\\Delta$F1 & 95\\% CI & $p_{\\mathrm{corr}}$ & $p_{\\mathrm{Holm}}$ & $d_z$ & $P(\\mathrm{better})$/$P(\\mathrm{ROPE})$/$P(\\mathrm{worse})$ \\\\", "\\midrule"]
for d in DS:
    for c in CL:
        for k, m in enumerate(["MID", "MIQ", "FCQ"]):
            x = vb[(vb.dataset == d) & (vb.classifier == c) & (vb.method == m)].iloc[0]
            t.append(f"{DSN[d] if (c == 'RF' and k == 0) else ''} & {c if k == 0 else ''} & {m} & "
                     f"{x['diff']:+.3f} & [{x.ci_low:+.3f}, {x.ci_high:+.3f}] & {x.p_corr:.2f} & {x.p_holm:.2f} & {x.d_z:+.2f} & "
                     f"{x.p_better:.2f}/{x.p_rope:.2f}/{x.p_worse:.2f} \\\\")
    t.append("\\midrule" if d != DS[-1] else "\\bottomrule")
t.append("\\end{tabular}")
open(os.path.join(TAB, "tab_vs_baseline.tex"), "w").write("\n".join(t))

# Table: other metrics (MCC, AUROC, AUPRC, sens, spec) averaged per dataset x method over classifiers? keep per dataset x classifier for ALL and best? -> per dataset x method, mean over classifiers
t = ["\\begin{tabular}{llccccc}", "\\toprule", "Dataset & Method & MCC & AUROC & AUPRC & Sensitivity & Specificity \\\\", "\\midrule"]
for d in DS:
    for m in ME:
        g = cv[(cv.dataset == d) & (cv.method == m)]
        t.append(f"{DSN[d] if m == 'ALL' else ''} & {m} & " + " & ".join(f(g[c].mean()) for c in ["mcc", "auroc", "auprc", "sensitivity", "specificity"]) + " \\\\")
    t.append("\\midrule" if d != DS[-1] else "\\bottomrule")
t.append("\\end{tabular}")
open(os.path.join(TAB, "tab_other_metrics.tex"), "w").write("\n".join(t))

# Table: LODO
t = ["\\begin{tabular}{llcccccc}", "\\toprule", "Clf. & Method & F1 & Bal. acc. & MCC & AUROC & Sens. & Spec. \\\\", "\\midrule"]
for c in CL:
    for m in ME:
        x = lodo[(lodo.classifier == c) & (lodo.method == m)].iloc[0]
        t.append(f"{c if m == 'ALL' else ''} & {m} & " + " & ".join(f(x[k]) for k in ["f1_weighted", "balanced_accuracy", "mcc", "auroc", "sensitivity", "specificity"]) + " \\\\")
    t.append("\\midrule" if c != CL[-1] else "\\bottomrule")
t.append("\\end{tabular}")
open(os.path.join(TAB, "tab_lodo.tex"), "w").write("\n".join(t))

# Table: stability + overlap + runtime
rt = cv.groupby(["dataset", "method"]).fs_time.mean().unstack()
t = ["\\begin{tabular}{llccccc}", "\\toprule",
     "Dataset & Clf. & \\multicolumn{3}{c}{Nogueira stability} & Jaccard & \\\\",
     "\\cmidrule(lr){3-5}", " & & MID & MIQ & FCQ & MIQ vs FCQ & \\\\", "\\midrule"]
t = ["\\begin{tabular}{llcccc}", "\\toprule",
     "Dataset & Clf. & \\multicolumn{3}{c}{Nogueira stability} & Jaccard \\\\",
     "\\cmidrule(lr){3-5}", " & & MID & MIQ & FCQ & MIQ vs FCQ \\\\", "\\midrule"]
for d in DS + ["Parkinson_SC_LODO"]:
    for c in CL:
        s = stab[(stab.dataset == d) & (stab.classifier == c)].set_index("method").stability
        j = ov[(ov.dataset == d) & (ov.classifier == c)].jaccard_MIQ_FCQ.iloc[0]
        t.append(f"{DSN[d] if c == 'RF' else ''} & {c} & {s['MID']:.2f} & {s['MIQ']:.2f} & {s['FCQ']:.2f} & {j:.2f} \\\\")
    t.append("\\midrule" if d != "Parkinson_SC_LODO" else "\\bottomrule")
t.append("\\end{tabular}")
open(os.path.join(TAB, "tab_stability.tex"), "w").write("\n".join(t))

t = ["\\begin{tabular}{lccc}", "\\toprule", "Dataset & MID & MIQ & FCQ \\\\", "\\midrule"]
for d in DS:
    t.append(f"{DSN[d]} & " + " & ".join(f"{rt.loc[d, m]:.2f}" for m in ["MID", "MIQ", "FCQ"]) + " \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TAB, "tab_runtime.tex"), "w").write("\n".join(t))

# Table: synthetic
t = ["\\begin{tabular}{lccccc}", "\\toprule",
     "Criterion & Latent factors (of 6) & Linear (of 4) & Nonlinear (of 2) & Redundant copies & Noise \\\\", "\\midrule"]
for c in ["MID", "MIQ", "FCD", "FCQ", "FCQ_signed"]:
    g = syn[syn.criterion == c]
    name = "FCQ, signed $\\rho$ (ablation)" if c == "FCQ_signed" else c
    t.append(f"{name} & " + " & ".join(f"{g[k].mean():.2f} $\\pm$ {g[k].std():.2f}" for k in
             ["latent_factors_found", "linear_found", "nonlinear_found", "redundant_copies", "noise_selected"]) + " \\\\")
t += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TAB, "tab_synthetic.tex"), "w").write("\n".join(t))

# Friedman per block
fr = pd.read_csv(os.path.join(RES, "friedman_f1_weighted.csv"))
t = ["\\begin{tabular}{llcccccc}", "\\toprule", "Dataset & Clf. & $\\chi^2_F$ & $p$ & rank ALL & rank MID & rank MIQ & rank FCQ \\\\", "\\midrule"]
for d in DS:
    for c in CL:
        x = fr[(fr.dataset == d) & (fr.classifier == c)].iloc[0]
        t.append(f"{DSN[d] if c == 'RF' else ''} & {c} & {x.chi2:.2f} & {x.p:.3f} & " + " & ".join(f"{x['rank_' + m]:.2f}" for m in ME) + " \\\\")
    t.append("\\midrule" if d != DS[-1] else "\\bottomrule")
t.append("\\end{tabular}")
open(os.path.join(TAB, "tab_friedman.tex"), "w").write("\n".join(t))

# key numbers for the text
key = {m: json.load(open(os.path.join(RES, f"global_ranks_{m}.json"))) for m in ["f1_weighted", "balanced_accuracy", "mcc"]}
ph = pd.read_csv(os.path.join(RES, "posthoc_f1_weighted.csv"))
key["posthoc_min_p_holm"] = float(ph.p_holm.min())
key["vs_baseline_min_p_holm_f1"] = float(vb.p_holm.min()); key["vs_baseline_min_p_corr_f1"] = float(vb.p_corr.min())
key["friedman_block_min_p"] = float(fr.p.min())
json.dump(key, open(os.path.join(TAB, "key_numbers.json"), "w"), indent=1)
print(json.dumps(key, indent=1))

# ---------------- Supplementary: Parkinson_SC sensitivity to the number of genes ----------------
SENS = os.path.join(HERE, "results_sensitivity_genes2000")
if os.path.isdir(SENS):
    r2 = pd.read_csv(os.path.join(SENS, "outer_fold_results.csv"))
    cv2 = r2[(r2.fold >= 0) & r2.f1_weighted.notna()]
    lodo2 = pd.read_csv(os.path.join(SENS, "summary_leave_one_donor_out.csv"))
    vb2 = pd.read_csv(os.path.join(SENS, "vs_baseline_f1_weighted.csv"))
    t = ["\\begin{tabular}{llcccccc}", "\\toprule",
         " & & \\multicolumn{2}{c}{Weighted F1} & \\multicolumn{2}{c}{Balanced accuracy} & \\multicolumn{2}{c}{LODO bal. acc.} \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}",
         "Clf. & Method & 500 & 2000 & 500 & 2000 & 500 & 2000 \\\\", "\\midrule"]
    for c in CL:
        for m in ME:
            a = cv[(cv.dataset == "Parkinson_SC") & (cv.classifier == c) & (cv.method == m)]
            b = cv2[(cv2.dataset == "Parkinson_SC") & (cv2.classifier == c) & (cv2.method == m)]
            la = lodo[(lodo.classifier == c) & (lodo.method == m)].balanced_accuracy.iloc[0]
            lb = lodo2[(lodo2.classifier == c) & (lodo2.method == m)].balanced_accuracy.iloc[0]
            t.append(f"{c if m == 'ALL' else ''} & {m} & {a.f1_weighted.mean():.3f} & {b.f1_weighted.mean():.3f} & "
                     f"{a.balanced_accuracy.mean():.3f} & {b.balanced_accuracy.mean():.3f} & {la:.3f} & {lb:.3f} \\\\")
        t.append("\\midrule" if c != CL[-1] else "\\bottomrule")
    t.append("\\end{tabular}")
    open(os.path.join(TAB, "tab_sensitivity_genes.tex"), "w").write("\n".join(t))
    key2 = dict(min_p_corr=float(vb2.p_corr.min()), max_p_holm_min=float(vb2.p_holm.min()),
                diff_range=[float(vb2["diff"].min()), float(vb2["diff"].max())],
                k_median={m: float(cv2[cv2.method == m].k.median()) for m in ["MID", "MIQ", "FCQ"]})
    json.dump(key2, open(os.path.join(TAB, "key_numbers_genes2000.json"), "w"), indent=1)
    print(key2)
