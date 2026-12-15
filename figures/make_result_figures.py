"""Result figures of the paper, drawn only from the tables in outputs/r03 and outputs/r06.
Usage: python make_result_figures.py [outputs folder] [figure folder]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "outputs"; DST = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "results"; DST.mkdir(parents=True, exist_ok=True)
T = lambda n, r="r06": pd.read_csv(SRC / r / f"{n}.csv")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
                     "xtick.major.width": .7, "ytick.major.width": .7, "pdf.fonttype": 42, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False, "savefig.facecolor": "white"})
W = 6.2; INK = "#1D2B27"; GRID = "#DCE3E0"; TARGETS = ["SB", "AF", "ST", "AVB1", "IVCD", "LQRSV", "Q-wave"]
ARM = {"attention": ("Attention", "#6B7A74", "o", "--"), "gate": ("Gate", "#C98500", "s", "-."), "gate_aux": ("Supervised gate", "#1F6F5A", "^", "-"), "residual network": ("Residual network", "#4B6CB7", "D", ":")}
COHORT = {"chapman": "Chapman–Shaoxing", "georgia": "Georgia", "ptb10": "PTB-XL fold 10"}
def finish(fig, name):
    fig.savefig(DST / f"{name}.pdf"); fig.savefig(DST / f"{name}.png", dpi=300); plt.close(fig); print(name)
def bars(ax, x, d, key, v="value", horizontal=False, label=None, ms=4):
    lab, col, mk, _ = ARM[key]; e = np.abs(np.stack([d[v] - d.ci_low, d.ci_high - d[v]])); kw = dict(fmt=mk, color=col, ms=ms, lw=1, capsize=0, label=lab if label is None else label, mec="white", mew=.4)
    ax.errorbar(d[v], x, xerr=e, **kw) if horizontal else ax.errorbar(x, d[v], yerr=e, **kw)
def letters(axes):
    for k, a in enumerate(np.ravel(axes)): a.set_title(f"({'abcdefghijkl'[k]}) {a.get_title(loc='left')}")
def legend(fig, ax, n): h, l = ax.get_legend_handles_labels(); u = dict(zip(l, h)); fig.legend(u.values(), u.keys(), loc="outside lower center", ncol=n)

def fig_training():
    h = T("training_history", "r03").merge(T("training_runs", "r03")[["name", "block", "arm", "seed", "best_epoch"]], on="name"); h = h[h.block == "T1"]; ap = "validation_ap"
    fig, axes = plt.subplots(1, 3, figsize=(W, 2.1), sharex=True, sharey=True, layout="constrained")
    for ax, a in zip(axes, ("attention", "gate", "gate_aux")):
        for _, q in h[h.arm == a].groupby("seed"): ax.plot(q.epoch, q[ap], color=ARM[a][1], lw=.6, alpha=.6); b = q[q.epoch == q.best_epoch]; ax.plot(b.epoch, b[ap], "o", color=INK, ms=2.2)
        ax.axvline(60, color="#B04A5A", lw=.8, ls=":"); ax.set_title(ARM[a][0]); ax.set_xlabel("Epoch")
    axes[0].set_ylabel("Validation macro AP"); letters(axes); finish(fig, "fig_training")

def fig_main():
    m = T("metrics_all"); m = m[(m.target == "macro") & (m.metric == "ap")]; c = T("contrasts_clean"); c = c[c.analysis == "T1 main arms"]; co = [k for k in COHORT if k in set(m.cohort)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 2.6), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.15]))
    for i, k in enumerate(ARM): d = m[m.model == k].set_index("cohort").loc[co]; bars(a, np.arange(len(co)) + (i - 1.5) * .16, d, k)
    a.set_xticks(range(len(co)), [COHORT[k].replace("–", "–\n").replace("XL ", "XL\n") for k in co]); a.set_ylabel("Macro AP"); a.set_title("Performance"); a.grid(axis="y", color=GRID, lw=.6)
    pr = [("gate_aux", "attention"), ("gate", "attention"), ("gate_aux", "gate")]; y = 0; lab = []
    b.fill_between([-.02, .02], -.45, .45, color="#CFE6DC", lw=0);      # equivalence margin: primary contrast only
    b.axvline(0, color=INK, lw=.7)
    for k in co:
        for p in pr:
            r = c[(c.cohort == k) & (c.a == p[0]) & (c.b == p[1])].iloc[0]; first = k == "chapman" and p == pr[0]; col = ARM["gate_aux"][1] if first else "#6B7A74"
            b.plot([r.ci_low, r.ci_high], [y, y], color=col, lw=1); b.plot(r.difference, y, "D" if first else "o", color=col, ms=4.5 if first else 3.5); lab.append((y, f"{ARM[p[0]][0]} − {ARM[p[1]][0].lower()}")); y -= 1
        lab.append((y + 3.75, COHORT[k])); y -= .9
    b.set_yticks([q[0] for q in lab], [q[1] for q in lab]); [t.set_fontweight("bold") for t in b.get_yticklabels() if t.get_text() in COHORT.values()]; b.tick_params(axis="y", length=0); b.set_xlabel("Difference in macro AP"); b.set_title("Paired differences"); letters((a, b)); legend(fig, a, 4); finish(fig, "fig_main")

def fig_factorial():
    c = T("configurations_macro_ap"); c = c[c.rule == "extended"]; co = [k for k in COHORT if k in set(c.cohort)]; fig, axes = plt.subplots(1, len(co), figsize=(W, 2.5), layout="constrained", squeeze=False)
    for ax, k in zip(axes[0], co):
        for (kind, lab, col, mk) in (("shared", "Leads encoded separately", "#1F6F5A", "^"), ("joint", "Leads encoded jointly", "#4B6CB7", "D")):
            for fs, ls in ((100, "-"), (500, ":")):
                q = [c[(c.cohort == k) & (c.kind == f"{kind}_{p}") & (c.fs == fs) & (c.arm == ("attention" if kind == "shared" else "none"))].iloc[0] for p in ("early", "late")]; x = np.array([0, 1]) + (.04 if fs == 500 else -.04); v = np.array([r.macro_ap for r in q])
                ax.errorbar(x, v, yerr=np.abs([[r.macro_ap - r.ci_low for r in q], [r.ci_high - r.macro_ap for r in q]]), color=col, ls=ls, marker=mk, ms=4, lw=1, mfc="white" if fs == 500 else col, label=f"{lab}, {fs} Hz")
        d = c[(c.cohort == k) & (c.kind == "deep_per_lead")].iloc[0]; ax.errorbar([.5], [d.macro_ap], yerr=np.abs([[d.macro_ap - d.ci_low], [d.ci_high - d.macro_ap]]), color="#C98500", marker="s", ms=4, lw=1, label="Deep encoder per lead, 100 Hz", ls="none")
        ax.set_xticks([0, 1], ["Early pooling", "Late pooling +\nresidual trunk"]); ax.set_xlim(-.3, 1.3); ax.set_title(COHORT[k]); ax.grid(axis="y", color=GRID, lw=.6)
    axes[0, 0].set_ylabel("Macro AP"); letters(axes); legend(fig, axes[0, 0], 2); finish(fig, "fig_factorial")

NICE = {"missing_1": "1 lead\nmissing", "missing_3": "3 leads\nmissing", "missing_6": "6 leads\nmissing", "lead_noise": "Gaussian\nnoise", "lead_attenuation": "Reduced\namplitude", "baseline_wander": "Drift", "arm_reversal": "Arm electrodes\nexchanged", "contact_loss": "Contact\nloss", "saturation": "Saturation"}
def fig_stress():
    l = T("corruption_macro_ap"); s = l[(l.battery == "submitted") & (l.condition != "mean of all conditions")]; order = list(dict.fromkeys(s.condition)); fig, ax = plt.subplots(figsize=(W, 2.4), layout="constrained")
    for i, (k, kind, arm) in enumerate((("attention", "shared_early", "attention"), ("gate", "shared_early", "gate"), ("gate_aux", "shared_early", "gate_aux"), ("residual network", "joint_late", "none"))):
        d = s[(s.kind == kind) & (s.arm == arm)].set_index("condition").loc[order]; bars(ax, np.arange(len(order)) + (i - 1.5) * .16, d, k, "macro_ap")
    ax.set_xticks(range(len(order)), [NICE.get(c, c.replace("_", " ")) for c in order]); ax.set_ylabel("Macro AP"); ax.grid(axis="y", color=GRID, lw=.6); legend(fig, ax, 4); finish(fig, "fig_stress")

def fig_realistic():
    l = T("corruption_macro_ap"); s = l[(l.battery == "realistic") & (l.kind == "shared_early")].set_index(["condition", "arm"]); snr = [12, 6, 0, -6]; fig, axes = plt.subplots(3, 3, figsize=(W, 5), sharex=True, sharey=True, layout="constrained")
    for r, (k, n) in enumerate((("em", "Electrode motion"), ("ma", "Muscle activity"), ("bw", "Baseline wander"))):
        for j, m in enumerate((1, 3, 12)):
            ax = axes[r, j]
            for i, a in enumerate(("attention", "gate", "gate_aux")):
                d = s.loc[[(f"{k}_{m}_{q}", a) for q in snr]]; bars(ax, np.arange(4) + (i - 1) * .1, d, a, "macro_ap"); ax.plot(np.arange(4) + (i - 1) * .1, d.macro_ap, color=ARM[a][1], ls=ARM[a][3], lw=.8)
            ax.set_title(f"{n}, {m} lead{'s' if m > 1 else ''}"); ax.grid(axis="y", color=GRID, lw=.6); ax.set_xticks(range(4), [str(q).replace("-", "−") for q in snr])
            if r == 2: ax.set_xlabel("Signal-to-noise ratio (dB)")
            if j == 0: ax.set_ylabel("Macro AP")
    letters(axes); legend(fig, axes[0, 0], 3); finish(fig, "fig_realistic")

def fig_weights():
    w = T("aggregation_weights"); w = w[(w.kind == "shared_early") & w.typical_ratio.notna()]; pick = [c for c in dict.fromkeys(w.condition) if c in NICE or c.endswith(("_1_-6", "_3_-6"))]
    sup = T("corruption_score_by_target"); sup = sup[(sup.arm == "gate_aux") & (sup.cohort == "chapman")].set_index("target").loc[TARGETS]
    fig, (a, b) = plt.subplots(1, 2, figsize=(W, 3.4), layout="constrained", gridspec_kw=dict(width_ratios=[1.3, 1])); kind = {"em": "Electrode", "ma": "Muscle", "bw": "Baseline"}
    name = lambda c: NICE[c].replace("\n", " ") if c in NICE else f"{kind[c[:2]]} noise, {c.split('_')[1]} lead{'s' if c.split('_')[1] != '1' else ''}" if c[:2] in kind else c.replace("_", " ")
    for i, k in enumerate(("attention", "gate", "gate_aux")):
        d = w[w.arm == k].set_index("condition").reindex(pick); d = d.assign(value=d.typical_ratio, ci_low=d.typical_ratio_low, ci_high=d.typical_ratio_high); bars(a, -np.arange(len(pick)) - (i - 1) * .2, d, k, horizontal=True)
    a.axvline(1, color=INK, lw=.7); a.set_xscale("log"); a.set_yticks(-np.arange(len(pick)), [name(c) for c in pick]); a.set_xlabel("Weight of corrupted leads, after / before (log scale)"); a.set_title("Weight change"); a.grid(axis="x", color=GRID, lw=.6)
    x = np.arange(7)
    for s, lo, hi, dx, col, mk, lab in (("c_positive", "c_positive_low", "c_positive_high", -.12, "#B04A5A", "o", "With the finding"), ("c_negative", "c_negative_low", "c_negative_high", .12, "#6B7A74", "s", "Without the finding")): b.errorbar(x + dx, sup[s], yerr=np.abs([sup[s] - sup[lo], sup[hi] - sup[s]]), fmt=mk, color=col, ms=4, lw=1, label=lab)
    b.set_xticks(x, TARGETS, rotation=45, ha="right"); b.set_ylabel("Mean corruption score, clean ECGs"); b.set_title("Clean ECGs"); b.set_ylim(0, 1.3 * sup[["c_positive_high", "c_negative_high"]].max().max()); b.legend(loc="upper right"); letters((a, b)); h, l = a.get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncol=3); finish(fig, "fig_weights")

def edge_labels(ax):
    """0 starts at the left edge and 1 ends at the right edge, so labels of neighbouring panels do not read as 10."""
    a, b = ax.xaxis.get_major_ticks(2)[:2]; a.label1.set_ha("left"); b.label1.set_ha("right")

def fig_roc(kind="tpr", name="fig_roc"):
    c = T("curves"); m = T("metrics_all"); co = [k for k in COHORT if k in set(c.cohort)]; fig, axes = plt.subplots(len(co), 7, figsize=(W + .6, 1.15 * len(co) + .45), sharex=True, sharey=True, layout="constrained", squeeze=False)
    for r, k in enumerate(co):
        for j, t in enumerate(TARGETS):
            ax = axes[r, j]; ax.set_box_aspect(1); q = c[(c.cohort == k) & (c.target == t)]
            if kind == "tpr": ax.plot([0, 1], [0, 1], color=GRID, lw=.8)
            for a in ("attention", "gate_aux", "residual network"): d = q[q.model == a]; ax.plot(d.grid, d[kind], color=ARM[a][1], ls=ARM[a][3], lw=1, label=ARM[a][0])
            v = m[(m.cohort == k) & (m.target == t) & (m.model == "gate_aux") & (m.metric == ("auroc" if kind == "tpr" else "ap"))].value.iloc[0]; ax.text(*((.97, .05) if kind == "tpr" else (.6, .4) if v > .6 else (.97, .86)), f"{v:.2f}", transform=ax.transAxes, ha="right", fontsize=6.5, color=ARM["gate_aux"][1])
            if r == 0: ax.set_title(t, loc="center")
            if j == 0: ax.set_ylabel(COHORT[k].replace("–", "–\n").replace("XL ", "XL\n"), fontsize=6.5)
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); edge_labels(ax)
    axes[-1, 3].set_xlabel("1 − specificity" if kind == "tpr" else "Recall"); fig.supylabel("Sensitivity" if kind == "tpr" else "Precision", fontsize=7.5); legend(fig, axes[0, 0], 3); finish(fig, name)

def fig_confusion():
    c = T("confusion_counts"); c = c[c.model == "gate_aux"]; co = [k for k in COHORT if k in set(c.cohort)]; fig, axes = plt.subplots(len(co), 7, figsize=(W + .6, 1.25 * len(co) + .4), layout="constrained", squeeze=False)
    for r, k in enumerate(co):
        for j, t in enumerate(TARGETS):
            q = c[(c.cohort == k) & (c.target == t)].iloc[0]; M = np.array([[q.tp, q.fn], [q.fp, q.tn]]); N = M / M.sum(1, keepdims=True).clip(1e-9); ax = axes[r, j]; im = ax.imshow(N, cmap="Greens", vmin=0, vmax=1)
            for a in range(2):
                for b in range(2): ax.text(b, a, f"{N[a, b]*100:.0f}%\n{M[a, b]:.0f}", ha="center", va="center", fontsize=7, color="white" if N[a, b] > .6 else INK)
            ax.set_xticks([0, 1], ["+", "−"] if r == len(co) - 1 else ["", ""]); ax.set_yticks([0, 1], ["+", "−"] if j == 0 else ["", ""]); ax.spines[:].set_visible(False); ax.tick_params(length=0)
            if r == 0: ax.set_title(t, loc="center")
            if j == 0: ax.set_ylabel(COHORT[k].replace("–", "–\n").replace("XL ", "XL\n"), fontsize=6.5)
    fig.supxlabel("Predicted", fontsize=7.5); fig.supylabel("Recorded label", fontsize=7.5); finish(fig, "fig_confusion")

def fig_reliability():
    c = T("reliability_bins"); co = [k for k in COHORT if k in set(c.cohort)]; fig, axes = plt.subplots(len(co), 7, figsize=(W + .6, 1.15 * len(co) + .45), sharex=True, sharey=True, layout="constrained", squeeze=False)
    for r, k in enumerate(co):
        for j, t in enumerate(TARGETS):
            ax = axes[r, j]; ax.set_box_aspect(1); ax.plot([0, 1], [0, 1], color=GRID, lw=.8)
            for a in ("attention", "gate_aux", "residual network"): d = c[(c.cohort == k) & (c.target == t) & (c.model == a)].sort_values("bin"); ax.plot(d.predicted, d.observed, color=ARM[a][1], ls=ARM[a][3], marker=ARM[a][2], ms=2.5, lw=.9, label=ARM[a][0])
            if r == 0: ax.set_title(t, loc="center")
            if j == 0: ax.set_ylabel(COHORT[k].replace("–", "–\n").replace("XL ", "XL\n"), fontsize=6.5)
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); edge_labels(ax)
    axes[-1, 3].set_xlabel("Mean model score"); fig.supylabel("Observed share", fontsize=7.5); legend(fig, axes[0, 0], 3); finish(fig, "fig_reliability")

def fig_targets():
    m = T("metrics_all"); m = m[(m.metric == "ap_over_prevalence") & (m.target != "macro")]; co = [k for k in COHORT if k in set(m.cohort)]; fig, axes = plt.subplots(1, len(co), figsize=(W, 2.8), sharey=True, layout="constrained", squeeze=False)
    for ax, k in zip(axes[0], co):
        for i, a in enumerate(("attention", "gate_aux", "residual network")): bars(ax, -np.arange(7) - (i - 1) * .22, m[(m.cohort == k) & (m.model == a)].set_index("target").loc[TARGETS], a, horizontal=True)
        n = m[(m.cohort == k) & (m.model == "attention")].set_index("target").loc[TARGETS].positives; ax.axvline(1, color=INK, lw=.7); ax.set_xscale("log"); ax.set_title(COHORT[k]); ax.grid(axis="x", color=GRID, lw=.6); ax.set_xlabel("AP / prevalence (log scale)")
        for y, v in zip(-np.arange(7), n): ax.text(1.02, y, f"{int(v):,}", transform=ax.get_yaxis_transform(), va="center", fontsize=6, color="#55655F")
    axes[0, 0].set_yticks(-np.arange(7), TARGETS); letters(axes); legend(fig, axes[0, 0], 3); finish(fig, "fig_targets")

def fig_quality():
    q = T("signal_quality_auroc"); P = q[(q.data == "PTB-XL") & q.level.str.contains("within")]; R = q[(q.data != "PTB-XL") & q.level.str.contains("max")]; kinds = {"baseline_drift": "Baseline drift", "static_noise": "Static noise", "burst_noise": "Burst noise", "electrodes_problems": "Electrode problem"}
    S = {"c, gate": ("Gate score", "#C98500", "s"), "c, gate_aux": ("Supervised gate score", "#1F6F5A", "^"), "high-frequency residual": ("High-frequency index", "#4B6CB7", "D"), "baseline power share": ("Baseline index", "#8A6FB0", "o")}; fig, ax = plt.subplots(figsize=(W, 2.5), layout="constrained")
    for i, (s, (lab, col, mk)) in enumerate(S.items()):
        d = pd.concat([P[P.score == s].set_index("label").loc[list(kinds)], R[R.score == s].set_index("label")]); ax.errorbar(np.arange(len(d)) + (i - 1.5) * .15, d.auroc, yerr=np.abs([d.auroc - d.ci_low, d.ci_high - d.auroc]), fmt=mk, color=col, ms=4, lw=1, label=lab)
    ax.axhline(.5, color=INK, lw=.7, ls=":"); ax.axvline(3.5, color=GRID, lw=1); ax.set_xticks(range(5), [f"{v}\n(PTB-XL)" for v in kinds.values()] + ["Unacceptable\n(Challenge 2011)"]); ax.set_ylabel("AUROC"); ax.grid(axis="y", color=GRID, lw=.6); legend(fig, ax, 4); finish(fig, "fig_quality")

def fig_explanations():
    d = T("explanation_deletion"); r = T("explanation_randomisation"); d = d[(d.target == "all") & (d.arm == "gate_aux")]; r = r[(r.arm == "gate_aux") & r.comparison.str.contains("minus")]; meth = list(dict.fromkeys(r.method)); fig, axes = plt.subplots(2, 2, figsize=(W, 4.2), sharey=True, layout="constrained", sharex="col"); REP = {"zero": ("Zeros", "#6B7A74", "o"), "donor lead": ("Donor lead", "#4B6CB7", "D"), "real noise added": ("Recorded noise", "#B04A5A", "^")}
    for row, c in zip(axes, ("chapman", "ptb10")):
        for i, (k, (lab, col, mk)) in enumerate(REP.items()): q = d[(d.cohort == c) & (d.replacement == k)].set_index("method").loc[meth]; row[0].errorbar(q.advantage, -np.arange(len(meth)) - (i - 1) * .2, xerr=np.abs([q.advantage - q.ci_low, q.ci_high - q.advantage]), fmt=mk, color=col, ms=3.5, lw=1, label=lab)
        q = r[r.cohort == c].set_index("method").loc[meth]
        for y, (_, v) in zip(-np.arange(len(meth)), q.iterrows()):
            ok = str(v.supported) == "True"; row[1].plot([v.ci_low, v.ci_high], [y, y], color="#1F6F5A", lw=1); row[1].plot(v.rho, y, "o", color="#1F6F5A", mfc="#1F6F5A" if ok else "white", ms=4.5)
        for a, t in zip(row, ("Deletion", "Randomization")): a.axvline(0, color=INK, lw=.7); a.set_title(t + (", Chapman" if c == "chapman" else ", PTB-XL")); a.grid(axis="x", color=GRID, lw=.6)
        row[0].set_yticks(-np.arange(len(meth)), [{"gradxinput_abs": "Gradient × input, absolute", "gradxinput_signed": "Gradient × input, signed", "intgrad_abs": "Integrated gradients, absolute", "intgrad_signed": "Integrated gradients, signed", "aggregation_weight": "Lead weight", "attention": "Attention"}[m] for m in meth])
    axes[1, 0].set_xlabel("Deletion advantage (probability)"); axes[1, 1].set_xlabel("Difference in rank correlation"); letters(axes); legend(fig, axes[0, 0], 3); finish(fig, "fig_explanations")

for f in (fig_training, fig_main, fig_factorial, fig_stress, fig_realistic, fig_weights, fig_roc, fig_confusion, fig_reliability, fig_targets, fig_quality, fig_explanations): f()
fig_roc("precision", "fig_pr")
