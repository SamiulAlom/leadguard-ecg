# %% [markdown]
# # 07 Summaries requested by the editor (CPU, no model is run)
# Reads only earlier outputs (r01, r03, r04, r05, r06) and writes outputs/r07:
# 1. paired_classification.csv: the paired arm differences in macro AP of the main arms (T1), the late-pooling gated arms (T6) and the earlier stopping rule (T2), clean and under stress, classified by the rule of section 5.2:
#    benefit if the 95% interval lies above 0, lower if it lies below 0, equivalent if the 90% interval lies inside +-0.02, otherwise inconclusive.
#    The margin was set for the primary comparison only; for all other rows the class is descriptive. Seed SDs come from r06/variance_split.csv.
# 2. paired_classification_counts.csv: number of conditions per class.
# 3. seed_paired_clean.csv: macro AP difference between two arms trained with the same seed, per seed, on clean ECGs of each cohort (main arms, 10 seeds).
# 4. training_late_rise.csv and training_late_rise_summary.csv: how much validation macro AP rose late in training, per run and per arm.
# 5. chapman_metadata_independence.json: what the Chapman-Shaoxing metadata can and cannot show about repeated patients (copied from r01).
# %%
import os, sys, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(os.environ.get("PAPER_ROOT", ".")).resolve()
PRI = ROOT / "prior_outputs" if (ROOT / "prior_outputs").exists() else ROOT / "outputs"
OUT = ROOT / "outputs/r07"; OUT.mkdir(parents=True, exist_ok=True)
MARGIN = 0.02
ARMS = {"gate_aux": "supervised gate", "gate": "gate", "attention": "attention"}


def classify(lo95, hi95, lo90, hi90):
    if lo95 > 0: return "benefit"
    if hi95 < 0: return "lower"
    if lo90 > -MARGIN and hi90 < MARGIN: return "equivalent"
    return "inconclusive"


# %%
cc = pd.read_csv(PRI / "r06/contrasts_clean.csv"); cr = pd.read_csv(PRI / "r06/contrasts_corruption.csv"); vs = pd.read_csv(PRI / "r06/variance_split.csv")
clean = cc[cc.analysis.isin(["T1 main arms", "T6 shared-lead late pooling", "T2 submitted stopping rule, cap lifted"])].copy()
clean["battery"] = "clean"; clean["kind"] = clean.analysis.map({"T1 main arms": "shared_early", "T6 shared-lead late pooling": "shared_late", "T2 submitted stopping rule, cap lifted": "shared_early, earlier stopping rule"}); clean["condition"] = "clean"
stress = cr.copy(); stress["cohort"] = "chapman"
AGG = {"mean of all conditions", "mean em", "mean ma", "mean bw"}; assert AGG <= set(cr.condition) | {"mean em", "mean ma", "mean bw"}
cols = ["cohort", "battery", "kind", "condition", "a", "b", "difference", "ci_low", "ci_high", "ci90_low", "ci90_high", "p"]
T = pd.concat([clean[cols], stress[cols]], ignore_index=True)
T = T[T.b.isin(["attention", "gate"]) & T.a.isin(["gate_aux", "gate"])]
T["class"] = [classify(*r) for r in T[["ci_low", "ci_high", "ci90_low", "ci90_high"]].to_numpy()]
T["inside_margin_90"] = (T.ci90_low > -MARGIN) & (T.ci90_high < MARGIN)
T["is_aggregate"] = T.condition.isin(AGG)
T["primary"] = (T.cohort == "chapman") & (T.battery == "clean") & (T.kind == "shared_early") & (T.a == "gate_aux") & (T.b == "attention")
assert T.primary.sum() == 1
# seed and record SDs from the variance split (main arms only: compact network)
v = vs.copy(); v["condition"] = v.condition.str.replace(r"^(submitted|realistic): ", "", regex=True)
v["battery"] = np.where(vs.condition.eq("clean"), "clean", vs.condition.str.split(":").str[0])
n0 = len(T)
T = T.merge(v[["cohort", "battery", "condition", "a", "b", "sd_joint", "sd_records_only", "sd_seeds_only", "sd_draws_only", "sd_between_single_seeds"]].assign(kind="shared_early"),
            on=["cohort", "battery", "kind", "condition", "a", "b"], how="left", validate="many_to_one")
assert len(T) == n0 and T.primary.sum() == 1
assert T[(T.kind == "shared_early")].sd_joint.notna().all(), "variance split missing for a compact-network row"
T.to_csv(OUT / "paired_classification.csv", index=False)
C = T[~T.is_aggregate].groupby(["cohort", "battery", "kind", "a", "b", "class"]).size().unstack("class", fill_value=0).reset_index()
for k in ("benefit", "lower", "equivalent", "inconclusive"):
    if k not in C: C[k] = 0
C["conditions"] = C[["benefit", "lower", "equivalent", "inconclusive"]].sum(1)
assert set(C[C.battery == "submitted"].conditions) == {6} and set(C[C.battery == "realistic"].conditions) == {39}, C
C.to_csv(OUT / "paired_classification_counts.csv", index=False); print(C.to_string())

# %%
runs = pd.read_csv(PRI / "r03/training_runs.csv"); main = runs[runs.block == "T1"]
per = pd.concat([pd.read_csv(PRI / "r04/clean_per_run_target_metrics.csv"), pd.read_csv(PRI / "r05/georgia_per_run_target_metrics.csv")])
per = per[per.name.isin(main.name)]
assert not per.duplicated(["cohort", "name", "target"]).any() and np.isfinite(per.ap).all() and per.groupby(["cohort", "name"]).target.apply(frozenset).nunique() == 1
m = per.groupby(["cohort", "name"]).ap.agg(["mean", "size"]).reset_index(); assert (m["size"] == 7).all()
m = m.merge(main[["name", "arm", "seed"]], on="name")
rows = []
for (co, a, b) in [(c, a, b) for c in ("chapman", "ptb10", "georgia") for a, b in (("gate_aux", "attention"), ("gate", "attention"), ("gate_aux", "gate"))]:
    w = m[m.cohort == co].pivot(index="seed", columns="arm", values="mean"); assert len(w) == 10 and w.notna().all().all()
    d = w[a] - w[b]
    rows.append(dict(cohort=co, a=a, b=b, seeds=len(d), mean_difference=d.mean(), sd_difference=d.std(ddof=1), min_difference=d.min(), max_difference=d.max(),
                     seeds_a_higher=int((d > 0).sum()), seeds_b_higher=int((d < 0).sum()), mean_macro_ap_a=w[a].mean(), mean_macro_ap_b=w[b].mean(),
                     sd_macro_ap_a=w[a].std(ddof=1), sd_macro_ap_b=w[b].std(ddof=1), per_seed=";".join(f"{s}:{x:.4f}" for s, x in d.items())))
S = pd.DataFrame(rows); S.to_csv(OUT / "seed_paired_clean.csv", index=False); print(S.drop(columns="per_seed").round(4).to_string())

# %%
H = pd.read_csv(PRI / "r03/training_history.csv"); ext = runs[runs.rule.isin(["extended", "submitted"])]
rows = []
for r in ext.itertuples():
    h = H[H.name == r.name].sort_values("epoch"); ap = h.set_index("epoch").validation_ap; best = int(r.best_epoch)
    assert abs(ap.loc[:best].max() - r.best_validation_ap) < 1e-9 and ap.idxmax() == best
    assert ap.index.tolist() == list(range(1, int(r.epochs_run) + 1)) and np.isfinite(ap).all()
    first = ap.iloc[0]; total = ap.loc[best] - first; assert total > 0
    up_to = lambda e: ap.loc[:min(e, best)].max()
    rows.append(dict(block=r.block, kind=r.kind, arm=r.arm, lam=r.lam, fs=r.fs, seed=r.seed, rule=r.rule, name=r.name, best_epoch=best, epochs_run=int(r.epochs_run),
                     hit_cap=bool(r.hit_cap), best_validation_ap=ap.loc[best], best_by_epoch_60=up_to(60) if r.epochs_run > 60 else np.nan, gain_after_epoch_60=ap.loc[best] - up_to(60) if r.epochs_run > 60 else np.nan,
                     share_of_gain_after_epoch_60=(ap.loc[best] - up_to(60)) / total if r.epochs_run > 60 else np.nan, gain_in_last_50_epochs_before_best=ap.loc[best] - ap.loc[:best - 50].max() if best > 50 else np.nan,
                     epochs_after_best=int(r.epochs_run) - best, best_after_best=ap.loc[best + 1:].max() if int(r.epochs_run) > best else np.nan))
L = pd.DataFrame(rows); assert not L.hit_cap.any(); L.to_csv(OUT / "training_late_rise.csv", index=False)
g = L.groupby(["block", "kind", "arm", "lam", "fs", "rule"])
Q = g.agg(runs=("name", "size"), runs_past_60=("gain_after_epoch_60", "count"), runs_best_after_50=("gain_in_last_50_epochs_before_best", "count"), best_epoch_min=("best_epoch", "min"), best_epoch_median=("best_epoch", "median"), best_epoch_max=("best_epoch", "max"),
          epochs_run_max=("epochs_run", "max"), gain_after_60_median=("gain_after_epoch_60", "median"), gain_after_60_min=("gain_after_epoch_60", "min"), gain_after_60_max=("gain_after_epoch_60", "max"),
          share_after_60_median=("share_of_gain_after_epoch_60", "median"), last50_median=("gain_in_last_50_epochs_before_best", "median"), last50_max=("gain_in_last_50_epochs_before_best", "max")).reset_index()
Q.to_csv(OUT / "training_late_rise_summary.csv", index=False); print(Q.round(4).to_string())

# %%
J = json.loads((PRI / "r01/source_metadata_summary.json").read_text())
J["note"] = (f"The source metadata table (Diagnostics.xlsx, {J['source_rows']} rows) has no patient identifier. For the {J['records']} matched records its 15 fields (rhythm, beat labels, age, sex and "
             f"measured intervals, rates, axes and counts) were compared: {J['duplicate_pairs']} identical rows belonged to exact waveform pairs, and "
             f"{J['groups_identical_in_all_15_fields_but_different_waveform']} groups of different waveforms shared all 15 fields. This cannot exclude repeated patients with different recordings.")
(OUT / "chapman_metadata_independence.json").write_text(json.dumps(J, indent=1))
(ROOT / "outputs/MANIFEST.md").write_text("\n".join(["| file | notebook | cell | description |", "|---|---|---|---|"] + [
    f"| r07/{f} | 07_editor_summaries_CPU | {c} | {d} |" for f, c, d in [
        ("paired_classification.csv", 2, "Paired macro AP differences classified as benefit, lower, equivalent or inconclusive, with seed SDs"),
        ("paired_classification_counts.csv", 2, "Number of conditions per class"),
        ("seed_paired_clean.csv", 3, "Seed-matched macro AP differences on clean ECGs, three cohorts"),
        ("training_late_rise.csv", 4, "Validation macro AP gain after epoch 60 and before the selected epoch, per run"),
        ("training_late_rise_summary.csv", 4, "The same per arm and block"),
        ("chapman_metadata_independence.json", 5, "Metadata check of Chapman-Shaoxing subject independence")]]) + "\n")
print(sorted(p.name for p in OUT.iterdir()))
