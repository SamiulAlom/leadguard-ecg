# %% [markdown]
# RUNTIME: GPU T4 - do NOT pick High-RAM
#
# Notebook 04: frozen models on the Chapman test records and PTB-XL, corruption batteries, signal quality and explanations
# (analysis_plan.md sections 4, 5, 6 and 8). Saves predictions in `lgpred/`; intervals and tables are computed in notebook 06.
# No Georgia file is used here. PTB-XL fold 9 is predicted only for the adaptation analysis of notebook 06; no performance on it is computed.
# %%
import os, sys, json, time, glob
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(os.environ.get("PAPER_ROOT", ".")).resolve(); sys.path.insert(0, str(ROOT)); import lglib as L, lgeval as E
SMOKE_TEST = False   # True: two seeds, 60 ECGs, one draw
OUT = ROOT / ("outputs/r04_smoke" if SMOKE_TEST else "outputs/r04"); OUT.mkdir(parents=True, exist_ok=True); PRED = ROOT / "lgpred"; PRED.mkdir(exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); assert SMOKE_TEST or dev.type == "cuda"
DATA = L.find_kept("lgdata", "chapman_split.npy"); T0 = time.time()
want = json.loads((ROOT / "prior_outputs/r01/data_files.json").read_text())
for f, v in want.items(): assert L.sha256(DATA / f) == v["sha256"], f
assert json.loads((ROOT / "prior_outputs/r03/training_status.json").read_text())["complete"], "training is not complete"; runs = pd.read_csv(ROOT / "prior_outputs/r03/training_runs.csv"); CK = {Path(p).parent.name: Path(p).parent.parent for p in glob.glob("/kaggle/input/**/lgckpt/*/complete.json", recursive=True)}
assert set(runs.name) == {r["name"] for r in L.run_list()} and set(runs.name) <= set(CK)
for r in runs.itertuples(): assert L.sha256(CK[r.name] / r.name / "best.pt") == r.checkpoint_sha256, r.name
csv = L.read_thresholds(ROOT / "prior_outputs/r03/validation_thresholds.csv"); TH = {}
for n in runs.name:      # thresholds come from the verified validation file of each run; the table must agree exactly
    v = CK[n] / n / "val.npz"; assert L.sha256(v) == runs.set_index("name").validation_sha256[n], n
    TH[n] = np.load(v)["thresholds"].astype(np.float32); assert (TH[n] == csv.loc[n].to_numpy()).all(), n
np.savez(PRED / "thresholds.npz", **TH)
if SMOKE_TEST: runs = runs[runs.seed.isin(L.SEEDS5[:2])].reset_index(drop=True)
M = {n: L.load_run(CK[n], n, dev) for n in runs.name}; print(len(M), "models loaded")
main = [r["name"] for r in L.run_list() if r["block"] == "T1" and r["name"] in M]
man = []
def save(name, desc, cell):
    man.append(f"| {OUT.name}/{name} | 04_evaluation_T4.ipynb | {cell} | {desc} |"); (ROOT / "outputs/MANIFEST.md").write_text("\n".join(["| file | notebook | cell | description |", "|---|---|---|---|"] + man) + "\n")
# %%
part = np.load(DATA / "chapman_split.npy"); te = np.flatnonzero(part == 2); tr = np.flatnonzero(part == 0); Y = np.load(DATA / "chapman_y.npy")
P = pd.read_csv(DATA / "ptb_meta.csv"); YP = np.load(DATA / "ptb_y.npy"); f9, f10 = np.flatnonzero(P.strat_fold == 9), np.flatnonzero(P.strat_fold == 10)
if SMOKE_TEST: te, f9, f10 = [np.unique(np.concatenate([i[:40]] + [i[y[i, j] == 1][:4] for j in range(7)])) for i, y in ((te, Y), (f9, YP), (f10, YP))]
row500 = {int(k): i for i, k in enumerate(np.load(DATA / "ptb_500_rows.npy"))}
x100 = np.load(DATA / "chapman_100.npy", mmap_mode="r"); x500 = np.load(DATA / "chapman_500.npy", mmap_mode="r"); p100 = np.load(DATA / "ptb_100.npy", mmap_mode="r"); p500 = np.load(DATA / "ptb_500.npy", mmap_mode="r")
X = {("chapman", 100): np.asarray(x100[te], np.float32), ("chapman", 500): np.asarray(x500[te], np.float32) / 1000,
     ("ptb10", 100): np.asarray(p100[f10], np.float32) / 1000, ("ptb10", 500): np.asarray(p500[[row500[i] for i in f10]], np.float32) / 1000,
     ("ptb9", 100): np.asarray(p100[f9], np.float32) / 1000, ("ptb9", 500): np.asarray(p500[[row500[i] for i in f9]], np.float32) / 1000}
assert not set(P.patient_id.iloc[f9]) & set(P.patient_id.iloc[f10]), "a patient is in both PTB-XL folds"
np.savez_compressed(PRED / "index.npz", chapman=te, ptb10=f10, ptb9=f9, y_chapman=Y[te], y_ptb10=YP[f10], y_ptb9=YP[f9], patient_ptb10=P.patient_id.to_numpy()[f10], patient_ptb9=P.patient_id.to_numpy()[f9])
by_fs = {fs: {n: M[n] for n in runs.name[runs.fs == fs]} for fs in (100, 500)}
rows = []
for (cohort, fs), x in X.items():
    d = E.clean_details(by_fs[fs], x, dev); 
    np.savez(PRED / f"clean_{cohort}_{fs}.npz", **{f"{n}|{k}": v for n, q in d.items() for k, v in q.items()})
    if cohort != "ptb9":
        for n, q in d.items(): rows += [dict(cohort=cohort, name=n, **r) for r in E.target_metrics({"chapman": Y[te], "ptb10": YP[f10]}[cohort], q["p"], TH[n])]
    print(cohort, fs, f"{time.time()-T0:.0f} s", flush=True)
res = pd.DataFrame(rows); res.to_csv(OUT / "clean_per_run_target_metrics.csv", index=False); save("clean_per_run_target_metrics.csv", "Clean-signal metrics per run and target, Chapman test and PTB-XL fold 10, at validation F1 thresholds", 3)
print(res.merge(runs[["name", "block", "kind", "arm", "fs", "lam", "rule"]], on="name").groupby(["cohort", "block", "kind", "arm", "fs", "lam", "rule"]).ap.mean().unstack(0).round(4).to_string())
# %%
# Submitted stress battery, 10 draws: main arms, the gated late-pooling arms and the residual network (the runs used in notebook 06)
draws = L.DRAWS[:1] if SMOKE_TEST else L.DRAWS; det = []
late = list(runs.name[(runs.kind == "shared_late") & (runs.fs == 100)]); ref = list(runs.name[(runs.kind == "joint_late") & (runs.fs == 100)]); use = main + late + ref
def clock(k): t = time.time(); E.battery({n: M[n] for n in use}, X["chapman", 100], L.STRESS[:1], L.DRAWS[:k], lambda v, c, s: L.stress(v, c, s, 100), dev); return time.time() - t
clock(1); t1, t3 = clock(1), clock(3); one = max((t3 - t1) / 2, 1e-3); setup = max(t1 - one, 0); hours = (2 * setup + one * (len(L.STRESS) * len(draws) + len(L.REALISTIC) * 5)) / 3600; print(f"setup {setup:.1f} s, one condition and draw {one:.1f} s; both batteries about {hours:.2f} h"); assert hours < 6, "too slow for one session"
pr, w, d = E.battery({n: M[n] for n in use}, X["chapman", 100], L.STRESS, draws, lambda v, c, s: L.stress(v, c, s, 100), dev)
np.save(PRED / "stress_p.npy", pr); np.save(PRED / "stress_w.npy", w); (PRED / "stress_names.json").write_text(json.dumps(dict(names=use, conditions=L.STRESS, draws=draws, fields=E.FIELDS))); det += [dict(battery="submitted", **q) for q in d]
print(f"{time.time()-T0:.0f} s")
# %%
# Faults absent from training: main arms and the gated shared-lead late-pooling arms
nb = np.load(DATA / "nstdb.npz"); noise = {k: nb[k + "_100"] for k in ("bw", "em", "ma")}; rdraws = L.DRAWS[:1] if SMOKE_TEST else E.REAL_DRAWS
sel = main + late; sub = {n: M[n] for n in sel}
pr, w, d = E.battery(sub, X["chapman", 100], L.REALISTIC, rdraws, lambda v, c, s: L.realistic(v, c, s, noise, 100), dev)
np.save(PRED / "real_p.npy", pr); np.save(PRED / "real_w.npy", w); (PRED / "real_names.json").write_text(json.dumps(dict(names=sel, conditions=L.REALISTIC, draws=rdraws, fields=E.FIELDS))); det += [dict(battery="realistic", **q) for q in d]
pd.DataFrame(det).to_csv(OUT / "corruption_detection.csv", index=False); save("corruption_detection.csv", "Lead-level AUROC and AP of the corruption score c (and of low weight) per run, condition and draw", 5)
print(pd.DataFrame(det).merge(runs[["name", "arm"]], on="name").groupby(["battery", "condition", "arm"]).auroc_c.mean().unstack().round(3).to_string()); del pr, w
# %%
# Real signal quality: PTB-XL annotations (all folds) and Challenge 2011 set A. Corruption score c only; no diagnostic metric here.
gated = [n for n in main if "-gate" in n]; pos = np.arange(len(P)) if not SMOKE_TEST else f10; C = np.zeros((len(gated), len(pos), 12), np.float32); H = []
for s in range(0, len(pos), 2048):
    v = np.asarray(p100[pos[s:s + 2048]], np.float32) / 1000; H.append(np.stack(E.quality_indices(v), -1)); t = torch.as_tensor(v).to(dev)
    for i, n in enumerate(gated): C[i, s:s + 2048] = L.predict(M[n], t, details=True)[1]
np.savez(PRED / "quality_ptb.npz", c=C, index=np.concatenate(H), rows=pos); json.dump(gated, open(PRED / "quality_names.json", "w"))
ch = np.load(DATA / "challenge2011.npz"); t = torch.as_tensor(ch["x"]).to(dev)
np.savez(PRED / "quality_2011.npz", c=np.stack([L.predict(M[n], t, details=True)[1] for n in gated]), index=np.stack(E.quality_indices(ch["x"]), -1), unacceptable=ch["unacceptable"])
print("quality", C.shape, f"{time.time()-T0:.0f} s")
# %%
# Explanations on the controlled arms: every positive test ECG and target
xtr = np.asarray(x100[tr], np.float32); pools = [np.flatnonzero(Y[tr, j] == 0) for j in range(7)]; KINDS = ["zero", "donor", "real_noise"]; nrand = 2 if SMOKE_TEST else 20
for cohort, y in (("chapman", Y[te]), ("ptb10", YP[f10])):
    e, j = np.nonzero(y == 1); x = X[cohort, 100][e]; amp = np.abs(x).mean(2); reps = {k: E.replacement(x, k, j, pools, xtr, noise, 20261214, 100) for k in KINDS}
    S = np.zeros((len(main), len(E.METHODS), len(e), 12), np.float32); D = np.zeros((len(main), 3, len(e), 12), np.float32)
    for i, n in enumerate(main):
        S[i] = E.all_scores(M[n], x, j)
        for k, kind in enumerate(KINDS): D[i, k] = E.deletion_drops(M[n], x, j, reps[kind])
    np.savez(PRED / f"xai_{cohort}.npz", scores=S, drops=D, ecg=e, target=j, amplitude=amp); print("explanations", cohort, S.shape, f"{time.time()-T0:.0f} s", flush=True)
    # Rank agreement of the lead scores, kept for every ECG-target pair so that notebook 06 can give paired intervals (NaN: all 12 scores equal)
    R = {}; A = E.unit_ranks(amp)
    for arm in L.ARMS:
        idx = [i for i, n in enumerate(main) if f"-{arm}-" in n]; run = next(r for r in L.run_list() if r["name"] == main[idx[0]]); T = E.unit_ranks(S[idx]); rnd = []
        for q in range(nrand):
            torch.manual_seed(9000 + q); rnd.append(E.unit_ranks(E.all_scores(L.make_model(run).to(dev).eval(), x, j)))
        rnd = np.stack(rnd); R[f"{arm}|random"] = np.einsum("imnl,qmnl->miqn", T, rnd); R[f"{arm}|trained"] = np.einsum("imnl,jmnl->mijn", T, T)
        R[f"{arm}|amplitude"] = np.einsum("imnl,nl->min", T, A); R[f"{arm}|random_amplitude"] = np.einsum("qmnl,nl->mqn", rnd, A)
        for stage, parts in (("classifier", ["classifier"]), ("heads", ["classifier", "weights"]), ("all", ["classifier", "weights", "lead_identity", "encoder"])):
            r = np.stack([E.unit_ranks(E.all_scores(E.reinitialise(M[main[i]], run, 7000 + i, parts), x, j)) for i in idx]); R[f"{arm}|cascade_{stage}"] = np.einsum("imnl,imnl->min", T, r)
        print("randomisation", cohort, arm, {k.split("|")[1]: np.round(np.nanmean(v, axis=tuple(range(1, v.ndim))), 2).tolist() for k, v in R.items() if k.startswith(arm + "|")}, f"{time.time()-T0:.0f} s", flush=True)
    np.savez(PRED / f"xai_rank_{cohort}.npz", **{k: v.astype(np.float32) for k, v in R.items()})
# %%
files = {p.name: {"bytes": p.stat().st_size, "sha256": L.sha256(p)} for p in sorted(PRED.iterdir())}; json.dump(files, open(OUT / "prediction_files.json", "w"), indent=1); save("prediction_files.json", "Saved prediction arrays: size and SHA-256", 8)
assert SOURCE_SHA256 == L.sha256(ROOT / "src_04_evaluation.py"); json.dump(E.freeze(ROOT, ["prior_outputs/r01/data_files.json", "prior_outputs/r03/training_runs.csv", "prior_outputs/r03/validation_thresholds.csv"]), open(OUT / "sources.json", "w"), indent=1); save("sources.json", "SHA-256 of the sources and input tables that made the predictions", 8)
if SMOKE_TEST: print("SMOKE TEST PASSED")
print("finished", f"{time.time()-T0:.0f} s")
