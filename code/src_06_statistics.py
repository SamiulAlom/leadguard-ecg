# %% [markdown]
# RUNTIME: CPU (standard) - no GPU, do NOT pick High-RAM
#
# Notebook 06: intervals, planned tests and tables (analysis_plan.md sections 3 to 8) from the saved predictions of notebooks 04 and 05. Figures are drawn from
# these tables by figures/make_result_figures.py.
# The same source runs twice; the notebook sets RUN_MODE. Internal run (no Georgia output attached): Chapman and PTB-XL only; its last cell writes the freeze file. Final run (Georgia output
# attached): checks the freeze and produces every table again with Georgia added.
# %%
import os, sys, json, time, glob, shutil, itertools, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(os.environ.get("PAPER_ROOT", ".")).resolve(); sys.path.insert(0, str(ROOT)); import lglib as L, lgeval as E, lgstats as S
PRI = ROOT / "prior_outputs"; FINAL = {"internal": False, "final": True}[RUN_MODE]; assert (PRI / "r05/georgia_files.json").exists() == (PRI / "r06_internal/freeze.json").exists() == E.mounted("lggeorgia") == FINAL, "the inputs do not belong to this run mode"; NAME, BOOK = ("r06", "06b_statistics_final_CPU.ipynb") if FINAL else ("r06_internal", "06a_statistics_internal_CPU.ipynb"); OUT = ROOT / "outputs" / NAME; T0 = time.time(); MARGIN = 0.02; torch.set_num_threads(os.cpu_count())
BOOT = ROOT / "lgboot"; PRED = L.find_kept("lgpred", "index.npz"); DATA = L.find_kept("lgdata", "chapman_split.npy"); AMENDED = {}      # file corrected after the freeze: number of its entry in section 10 of the plan
FROZEN = ["analysis_plan.md", "prior_outputs/r01/data_files.json", "prior_outputs/r03/training_runs.csv", "prior_outputs/r04/prediction_files.json", "prior_outputs/r04/sources.json"]
assert all((ROOT / f).is_file() for f in FROZEN), "an input of the freeze is missing"; E.check_files(PRED, json.loads((PRI / "r04/prediction_files.json").read_text()))
E.check_files(DATA, json.loads((PRI / "r01/data_files.json").read_text()), skip=("_100.npy", "_500.npy"))
if FINAL:
    GA = L.find_kept("lggeorgia", "index.npz"); fz, changed = E.verify_freeze(ROOT, PRI / "r06_internal/freeze.json", AMENDED); print("freeze verified; files amended since:", {f: AMENDED[f] for f in changed} or "none")
    gf = json.loads((PRI / "r05/georgia_files.json").read_text()); assert gf["freeze_sha256"] == L.sha256(PRI / "r06_internal/freeze.json"), "the Georgia predictions belong to another freeze"; assert {"index.npz", "clean_georgia_100.npz", "clean_georgia_500.npz"} <= set(gf["files"]), "Georgia files are missing from the list"
    E.check_files(GA, gf["files"])
assert SOURCE_SHA256 == L.sha256(ROOT / "src_06_statistics.py"); src4 = json.loads((PRI / "r04/sources.json").read_text()); tabs = [f for f in src4 if f.startswith("prior_outputs/")]; assert len(tabs) == 3 and all(L.sha256(ROOT / f) == src4[f] for f in tabs), "notebook 04 used other input tables"; assert all(L.sha256(ROOT / f) == src4[f] for f in ("lglib.py", "lgeval.py", "src_04_evaluation.py")) or FINAL, "the sources changed after the predictions were made"; man = []
def save(df, name, desc, cell):
    df.to_csv(OUT / name, index=False); man.append(f"| {NAME}/{name} | {BOOK} | {cell} | {desc} |")
    (ROOT / "outputs/MANIFEST.md").write_text("\n".join(["| file | notebook | cell | description |", "|---|---|---|---|"] + man) + "\n")
runs = pd.read_csv(PRI / "r03/training_runs.csv"); TH = np.load(PRED / "thresholds.npz"); assert sorted(runs.name) == sorted(TH.files) == sorted(r["name"] for r in L.run_list()); csv_ = L.read_thresholds(PRI / "r03/validation_thresholds.csv")
for n in runs.name: assert TH[n].shape == (7,) and np.isfinite(TH[n]).all() and (TH[n] == csv_.loc[n].to_numpy()).all(), ("thresholds differ from the validation table", n)
ix = np.load(PRED / "index.npz"); un = np.load(DATA / "chapman_uncertain.npy")[ix["chapman"]]; unp = np.load(DATA / "ptb_uncertain.npy"); meta = pd.read_csv(DATA / "ptb_meta.csv")
part_, fold_, pid_ = np.load(DATA / "chapman_split.npy"), meta.strat_fold.to_numpy(), meta.patient_id.to_numpy(); yc_, yp_ = np.load(DATA / "chapman_y.npy"), np.load(DATA / "ptb_y.npy"); te_, f10_, f9_ = np.flatnonzero(part_ == 2), np.flatnonzero(fold_ == 10), np.flatnonzero(fold_ == 9)
for k, v in dict(chapman=te_, ptb10=f10_, ptb9=f9_, y_chapman=yc_[te_], y_ptb10=yp_[f10_], y_ptb9=yp_[f9_], patient_ptb10=pid_[f10_], patient_ptb9=pid_[f9_]).items(): assert np.array_equal(ix[k], v), ("records, labels or patients differ from the audited data", k)
assert not set(pid_[f9_]) & set(pid_[f10_])
CO = {"chapman": dict(y=ix["y_chapman"], g=np.arange(len(ix["chapman"])), u=un), "ptb10": dict(y=ix["y_ptb10"], g=ix["patient_ptb10"], u=unp[ix["ptb10"]])}
if FINAL:
    gx = np.load(GA / "index.npz"); n_ = len(gx["record"]); CO["georgia"] = dict(y=gx["y"], g=gx["cluster"], u=gx["uncertain"]); ad_ = gx["adaptation"]
    assert len(set(gx["record"].tolist())) == n_ and gx["y"].shape == gx["uncertain"].shape == (n_, 7) and np.isin(gx["y"], (0, 1)).all() and gx["uncertain"].dtype == bool and not (gx["uncertain"] & (gx["y"] == 1)).any(), "Georgia labels"
    assert gx["cluster"].shape == ad_.shape == gx["clean_unique"].shape == (n_,) and np.issubdtype(gx["cluster"].dtype, np.integer) and ad_.dtype == gx["clean_unique"].dtype == bool and 0 < ad_.sum() < n_ and not set(gx["cluster"][ad_].tolist()) & set(gx["cluster"][~ad_].tolist()), "Georgia groups and masks"
for k, c in CO.items(): c["W"] = S.weights(c["g"], {"chapman": 101, "ptb10": 102, "georgia": 103}[k]); print(k, len(c["y"]), "records", len(np.unique(c["g"])), "resampling units", dict(zip(L.SHORT, c["y"].sum(0).tolist())))
Z = {(c, fs): np.load((GA if c == "georgia" else PRED) / f"clean_{c}_{fs}.npz") for c in [*CO, "ptb9"] for fs in (100, 500)}
def fits(what, a, shape, finite=True): assert a.shape == tuple(shape) and (not finite or all(np.isfinite(a[k]).all() for k in range(len(a)))), ("scores and records do not match", what, a.shape, tuple(shape))
# Every array that this notebook reads has one entry per record (or ECG-target pair) and run, in the expected order of axes
for (c, fs), z in Z.items():
    n_ = len(ix["ptb9"]) if c == "ptb9" else len(CO[c]["y"])
    for r in runs[runs.fs == fs].itertuples():
        want = {"p": 7} if r.arm == "none" else {"p": 7, "c": 12, "w": 12, "a": 12, **({} if r.arm == "attention" else {"p_gate_off": 7})}
        for k, m in want.items(): fits((c, r.name, k), z[f"{r.name}|{k}"], (n_, m))
nt, main_ = len(ix["chapman"]), [r["name"] for r in L.run_list() if r["block"] == "T1"]; gated_ = [n for n in main_ if "-gate" in n]
for f, cond in (("stress", L.STRESS), ("real", L.REALISTIC)):
    q = json.loads((PRED / f"{f}_names.json").read_text()); assert q["conditions"] == json.loads(json.dumps(cond)) and q["draws"] == list(L.DRAWS if f == "stress" else E.REAL_DRAWS) and q["fields"] == E.FIELDS, f
    fits(f, np.load(PRED / f"{f}_p.npy", mmap_mode="r"), (len(q["names"]), len(cond), len(q["draws"]), nt, 7))
    late_ = list(runs.name[(runs.kind == "shared_late") & (runs.fs == 100)]); ref_ = list(runs.name[(runs.kind == "joint_late") & (runs.fs == 100)]); assert q["names"] == main_ + late_ + (ref_ if f == "stress" else []), "order of the runs"
    w_ = np.load(PRED / f"{f}_w.npy", mmap_mode="r"); fits(f + " weights", w_, (len(q["names"]), len(cond), len(q["draws"]), nt, len(E.FIELDS)), finite=False)
    for b, cn in enumerate(cond):      # a noise condition leaves a flat lead unchanged, so an ECG can have no corrupted lead, or 11 of 12; this depends on the ECG and draw, not on the model
        first = None
        for a, n in enumerate(q["names"]):
            v = np.asarray(w_[a, b]); g = np.isfinite(v); assert not np.isinf(v).any()
            if n in ref_: assert not g.any(), n; continue
            some, fall, lr = g[..., 0], g[..., 2], g[..., 3]; first = (some, fall) if first is None else first; noisy = cn.split("_")[0] in ("em", "ma", "bw")
            assert all(np.array_equal(g[..., m], some) for m in (1, 4, 5, 6)) and np.array_equal(some, first[0]) and np.array_equal(fall, first[1]) and not (fall & ~some).any() and not (lr & ~fall).any() and (lr | ~fall | (np.minimum(v[..., 0], v[..., 1]) < 2e-6)).all() and (noisy or some.all()) and ("_12_" in cn or np.array_equal(fall, some)), ("undefined weights", n, cn)
assert json.loads((PRED / "quality_names.json").read_text()) == gated_; q = np.load(PRED / "quality_ptb.npz"); fits("quality_ptb", q["c"], (len(gated_), len(meta), 12)); fits("index_ptb", q["index"], (len(meta), 12, 3)); assert np.array_equal(q["rows"], np.arange(len(meta)))
q = np.load(PRED / "quality_2011.npz"); fits("quality_2011", q["c"], (len(gated_), len(q["unacceptable"]), 12)); fits("index_2011", q["index"], (len(q["unacceptable"]), 12, 3)); assert q["unacceptable"].dtype == bool and np.array_equal(q["unacceptable"], np.load(DATA / "challenge2011.npz")["unacceptable"]), "Challenge 2011 labels"
for c in ("chapman", "ptb10"):
    q, h = np.load(PRED / f"xai_{c}.npz"), np.load(PRED / f"xai_rank_{c}.npz"); e, j = np.nonzero(CO[c]["y"] == 1); assert np.array_equal(q["ecg"], e) and np.array_equal(q["target"], j), "ECG-target pairs"; M_ = len(E.METHODS)
    fits(("xai", c), q["scores"], (len(main_), M_, len(e), 12)); fits(("drops", c), q["drops"], (len(main_), 3, len(e), 12))
    for a in L.ARMS:
        for k, m in (("trained", (M_, 10, 10)), ("random", (M_, 10, 20)), ("amplitude", (M_, 10)), ("random_amplitude", (M_, 20)), *((f"cascade_{t}", (M_, 10)) for t in ("classifier", "heads", "all"))): v = h[f"{a}|{k}"]; fits(("rank", c, a, k), v, (*m, len(e)), finite=False); assert not np.isinf(v).any() and (np.nan_to_num(np.abs(v)) < 1.001).all()      # undefined where all 12 scores are equal
OUT.mkdir(parents=True, exist_ok=True); BOOT.mkdir(exist_ok=True)      # folders are made only after every input check
fs_of = dict(zip(runs.name, runs.fs)); prob = lambda c, n, k="p": Z[c, fs_of[n]][f"{n}|{k}"]
def nm(kind, arm, s, fs=100, lam=None, rule="extended"):
    lam = (0.2 if arm == "gate_aux" else 0.0) if lam is None else lam; return f"{kind}-{arm}-fs{fs}-lam{lam:g}-{rule}-s{s}"
SW = {10: S.seed_weights(10, 11), 5: S.seed_weights(5, 12), 3: S.seed_weights(3, 13)}
AP = {(c, n): S.ap_boot(CO[c]["y"], prob(c, n), CO[c]["W"]) for c in CO for n in runs.name}; print("clean bootstrap", f"{time.time()-T0:.0f} s")
HAVE = {c: q["y"].sum(0) > 0 for c, q in CO.items()}; print("targets with positive records", {c: int(h.sum()) for c, h in HAVE.items()})
def group(c, names): return np.stack([AP[c, n][:, HAVE[c]].mean(1) for n in names])              # macro AP over the targets with positive records [seed, 1+B]
# %%
# Every configuration: clean macro AP per cohort; primary contrast; all planned clean contrasts
rows = []
for (kind, arm, fs, lam, rule), q in runs.groupby(["kind", "arm", "fs", "lam", "rule"]):
    q = q.sort_values("seed")
    for c in CO:
        V = group(c, q.name); e, lo, hi = S.summary(S.two_level(V, SW[len(q)]))
        rows.append(dict(cohort=c, kind=kind, arm=arm, fs=fs, lam=lam, rule=rule, seeds=len(q), macro_ap=e, ci_low=lo, ci_high=hi, targets_averaged=int(HAVE[c].sum()), seed_sd=float(V[:, 0].std(ddof=1)), parameters=int(q.parameters.iloc[0]),
                         median_best_epoch=float(q.best_epoch.median()), max_epochs=int(q.epochs_run.max()), at_cap=int(q.hit_cap.sum())))
conf = pd.DataFrame(rows); save(conf, "configurations_macro_ap.csv", "Macro AP with two-level 95% intervals for every configuration and cohort", 3)
print(conf.pivot_table(index=["kind", "arm", "fs", "lam", "rule"], columns="cohort", values="macro_ap").round(4).to_string())
PAIRS = [("gate_aux", "attention"), ("gate", "attention"), ("gate_aux", "gate")]; rows = []; var = []
def diff(c, a, b): return group(c, a) - group(c, b)
def add(analysis, c, D, **k):      # the registered decisions (equivalence, benefit) belong to the primary contrast only; everything else is an estimate with intervals
    primary = analysis == "T1 main arms" and c == "chapman" and (k["a"], k["b"]) == ("gate_aux", "attention"); rows.append(dict(analysis=analysis, role="primary" if primary else "secondary or exploratory", cohort=c, **k, seeds=len(D), targets_averaged=int(HAVE[c].sum()), **S.contrast(S.two_level(D, SW[len(D)]), MARGIN if primary else None)))
def arm_names(kind, arm, seeds, **k): return [nm(kind, arm, s, **k) for s in seeds]
for c in CO:
    for a, b in PAIRS:
        D = diff(c, arm_names("shared_early", a, L.SEEDS10), arm_names("shared_early", b, L.SEEDS10)); add("T1 main arms", c, D, a=a, b=b); var.append(dict(cohort=c, condition="clean", a=a, b=b, **S.variance_split(D, SW[10])))
        add("T2 submitted stopping rule, cap lifted", c, diff(c, arm_names("shared_early", a, L.SEEDS10[:3], rule="submitted"), arm_names("shared_early", b, L.SEEDS10[:3], rule="submitted")), a=a, b=b)
        add("T6 shared-lead late pooling", c, diff(c, arm_names("shared_late", a, L.SEEDS5), arm_names("shared_late", b, L.SEEDS5)), a=a, b=b)
    for lam in (0.05, 0.1, 0.2, 0.5, 1.0):
        add("T3 auxiliary weight", c, diff(c, arm_names("shared_early", "gate_aux", L.SEEDS5, lam=lam), arm_names("shared_early", "attention", L.SEEDS5)), a=f"gate_aux lambda {lam:g}", b="attention")
        add("T3 auxiliary weight", c, diff(c, arm_names("shared_early", "gate_aux", L.SEEDS5, lam=lam), arm_names("shared_early", "gate", L.SEEDS5)), a=f"gate_aux lambda {lam:g}", b="gate (lambda 0)")
    F = {(mix, pool, fs): group(c, arm_names(f"{mix}_{pool}", "attention" if mix == "shared" else "none", L.SEEDS5, fs=fs)) for mix, pool, fs in itertools.product(("shared", "joint"), ("early", "late"), (100, 500))}
    sm, sp, sf = (lambda k: 1 if k[0] == "joint" else -1), (lambda k: 1 if k[1] == "late" else -1), (lambda k: 1 if k[2] == 500 else -1)
    def effect(sign): return sum(sign(k) * F[k] for k in F) / 4
    for name, sg in (("joint minus shared lead encoding", sm), ("late minus early temporal pooling", sp), ("500 Hz minus 100 Hz", sf)): add("T4 main effect", c, effect(sg), a=name, b="")
    for name, s1, s2 in (("lead encoding x pooling", sm, sp), ("lead encoding x sampling", sm, sf), ("pooling x sampling", sp, sf)): add("T4 interaction (half difference of differences)", c, effect(lambda k: s1(k) * s2(k)), a=name, b="")
    base = F["shared", "early", 100]; deep = group(c, arm_names("deep_per_lead", "attention", L.SEEDS5))
    for name, v in (("joint-lead late pooling, 100 Hz", F["joint", "late", 100]), ("joint-lead early pooling, 100 Hz", F["joint", "early", 100]), ("shared-lead late pooling, 100 Hz", F["shared", "late", 100]),
                    ("shared-lead early pooling, 500 Hz", F["shared", "early", 500]), ("deep per-lead encoder, 100 Hz", deep)): add("Gap to the compact attention model", c, v - base, a=name, b="shared-lead early pooling, 100 Hz")
    add("Gap to the residual network", c, F["joint", "late", 100] - deep, a="joint-lead late pooling, 100 Hz", b="deep per-lead encoder, 100 Hz")
    add("Leads fused with the time axis present vs after time averaging", c, F["shared", "late", 100] - deep, a="shared-lead late pooling, 100 Hz", b="deep per-lead encoder, 100 Hz")
clean = pd.DataFrame(rows); save(clean, "contrasts_clean.csv", "Paired macro AP differences on clean signals with 95% and 90% intervals", 3); print(clean.round(4).to_string())
rows = []
for c in CO:
    for a, b in PAIRS + [("residual network", "attention")]:
        res = a == "residual network"; seeds = L.SEEDS5 if res else L.SEEDS10
        A = arm_names("joint_late", "none", seeds) if res else arm_names("shared_early", a, seeds); D = np.stack([AP[c, x] - AP[c, y] for x, y in zip(A, arm_names("shared_early", b, seeds))])
        for j in range(7): rows.append(dict(cohort=c, target=L.SHORT[j], a=a, b=b, **S.contrast(S.two_level(D[:, :, j], SW[len(A)]))))
save(pd.DataFrame(rows), "contrasts_clean_per_target.csv", "Per-target AP differences on clean signals", 3)
# %%
# Corruption batteries on the Chapman test records
def battery(title, P, conds, names, want):
    """Macro AP [condition, draw, 1+B] for each wanted run. Saved per run in lgboot/, so an interrupted or repeated notebook reuses it (the file name carries a hash of scores, labels, weights, names, conditions and code; the content has its own hash)."""
    y, W = CO["chapman"]["y"], CO["chapman"]["W"]; pos = {n: i for i, n in enumerate(names)}; out = {}; new = 0
    tag = hashlib.sha256(json.dumps([L.sha256(PRI / "r04/prediction_files.json"), title, names, conds, hashlib.sha256(y.tobytes()).hexdigest(), hashlib.sha256(W.numpy().tobytes()).hexdigest(), SOURCE_SHA256, L.sha256(ROOT / "lglib.py"), L.sha256(ROOT / "lgstats.py")]).encode()).hexdigest()[:16]
    for k, n in enumerate(want):
        f = BOOT / f"{title}_{n}_{tag}.npy"; old = glob.glob(f"/kaggle/input/**/lgboot/{f.name}", recursive=True); t = time.time()
        if old and not f.exists(): shutil.copy(old[0], f); shutil.copy(old[0] + ".sha256", str(f) + ".sha256")
        if not f.exists():
            new += 1; v = np.zeros((len(conds), P.shape[2], len(W)), np.float64)
            for a, c in enumerate(conds):
                for d in range(P.shape[2]): v[a, d] = v[a, 0] if c == "arm_reversal" and d else S.ap_boot(y, P[pos[n], a, d], W)[:, HAVE["chapman"]].mean(1)
            np.save(f.with_suffix(".tmp.npy"), v); Path(str(f) + ".sha256").write_text(L.sha256(f.with_suffix(".tmp.npy"))); os.replace(f.with_suffix(".tmp.npy"), f)
            if new == 1: print(f"{title}: {time.time()-t:.0f} s for one run, {k} reused, at most {(time.time()-t)*(len(want)-k-1)/3600:.1f} h for the rest", flush=True)
        assert L.sha256(f) == Path(str(f) + ".sha256").read_text(); out[n] = np.load(f); assert out[n].shape == (len(conds), P.shape[2], len(W)), f.name
    return out
strs = json.loads((PRED / "stress_names.json").read_text()); reas = json.loads((PRED / "real_names.json").read_text()); assert strs["fields"] == reas["fields"] == E.FIELDS
T1 = [n for a in L.ARMS for n in arm_names("shared_early", a, L.SEEDS10)]; T6 = [n for a in L.ARMS for n in arm_names("shared_late", a, L.SEEDS5)]; REF = arm_names("joint_late", "none", L.SEEDS5)
BS = battery("submitted", np.load(PRED / "stress_p.npy", mmap_mode="r"), L.STRESS, strs["names"], T1 + T6 + REF); print("submitted battery", f"{time.time()-T0:.0f} s", flush=True)
BR = battery("realistic", np.load(PRED / "real_p.npy", mmap_mode="r"), L.REALISTIC, reas["names"], T1 + T6); print("realistic battery", f"{time.time()-T0:.0f} s", flush=True)
DW = {"submitted": S.seed_weights(10, 21), "realistic": S.seed_weights(5, 22)}; level, con = [], []
for title, R, conds in (("submitted", BS, L.STRESS), ("realistic", BR, L.REALISTIC)):
    dw = DW[title]; groups = [(c, [i]) for i, c in enumerate(conds)] + [("mean of all conditions", list(range(len(conds))))]
    if title == "realistic": groups += [(f"mean {k}", [i for i, c in enumerate(conds) if c.startswith(k + "_")]) for k in ("em", "ma", "bw")]
    for kind, seeds in (("shared_early", L.SEEDS10), ("shared_late", L.SEEDS5)):
        V = {a: np.stack([R[nm(kind, a, s)] for s in seeds]) for a in L.ARMS}                              # [seed, condition, draw, 1+B]
        for c, i in groups:
            for a in L.ARMS:
                e, lo, hi = S.summary(S.two_level(V[a][:, i].mean(1), SW[len(seeds)], dw)); level.append(dict(battery=title, kind=kind, condition=c, arm=a, macro_ap=e, ci_low=lo, ci_high=hi, targets_averaged=int(HAVE["chapman"].sum())))
            for a, b in PAIRS:
                D = (V[a] - V[b])[:, i].mean(1); con.append(dict(battery=title, kind=kind, condition=c, a=a, b=b, targets_averaged=int(HAVE["chapman"].sum()), **S.contrast(S.two_level(D, SW[len(seeds)], dw))))
                if kind == "shared_early": var.append(dict(cohort="chapman", condition=f"{title}: {c}", a=a, b=b, **S.variance_split(D, SW[len(seeds)], dw)))
for i, c in enumerate(L.STRESS):
    e, lo, hi = S.summary(S.two_level(np.stack([BS[n][i] for n in REF]), SW[5], DW["submitted"])); level.append(dict(battery="submitted", kind="joint_late", condition=c, arm="none", macro_ap=e, ci_low=lo, ci_high=hi, targets_averaged=int(HAVE["chapman"].sum())))
con = pd.DataFrame(con); save(pd.DataFrame(level), "corruption_macro_ap.csv", "Macro AP per corruption condition and arm with two-level intervals", 4); save(con, "contrasts_corruption.csv", "Paired macro AP differences per corruption condition", 4)
save(pd.DataFrame(var), "variance_split.csv", "Bootstrap SD of the arm differences: all sources together, each source alone (others as observed) and the signed variance remainder", 4)
# Holm families of the plan: supervised gate minus attention, main arms
m = (con.kind == "shared_early") & (con.a == "gate_aux") & (con.b == "attention"); t1 = clean[(clean.analysis == "T1 main arms") & (clean.a == "gate_aux") & (clean.b == "attention")].rename(columns={"cohort": "condition"})
fam = [("F1", con[m & (con.battery == "submitted") & (con.condition == "mean of all conditions")]), ("F2", con[m & (con.battery == "submitted") & con.condition.isin(L.STRESS)]),
       ("F3", con[m & (con.battery == "realistic") & con.condition.isin(L.REALISTIC)]), *([("F4", t1[t1.condition == "georgia"])] if FINAL else []), ("F5", t1[t1.condition == "ptb10"])]
fam = pd.concat([f.assign(family=k, p_holm=S.holm(f.p)) for k, f in fam])[["family", "condition", "difference", "ci_low", "ci_high", "p", "p_holm"]]
save(fam, "planned_secondary_tests.csv", "Planned secondary contrasts with Holm-adjusted p values", 4); print(fam.round(4).to_string(index=False)); print(pd.DataFrame(var).round(4).to_string(index=False))
# %%
# Common metrics per arm and target in every cohort; calibration; curves and confusion counts
MODELSETS = {a: arm_names("shared_early", a, L.SEEDS10) for a in L.ARMS}; MODELSETS["residual network"] = REF; rows = []; cal = []
for c, q in CO.items():
    for label, names in MODELSETS.items():
        pr = S.prevalence_boot(q["y"], q["W"]); V = {"auroc": np.stack([S.auc_boot(q["y"], prob(c, n), q["W"]) for n in names]), "ap": np.stack([AP[c, n] for n in names])}; V["ap_over_prevalence"] = V["ap"] / np.where(pr > 0, pr, np.nan)[None]; V["prevalence"] = np.repeat(pr[None], len(names), 0)
        th = [S.threshold_boot(q["y"], prob(c, n), TH[n], q["W"]) for n in names]
        V.update({k: np.stack([t[k] for t in th]) for k in th[0]})
        for k, v in V.items():
            mac, nt = S.macro(v)
            for j in range(8):
                b = S.two_level(v[:, :, j] if j < 7 else mac, SW[len(names)]); e, lo, hi = S.summary(b)
                rows.append(dict(cohort=c, model=label, target=(L.SHORT + ["macro"])[j], metric=k, value=e, ci_low=lo, ci_high=hi, targets_averaged=nt if j == 7 else 1, valid_replicates=int(np.isfinite(b[1:]).sum()), records=len(q["y"]), positives=int(q["y"][:, j].sum()) if j < 7 else np.nan))
        for n in names: cal += [dict(cohort=c, model=label, name=n, target=L.SHORT[j], **S.calibration(q["y"][:, j], prob(c, n)[:, j])) for j in range(7)]
    print("metrics", c, f"{time.time()-T0:.0f} s", flush=True)
met = pd.DataFrame(rows); save(met, "metrics_all.csv", "AUROC, AP, AP over prevalence, accuracy, sensitivity, specificity, PPV, NPV, F1 and Brier per cohort, model and target with two-level intervals", 5)
save(pd.DataFrame(cal), "calibration.csv", "Calibration intercept, slope and expected calibration error per run and target", 5); print(met[met.target == "macro"].pivot_table(index=["cohort", "model"], columns="metric", values="value").round(3).to_string())
from sklearn.metrics import roc_curve, precision_recall_curve
curves, counts, rel = [], [], []; grid = np.linspace(0, 1, 101); edges = np.linspace(0, 1, 11)
for c, q in CO.items():
    for (label, names), j in itertools.product(MODELSETS.items(), range(7)):
        y = q["y"][:, j]; tpr, prec, mats = [], [], []; bins = np.full((len(names), 10, 2), np.nan)
        for r, n in enumerate(names):
            p = prob(c, n)[:, j]; a, b, _ = roc_curve(y, p); t = np.interp(grid, a, b); t[0] = 0; tpr.append(t); u, v, _ = precision_recall_curve(y, p); prec.append(np.interp(grid, v[::-1], u[::-1]))
            d = p >= TH[n][j]; mats.append([(d & (y == 1)).sum(), (d & (y == 0)).sum(), (~d & (y == 1)).sum(), (~d & (y == 0)).sum()]); k = np.clip(np.digitize(p, edges[1:-1]), 0, 9)
            for i in range(10):
                if (k == i).sum() >= 10: bins[r, i] = p[k == i].mean(), y[k == i].mean()
        key = dict(cohort=c, model=label, target=L.SHORT[j]); curves += [dict(**key, grid=g, tpr=x, precision=z) for g, x, z in zip(grid, np.mean(tpr, 0), np.mean(prec, 0))]; counts.append(dict(**key, **dict(zip(("tp", "fp", "fn", "tn"), np.mean(mats, 0)))))
        rel += [dict(**key, bin=i, predicted=np.nanmean(bins[:, i, 0]), observed=np.nanmean(bins[:, i, 1]), runs=int(np.isfinite(bins[:, i, 0]).sum())) for i in range(10) if np.isfinite(bins[:, i, 0]).any()]
save(pd.DataFrame(curves), "curves.csv", "Seed-averaged ROC (tpr at false-positive rate = grid) and precision-recall (precision at recall = grid) curves", 5)
save(pd.DataFrame(counts), "confusion_counts.csv", "Confusion counts per target averaged over training seeds", 5); save(pd.DataFrame(rel), "reliability_bins.csv", "Reliability diagram bins averaged over training seeds", 5)
# %%
# Three-state labels and signal-quality strata. All PTB-XL fold 10 records are human-validated (plan, item 19), so there is no separate analysis of them
rows = []; assert meta.validated_by_human.astype(str).eq("True").to_numpy()[ix["ptb10"]].all(); Q = np.load(DATA / "ptb_quality.npz"); bad = Q["any"][ix["ptb10"]].any(1); low = np.load(DATA / "ptb_low_likelihood.npy")[ix["ptb10"]].astype(bool); rep7 = lambda v: np.repeat(v[:, None], 7, 1); MINIMUM = 10      # a target enters a subset analysis only with at least 10 positive records
for c, q in CO.items():
    sets = [("all labels", np.ones_like(q["u"], bool)), ("uncertain labels removed", ~q["u"].astype(bool))]
    if c == "ptb10": sets += [("AVB1 and IVCD statements without full likelihood removed", ~low), ("no signal-quality annotation", rep7(~bad)), ("any signal-quality annotation", rep7(bad))]
    if c == "georgia": sets.append(("exact copies reduced to one record, records without signal removed", rep7(gx["clean_unique"])))
    for title, val in sets:
        npos = [int(q["y"][val[:, j], j].sum()) for j in range(7)]; use = np.array(npos) >= MINIMUM; print(c, title, "positives", npos)
        V = {k: np.where(use, np.stack([S.ap_boot(q["y"], prob(c, n), q["W"], val) for n in names]), np.nan) for k, names in MODELSETS.items()}
        for k, v in V.items():
            for j in range(8):
                e, lo, hi = S.summary(S.two_level(v[:, :, j] if j < 7 else v[:, :, use].mean(2), SW[len(v)])); rows.append(dict(cohort=c, labels=title, model=k, target=(L.SHORT + ["macro"])[j], records=int(val[:, j].sum()) if j < 7 else int(val.any(1).sum()), positives=npos[j] if j < 7 else np.nan, targets_averaged=int(use.sum()) if j == 7 else 1, ap=e, ci_low=lo, ci_high=hi))
        for a, b in PAIRS: rows.append(dict(cohort=c, labels=title, model=f"{a} minus {b}", target="macro", targets_averaged=int(use.sum()), **dict(zip(("ap", "ci_low", "ci_high"), S.summary(S.two_level((V[a] - V[b])[:, :, use].mean(2), SW[10]))))))
lab = pd.DataFrame(rows); save(lab, "label_and_quality_sensitivity.csv", "AP with uncertain labels removed and in signal-quality strata", 6); print(lab[lab.target == "macro"].round(4).to_string(index=False))
# %%
# Separate adaptation analysis (not validation): probabilities and thresholds refitted on an adaptation set and tested on other records
ytr = np.load(DATA / "chapman_y.npy")[np.load(DATA / "chapman_split.npy") == 0]; old = ytr.mean(0); rows = []; maps = []; KEEP = ("target", "n", "n_pos", "sensitivity", "specificity", "ppv", "npv", "f1", "accuracy", "brier")
if FINAL: ga, gt = np.flatnonzero(gx["adaptation"]), np.flatnonzero(~gx["adaptation"]); assert not set(gx["cluster"][ga]) & set(gx["cluster"][gt])
for c in [k for k in CO if k != "chapman"]:
    for label, names in MODELSETS.items():
        for n in names:
            pa, ya = (prob("ptb9", n), ix["y_ptb9"]) if c == "ptb10" else (prob(c, n)[ga], gx["y"][ga]); pt, yt = (prob(c, n), ix["y_ptb10"]) if c == "ptb10" else (prob(c, n)[gt], gx["y"][gt]); t0 = TH[n].astype(np.float64)
            new = np.clip(ya.mean(0), 1e-4, 1 - 1e-4); ab = [S.platt(S.logit(pa[:, j]), ya[:, j].astype(float)) for j in range(7)]; enough = ya.sum(0) >= MINIMUM      # with fewer positives the source threshold stays
            # All maps are increasing, so decisions are taken on the logit of the raw score (no rounding after the map); the mapped probabilities give Brier score and calibration
            lr = np.log(new / (1 - new)) - np.log(old / (1 - old)); za, zt, z0 = S.logit(pa), S.logit(pt), S.logit(t0); t1 = np.where(enough, L.f1_thresholds(ya, pa), t0); shift = S.expit(zt + lr); pl = S.expit(np.array([q[0] for q in ab]) + np.array([q[1] for q in ab]) * zt)
            maps += [dict(cohort=c, model=label, name=n, target=L.SHORT[j], adaptation_records=len(ya), adaptation_positives=int(ya[:, j].sum()), intercept=ab[j][0], slope=ab[j][1], map=ab[j][2], threshold="refitted" if enough[j] else "source", raw_cutoff_source=t0[j], raw_cutoff_target=t1[j], log_odds_shift=lr[j]) for j in range(7)]
            for mode, p, score, t in (("no adaptation", pt, pt, t0), ("raw scores adjusted for prevalence, source thresholds", shift, zt + lr, z0), ("target thresholds only", pt, pt, t1), ("Platt scaling and target thresholds", pl, pt, t1)):
                for j, r in enumerate(E.target_metrics(yt, score, t)):
                    r["brier"] = float(np.mean((p[:, j] - yt[:, j]) ** 2)); cb = S.calibration(yt[:, j], p[:, j]); rows.append(dict(cohort=c, model=label, name=n, adaptation=mode, **{k: r[k] for k in KEEP}, slope=cb["slope"], intercept=cb["intercept"], ece=cb["ece"]))
save(pd.DataFrame(maps), "recalibration_maps.csv", "Fitted recalibration map and threshold status per run and target (adaptation records only)", 7); print(pd.DataFrame(maps).groupby(["cohort", "map", "threshold"]).size())
ad = pd.DataFrame(rows); save(ad, "recalibration_runs.csv", "Adaptation analysis per run and target", 7); cols = [c for c in ad.columns if c not in ("cohort", "model", "name", "adaptation", "target")]
a2 = ad.groupby(["cohort", "model", "adaptation", "target"])[cols].agg(lambda v: v.mean(skipna=False)).reset_index(); save(a2, "recalibration_summary.csv", "Adaptation analysis averaged over training seeds; empty if a value is undefined for any seed", 7)
a3 = a2.drop(columns=["target"]).melt(["cohort", "model", "adaptation"], var_name="metric").groupby(["cohort", "model", "adaptation", "metric"], sort=False).value.agg(macro="mean", targets_averaged="count").reset_index(); save(a3, "recalibration_macro.csv", "Adaptation analysis: mean over the targets defined for every seed, with their number", 7)
print(a3[a3.metric.isin(["sensitivity", "specificity", "ppv", "f1", "brier", "slope", "ece"])].round(3).to_string(index=False))
# %%
# Aggregation weights under corruption; corruption score by target status; gate switched off at inference
rows = []; w1 = CO["chapman"]["W"].numpy()
wmean = S.wmean
for title, f, info in (("submitted", "stress_w.npy", strs), ("realistic", "real_w.npy", reas)):
    W = np.load(PRED / f, mmap_mode="r"); pos = {n: i for i, n in enumerate(info["names"])}; nd = W.shape[2]
    for kind, seeds in (("shared_early", L.SEEDS10), ("shared_late", L.SEEDS5)):
        for arm, (i, c) in itertools.product(L.ARMS, enumerate(info["conditions"])):
            A = np.stack([np.asarray(W[pos[n], i], np.float64) for n in arm_names(kind, arm, seeds)])              # [seed, draw, ecg, field]
            if "_12_" in c: A[..., 2:4] = np.nan      # fall and ratio are not reported for this condition (plan, item 11), also not for the few ECGs in which a flat lead leaves 11 corrupted leads
            V = {k: np.stack([[wmean(A[s, d, :, q], w1) for d in range(nd)] for s in range(len(seeds))]) for q, k in enumerate(E.FIELDS)}; boot = {k: S.two_level(v, SW[len(seeds)], DW[title]) for k, v in V.items()}
            part_ = np.isfinite(A[..., 2]); before, after = [S.two_level(np.stack([[wmean(np.where(part_[s, d], A[s, d, :, q], np.nan), w1) for d in range(nd)] for s in range(len(seeds))]), SW[len(seeds)], DW[title]) for q in (0, 1)]      # ECGs with 1 to 11 corrupted leads: with all 12 the mean weight is fixed at 1/12
            boot["ratio_of_means"] = after / before; boot["typical_ratio"] = np.exp(boot.pop("log_ratio")); row = dict(battery=title, kind=kind, arm=arm, condition=c, mean_ecgs_with_corruption=float(np.isfinite(A[0, :, :, 0]).sum(1).mean()), mean_ecgs_in_ratio_of_means=float(part_.sum(2).mean()), mean_ecgs_in_typical_ratio=float(np.isfinite(A[..., 3]).sum(2).mean()), distinct_ecgs_in_typical_ratio=int(np.isfinite(A[..., 3]).any((0, 1)).sum()))      # typical_ratio: geometric mean over ECGs
            for k, t in boot.items(): row[k], row[k + "_low"], row[k + "_high"] = S.summary(t)
            rows.append(row)
ww = pd.DataFrame(rows); save(ww, "aggregation_weights.csv", "Weight and corruption score of the corrupted leads before and after corruption, share of ECGs in which the weight falls, weight moved between leads", 8); print(ww[ww.kind == "shared_early"].pivot_table(index=["battery", "condition"], columns="arm", values="typical_ratio").round(3).to_string())
rows = []
for (c, q), arm in itertools.product(CO.items(), ("gate", "gate_aux")):
    names = MODELSETS[arm]; cm = np.stack([prob(c, n, "c").mean(1) for n in names]).astype(np.float64); W = q["W"].numpy()
    off = [S.ap_boot(q["y"], prob(c, n, "p_gate_off"), q["W"]) for n in names]
    for j in range(7):
        y = q["y"][:, j] == 1; mean = lambda k: np.stack([wmean(v[k], W[:, k]) for v in cm]); a, b = mean(y), mean(~y); r = dict(cohort=c, arm=arm, target=L.SHORT[j], positives=int(y.sum()))
        r["c_positive"], r["c_positive_low"], r["c_positive_high"] = S.summary(S.two_level(a, SW[10])); r["c_negative"], r["c_negative_low"], r["c_negative_high"] = S.summary(S.two_level(b, SW[10])); r.update(S.contrast(S.two_level(a - b, SW[10])))
        D = np.stack([AP[c, n][:, j] - o[:, j] for n, o in zip(names, off)]); r["ap_gate_on_minus_off"], r["ap_gate_low"], r["ap_gate_high"] = S.summary(S.two_level(D, SW[10])); rows.append(r)
sup = pd.DataFrame(rows); save(sup, "corruption_score_by_target.csv", "Corruption score in clean ECGs with and without each target, and AP change when the gate is switched off", 8); print(sup.round(4).to_string(index=False))
# Clean ECGs: weight of each lead with and without each target (the weights sum to 1 over the 12 leads, so each lead is reported), and how many leads carry the weight
rows = []
for (c, q), arm in itertools.product(CO.items(), L.ARMS):
    ws = [prob(c, n, "w").astype(np.float64) for n in MODELSETS[arm]]; ws = [np.concatenate([w, 1 / (w ** 2).sum(1, keepdims=True)], 1) for w in ws]; W = q["W"].numpy()
    for j in range(7):
        y = q["y"][:, j] == 1; a, b = [np.stack([S.wmean(w[k], W[:, k]) for w in ws]) for k in (y, ~y)]
        for l in range(13):
            r = dict(cohort=c, arm=arm, target=L.SHORT[j], lead=(L.LEADS + ["effective number of leads"])[l], positives=int(y.sum())); r["positive"], r["positive_low"], r["positive_high"] = S.summary(S.two_level(a[:, :, l], SW[10])); r["negative"], r["negative_low"], r["negative_high"] = S.summary(S.two_level(b[:, :, l], SW[10]))
            rows.append({**r, **S.contrast(S.two_level((a - b)[:, :, l], SW[10]))})
lw = pd.DataFrame(rows); save(lw, "clean_weight_by_target.csv", "Aggregation weight of each lead in clean ECGs with and without each target", 8); print(lw[(lw.target == "LQRSV") & (lw.cohort == "chapman")].round(4).to_string(index=False))
# %%
# Real signal quality: corruption score and two simple indices against human labels
# Every AUROC is the mean over single training runs (ten for c, one for an index), with runs and patients or records resampled. Controls are leads of records without any
# annotation, so this measures agreement with the annotations; it does not show that the control leads are good.
rows = []; qp = np.load(PRED / "quality_ptb.npz"); gated = json.loads((PRED / "quality_names.json").read_text()); C, idx = qp["c"], qp["index"]; pid = meta.patient_id.to_numpy(); anyq = Q["any"].any(1); QB = min(500, S.B); WQ = S.weights(pid, 104, QB); S500 = {10: SW[10][:QB + 1], 1: np.ones((QB + 1, 1))}; S1 = {10: SW[10], 1: np.ones((S.B + 1, 1))}
def scores(c, index):
    s = {"c, " + a: c[[i for i, n in enumerate(gated) if f"-{a}-" in n]] for a in ("gate", "gate_aux")}; s["high-frequency residual"] = index[None, :, :, 0]; s["baseline power share"] = index[None, :, :, 1]; return s
def auc_big(y, s, rec): return np.concatenate([S.WeightedAUC(y)(s, WQ[b:b + 25][:, torch.as_tensor(rec)]).numpy() for b in range(0, len(WQ), 25)])   # in blocks, to limit memory
def quality_row(per, sw, **k): return dict(**k, **dict(zip(("auroc", "ci_low", "ci_high"), S.summary(S.two_level(per, sw[len(per)])))), auroc_min_run=per[:, 0].min(), auroc_max_run=per[:, 0].max())
read_all = (Q["parsed"] == Q["any"]).all(1)                                                                    # records whose annotations were all read completely
for k, kind in enumerate(["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]):
    lead = Q["lead"][:, k]; rec, ld = np.nonzero(lead | ~anyq[:, None]); y = lead[rec, ld]
    within = read_all & lead.any(1) & (~Q["lead"].any(1)).any(1); wr = np.flatnonzero(within); pl, nl = lead[wr], ~Q["lead"].any(1)[wr]      # same record: named leads against leads with no annotation of any kind
    for name, s in scores(C, idx).items():
        rows.append(quality_row(np.stack([auc_big(y, t[rec, ld], rec) for t in s]), S500, data="PTB-XL", label=kind, level="lead, against records without annotation", score=name, positives=int(y.sum()), negatives=int((~y).sum())))
        one = np.stack([(((t[wr][:, :, None] > t[wr][:, None, :]) + 0.5 * (t[wr][:, :, None] == t[wr][:, None, :])) * (pl[:, :, None] & nl[:, None, :])).sum((1, 2)) / (pl.sum(1) * nl.sum(1)) for t in s]); rows.append(quality_row(np.stack([wmean(o, WQ.numpy()[:, wr]) for o in one]), S500, data="PTB-XL", label=kind, level="lead, within the same record", score=name, positives=int(pl.sum()), negatives=int(nl.sum())))
    print("quality", kind, f"{time.time()-T0:.0f} s", flush=True)
q2 = np.load(PRED / "quality_2011.npz"); y = q2["unacceptable"]; W = S.weights(np.arange(len(y)), 105)
for (name, s), (agg, f) in itertools.product(scores(q2["c"], q2["index"]).items(), (("mean", np.mean), ("max", np.max))):
    rows.append(quality_row(np.stack([S.WeightedAUC(y)(f(t, 1), W).numpy() for t in s]), S1, data="Challenge 2011 set A", label="unacceptable", level=f"record, {agg} over leads", score=name, positives=int(y.sum()), negatives=int((~y).sum())))
qq = pd.DataFrame(rows); save(qq, "signal_quality_auroc.csv", "Agreement of the corruption score and two simple indices with human signal-quality labels", 9); print(qq.round(3).to_string(index=False))
# %%
# Explanations: deletion advantage of the top-ranked lead over the exact mean of the 12 single-lead deletions. The ten training seeds are averaged within each ECG-target
# pair first; records (Chapman) or patients (PTB-XL) are then resampled. "all" is the mean over ECG-target pairs.
rows = []; names = [r["name"] for r in L.run_list() if r["block"] == "T1"]; REFERENCE = "largest single-lead effect (upper reference, chosen per replacement)"
for c, grp in (("chapman", ix["chapman"]), ("ptb10", ix["patient_ptb10"])):
    x = np.load(PRED / f"xai_{c}.npz"); SC, DR, e, j = x["scores"], x["drops"].astype(np.float64), x["ecg"], x["target"]; W = S.weights(grp[e], 106).numpy()
    for arm, (r, rep) in itertools.product(L.ARMS, enumerate(("zero", "donor lead", "real noise added"))):
        i = [k for k, n in enumerate(names) if f"-{arm}-" in n]; d = DR[i, r]; exact = d.mean(2)
        for m, meth in enumerate(E.METHODS + [REFERENCE]):
            adv = ((d.max(2) if meth == REFERENCE else E.top_lead_drop(d, SC[i, m])) - exact).mean(0)
            for t in range(-1, 7):
                u = np.ones(len(e), bool) if t < 0 else j == t; v, lo, hi = S.summary(wmean(adv[u], W[:, u]))
                rows.append(dict(cohort=c, arm=arm, method=meth, replacement=rep, target="all" if t < 0 else L.SHORT[t], pairs=int(u.sum()), advantage=v, ci_low=lo, ci_high=hi))
xx = pd.DataFrame(rows); save(xx, "explanation_deletion.csv", "Deletion advantage of the top-ranked lead per method, replacement, arm and target", 10)
print(xx[xx.target == "all"].pivot_table(index=["cohort", "arm", "method"], columns="replacement", values="advantage").round(4).to_string())
# %%
# Model-randomisation check. Rule of the plan: a method is unsupported unless its agreement with random models is clearly below its agreement between trained seeds,
# read as: the 95% interval of (trained vs trained) minus (trained vs random) lies above zero. Trained seeds, random models and records or patients are resampled together.
rows = []; SR = S.seed_weights(20, 31)
def pairs(R, w):      # record-weighted mean correlation for every model pair: [a, b, 1+B]; undefined if no defined ECG-target pair has weight
    ok = np.isfinite(R); d = ok.astype(float) @ w.T; return np.where(d > 0, (np.where(ok, R, 0) @ w.T) / np.where(d > 0, d, 1), np.nan)
for c, grp in (("chapman", ix["chapman"]), ("ptb10", ix["patient_ptb10"])):
    x = np.load(PRED / f"xai_rank_{c}.npz"); e = np.load(PRED / f"xai_{c}.npz")["ecg"]; w = S.weights(grp[e], 107).numpy(); s = SW[10]
    for arm, (m, meth) in itertools.product(L.ARMS, enumerate(E.METHODS)):
        tr_, rn = x[f"{arm}|trained"][m].astype(np.float64), x[f"{arm}|random"][m].astype(np.float64); tt = S.seed_pairs(pairs(tr_, w), s); rr = S.two_level(pairs(rn, w), s, SR)
        one_ = lambda k, u: S.two_level(pairs(x[f"{arm}|{k}"][m][None].astype(np.float64), w)[0], u); amp, ramp = one_("amplitude", s), one_("random_amplitude", SR); parts = {"trained vs trained": tt, "trained vs random": rr, "trained vs trained minus trained vs random": tt - rr, "trained vs amplitude": amp, "random vs amplitude": ramp}
        for st in ("classifier", "heads", "all"): parts[f"trained vs reinitialised ({st})"] = one_(f"cascade_{st}", s)
        cover = dict(defined_share_trained=float(np.isfinite(tr_).mean()), defined_share_random=float(np.isfinite(rn).mean()))
        for k, v in parts.items(): a, lo, hi = S.summary(v); rows.append(dict(cohort=c, arm=arm, method=meth, comparison=k, rho=a, ci_low=lo, ci_high=hi, pairs=len(e), **cover, valid_replicates=int(np.isfinite(v[1:]).sum()), supported=bool(np.isfinite(lo) and lo > 0) if "minus" in k else np.nan))
    print("randomisation", c, f"{time.time()-T0:.0f} s", flush=True)
rd = pd.DataFrame(rows); save(rd, "explanation_randomisation.csv", "Mean rank correlation of the 12 lead scores between models, with paired intervals and the decision of the plan", 11); print(rd.pivot_table(index=["cohort", "arm", "method"], columns="comparison", values="rho").round(3).to_string()); print(rd[rd.supported.notna()][["cohort", "arm", "method", "rho", "ci_low", "ci_high", "supported"]].round(3).to_string(index=False))
# %%
# Freeze (internal run only): after this file exists, Georgia may be opened
if not FINAL:
    json.dump(dict(written_unix=int(time.time()), checkpoints=dict(zip(runs.name, runs.checkpoint_sha256)), run_list=L.run_list(), files=E.freeze(ROOT, FROZEN)), open(OUT / "freeze.json", "w"), indent=1)
    man.append(f"| {NAME}/freeze.json | {BOOK} | 12 | Hashes of checkpoints, sources, plan, thresholds and inputs, fixed before the Georgia evaluation |"); (ROOT / "outputs/MANIFEST.md").write_text("\n".join(["| file | notebook | cell | description |", "|---|---|---|---|"] + man) + "\n")
print("finished", NAME, f"{time.time()-T0:.0f} s")
