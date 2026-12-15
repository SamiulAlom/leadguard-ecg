# %% [markdown]
# RUNTIME: CPU (standard)
#
# Code test of notebooks 04, 05 and 06 with made-up random arrays and untrained models. It checks that the code runs from end to end, that files fit together and that
# the statistics agree with reference implementations. Nothing here is a result: only the pass/fail log leaves this notebook.
# %%
import os, sys, json, re, time, shutil, subprocess, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch, scipy.io
ROOT = Path(os.environ["PAPER_ROOT"]).resolve(); FX = Path("/kaggle/working/fixture"); shutil.rmtree(FX, ignore_errors=True); JOB = FX / "job"; IN = FX / "input"; JOB.mkdir(parents=True); OUT = ROOT / "outputs/r00"; OUT.mkdir(parents=True, exist_ok=True); T0 = time.time(); LOG = []
def ok(name, cond=True): assert cond, name; LOG.append(f"PASS {name}"); print(LOG[-1], f"{time.time()-T0:.0f} s", flush=True)
def patch(name, pairs):
    s = (ROOT / name).read_text(encoding="utf8").replace("/kaggle/input", str(IN))
    for a, b in pairs: assert s.count(a) == 1, (name, a, s.count(a)); s = s.replace(a, b)
    (JOB / name).write_text(s, encoding="utf8")
patch("lglib.py", []); patch("lgtrain.py", []); patch("lgeval.py", []); patch("lgstats.py", [("\nB = 2000\n", "\nB = 60\n")]); patch("build_nb.py", [])
patch("src_04_evaluation.py", [('assert SMOKE_TEST or dev.type == "cuda"', "pass")]); patch("src_06_statistics.py", [])
patch("src_05_georgia.py", [('BASE = "https://physionet.org/files/challenge-2021/1.0.3/"', f'BASE = "file://{FX}/web/"'), ("len(stems) > 10000", "len(stems) > 10")])
sys.path.insert(0, str(JOB)); import lglib as L, lgeval as E, lgstats as S; assert Path(L.__file__).parent == JOB
# %%
# Statistics against reference implementations
from sklearn.metrics import average_precision_score, roc_auc_score; from sklearn.linear_model import LogisticRegression; from scipy.stats import spearmanr
rng = np.random.default_rng(0); n = 150; y = (rng.random((n, 7)) < .25).astype(int); p = np.round(rng.random((n, 7)) * .7 + y * .2, 2).astype(np.float32); g = np.repeat(np.arange(75), 2); W = S.weights(g, 1); w = W.numpy().astype(int); ok("grouped weights are equal within a group", (w[:, ::2] == w[:, 1::2]).all() and (w[0] == 1).all())
A, U = S.ap_boot(y, p, W), S.auc_boot(y, p, W); rep = [np.repeat(np.arange(n), k) for k in w]
ok("weighted AP equals scikit-learn on repeated records", np.allclose(A, [[average_precision_score(y[r, j], p[r, j]) for j in range(7)] for r in rep]))
ok("weighted AUROC equals scikit-learn on repeated records", np.allclose(U, [[roc_auc_score(y[r, j], p[r, j]) for j in range(7)] for r in rep]))
z0 = np.zeros((n, 7), int); ok("AP and AUROC without positives are undefined", np.isnan(S.ap_boot(z0, p, W)).all() and np.isnan(S.auc_boot(z0, p, W)).all())
t = S.threshold_boot(y, p, np.full(7, .5, np.float32), W); r = rep[5]; d = p[r, 2] >= np.float32(.5); yy = y[r, 2] == 1; ok("threshold metrics", np.allclose([t["sensitivity"][5, 2], t["ppv"][5, 2], t["accuracy"][5, 2]], [d[yy].mean(), yy[d].mean(), (d == yy).mean()]))
V = rng.normal(size=(5, 4, 61)); a, b = S.seed_weights(5, 2), S.seed_weights(4, 3); ok("two-level bootstrap", np.allclose(S.two_level(V, a, b), [sum(a[k, i] * b[k, j] * V[i, j, k] for i in range(5) for j in range(4)) for k in range(61)]))
V2 = rng.normal(size=(5, 61)); V2[3] = np.nan; q = S.two_level(V2, a); ok("undefined seed matters only where it is drawn", (np.isnan(q) == (a[:, 3] > 0)).all()); ok("undefined contrast has no p value", np.isnan(S.contrast(np.full(61, np.nan), .02)["p"]) and not S.contrast(np.full(61, np.nan), .02)["equivalent"])
R0 = np.full((10, 10, 40), 1.0); wb = np.ones((61, 40)); nanpair = np.where(np.ones((10, 20, 61)) > 0, np.nan, 0); ok("no defined random comparison gives no support", np.isnan(S.two_level(nanpair, S.seed_weights(10, 1), S.seed_weights(20, 2))).all() and np.isnan(S.wmean(np.full(40, np.nan), wb)).all())
P0 = rng.normal(size=(10, 10, 61)); s0 = S.seed_weights(10, 4); ref = [sum(s0[k, i] * s0[k, j] * P0[i, j, k] for i in range(10) for j in range(10) if i != j) / sum(s0[k, i] * s0[k, j] for i in range(10) for j in range(10) if i != j) for k in range(61)]; ok("pairs of trained seeds", np.allclose(S.seed_pairs(P0, s0), ref))
D0 = np.repeat(rng.normal(size=10)[:, None], 61, 1); vs = S.variance_split(D0, s0); ok("variance split of a seed-only difference has no remainder", abs(vs["variance_remainder"]) < 1e-12 and vs["sd_seeds_only"] > 0)
ok("Holm", np.allclose(S.holm([.01, .04, .03]), [.03, .06, .06]) and np.allclose(S.holm([.01, np.nan, .03]), [.03, np.nan, .06], equal_nan=True))
x1 = rng.normal(size=400); y1 = (rng.random(400) < S.expit(.7 * x1 - 1)).astype(float); f = LogisticRegression(penalty=None, tol=1e-10, max_iter=5000).fit(x1[:, None], y1); m = S.platt(x1, y1); ok("logistic recalibration equals scikit-learn", np.allclose([m[0], m[1]], [f.intercept_[0], f.coef_[0, 0]], atol=1e-4) and m[2] == "fitted")
ok("recalibration fallbacks", S.platt(x1, np.zeros(400))[2].startswith("unchanged") and S.platt(-x1, y1)[1:] == (1.0, "intercept only") and S.platt(x1, (x1 > 0).astype(float))[2] == "intercept only" and np.isnan(S.calibration(np.zeros(400), p[:1].repeat(400)[:400])["slope"]))
v = np.float32([1e-30, 1e-9, .2, .20000002, .9999999, 1]); ok("no new ties in the logit", len(np.unique(S.logit(v))) == len(np.unique(v)))
a1, b1 = rng.normal(size=(9, 12)).round(1), rng.normal(size=(9, 12)).round(1); ok("rank correlation", np.allclose((E.unit_ranks(a1) * E.unit_ranks(b1)).sum(1), [spearmanr(i, j)[0] for i, j in zip(a1, b1)])); y_ = np.zeros((6, 7), int); q_ = np.full((6, 7), .1); t_ = np.full(7, .5); ok("F1 is undefined without positives and positive predictions, zero when positives are missed", all(np.isnan(r["f1"]) for r in E.target_metrics(y_, q_, t_)) and all(r["f1"] == 0 for r in E.target_metrics(1 - y_, q_, t_)) and np.isnan(S.threshold_boot(y_, q_, t_, torch.ones(1, 6).double())["f1"]).all() and (S.threshold_boot(1 - y_, q_, t_, torch.ones(1, 6).double())["f1"] == 0).all()); ok("tied top leads share the effect", E.top_lead_drop(np.arange(12.)[None], np.r_[1, 1, np.zeros(10)][None])[0] == .5)
# %%
# Made-up arrays with the shapes and file names of notebook 01, and untrained models with the files of notebook 03
def save_json(o, f): f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(o))
D = IN / "k1/lgdata"; D.mkdir(parents=True); PRI = JOB / "prior_outputs"; (JOB / "analysis_plan.md").write_text("plan of the code test")
def ecg(n): t = np.arange(5000) / 500; f = rng.uniform(.8, 2, (n, 1, 1)); return (np.sin(2 * np.pi * f * t + rng.uniform(0, 6, (n, 12, 1))) * rng.uniform(.1, 1, (n, 12, 1)) + rng.normal(0, .05, (n, 12, 5000))).astype(np.float32)
def lab(n): y = (rng.random((n, 7)) < .3).astype(np.int8); return y
nc, npt = 400, 320; xc, xp = ecg(nc), ecg(npt); part = np.r_[np.zeros(200), np.ones(80), np.full(100, 2), np.full(20, -1)].astype(int); yc, yp = lab(nc), lab(npt); fold = np.r_[np.repeat(np.arange(1, 9), 20), np.full(80, 9), np.full(80, 10)]
xc[285:289, 2] = 0      # test records with one flat lead
np.save(D / "chapman_100.npy", xc[:, :, ::5]); np.save(D / "chapman_500.npy", (xc * 1000).round().astype(np.int16)); np.save(D / "chapman_y.npy", yc); np.save(D / "chapman_split.npy", part); np.save(D / "chapman_uncertain.npy", (yc == 0) & (rng.random(yc.shape) < .05))
pd.DataFrame(dict(strat_fold=fold, patient_id=1000 + np.arange(npt) // 2, validated_by_human=(fold == 10) | (rng.random(npt) < .8))).to_csv(D / "ptb_meta.csv", index=False); sel = np.flatnonzero(fold >= 9)
np.save(D / "ptb_500_rows.npy", sel); np.save(D / "ptb_100.npy", (xp[:, :, ::5] * 1000).round().astype(np.int16)); np.save(D / "ptb_500.npy", (xp[sel] * 1000).round().astype(np.int16)); np.save(D / "ptb_y.npy", yp); np.save(D / "ptb_uncertain.npy", (yp == 0) & (rng.random(yp.shape) < .05)); np.save(D / "ptb_low_likelihood.npy", (yp == 1) & (rng.random(yp.shape) < .1))
ld = (rng.random((npt, 4, 12)) < .3) & (rng.random((npt, 4, 1)) < .25); an = ld.any(2) | (rng.random((npt, 4)) < .03); np.savez_compressed(D / "ptb_quality.npz", lead=ld, any=an, parsed=ld.any(2), partial=an & ~ld.any(2))
np.savez(D / "nstdb.npz", **{f"{k}_{fs}": rng.normal(size=(2, 30 * fs)).astype(np.float32) for k in ("bw", "em", "ma") for fs in (100, 500)}); np.savez_compressed(D / "challenge2011.npz", x=ecg(60)[:, :, ::5], unacceptable=rng.random(60) < .3, record=np.arange(60).astype(str))
save_json({f.name: dict(bytes=f.stat().st_size, sha256=L.sha256(f)) for f in sorted(D.iterdir())}, PRI / "r01/data_files.json")
C = IN / "k3/lgckpt"; rows = []; th = []; va = np.flatnonzero(part == 1)
for r in L.run_list():
    o = C / r["name"]; o.mkdir(parents=True); torch.save(dict(state=L.initial_state(r), run=r), o / "best.pt"); pv = L.predict(L.load_run(C, r["name"], torch.device("cpu")), xc[va][:, :, :: (5 if r["fs"] == 100 else 1)]); t = L.f1_thresholds(yc[va], pv); np.savez_compressed(o / "val.npz", p=pv, thresholds=t); (o / "history.csv").write_text("epoch\n1\n")
    res = {**r, "best_epoch": 1, "best_validation_ap": .5, "epochs_run": 2, "hit_cap": False, "parameters": 1, "checkpoint_sha256": L.sha256(o / "best.pt"), "validation_sha256": L.sha256(o / "val.npz")}; save_json(res, o / "complete.json"); rows.append(res); th.append({"name": r["name"], **dict(zip(L.SHORT, t))})
(PRI / "r03").mkdir(); pd.DataFrame(rows).to_csv(PRI / "r03/training_runs.csv", index=False); pd.DataFrame(th).to_csv(PRI / "r03/validation_thresholds.csv", index=False); save_json(dict(complete=True), PRI / "r03/training_status.json"); ok(f"fixture with {len(rows)} untrained models")
# %%
import nbformat; from nbclient import NotebookClient; from nbclient.exceptions import CellExecutionError
def run(src, nb, *mode):
    t = time.time(); subprocess.run([sys.executable, "build_nb.py", src, nb, "--launch", *[f"--mode={q}" for q in mode]], cwd=JOB, check=True); book = nbformat.read(JOB / nb, 4); env = {**os.environ, "PAPER_ROOT": str(JOB)}; shutil.rmtree(JOB / "outputs", ignore_errors=True)
    try: NotebookClient(book, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(JOB)}}).execute(env=env)
    except CellExecutionError as e: print(str(e)[-6000:]); raise SystemExit(f"{nb} failed")
    finally: print("\n".join(str(o.get("text", ""))[-1500:] for c in book.cells for o in c.get("outputs", []) if o.get("output_type") == "stream")[-9000:])
    made = {f.relative_to(JOB / "outputs").as_posix() for f in (JOB / "outputs").rglob("*") if f.is_file()} - {"MANIFEST.md"}; listed = {l.split("|")[1].strip() for l in (JOB / "outputs/MANIFEST.md").read_text().splitlines()[2:]}; assert made == listed, made ^ listed; ok(f"{nb} ran, {len(made)} files, all listed, {time.time()-t:.0f} s")
def hand_over(name, kept=None, box=None):
    shutil.copytree(JOB / "outputs" / name, PRI / name, dirs_exist_ok=True)
    if kept: (IN / box).mkdir(parents=True, exist_ok=True); shutil.move(JOB / kept, IN / box / kept)
run("src_04_evaluation.py", "04.ipynb"); hand_over("r04", "lgpred", "k4")
def refused(mode, message):      # the first cell must stop with this message and leave no folder behind
    shutil.rmtree(JOB / "outputs", ignore_errors=True); shutil.rmtree(JOB / "lgboot", ignore_errors=True); os.environ["PAPER_ROOT"] = str(JOB)
    try: exec(head_, {"SOURCE_SHA256": L.sha256(JOB / "src_06_statistics.py"), "RUN_MODE": mode}); raise SystemExit(f"accepted although: {message}")
    except AssertionError as e: assert message in str(e), str(e)[:300]
    finally: os.environ["PAPER_ROOT"] = str(ROOT)
    assert not (JOB / "outputs").exists() and not (JOB / "lgboot").exists(); ok(f"{mode} run refused, nothing written: {message}")
tb = PRI / "r03/training_runs.csv"; keep_ = tb.read_bytes(); tb.write_bytes(keep_ + b"\n"); head_ = (JOB / "src_06_statistics.py").read_text(encoding="utf8").split("# %%\n")[1]
refused("internal", "notebook 04 used other input tables"); tb.write_bytes(keep_); refused("final", "the inputs do not belong to this run mode")
run("src_06_statistics.py", "06a.ipynb", "internal"); hand_over("r06_internal", "lgboot", "k6"); fz = json.loads((PRI / "r06_internal/freeze.json").read_text()); ok("freeze covers plan, sources and inputs", {"analysis_plan.md", "src_05_georgia.py", "src_06_statistics.py", "lgstats.py", "prior_outputs/r04/prediction_files.json"} <= set(fz["files"]))
refused("final", "the inputs do not belong to this run mode"); refused("internal", "the inputs do not belong to this run mode")      # freeze present, Georgia absent
# %%
# Made-up Georgia files in the published format: plain records and one of every special case
G = FX / "web/training/georgia/g1"; G.mkdir(parents=True); truth = {}; base = ecg(60); special = {50: "short", 51: "copy", 52: "flat", 53: "order", 54: "baseline", 55: "no label", 56: "missing sample", 57: "microvolt", 58: "mixed units", 59: "flat", 49: "constant"}; sums = []
for i in range(60):
    k = special.get(i); s = f"E{i + 1:05d}"; x = base[i].copy(); names = list(L.LEADS); b = 0; unit = "mV"; gain = 1000
    if k == "copy": x = base[0].copy()
    if k == "flat": x[:] = 0
    if k == "constant": x[:] = np.arange(1, 13)[:, None] / 100
    v = (x * 1000).round().astype(np.int16); keep = v / 1000
    if k == "short": v = v[:, :4000]
    if k == "order": o = rng.permutation(12); v = v[o]; names = [names[q] for q in o]
    if k == "baseline": b = 100; v = v + np.int16(100)
    if k == "missing sample": v[3, 10] = -32768
    if k == "microvolt": unit, gain = "uV", 1
    scipy.io.savemat(G / f"{s}.mat", {"val": v}, format="4"); cs = [int(np.int64(((int(r.sum(dtype=np.int64)) + 32768) % 65536) - 32768)) for r in v]; lb = [c for c, u in zip(L.SNOMED, rng.random(7)) if u < .35] or ["426783006"]
    if k == "copy": lb = first
    if i == 0: cs[2] = (cs[2] + 5 + 32768) % 65536 - 32768      # wrong checksum in the first of two copies
    if i == 0: first = lb
    sp = f"{gain}({b})/{unit}" if k == "baseline" else f"{gain}/{unit}"; sp = [("1/uV" if q % 2 else "1000/mV") if k == "mixed units" else sp for q in range(12)]; h = [f"{s} 12 500 {v.shape[1]}"] + [f"{s}.mat 16+24 {u_} 16 0 {int(r[0])} {c} 0 {n_}" for u_, r, c, n_ in zip(sp, v, cs, names)] + ["# Age: 60", "# Sex: Female"] + ([] if k == "no label" else ["# Dx: " + ",".join(lb)]); (G / f"{s}.hea").write_text("\n".join(h) + "\n"); truth[s] = (keep.astype(np.float32), lb)
for f in sorted(G.iterdir()): sums.append(f"{hashlib.sha256(f.read_bytes()).hexdigest()} training/georgia/g1/{f.name}")
(FX / "web/SHA256SUMS.txt").write_text("\n".join(sums) + "\n")
run("src_05_georgia.py", "05.ipynb"); dc = pd.read_csv(JOB / "outputs/r05/georgia_decoder_check.csv"); ok("WFDB comparison covers mixed units", "E00059" in set(dc.record) and (dc.largest_difference < 1e-3).all()); fl = pd.read_csv(JOB / "outputs/r05/georgia_flow.csv").set_index("step").records; print(fl); rec = pd.read_csv(JOB / "outputs/r05/georgia_records.csv").set_index("record")
ok("Georgia selection and flags", list(fl)[:4] == [60, 58, 58, 57] and fl["of these: lead order changed to I ... V6"] == 1 and fl["of these: header checksum differs"] == 1 and fl["of these: no signal in any lead"] == 3 and fl["of these: in a group of exact copies"] == 4 and rec.cluster["E00053"] == rec.cluster["E00060"] and not rec.clean_unique["E00001"] and rec.clean_unique["E00052"] and not {"E00051", "E00056", "E00057"} & set(rec.index) and rec.clean_unique.sum() == 53)
ns = dict(re=re, io=__import__("io"), scipy=scipy, np=np, Path=Path, L=L); src = (JOB / "src_05_georgia.py").read_text(); exec(src[src.index("def decode("):src.index("def one(")], ns)
for s in ("E00001", "E00054", "E00055", "E00058", "E00059"): r, x = ns["decode"](s, (G / f"{s}.hea").read_bytes(), (G / f"{s}.mat").read_bytes()); assert np.allclose(x, truth[s][0], atol=1e-6) and set(truth[s][1]) == set(r["dx"].split(";")), s
h0 = (G / "E00001.hea").read_bytes(); m0 = (G / "E00001.mat").read_bytes(); line = h0.decode().splitlines()[1].split(); wrong = line.copy(); wrong[5] = str(int(line[5]) + 1); ok("a record whose first sample disagrees is not used", not ns["decode"]("E00001", h0.replace(" ".join(line).encode(), " ".join(wrong).encode()), m0)[0]["usable"])
for bad in (h0.replace(b"16+24", b"160"), h0.replace(b"E00001.mat", b"E00002.mat")):
    try: ns["decode"]("E00001", bad, m0); raise SystemExit("a wrong header was accepted")
    except AssertionError: pass
ok("Georgia signals, lead order, baseline, units, labels and header checks"); hand_over("r05", "lggeorgia", "k5")
gl = PRI / "r05/georgia_files.json"; g0 = gl.read_text(); g1 = json.loads(g0); save_json({**g1, "freeze_sha256": "0" * 64}, gl); refused("final", "the Georgia predictions belong to another freeze"); save_json({**g1, "files": {}}, gl); refused("final", "Georgia files are missing from the list"); gl.write_text(g0)
gl.rename(gl.with_suffix(".off")); refused("final", "the inputs do not belong to this run mode"); refused("internal", "the inputs do not belong to this run mode"); gl.with_suffix(".off").rename(gl)
k5, fzf, away = IN / "k5", PRI / "r06_internal/freeze.json", JOB / "away"; mode_ = "the inputs do not belong to this run mode"; away.mkdir()
k5.rename(away / "k5"); refused("final", mode_); (away / "k5").rename(k5)      # both lists present, Georgia arrays not attached
gl.rename(away / "g"); fzf.rename(away / "f"); refused("internal", mode_); gi = k5 / "lggeorgia/index.npz"; gi.rename(away / "i"); refused("internal", mode_); (away / "i").rename(gi); (away / "g").rename(gl); (away / "f").rename(fzf); away.rmdir()      # Georgia arrays attached to an internal run, with and without their index
pl = PRI / "r04/prediction_files.json"; p0 = pl.read_text(); p1 = json.loads(p0); p1.pop("clean_ptb10_100.npz"); save_json(p1, pl); refused("final", "files and list differ"); pl.write_text(p0)
cf_ = IN / "k4/lgpred/clean_ptb10_100.npz"; c0 = cf_.read_bytes(); z0 = dict(np.load(cf_)); k0 = next(k for k in z0 if k.endswith("|p_gate_off")); z0[k0] = np.concatenate([z0[k0][:1], z0[k0]]); np.savez(cf_, **z0); p1 = json.loads(p0); p1[cf_.name] = dict(bytes=cf_.stat().st_size, sha256=L.sha256(cf_))
save_json(p1, pl); fzt = fzf.read_text(); f1_ = json.loads(fzt); f1_["files"]["prior_outputs/r04/prediction_files.json"] = L.sha256(pl); save_json(f1_, fzf); g2 = json.loads(g0); g2["freeze_sha256"] = L.sha256(fzf); save_json(g2, gl); refused("final", "scores and records do not match"); cf_.write_bytes(c0); pl.write_text(p0); fzf.write_text(fzt); gl.write_text(g0)      # one score row too many, all lists consistent
# %%
run("src_06_statistics.py", "06b.ipynb", "final"); R6 = JOB / "outputs/r06"; c = pd.read_csv(R6 / "contrasts_clean.csv"); ok("one primary contrast with a decision", (c.role == "primary").sum() == 1 and c.equivalent.notna().sum() == 1); ok("Georgia in the final tables", {"chapman", "ptb10", "georgia"} == set(pd.read_csv(R6 / "metrics_all.csv").cohort)); f = pd.read_csv(R6 / "planned_secondary_tests.csv").groupby("family").size().to_dict(); ok(f"planned families {f}", f == dict(F1=1, F2=6, F3=39, F4=1, F5=1))
i0 = pd.read_csv(PRI / "r06_internal/contrasts_corruption.csv"); ok("internal and final runs give identical corruption results", i0.equals(pd.read_csv(R6 / "contrasts_corruption.csv")))
w = pd.read_csv(R6 / "aggregation_weights.csv"); em1 = w[w.condition == "em_1_0"].mean_ecgs_with_corruption; ok("a flat lead is not counted as corrupted", np.allclose(em1, 99.6)); ok("all-lead corruption keeps the mean weight near 1/12", np.allclose(w[w.condition.str.contains("_12_")].weight_after, 1 / 12, atol=1e-3) and w[w.condition.str.contains("_12_")].weight_falls.isna().all())
(JOB / "lgstats.py").write_text((JOB / "lgstats.py").read_text() + "\n# changed\n")
try: E.verify_freeze(JOB, PRI / "r06_internal/freeze.json"); raise SystemExit("a changed file was accepted")
except AssertionError: ok("a file changed after the freeze is refused")
(OUT / "code_test_log.txt").write_text("Code test with made-up arrays and untrained models; no value in it is a result.\n" + "\n".join(LOG) + "\n"); (ROOT / "outputs/MANIFEST.md").write_text("| file | notebook | cell | description |\n|---|---|---|---|\n| r00/code_test_log.txt | 00_code_test_CPU.ipynb | 7 | Pass/fail log of the code test |\n"); shutil.rmtree(FX); print("CODE TEST PASSED", len(LOG))
