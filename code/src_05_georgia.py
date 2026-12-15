# %% [markdown]
# RUNTIME: GPU T4 - do NOT pick High-RAM
#
# Notebook 05: external validation on the Georgia 12-lead cohort (Challenge 2021, 1.0.3), analysis_plan.md section 6, X1.
# The cohort is downloaded here for the first time, after the freeze file written by the internal run of notebook 06. Nothing is fitted or chosen on it.
# %%
import os, sys, io, re, subprocess, tempfile, json, time, glob, hashlib, urllib.request, concurrent.futures as cf
from pathlib import Path
import numpy as np, pandas as pd, torch, scipy.io
from scipy.signal import resample_poly
ROOT = Path(os.environ.get("PAPER_ROOT", ".")).resolve(); sys.path.insert(0, str(ROOT)); import lglib as L, lgeval as E
OUT = ROOT / "outputs/r05"; OUT.mkdir(parents=True, exist_ok=True); GA = ROOT / "lggeorgia"; GA.mkdir(exist_ok=True); T0 = time.time()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FZ = ROOT / "prior_outputs/r06_internal/freeze.json"; FZ_SHA = L.sha256(FZ); fz, _ = E.verify_freeze(ROOT, FZ); CK = {Path(p).parent.name: Path(p).parent.parent for p in glob.glob("/kaggle/input/**/lgckpt/*/complete.json", recursive=True)}
assert set(fz["checkpoints"]) == {r["name"] for r in L.run_list()}
for n, h in fz["checkpoints"].items(): assert L.sha256(CK[n] / n / "best.pt") == h, n
TF = L.find_kept("lgpred", "thresholds.npz") / "thresholds.npz"; assert L.sha256(TF) == json.loads((ROOT / "prior_outputs/r04/prediction_files.json").read_text())["thresholds.npz"]["sha256"]; TH = np.load(TF)
print("freeze verified:", len(fz["checkpoints"]), "checkpoints, thresholds and", len(fz["files"]), "files")
assert SOURCE_SHA256 == fz["files"]["src_05_georgia.py"]
man = []
def save(name, desc, cell):
    man.append(f"| r05/{name} | 05_georgia_T4.ipynb | {cell} | {desc} |"); (ROOT / "outputs/MANIFEST.md").write_text("\n".join(["| file | notebook | cell | description |", "|---|---|---|---|"] + man) + "\n")
# %%
BASE = "https://physionet.org/files/challenge-2021/1.0.3/"
def get(url, tries=8):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r: return r.read()
        except Exception as e: err = e; time.sleep(2 * (k + 1))
    raise RuntimeError(f"{url}: {err}")
sums = {}
for l in get(BASE + "SHA256SUMS.txt").decode().splitlines():
    h, _, p = l.strip().partition(" "); p = p.strip()
    if p.startswith("training/georgia/") and p.endswith((".mat", ".hea")): sums[p] = h
stems = sorted({p[:-4] for p in sums}); assert len(sums) == 2 * len(stems) and len(stems) > 10000; print("Georgia records listed:", len(stems))
def decode(s, h, m):
    """One record: header fields and signal in mV, leads in the order I ... V6. `eligible`: 12 leads, 500 Hz, 5,000 samples, all finite (the registered rule);
    `usable`: also the first sample of every lead agrees with the header (otherwise signal and header do not belong together)."""
    t = h.decode().splitlines(); top = t[0].split(); ns = int(top[1]); sig = [q.split() for q in t[1:1 + ns]]; info = {g[1]: g[2].strip() for q in t[1 + ns:] if (g := re.match(r"#\s*(\w+):\s*(.*)", q))}
    v = scipy.io.loadmat(io.BytesIO(m))["val"]; assert top[0] == Path(s).name and v.shape == (ns, int(top[3])) and all(re.fullmatch(r"16(x1)?(\+\d+)?", q[1]) and q[0] == Path(s).name + ".mat" for q in sig), (s, top, v.shape)
    spec = [re.fullmatch(r"([0-9.eE+]+)(?:\((-?\d+)\))?(?:/(\S+))?", q[2]) for q in sig]; assert all(spec), (s, sig[0]); gain = np.array([float(g[1]) or 200.0 for g in spec]); base = np.array([float(g[2] if g[2] is not None else q[4]) for g, q in zip(spec, sig)])
    unit = [(g[3] or "mV").lower() for g in spec]; assert set(unit) <= {"mv", "uv"}, (s, unit); scale = np.array([1.0 if u == "mv" else 1e-3 for u in unit]); names = [q[-1].upper() for q in sig]
    start = all(int(q[5]) == int(r[0]) for q, r in zip(sig, v)); check = all((int(q[6]) - int(r.sum(dtype=np.int64))) % 65536 == 0 for q, r in zip(sig, v)); x = np.where(v == -32768, np.nan, (v - base[:, None]) / gain[:, None] * scale[:, None]).astype(np.float32)
    ok = sorted(names) == sorted(L.LEADS) and float(top[2].split("/")[0]) == 500 and v.shape[1] == 5000 and bool(np.isfinite(x).all())
    if ok: x = x[[names.index(l) for l in L.LEADS]]
    dx = info.get("Dx", "").replace(",", ";").replace(" ", "")
    return dict(record=Path(s).name, samples=v.shape[1], fs=top[2], leads=ns, gains=" ".join(sorted({g[0] for g in spec})), pattern=" ".join(f"{n}:{g[0]}:{q[4]}" for n, g, q in zip(names, spec, sig)), lead_order_changed=names != L.LEADS, first_sample_agrees=start, checksum_agrees=check, age=info.get("Age"), sex=info.get("Sex"), dx=dx, labelled=bool(re.search(r"\d", dx)), eligible=ok, usable=ok and start), x if ok and start else None
def one(s):
    h, m = get(BASE + s + ".hea"), get(BASE + s + ".mat"); assert hashlib.sha256(h).hexdigest() == sums[s + ".hea"] and hashlib.sha256(m).hexdigest() == sums[s + ".mat"], s
    return decode(s, h, m)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "wfdb"], check=True)
try: import wfdb
except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wfdb"], check=True); import wfdb
meta = []; X5 = np.zeros((len(stems), 12, 5000), np.float32)
with cf.ThreadPoolExecutor(24) as ex:
    for i, (r, x) in enumerate(ex.map(one, stems)):
        meta.append(r)
        if x is not None: X5[i] = x
        if (i + 1) % 1000 == 0: print(i + 1, f"{time.time()-T0:.0f} s", flush=True)
G = pd.DataFrame(meta); flow = [("records listed", len(G)), ("12 leads, 500 Hz, exactly 10 s, finite signals", int(G.eligible.sum())), ("signal agrees with the first samples in the header", int(G.usable.sum())), ("with a diagnosis field", int((G.usable & G.labelled).sum()))]
# The reader is checked against the WFDB package on 25 random records and the first usable record of every pattern of leads, gains, baselines and units, before any label is used
first_ = np.flatnonzero(G.usable & ~G.pattern.where(G.usable, G.record).duplicated()); print("lead, gain and unit patterns:", len(first_)); assert len(first_) < 1000; W_ = Path(tempfile.mkdtemp()); chk = []
for s in sorted({*np.random.default_rng(1).choice(stems, 25, replace=False), *(stems[i] for i in first_)}):
    for e in (".hea", ".mat"): (W_ / (Path(s).name + e)).write_bytes(get(BASE + s + e))
    r, x = one(s); w = wfdb.rdrecord(str(W_ / Path(s).name)); nm = [q.upper() for q in w.sig_name]; mv = w.p_signal.T * np.array([1.0 if q.lower() == "mv" else 1e-3 for q in w.units])[:, None]
    if x is not None: chk.append(dict(record=r["record"], units=" ".join(sorted(set(w.units))), largest_difference=float(np.abs(mv[[nm.index(l) for l in L.LEADS]] - x).max())))
chk = pd.DataFrame(chk); chk.to_csv(OUT / "georgia_decoder_check.csv", index=False); save("georgia_decoder_check.csv", "Georgia reader against the WFDB package on sampled records", 3); print("decoder check", len(chk), chk.largest_difference.max()); assert len(chk) >= 15 and set(G.record.iloc[first_]) <= set(chk.record) and (chk.largest_difference < 1e-3).all()
keep = np.flatnonzero(G.usable & G.labelled); G = G.iloc[keep].reset_index(drop=True); X5 = X5[keep]
# All eligible records stay in the primary cohort. Exact copies form one resampling unit; copies and records without any signal are flagged for a sensitivity analysis
G["flat"] = [bool((np.ptp(x, axis=1) == 0).all()) for x in X5]; hx = [hashlib.sha256((x + 0.0).tobytes()).hexdigest() for x in X5]; G["cluster"] = np.unique(hx, return_inverse=True)[1]; G["copies"] = G.groupby("cluster").record.transform("size")
# Adaptation records of the separate recalibration analysis: a fixed random 20% of the resampling units, drawn before any label is read
u = np.random.default_rng(20261214).permutation(G.cluster.max() + 1); G["adaptation"] = G.cluster.isin(u[: len(u) // 5])
flow += [("of these: lead order changed to I ... V6", int(G.lead_order_changed.sum())), ("of these: header checksum differs", int((~G.checksum_agrees).sum())), ("of these: no signal in any lead", int(G.flat.sum())), ("of these: in a group of exact copies", int((G.copies > 1).sum())), ("of these: adaptation records", int(G.adaptation.sum()))]
pd.DataFrame(flow, columns=["step", "records"]).to_csv(OUT / "georgia_flow.csv", index=False); save("georgia_flow.csv", "Georgia records at each selection step and flagged records", 3); print(flow, G.gains.value_counts().to_dict())
# %%
code = [set(s.split(";")) for s in G.dx]; Y = np.array([[c in s for c in L.SNOMED] for s in code], np.int8); G["labels_agree"] = pd.Series([str(y.tolist()) for y in Y]).groupby(G.cluster).transform("nunique") == 1; fit = G.labels_agree & ~G.flat & G.checksum_agrees; G["clean_unique"] = fit & ~G.cluster.where(fit, -1 - np.arange(len(G))).duplicated()      # first suitable record of each copy group
U = np.array([[not y[j] and bool(s & L.UNCERTAIN_SNOMED[j]) for j in range(7)] for y, s in zip(Y, code)])
pd.DataFrame(dict(target=L.SHORT, records=len(Y), positive=Y.sum(0), uncertain=U.sum(0))).to_csv(OUT / "georgia_support.csv", index=False); save("georgia_support.csv", "Positive and uncertain counts per target in Georgia", 4); print(dict(zip(L.SHORT, Y.sum(0))))
X1 = np.stack([resample_poly(x, 1, 5, axis=1).astype(np.float32) for x in X5]); runs = pd.read_csv(ROOT / "prior_outputs/r03/training_runs.csv"); rows = []
age = pd.to_numeric(G.age, errors="coerce"); pd.DataFrame([dict(records=len(G), female=int(G.sex.str.lower().str.startswith("f").sum()), male=int(G.sex.str.lower().str.startswith("m").sum()), age_median=age.median(), age_q1=age.quantile(.25), age_q3=age.quantile(.75))]).to_csv(OUT / "georgia_demographics.csv", index=False); save("georgia_demographics.csv", "Sex and age of the Georgia records used", 4)
np.savez_compressed(GA / "index.npz", y=Y, uncertain=U, record=G.record.to_numpy(str), cluster=G.cluster.to_numpy(), adaptation=G.adaptation.to_numpy(bool), clean_unique=G.clean_unique.to_numpy(bool)); assert not set(G.cluster[G.adaptation]) & set(G.cluster[~G.adaptation])
G[["record", "flat", "cluster", "copies", "labels_agree", "clean_unique", "adaptation", "checksum_agrees"]].to_csv(OUT / "georgia_records.csv", index=False); save("georgia_records.csv", "Georgia records used, with copy groups, flags and the adaptation split", 4)
for fs, x in ((100, X1), (500, X5)):
    d = E.clean_details({n: L.load_run(CK[n], n, dev) for n in runs.name[runs.fs == fs]}, x, dev); np.savez(GA / f"clean_georgia_{fs}.npz", **{f"{n}|{k}": v for n, q in d.items() for k, v in q.items()})
    for n, q in d.items(): rows += [dict(cohort="georgia", name=n, **r) for r in E.target_metrics(Y, q["p"], TH[n])]
res = pd.DataFrame(rows); res.to_csv(OUT / "georgia_per_run_target_metrics.csv", index=False); save("georgia_per_run_target_metrics.csv", "Georgia metrics per run and target at the frozen Chapman validation thresholds", 4)
print(res.merge(runs[["name", "block", "kind", "arm", "fs", "lam", "rule"]], on="name").groupby(["block", "kind", "arm", "fs", "lam", "rule"])[["auroc", "ap"]].mean().round(4).to_string())
files = {p.name: {"bytes": p.stat().st_size, "sha256": L.sha256(p)} for p in sorted(GA.iterdir())}; assert L.sha256(FZ) == FZ_SHA; json.dump({"freeze_sha256": FZ_SHA, "files": files}, open(OUT / "georgia_files.json", "w"), indent=1); save("georgia_files.json", "Hash of the freeze file that was verified, and size and SHA-256 of the saved Georgia predictions", 4); print(f"{time.time()-T0:.0f} s")
