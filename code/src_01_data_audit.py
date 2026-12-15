# %% [markdown]
# RUNTIME: CPU (standard) - no GPU, do NOT pick High-RAM
#
# Notebook 01: download the public ECG sources, rebuild the Chapman arrays at 100 and 500 Hz, and audit the source metadata
# (analysis_plan.md sections 1, 5 and 7). No model is trained or evaluated. Georgia is not downloaded here.
# Arrays go to `lgdata/` (kept private on the platform); tables go to `outputs/r01/`.
# %%
import os, io, re, ast, glob, json, tarfile, time, hashlib, threading, urllib.request, concurrent.futures as cf
from pathlib import Path
import numpy as np, pandas as pd, scipy.io
from scipy.signal import resample_poly
ROOT = Path(os.environ.get("PAPER_ROOT", ".")).resolve()
import sys; sys.path.insert(0, str(ROOT)); import lglib as L
RAW = ROOT / "data/raw"; OUT = ROOT / "outputs/r01"; OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "lgdata"; DATA.mkdir(exist_ok=True)
S3 = "https://physionet-open.s3.amazonaws.com/"
rows = []
def manifest(rel, cell, desc):
    rows.append(f"| r01/{rel} | 01_data_audit_CPU.ipynb | {cell} | {desc} |")
    (ROOT / "outputs/MANIFEST.md").write_text("\n".join(["| file | notebook | cell | description |", "|---|---|---|---|"] + rows) + "\n")
def get(url, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r: return r.read()
        except Exception as e:
            err = e; time.sleep(1.5 * (k + 1))
    raise RuntimeError(f"{url}: {err}")
def fetch_all(fn, items, workers=48, label=""):
    t = time.time(); n = 0
    with cf.ThreadPoolExecutor(workers) as ex:
        for f in cf.as_completed([ex.submit(fn, i) for i in items]):
            f.result(); n += 1
            if n % 4000 == 0: print(label, n, "/", len(items), f"{time.time()-t:.0f} s", flush=True)
    print(label, "complete", n, f"{time.time()-t:.0f} s", flush=True)
# %%
# Chapman: records of the project manifest, fetched from the open S3 copy and checked against the project's waveform hashes
man = pd.read_csv(RAW / "drive/LeadGuard/data_manifests/chapman_target_manifest.csv", dtype={"diagnosis_codes": str})
dup = pd.read_csv(RAW / "drive/LeadGuard/revision_20261014/audit/duplicate_screen_manifest.csv")
assert len(man) == 10247 and (man.record_id.values == dup.record_id.values).all()
recs = get(S3 + "ecg-arrhythmia/1.0.0/RECORDS").decode().split()
path_of = {}
def index_dir(d):
    for r in get(S3 + "ecg-arrhythmia/1.0.0/" + d.strip("/") + "/RECORDS").decode().split(): path_of[r] = d.strip("/") + "/" + r
fetch_all(index_dir, recs, 32, "index")
missing = [r for r in man.record_id if r not in path_of]; print("records without an S3 path:", len(missing)); assert not missing
X500 = np.lib.format.open_memmap(DATA / "chapman_500.npy", mode="w+", dtype=np.int16, shape=(10247, 12, 5000))
X100 = np.lib.format.open_memmap(DATA / "chapman_100.npy", mode="w+", dtype=np.float32, shape=(10247, 12, 1000))
same = np.zeros(10247, bool)
def one(i):
    v = scipy.io.loadmat(io.BytesIO(get(S3 + "ecg-arrhythmia/1.0.0/" + path_of[man.record_id[i]] + ".mat")))["val"]
    assert v.shape == (12, 5000), (man.record_id[i], v.shape); assert v.min() >= -32768 and v.max() <= 32767
    X500[i] = v; w = resample_poly(v.astype(np.float32) / 1000.0, 1, 5, axis=1).astype(np.float32)
    X100[i] = w; same[i] = hashlib.sha256(w.tobytes()).hexdigest() == dup["hash"][i]
fetch_all(one, range(10247), 48, "chapman")
X500.flush(); X100.flush(); print("100 Hz waveforms identical to the project cache by SHA-256:", same.sum(), "/ 10247")
# %%
# Every rebuilt waveform must equal the one used in the submitted study; a difference is written out and stops the notebook
pd.DataFrame([{"records": 10247, "sha256_identical_100hz": int(same.sum())}]).to_csv(OUT / "chapman_waveform_parity.csv", index=False)
manifest("chapman_waveform_parity.csv", 3, "Chapman 100 Hz waveforms rebuilt from the public source vs the cache used in the submitted study")
d = np.flatnonzero(~same); pd.DataFrame({"record_id": man.record_id[d], "split": dup.split[d], "expected": dup["hash"][d], "observed": [hashlib.sha256(np.asarray(X100[i]).tobytes()).hexdigest() for i in d]}).to_csv(OUT / "chapman_waveform_mismatch.csv", index=False)
manifest("chapman_waveform_mismatch.csv", 4, "Records whose rebuilt 100 Hz waveform differs from the submitted cache (empty when all agree)")
assert same.all(), f"{len(d)} rebuilt 100 Hz waveforms differ from the submitted cache"
Y = man[L.TARGETS].to_numpy(np.int8); np.save(DATA / "chapman_y.npy", Y)
code = [set(str(s).split(";")) for s in man.diagnosis_codes]
assert all((Y[:, j] == np.array([c in s for s in code])).all() for j, c in enumerate(L.SNOMED))
part = dup.split.map({"train": 0, "validation": 1, "test": 2}).to_numpy().copy(); part[~dup.retained_revision.astype(str).eq("True").to_numpy()] = -1
assert [(part == k).sum() for k in (0, 1, 2, -1)] == [7167, 1534, 1533, 13]
np.save(DATA / "chapman_split.npy", part); man.assign(partition=part).to_csv(DATA / "chapman_meta.csv", index=False)
U = np.stack([(Y[:, j] == 0) & np.array([bool(s & L.UNCERTAIN_SNOMED[j]) for s in code]) for j in range(7)], 1); np.save(DATA / "chapman_uncertain.npy", U)
codes = [dict(target=L.SHORT[j], vocabulary=v, codes=" ".join(sorted(c[j]))) for v, c in (("SNOMED CT (Chapman, Georgia)", L.UNCERTAIN_SNOMED), ("SCP-ECG (PTB-XL)", L.UNCERTAIN_SCP)) for j in range(7)]
pd.DataFrame(codes).to_csv(OUT / "uncertain_code_lists.csv", index=False); manifest("uncertain_code_lists.csv", 4, "Codes that make an absent target label uncertain")
# %%
# A1. Source metadata audit: record JSnnnnn against row nnnnn of the original Diagnostics.xlsx
D = pd.read_excel(RAW / "figshare/Diagnostics.xlsx"); H = pd.read_csv(ROOT / "data/derived/headers.csv", dtype={"dx": str}).set_index("rec").loc[man.record_id].reset_index()
assert len(D) == 10646 and D.FileName.is_unique
M = D.iloc[H.num.to_numpy() - 1].reset_index(drop=True)
beat = M.Beat.fillna("").str.split()
age_h = pd.to_numeric(H.age, errors="coerce"); capped = M.PatientAge >= 90
rng = np.random.default_rng(0); shuf = M.sample(frac=1, random_state=0).reset_index(drop=True)
agree = []
def add(name, a, b, b2): agree.append({"field": name, "records": len(a), "agree": int((a == b).sum()), "agree_after_random_row_shuffle": int((a == b2).sum())})
add("sex", H.sex.str.lower(), M.Gender.str.lower(), shuf.Gender.str.lower())
add("age (source ages of 90 or more compared as 89)", age_h, M.PatientAge.where(~capped, 89), shuf.PatientAge.where(shuf.PatientAge < 90, 89))
for j, r in ((0, "SB"), (1, "AFIB"), (2, "ST")): add(f"rhythm label {L.SHORT[j]}", pd.Series(Y[:, j] == 1), M.Rhythm == r, shuf.Rhythm == r)
add("condition label AVB1", pd.Series(Y[:, 3] == 1), beat.apply(lambda s: "1AVB" in s), shuf.Beat.fillna("").str.split().apply(lambda s: "1AVB" in s))
add("condition label Q-wave (abnormal Q wave)", pd.Series(Y[:, 6] == 1), beat.apply(lambda s: "AQW" in s), shuf.Beat.fillna("").str.split().apply(lambda s: "AQW" in s))
all_ok = (H.sex.str.lower() == M.Gender.str.lower()) & (age_h == M.PatientAge.where(~capped, 89)) & ((Y[:, 0] == 1) == (M.Rhythm == "SB")) & ((Y[:, 1] == 1) == (M.Rhythm == "AFIB")) & ((Y[:, 2] == 1) == (M.Rhythm == "ST"))
agree.append({"field": "sex, age and three rhythm labels together", "records": len(H), "agree": int(all_ok.sum()), "agree_after_random_row_shuffle": np.nan})
pd.DataFrame(agree).to_csv(OUT / "source_metadata_agreement.csv", index=False); manifest("source_metadata_agreement.csv", 5, "Challenge record number vs row number in the original metadata, per field")
print(pd.DataFrame(agree).to_string(index=False)); print("ages 90+ in source:", int(capped.sum()), "header ages of those:", age_h[capped].unique())
miss = sorted(set(range(1, 10647)) - set(H.num)); absent = D.iloc[[m - 1 for m in miss]].Rhythm.value_counts().rename_axis("rhythm").reset_index(name="rows"); absent.to_csv(OUT / "source_rows_absent_from_challenge.csv", index=False)
manifest("source_rows_absent_from_challenge.csv", 5, "Rhythm label of the source rows that the Challenge release does not contain")
# duplicate pairs and metadata twins
meas = ["PatientAge", "Gender", "Rhythm", "Beat", "VentricularRate", "AtrialRate", "QRSDuration", "QTInterval", "QTCorrected", "RAxis", "TAxis", "QRSCount", "QOnset", "QOffset", "TOffset"]
key = M[meas].astype(str).agg("|".join, axis=1); hh = dup["hash"]
g = hh.groupby(hh).transform("size") > 1
pairs = pd.DataFrame({"record_id": man.record_id, "hash": hh.str[:10], "split": dup.split, "file": M.FileName, "key": key, "age": M.PatientAge, "sex": M.Gender, "rhythm": M.Rhythm})[g].sort_values(["hash", "record_id"])
s = pairs.groupby("hash").agg(records=("record_id", " ".join), same_metadata=("key", lambda k: k.nunique() == 1), different_file_names=("file", lambda k: k.nunique() == 2), age=("age", "first"), sex=("sex", "first"), rhythm=("rhythm", "first")).reset_index(drop=True)
s.to_csv(OUT / "duplicate_pairs.csv", index=False); manifest("duplicate_pairs.csv", 5, "Exact-duplicate waveform pairs with their source metadata")
tw = key[key.duplicated(keep=False)]; twin_extra = sum(1 for k, i in tw.groupby(tw).groups.items() if hh[i].nunique() > 1)
summ = {"records": 10247, "source_rows": 10646, "duplicate_pairs": len(s), "pairs_same_metadata": int(s.same_metadata.sum()), "pairs_different_export_names": int(s.different_file_names.sum()),
        "groups_identical_in_all_15_fields_but_different_waveform": twin_extra, "ages_capped_at_89": int(capped.sum()), "absent_rows": len(miss)}
json.dump(summ, open(OUT / "source_metadata_summary.json", "w"), indent=1); manifest("source_metadata_summary.json", 5, "Summary of the source metadata audit"); print(summ)
# %%
# Rate labels against the measured ventricular rate; label composition; uncertain negatives
vr = M.VentricularRate; R = []
for j, cond, name in ((0, vr < 60, "ventricular rate below 60/min"), (2, vr > 100, "ventricular rate above 100/min")):
    sinus = M.Rhythm.isin(["SB", "SR", "ST", "SA"])
    R.append({"target": L.SHORT[j], "criterion": name, "positives": int(Y[:, j].sum()), "positives_meeting_criterion": int((cond & (Y[:, j] == 1)).sum()), "negatives_meeting_criterion": int((cond & (Y[:, j] == 0)).sum()), "of_these_in_sinus_rhythm": int((cond & (Y[:, j] == 0) & sinus).sum())})
pd.DataFrame(R).to_csv(OUT / "rate_label_check.csv", index=False); manifest("rate_label_check.csv", 6, "SB and ST labels vs the measured ventricular rate in the source metadata"); print(pd.DataFrame(R).to_string(index=False))
comp = []
for j, names in ((4, ["IVB", "IDC"]), (5, ["LVQRSAL", "LVQRSCL", "LVQRSLL"]), (6, ["AQW"]), (3, ["1AVB"])):
    for a in names: comp.append({"target": L.SHORT[j], "source_acronym": a, "positives_with_acronym": int((beat.apply(lambda s: a in s) & (Y[:, j] == 1)).sum()), "negatives_with_acronym": int((beat.apply(lambda s: a in s) & (Y[:, j] == 0)).sum())})
pd.DataFrame(comp).to_csv(OUT / "source_label_composition.csv", index=False); manifest("source_label_composition.csv", 6, "Original Chapman acronyms behind each SNOMED target"); print(pd.DataFrame(comp).to_string(index=False))
cnt = [{"cohort": "Chapman " + n, "target": L.SHORT[j], "records": int((part == k).sum()), "positive": int(Y[part == k, j].sum()), "uncertain": int(U[part == k, j].sum())} for k, n in ((0, "training"), (1, "validation"), (2, "test")) for j in range(7)]
# %%
# PTB-XL 1.0.3: all folds at 100 Hz, folds 9 and 10 at 500 Hz; file hashes checked against the published list
db = pd.read_csv(io.BytesIO(get(S3 + "ptb-xl/1.0.3/ptbxl_database.csv"))); db.to_csv(DATA / "ptb_meta.csv", index=False)
sums = dict(reversed(l.split(maxsplit=1)) for l in get(S3 + "ptb-xl/1.0.3/SHA256SUMS.txt").decode().splitlines() if l.strip())
pt = pd.read_csv(RAW / "drive/LeadGuard/data_manifests/ptbxl_target_manifest.csv").set_index("ecg_id").loc[db.ecg_id].reset_index()
P100 = np.lib.format.open_memmap(DATA / "ptb_100.npy", mode="w+", dtype=np.int16, shape=(len(db), 12, 1000))
sel = np.flatnonzero(db.strat_fold >= 9); np.save(DATA / "ptb_500_rows.npy", sel)
P500 = np.lib.format.open_memmap(DATA / "ptb_500.npy", mode="w+", dtype=np.int16, shape=(len(sel), 12, 5000))
def ptb(job):
    k, rel, arr, T = job; b = get(S3 + "ptb-xl/1.0.3/" + rel + ".dat"); assert hashlib.sha256(b).hexdigest() == sums[rel + ".dat"], rel
    arr[k] = np.frombuffer(b, "<i2").reshape(T, 12).T
fetch_all(ptb, [(k, r, P100, 1000) for k, r in enumerate(db.filename_lr)], 64, "ptb100")
fetch_all(ptb, [(k, db.filename_hr[i], P500, 5000) for k, i in enumerate(sel)], 64, "ptb500"); P100.flush(); P500.flush()
def header(job):                                              # every header: published hash, size, rate, format, units and lead order assumed by the reader above
    rel, fs_ = job; b = get(S3 + "ptb-xl/1.0.3/" + rel + ".hea"); assert hashlib.sha256(b).hexdigest() == sums[rel + ".hea"], rel
    l = [q.split() for q in b.decode().splitlines()]; n_ = rel.split("/")[-1]; assert l[0][:4] == [n_, "12", str(fs_), str(10 * fs_)] and all(q[0] == n_ + ".dat" for q in l[1:13]) and [q[-1].upper() for q in l[1:13]] == L.LEADS, (rel, l[0])
    assert all(q[1] == "16" and q[2] == "1000.0(0)/mV" for q in l[1:13]), (rel, l[1])
fetch_all(header, [(r, 100) for r in db.filename_lr] + [(db.filename_hr[i], 500) for i in sel], 64, "ptb headers")
scp = [set(ast.literal_eval(s)) for s in db.scp_codes]; lik = [ast.literal_eval(s) for s in db.scp_codes]
YP = pt[L.TARGETS].to_numpy(np.int8); names = ["SBRAD", "AFIB", "STACH", "1AVB", "IVCD", "LVOLT", "QWAVE"]
assert all((YP[:, j] == np.array([c in s for s in scp])).all() for j, c in enumerate(names)); np.save(DATA / "ptb_y.npy", YP)
UP = np.stack([(YP[:, j] == 0) & np.array([bool(s & L.UNCERTAIN_SCP[j]) for s in scp]) for j in range(7)], 1)
LOW = np.zeros_like(UP)                                  # statement present with likelihood below 100; 0 means "unknown" in PTB-XL
for j, c in ((3, "1AVB"), (4, "IVCD")): LOW[:, j] = np.array([c in q and q[c] < 100 for q in lik])
np.save(DATA / "ptb_uncertain.npy", UP); np.save(DATA / "ptb_low_likelihood.npy", LOW)
for f in (9, 10): cnt += [{"cohort": f"PTB-XL fold {f}", "target": L.SHORT[j], "records": int((db.strat_fold == f).sum()), "positive": int(YP[db.strat_fold == f, j].sum()), "uncertain": int(UP[db.strat_fold == f, j].sum()), "positive_below_full_likelihood": int(LOW[db.strat_fold == f, j].sum())} for j in range(7)]
pd.DataFrame(cnt).to_csv(OUT / "target_support.csv", index=False); manifest("target_support.csv", 7, "Positive and uncertain counts per target and cohort"); print(pd.DataFrame(cnt).pivot(index="target", columns="cohort", values="positive").loc[L.SHORT].to_string())
v = db[db.strat_fold == 10]; pd.DataFrame([{"ecgs": len(v), "patients": v.patient_id.nunique(), "validated_by_human": int((v.validated_by_human.astype(str) == "True").sum())}]).to_csv(OUT / "ptb_fold10_validation.csv", index=False); manifest("ptb_fold10_validation.csv", 7, "PTB-XL fold 10: records, patients, human-validated records")
# %%
# PTB-XL signal annotations: which leads are named (analysis_plan.md section 5)
ORDER = {l: i for i, l in enumerate(L.LEADS)}
WORDS = {"MITTEL", "LEICHT", "STARK", "STARK!", "STARKE", "NOISY", "RECORDING", "NOISE", "DRIFT", "STUFE", "STUFEN", "ABL", "KONTAKTPROBLEME"}
def leads_of(text):
    """(leads named in one annotation, whether every token was understood). Severity words are ignored; 'V3,5,6' means V3, V5, V6."""
    s = str(text).upper(); out, whole, chest = set(), "?" not in s, False                       # a question mark means the annotator was unsure
    s = s.replace("?", " ")
    if "VERTAUSCHT" in s: return set(), False
    s = re.sub(r"\bV\s+([1-6])\b", r"V\1", s); s = re.sub(r"\s*-\s*", "-", s); tok = "(AVR|AVL|AVF|III|II|I|V[1-6])"
    for t in filter(None, re.split(r"[,;.\s]+", s)):
        if t in WORDS: continue
        if t in ("ALLE", "ALLES"): out |= set(range(12)); continue
        if chest: t = re.sub(r"^([1-6])(?=$|-)", r"V\1", t)                             # bare digits after a chest lead
        t = re.sub(r"^(V[1-6])-([1-6])$", r"\1-V\2", t); m, r = re.fullmatch(tok, t), re.fullmatch(tok + "-" + tok, t)
        if m: out.add(ORDER[m[1]]); chest = m[1].startswith("V")
        elif r: a, b = sorted((ORDER[r[1]], ORDER[r[2]])); out |= set(range(a, b + 1)); chest = r[2].startswith("V")
        else: whole = False
    return out, whole
for t_, want_ in {"V3,5,6": "V3 V5 V6", " , I,II,AVR,AVL.AVF,V1,  ": "I II AVR AVL AVF V1", " , V1,V2;V6": "V1 V2 V6", "v5-6,  ": "V5 V6", " , II-AVL,AVF": "II III AVR AVL AVF", " , v1-2, i-ii": "V1 V2 I II", " , V 4": "V4", " , mittel,  ": "", " , avl-iii, Stark,  ": "III AVR AVL", "alle Abl.,  ": " ".join(L.LEADS)}.items():
    assert leads_of(t_) == ({ORDER[l] for l in want_.split()}, True), (t_, leads_of(t_))
assert leads_of("V3?") == ({8}, False) and leads_of("I-ALF") == (set(), False) and leads_of(" , V1,V2,V&,  ")[1] is False
KIND = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems"]; LAB = np.zeros((len(db), 4, 12), bool); ANY = np.zeros((len(db), 4), bool); PARSED = np.zeros((len(db), 4), bool); PARTIAL = np.zeros((len(db), 4), bool)
for k, c in enumerate(KIND):
    for i, t in db[c].dropna().items():
        ANY[i, k] = True; q, whole = leads_of(t); PARTIAL[i, k] = bool(q) and not whole
        if q and whole: LAB[i, k, sorted(q)] = True; PARSED[i, k] = True               # annotations read only in part are not used
np.savez_compressed(DATA / "ptb_quality.npz", lead=LAB, any=ANY, parsed=PARSED, partial=PARTIAL)
q = pd.DataFrame({"annotation": KIND, "records": ANY.sum(0), "records_with_named_leads": PARSED.sum(0), "records_read_only_in_part": PARTIAL.sum(0), "fold10_records": ANY[db.strat_fold == 10].sum(0), "annotated_leads": LAB.sum((0, 2))}); q.loc[len(q)] = ["any", ANY.any(1).sum(), PARSED.any(1).sum(), PARTIAL.any(1).sum(), ANY[db.strat_fold == 10].any(1).sum(), LAB.any(1).sum()]
q.to_csv(OUT / "ptb_quality_annotations.csv", index=False); manifest("ptb_quality_annotations.csv", 8, "PTB-XL signal-quality annotations and parsed leads"); print(q.to_string(index=False))
ex = [(c, t, n, " ".join(L.LEADS[i] for i in sorted(leads_of(t)[0])), leads_of(t)[1]) for c in KIND for t, n in db[c].dropna().value_counts().items()]
pd.DataFrame(ex, columns=["annotation", "text", "records", "leads", "fully_understood"]).to_csv(OUT / "ptb_quality_parser_examples.csv", index=False); manifest("ptb_quality_parser_examples.csv", 8, "Every annotation string and the leads read from it")
# %%
# MIT-BIH Noise Stress Test records (format 212, 360 Hz) and PhysioNet/CinC Challenge 2011 set A
NST = "https://physionet.org/files/nstdb/1.0.0/"
def read212(b, n):
    a = np.frombuffer(b, np.uint8)[: n * 3].reshape(-1, 3).astype(np.int32); x = ((a[:, 1] & 15) << 8) | a[:, 0]; y = ((a[:, 1] >> 4) << 8) | a[:, 2]
    f = lambda v: np.where(v > 2047, v - 4096, v); return np.stack([f(x), f(y)])
bank = {}; RAWN = {}
for r in ("bw", "em", "ma"):
    h = get(NST + r + ".hea").decode().splitlines(); n = int(h[0].split()[3]); assert h[0].split()[1:3] == ["2", "360"] and " 212 " in h[1]
    raw = read212(get(NST + r + ".dat"), n); assert raw.shape == (2, n); first = [int(h[k].split()[5]) for k in (1, 2)]; assert list(raw[:, 0]) == first, (r, raw[:, 0], first)
    chk = [((int(raw[c].sum()) + 32768) % 65536) - 32768 for c in (0, 1)]; assert chk == [int(h[k].split()[6]) for k in (1, 2)], (r, chk)
    RAWN[r] = raw; bank[r + "_100"] = resample_poly(raw.astype(np.float64), 5, 18, axis=1).astype(np.float32); bank[r + "_500"] = resample_poly(raw.astype(np.float64), 25, 18, axis=1).astype(np.float32)
np.savez(DATA / "nstdb.npz", **bank); print({k: v.shape for k, v in bank.items()})
tar = tarfile.open(fileobj=io.BytesIO(get(S3 + "challenge-2011/1.0.0/set-a.tar.gz"))); F = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
rd = lambda n: tar.extractfile(F[n]).read(); acc = rd("RECORDS-acceptable").decode().split(); una = rd("RECORDS-unacceptable").decode().split(); print(len(acc), len(una), len(set(acc) & set(una)))
ids = sorted(set(acc) | set(una)); Q = np.zeros((len(ids), 12, 1000), np.float32); ql = np.array([i in set(una) for i in ids]); keep = np.ones(len(ids), bool)
for i, r in enumerate(ids):
    h = rd(r + ".hea").decode().splitlines(); n, T = int(h[0].split()[1]), int(h[0].split()[3]); s = [l.split() for l in h[1:13]]
    if n != 12 or T != 5000: keep[i] = False; continue
    spec = [re.fullmatch(r"([0-9.]+)(?:\((-?[0-9]+)\))?(?:/mV)?", q_[2]) for q_ in s]; assert all(spec) and all(q_[1] == "16" for q_ in s) and float(h[0].split()[2]) == 500, (r, s[0])
    gain = np.array([float(q_[1]) for q_ in spec]); base = np.array([float(q_[2] if q_[2] is not None else z[4]) for q_, z in zip(spec, s)]); v = np.frombuffer(rd(r + ".dat"), "<i2").reshape(T, 12).T
    w = resample_poly(((v - base[:, None]) / gain[:, None]).astype(np.float32), 1, 5, axis=1); nm = [q_[-1].upper() for q_ in s]; Q[i] = w[[nm.index(l) for l in L.LEADS]]
np.savez_compressed(DATA / "challenge2011.npz", x=Q[keep], unacceptable=ql[keep], record=np.array(ids)[keep])
pd.DataFrame([{"acceptable": int((~ql[keep]).sum()), "unacceptable": int(ql[keep].sum()), "excluded_format": int((~keep).sum())}]).to_csv(OUT / "challenge2011_counts.csv", index=False); manifest("challenge2011_counts.csv", 9, "PhysioNet/CinC 2011 set A records used and their quality labels")
# %%
# Independent check of the decoders: one or more records of every format and rate read again with the WFDB package
import subprocess, tempfile
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "wfdb"], check=True)
try: import wfdb
except ImportError: subprocess.run([sys.executable, "-m", "pip", "install", "-q", "wfdb"], check=True); import wfdb
W_ = Path(tempfile.mkdtemp()); chk = []
def ref(url, stem, exts=(".hea", ".dat")):
    for e in exts: (W_ / (Path(stem).name + e)).write_bytes(get(url + stem + e))
    return wfdb.rdrecord(str(W_ / Path(stem).name))
rs = np.random.default_rng(1)
for k in rs.choice(len(db), 25, replace=False):
    r_ = ref(S3 + "ptb-xl/1.0.3/", db.filename_lr[k]); assert [n_.upper() for n_ in r_.sig_name] == L.LEADS and r_.fs == 100 and set(r_.units) == {"mV"}; chk.append(("PTB-XL 100 Hz", r_.record_name, float(np.abs(r_.p_signal.T - P100[k] / 1000).max())))
for k in rs.choice(len(sel), 25, replace=False):
    r_ = ref(S3 + "ptb-xl/1.0.3/", db.filename_hr[sel[k]]); assert [n_.upper() for n_ in r_.sig_name] == L.LEADS and r_.fs == 500 and set(r_.units) == {"mV"}; chk.append(("PTB-XL 500 Hz", r_.record_name, float(np.abs(r_.p_signal.T - P500[k] / 1000).max())))
for i in rs.choice(10247, 25, replace=False):
    r_ = ref(S3 + "ecg-arrhythmia/1.0.0/", path_of[man.record_id[i]], (".hea", ".mat")); assert [n_.upper() for n_ in r_.sig_name] == L.LEADS and r_.fs == 500 and set(r_.units) == {"mV"}; chk.append(("Chapman 500 Hz", r_.record_name, float(np.abs(r_.p_signal.T - X500[i] / 1000).max())))
for r in ("bw", "em", "ma"):
    ref(NST, r); dig = wfdb.rdrecord(str(W_ / r), physical=False).d_signal.T; chk.append(("Noise stress test, stored samples", r, float(np.abs(dig - RAWN[r]).max())))
    for key_, up in (("_100", 5), ("_500", 25)): chk.append(("Noise stress test, resampled", r + key_, float(np.abs(resample_poly(dig.astype(np.float64), up, 18, axis=1).astype(np.float32) - bank[r + key_]).max())))
kept = np.flatnonzero(keep)
for i in rs.choice(kept, 10, replace=False):
    for e in (".hea", ".dat"): (W_ / (ids[i] + e)).write_bytes(rd(ids[i] + e))
    r_ = wfdb.rdrecord(str(W_ / ids[i])); nm = [n_.upper() for n_ in r_.sig_name]; v = resample_poly(r_.p_signal.T.astype(np.float32), 1, 5, axis=1)[[nm.index(l) for l in L.LEADS]]; chk.append(("Challenge 2011", ids[i], float(np.abs(v - Q[i]).max())))
chk = pd.DataFrame(chk, columns=["source", "record", "largest_difference"]); chk.to_csv(OUT / "wfdb_decoder_check.csv", index=False); manifest("wfdb_decoder_check.csv", 10, "Arrays built here against the WFDB reader for sampled records of each source")
print(chk.groupby("source").largest_difference.agg(["size", "max"])); assert (chk.largest_difference < 1e-3).all()
# %%
files = {p.name: {"bytes": p.stat().st_size, "sha256": L.sha256(p)} for p in sorted(DATA.iterdir())}
json.dump(files, open(OUT / "data_files.json", "w"), indent=1); manifest("data_files.json", 11, "Arrays built for the experiments: size and SHA-256"); print(json.dumps(files, indent=1))
