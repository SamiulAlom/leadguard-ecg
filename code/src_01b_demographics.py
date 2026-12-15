# %% [markdown]
# # 01b Age and sex of the records used (CPU)
# Input: the kept data of notebook 01 (record lists, partitions, PTB-XL metadata) and the ages and sexes of the Chapman-Shaoxing headers. Output: one table.
# Chapman-Shaoxing: records after duplicate removal, per partition. PTB-XL: folds 9 and 10; the release gives the age of subjects above 89 as 300. These ages are read as 90 for the quartiles, and the oldest category is written as ">=90". The Chapman-Shaoxing headers end at 89, which stands for 89 or older.
# %%
import os, sys, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(os.environ.get("PAPER_ROOT", ".")).resolve(); sys.path.insert(0, str(ROOT)); import lglib as L
OUT = ROOT / "outputs/r01b"; OUT.mkdir(parents=True, exist_ok=True); DATA = L.find_kept("lgdata", "chapman_meta.csv"); H0 = json.loads((ROOT / "prior_outputs/r01/data_files.json").read_text())
for f in ("chapman_meta.csv", "chapman_split.npy", "ptb_meta.csv"): assert L.sha256(DATA / f) == H0[f]["sha256"], f
C = pd.read_csv(DATA / "chapman_meta.csv", dtype=str); part = np.load(DATA / "chapman_split.npy"); H = pd.read_csv(ROOT / "data/derived/headers.csv", dtype=str).set_index("rec")
assert H.index.is_unique and len(C) == len(part) == 10247 and (C.partition.astype(int).to_numpy() == part).all()
H = H.loc[C.record_id]; P = pd.read_csv(DATA / "ptb_meta.csv"); assert set(P.sex) <= {0, 1}      # PTB-XL: 0 male, 1 female


def row(name, age, female, male, top):
    age = pd.Series(np.asarray(age, float)); assert not (age > top).any(); q = age.quantile([.25, .5, .75]).tolist()
    return dict(cohort=name, records=len(age), female=int(np.sum(female)), male=int(np.sum(male)), sex_missing=int(len(age) - np.sum(female) - np.sum(male)), age_missing=int(age.isna().sum()), age_q1=q[0], age_median=q[1], age_q3=q[2], age_min=age.min(), age_max=f">={top}" if (age == top).any() else f"{age.max():g}", oldest_category=int((age == top).sum()))


rows = []
for k, name in enumerate(("Chapman training", "Chapman validation", "Chapman test")):
    h = H[part == k]; s = h.sex.str.strip().str.lower(); rows.append(row(name, pd.to_numeric(h.age, errors="coerce"), s.eq("female") | s.eq("f"), s.eq("male") | s.eq("m"), 89))
for f in (9, 10):
    q = P[P.strat_fold == f]; rows.append(row(f"PTB-XL fold {f}", q.age.where(q.age != 300, 90), q.sex == 1, q.sex == 0, 90))
T = pd.DataFrame(rows); assert T.records.tolist() == [7167, 1534, 1533, 2183, 2198]; print(T.to_string()); T.to_csv(OUT / "demographics.csv", index=False)
(ROOT / "outputs/MANIFEST.md").write_text("\n".join(["| file | notebook | cell | description |", "|---|---|---|---|", "| r01b/demographics.csv | 01b_demographics_CPU | 1 | Age and sex of the records per partition or fold |"]) + "\n")
