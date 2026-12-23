# LeadGuard: reliability-aware ECG lead aggregation under signal corruption and dataset shift

Code, pre-specified analysis plan and derived result tables for the paper "LeadGuard: A Controlled Evaluation of
Reliability-Aware ECG Lead Aggregation Under Signal Corruption and Dataset Shift" (under review).

This is research code. It is not a medical device, has not been validated for clinical use, and must not be used to
make decisions about patients.

## What the study asks

A twelve-lead ECG model has to combine the information from its leads. LeadGuard compares three ways of doing so with
matched models: attention over leads, a gate that estimates how unreliable each lead is without being told which leads are corrupted,
and the same gate supervised by an auxiliary loss on corruption labels. Models were trained on Chapman-Shaoxing, frozen, and tested on clean and artificially
corrupted ECGs, on PTB-XL fold 10, and on the Georgia collection. The study also compares the compact
network with a residual network, 100 Hz with 500 Hz signals, and several values of the auxiliary loss weight, and it
asks whether the gate's lead weights follow real signal-quality problems. Seven findings are scored: sinus
bradycardia, atrial fibrillation, sinus tachycardia, first-degree AV block, nonspecific intraventricular conduction
disorder, low QRS voltage and Q-wave abnormality. The primary measure is macro average precision on the
Chapman-Shaoxing test records. The comparisons and statistics are written in `analysis_plan.md`, which was fixed
before the revision models were trained; section 10 lists every later change with its date and reason.

## Data (not included)

No raw signal is in this repository. All sources are open on PhysioNet; download them under their own terms.

| Data set | Version | Link |
|---|---|---|
| Chapman-Shaoxing 12-lead ECG database | 1.0.0, 500 Hz copy | https://doi.org/10.13026/wgex-er52 |
| Chapman-Shaoxing metadata table (`Diagnostics.xlsx`) | figshare, version 2 | https://doi.org/10.6084/m9.figshare.8360408.v2 |
| PhysioNet/Computing in Cardiology Challenge 2021 (record list and headers of the Chapman-Shaoxing records; Georgia records) | 1.0.3 | https://doi.org/10.13026/34va-7q14 |
| PTB-XL | 1.0.3 | https://doi.org/10.13026/kfzx-aw45 |
| MIT-BIH Noise Stress Test Database (records bw, em, ma) | PhysioNet | https://doi.org/10.13026/C2HS3T |
| PhysioNet/Computing in Cardiology Challenge 2011, set A | PhysioNet | https://physionet.org/content/challenge-2011/ |

The tables in `results/` hold counts, metrics, identifiers of Chapman-Shaoxing records (for example the 13 pairs of
duplicate recordings) and other aggregate quantities. They hold no signal values.

## Folder layout

```
analysis_plan.md        pre-specified plan, unedited
code/                   analysis notebooks (.ipynb) and the Python sources they run
configs/run_list.csv    the 109 training runs: architecture, arm, sampling rate, loss weight, seed, stopping rule, parameters, checkpoint SHA-256
results/                derived tables (CSV, JSON), one folder per analysis stage (see below)
figures/                make_result_figures.py
copy_results.py         copies result tables from a run's output folder into results/
requirements.txt        package versions
SHA256SUMS              hashes of the checkpoint archive parts (distributed with the archive)
```

When you run the code, the notebooks expect the files of `code/` side by side in one working folder (set the
environment variable `PAPER_ROOT` to it), with these further folders:

```
data/raw/               downloaded source data (see above)
data/derived/           headers.csv, written by the data audit from the Challenge headers
lgdata/                 100 Hz and 500 Hz arrays and the split, written by notebook 01
prior_outputs/          result folders of earlier steps (r01, r03, r06_internal), read by later notebooks
outputs/                tables written by each notebook (r01, r01b, r03, r04, r05_headers, r05, r06_internal, r06)
lgckpt/<run_name>/      best.pt and complete.json of every training run
```

## How to run

The notebooks were run on Kaggle (one GPU notebook with two T4 cards for training and evaluation, CPU notebooks
for the rest). Each notebook is a thin launcher that runs the matching `src_*.py` file cell by cell, so the code that
ran is the hashed source file. Run them in this order:

| Step | Notebook | What it does |
|---|---|---|
| 1 | `01_data_audit_CPU` | Audits the source files, labels, duplicates and split; writes `results/r01` and the arrays in `lgdata/` |
| 2 | `01b_demographics_CPU` | Age and sex of each cohort (`results/r01b`) |
| 3 | `02_smoke_CPU` | Smoke test of the training code on 1% of the data; no result |
| 4 | `03_training_T4` | All 109 training runs (`results/r03`, checkpoints in `lgckpt/`) |
| 5 | `00_code_test_CPU` | Unit tests of the evaluation code on made-up arrays; no result is taken from them |
| 6 | `04_evaluation_T4` | Predictions of every run on clean and corrupted data, on Chapman-Shaoxing and PTB-XL |
| 7 | `06a_statistics_internal_CPU` | Statistics for the internal and PTB-XL data (`results/r06_internal`); writes `freeze.json`, the hashes of every frozen input |
| 8 | `05h_georgia_headers_CPU` | Checks the format of the Georgia headers (`results/r05_headers`); see item 21 in section 10 of the plan |
| 9 | `05_georgia_T4` | One evaluation on Georgia with the frozen models |
| 10 | `06b_statistics_final_CPU` | Final statistics including Georgia |
| 11 | `07_editor_summaries_CPU` | Descriptive summaries of existing outputs (no model run): paired-difference classes, seed-matched differences, late rise in validation AP, Chapman-Shaoxing metadata check (`results/r07`); item 22 in section 10 of the plan |

`lglib.py`, `lgeval.py`, `lgstats.py` and `lgtrain.py` are the shared libraries; `build_nb.py` turns a `src_*.py` file
into a notebook. The numbers `00` to `06` follow the order in which the notebooks were written; use the order in the
table to reproduce the results. Training uses fixed seeds and deterministic cuDNN, but results can still differ in the
last digits on other hardware. The recorded checkpoint hashes are those of the archive below.

Result figures: `python figures/make_result_figures.py results figures/out` (reads the training tables and the final
statistics tables in `results/r03` and `results/r06`).

## Checkpoints

The 109 trained models are distributed as an archive of `best.pt` and `complete.json` per run (kept out of git because
of their size; the archive is provided with release v1.0.0). `SHA256SUMS` lists the hash of the archive (first line) and of every `best.pt` (extracted path `lgckpt/<run_name>/best.pt`).
Put `leadguard-checkpoints-v1.zip` next to `SHA256SUMS`, unzip it there, then check the archive and every model:

```
sha256sum -c SHA256SUMS
```

Every row of `configs/run_list.csv` gives the expected SHA-256 of that run's `best.pt`:

```python
import hashlib, pandas as pd
runs = pd.read_csv("configs/run_list.csv")
for r in runs.itertuples():
    h = hashlib.sha256(open(f"lgckpt/{r.run_name}/best.pt", "rb").read()).hexdigest()
    assert h == r.checkpoint_sha256, r.run_name
```

To load one model, run Python from the folder that holds `lglib.py`:

```python
import lglib as L
model = L.load_run("lgckpt", "shared_early-gate_aux-fs100-lam0.2-extended-s17", "cpu")  # network in eval mode
```

Each `best.pt` stores the run description (`run`) and the weights (`state`); `load_run` rebuilds the network from the
run description and loads the weights.

## Result tables

| Folder | Content |
|---|---|
| `results/r01` | Data audit: source label composition, duplicate record pairs, agreement of the metadata, target support per cohort (positive and uncertain labels), PTB-XL signal-quality annotations, decoder checks, Challenge 2011 counts |
| `results/r01b` | Age and sex of each cohort |
| `results/r03` | Training: one row per run (`training_runs.csv`), epoch-by-epoch history, validation thresholds, status and worker logs |
| `results/r05_headers` | Format properties of the Georgia headers (no labels) |
| `results/r06_internal` | Statistics on the Chapman-Shaoxing test records and PTB-XL fold 10: all metrics with intervals (`metrics_all.csv`), contrasts between arms, corruption batteries, calibration, confusion counts, curves, lead weights, explanation tests, adaptation analysis, label and quality sensitivity, secondary tests, and `freeze.json` |
| `results/r04` | Metrics per run and target on the clean test data, and detection of the corrupted leads |
| `results/r05` | Georgia: records at each selection step, label counts, decoder check, metrics per run and target |
| `results/r06` | Final statistics: the tables of `r06_internal` with the Georgia results added. The manuscript uses these tables |

## Citation and licence

See `CITATION.cff`. Code is released under the MIT licence (`LICENSE`). The data sets keep their own licences; the
tables here contain derived quantities only.
