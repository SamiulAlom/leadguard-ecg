# %% [markdown]
# RUNTIME: GPU T4 (x2 on Kaggle) - do NOT pick High-RAM
#
# Notebook 03: all training runs of analysis_plan.md section 2 (blocks T1-T6). Selection uses Chapman validation records only; no test record is
# read. Finished runs are verified and skipped, interrupted runs continue, so the notebook can be started again with the earlier output attached.
# %%
import os, sys, json, time, shutil, subprocess, glob
from pathlib import Path
import textwrap, tempfile, numpy as np, pandas as pd, torch
ROOT = Path(os.environ.get("PAPER_ROOT", ".")).resolve(); sys.path.insert(0, str(ROOT)); import lglib as L
SMOKE_TEST = False   # True: 1% of the data, 2 epochs, one run per model type, CPU
HOURS = 10.5; T0 = time.time()
OUT = ROOT / ("outputs/r02" if SMOKE_TEST else "outputs/r03"); OUT.mkdir(parents=True, exist_ok=True); CK = ROOT / ("lgckpt_smoke" if SMOKE_TEST else "lgckpt"); CK.mkdir(exist_ok=True)
DATA = L.find_kept("lgdata", "chapman_split.npy"); FILES = ROOT / "prior_outputs/r01/data_files.json"
want = json.loads(FILES.read_text())
for f in ("chapman_100.npy", "chapman_500.npy", "chapman_y.npy", "chapman_split.npy"): assert L.sha256(DATA / f) == want[f]["sha256"], f
print("data verified", DATA, "torch", torch.__version__, "GPUs", torch.cuda.device_count())
# %%
runs = L.run_list(SMOKE_TEST); names = [r["name"] for r in runs]; print("planned runs", len(runs), pd.Series([r["block"] for r in runs]).value_counts().to_dict())
if not SMOKE_TEST:      # continue from an earlier session if one is attached
    old = [Path(p) for p in glob.glob("/kaggle/input/**/lgckpt/*", recursive=True) if Path(p).name in names]; assert len({p.name for p in old}) == len(old), "two copies of one run are attached"
    for d in old:
        t = CK / ("_copy_" + d.name); shutil.rmtree(t, ignore_errors=True)
        if (d / "complete.json").exists() and not L.intact(d): print("not restored, files missing or changed:", d.name); continue
        if not (CK / d.name).exists(): shutil.copytree(d, t); assert all(L.sha256(q) == L.sha256(t / q.name) for q in d.iterdir()), d.name; t.rename(CK / d.name)      # complete copy or none; the worker verifies configuration, data, code and file hashes before it reuses anything
    print("runs found from an earlier session:", len(old), "finished:", sum((CK / d.name / "complete.json").exists() for d in old))
if SMOKE_TEST: jobs = [("cpu", 0, 1)]
else:                   # one worker per GPU: no two runs share device memory
    n = torch.cuda.device_count(); assert n >= 1, "a T4 GPU is required"; jobs = [(f"cuda:{k}", k, n) for k in range(n)]
for f in CK.glob("accepted_*"): f.unlink()      # only runs accepted by the workers of this session are reported
procs = []
for dev, k, n in jobs:
    log = open(OUT / f"worker_{k}.log", "w")
    procs.append((k, log, subprocess.Popen([sys.executable, str(ROOT / "lgtrain.py"), dev, str(k), str(n), str(DATA), str(CK), str(T0 + HOURS * 3600), "1" if SMOKE_TEST else "0"], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                 env={**os.environ, "OMP_NUM_THREADS": "1" if len(jobs) > 1 else "4", "PYTHONPATH": str(ROOT), "LG_DATA_FILES": str(FILES)})))
last = -1
while any(p.poll() is None for _, _, p in procs):
    if time.time() > T0 + (HOURS + 0.5) * 3600:      # workers stop by themselves after the epoch in which the deadline falls; one that does not is ended and its runs stay unfinished
        for k, _, p in procs:
            if p.poll() is None: print("worker", k, "stopped: no answer 30 min after the deadline"); p.kill(); p.wait()
        break
    time.sleep(20); done = len(list(CK.glob("*/complete.json")))
    if done != last: print(f"{(time.time()-T0)/60:.0f} min: {done} runs finished", flush=True); last = done
for k, log, p in procs: log.close(); print("worker", k, "exit", p.returncode, "|", (OUT / f"worker_{k}.log").read_text()[-900:])
# %%
good = {n for f in CK.glob("accepted_*.json") for n in json.loads(f.read_text())}; good = {n for n in good if L.intact(CK / n)}
res = pd.DataFrame([{k: v for k, v in json.loads((CK / n / "complete.json").read_text()).items() if k != "key"} for n in names if n in good]); miss = [n for n in names if n not in good]
bad = [k for k, _, p in procs if p.returncode != 0]; complete = not miss and not bad
json.dump(dict(complete=complete, planned=len(names), finished=len(res), missing=miss, workers_with_errors=bad, gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", torch=torch.__version__, hours=round((time.time() - T0) / 3600, 2)), open(OUT / "training_status.json", "w"), indent=1)
# The table name says whether the planned set is complete; notebook 04 accepts only training_runs.csv
tag = "" if complete else "_PARTIAL"; t = {"training_status.json": "Planned, finished and missing runs"}
if len(res):
    res.to_csv(OUT / f"training_runs{tag}.csv", index=False); t[f"training_runs{tag}.csv"] = "One row per training run: protocol, best epoch, epochs run, validation AP, checkpoint hash"
    pd.concat([pd.read_csv(CK / n / "history.csv").assign(name=n) for n in res.name]).to_csv(OUT / f"training_history{tag}.csv", index=False); t[f"training_history{tag}.csv"] = "Losses, validation macro AP and learning rate per epoch and run"
    pd.DataFrame([{"name": n, **dict(zip(L.SHORT, np.load(CK / n / "val.npz")["thresholds"]))} for n in res.name]).to_csv(OUT / f"validation_thresholds{tag}.csv", index=False); t[f"validation_thresholds{tag}.csv"] = "Validation F1 thresholds per run and target"
t.update({f"worker_{k}.log": "Training log of one worker" for k, _, _ in procs}); nbn = "02_smoke_CPU.ipynb" if SMOKE_TEST else "03_training_T4.ipynb"
(ROOT / "outputs/MANIFEST.md").write_text("\n".join(["| file | notebook | cell | description |", "|---|---|---|---|"] + [f"| {OUT.name}/{f} | {nbn} | 4 | {d} |" for f, d in t.items()]) + "\n")
print("COMPLETE" if complete else "INCOMPLETE: run again with this output attached", len(res), "of", len(names), "missing", miss[:5], "worker errors", bad)
if len(res): print(res.groupby(["block", "kind", "arm", "fs", "lam", "rule"]).agg(n=("seed", "size"), val_ap=("best_validation_ap", "mean"), epochs=("epochs_run", "max"), cap=("hit_cap", "sum"), skipped=("skipped_steps", "sum"), sec=("seconds", "mean")).round(4).to_string())
# %%
if SMOKE_TEST:
    assert complete, "smoke test: not every configuration finished"; cpu = torch.device("cpu"); part = np.load(DATA / "chapman_split.npy"); Y = np.load(DATA / "chapman_y.npy"); tr, va = L.split_rows(Y, part, True); arr = {fs: np.load(DATA / f"chapman_{fs}.npy", mmap_mode="r") for fs in (100, 500)}
    thr = L.read_thresholds(OUT / "validation_thresholds.csv")
    for r in runs:      # every saved model, reloaded, gives the validation predictions and decisions stored when it was selected
        v = np.load(CK / r["name"] / "val.npz"); m = L.load_run(CK, r["name"], cpu); x = torch.as_tensor(np.asarray(arr[r["fs"]][va], dtype=np.float32) / np.float32(1 if r["fs"] == 100 else 1000)); p = L.predict(m, x); t = thr.loc[r["name"]].to_numpy()
        assert np.allclose(p, v["p"], atol=1e-6) and p.dtype == v["p"].dtype == t.dtype == np.float32 and np.array_equal(t, v["thresholds"]) and np.array_equal(v["p"] >= t, v["p"] >= v["thresholds"]) and np.array_equal(p >= t, v["p"] >= v["thresholds"]), r["name"]
        if hasattr(m, "weights"): q = L.predict(m, x, details=True); assert np.allclose(q[2].sum(1), 1, atol=1e-4) and np.array_equal(p, q[0])
    # an interrupted run continues to exactly the same result
    d = dict(xtr=torch.as_tensor(np.asarray(arr[100][tr])), ytr=torch.as_tensor(Y[tr], dtype=torch.float32), xva=torch.as_tensor(np.asarray(arr[100][va])), yva=Y[va], scale=1.0, key="resume test"); r = next(q for q in runs if q["arm"] == "gate_aux" and q["kind"] == "shared_early")
    with tempfile.TemporaryDirectory() as tmp:
        A, B = Path(tmp) / "a", Path(tmp) / "b"; L.train_run(r, d, A, cpu, max_epochs=6); assert L.train_run(r, d, B, cpu, max_epochs=6, pause_after=3) is None and torch.load(B / "state.pt", weights_only=False)["st"]["epoch"] == 3; L.train_run(r, d, B, cpu, max_epochs=6)
        assert (A / "history.csv").read_text() == (B / "history.csv").read_text() and all(np.array_equal(np.load(A / "val.npz")[k], np.load(B / "val.npz")[k]) for k in ("p", "thresholds")); sa, sb = [torch.load(k / "best.pt", weights_only=True)["state"] for k in (A, B)]; assert all(torch.equal(sa[k], sb[k]) for k in sa)
        try: L.train_run(r, d, B, cpu, max_epochs=8); raise SystemExit("a run with another epoch limit was reused")
        except AssertionError: pass
    print("reload and resume checks passed")
    # the submitted training loop, taken from its own source file, and the new loop: same initial tensors, then one epoch on the same 300 training records
    arch = ROOT / "data/raw/drive/LeadGuard/revision_20261014"; src = (arch / "scripts/controlled_training.py").read_text(); ns = dict(DEVICE=cpu, np=np, TX=torch.as_tensor(np.asarray(arr[100][np.flatnonzero(part == 0)[:300]])), TY=torch.as_tensor(Y[np.flatnonzero(part == 0)[:300]], dtype=torch.float32), seed=17, epoch=1)
    exec((arch / "scripts/recovered_models.py").read_text(), ns); exec(src[src.index("class ControlledLead"):src.index("training_config=")], ns); exec(src[src.index("positive=TY.sum(0)"):src.index("TRAIN_SUMMARY=[]")], ns)
    step = textwrap.dedent(src[src.index("            torch.manual_seed(seed*10000+epoch)"):src.index("            vp=predict(model")])
    ren = lambda k: k.replace("shared_lead_encoder", "encoder").replace("attention_head", "weights.attention_head").replace("corruption_head", "weights.corruption_head")      # archived names -> new names
    for old_arm, arm in (("attention_only", "attention"), ("gate_no_aux", "gate"), ("gate_aux_0.2", "gate_aux")):
        run = next(q for q in L.run_list() if q["arm"] == arm and q["seed"] == 17 and q["block"] == "T1"); torch.manual_seed(17); start = L.initial_state(run); torch.manual_seed(17); first = {k: v.clone() for k, v in ns["ControlledLead"]("attention_only").state_dict().items()}
        assert {ren(k) for k in first} == set(start) and all(torch.equal(v, start[ren(k)]) for k, v in first.items()), "initial tensors differ"
        ns.update(arm=old_arm, model=ns["ControlledLead"](old_arm)); ns["model"].load_state_dict(first); ns["optimizer"] = torch.optim.AdamW(ns["model"].parameters(), lr=.001, weight_decay=.0001); ns["scaler"] = torch.amp.GradScaler("cuda", enabled=False)
        seen = {"old": [], "new": []}; old_aug, new_aug = ns["augment_train"], L.augment_train      # every shuffled batch, its mask and the parameters before its update
        def spy(tag, fn, model):
            def call(*a, **k): o = fn(*a, **k); seen[tag].append((o[0].clone(), o[1].clone(), {q: v.clone() for q, v in model.state_dict().items()})); return o
            return call
        aux = {"old": [], "new": []}; old_q = ns["quality_criterion"]      # what reaches the corruption loss in every batch
        def spy_q(tag, fn):
            def call(u, m): o = fn(u, m); aux[tag].append((u.detach().clone(), m.detach().clone().float(), float(o))); return o
            return call
        ns["augment_train"] = spy("old", old_aug, ns["model"]); ns["quality_criterion"] = spy_q("old", old_q); exec(step, ns); ns["augment_train"], ns["quality_criterion"] = old_aug, old_q
        new = L.make_model(run); new.load_state_dict(start); old = ns["ControlledLead"](old_arm); old.load_state_dict(first); xb = ns["TX"][:128]      # first batch: corrupted signal, mask, logits and corruption scores
        a_, b_ = ns["augment_train"](xb, torch.Generator().manual_seed(5)), L.augment_train(xb, torch.Generator().manual_seed(5), 100, L.PROTOCOL["corruption_probability"]); assert torch.equal(a_[0], b_[0]) and torch.equal(a_[1].float(), b_[1].float()) and a_[1].sum() > 0
        torch.manual_seed(6); la, ua = old(a_[0]); torch.manual_seed(6); lb, ub = new(b_[0]); crit, qcrit = L.losses(ns["TY"], cpu); assert torch.allclose(la, lb, atol=1e-6) and torch.allclose(ua, ub, atol=1e-6) and abs(float(ns["criterion"](la, ns["TY"][:128]) - crit(lb, ns["TY"][:128]))) < 1e-6 and abs(float(ns["quality_criterion"](ua, a_[1]) - qcrit(ub, b_[1]))) < 1e-6, arm
        new.load_state_dict(start); opt = torch.optim.AdamW(new.parameters(), lr=L.PROTOCOL["lr"], weight_decay=L.PROTOCOL["weight_decay"]); L.augment_train = spy("new", new_aug, new); mean, _ = L.train_epoch(new, opt, torch.amp.GradScaler("cuda", enabled=False), ns["TX"], ns["TY"], 1.0, run, crit, spy_q("new", qcrit), 1); L.augment_train = new_aug
        assert len(seen["old"]) == len(seen["new"]) == 3 and all(torch.equal(o[0], q[0]) and torch.equal(o[1].float(), q[1].float()) for o, q in zip(seen["old"], seen["new"])), (arm, "shuffled batches or masks differ"); assert len(aux["old"]) == len(aux["new"]) == 3 and all(torch.equal(o[1], q[1]) and float((o[0] - q[0]).abs().max()) < 1e-5 and abs(o[2] - q[2]) < 1e-5 for o, q in zip(aux["old"], aux["new"])), (arm, "corruption loss differs"); assert all(float((v.float() - seen["new"][1][2][ren(k)].float()).abs().max()) < 1e-6 for k, v in seen["old"][1][2].items()), (arm, "parameters after the first update differ")
        now = new.state_dict(); gap = max(float((v.float() - now[ren(k)].float()).abs().max()) for k, v in ns["model"].state_dict().items()); moved = max(float((now[k].float() - start[k].float()).abs().max()) for k in start); print(arm, "loss", np.mean(ns["losses"]), mean[0], "largest parameter difference", gap, "largest change in the epoch", moved); assert abs(np.mean(ns["losses"]) - mean[0]) < 1e-5 and gap < 1e-5 and moved > 1e-3, arm
    print("one training epoch equals the submitted code for all three arms")
    # the nine submitted checkpoints give the submitted validation AP in the new code
    rows = []; va = np.flatnonzero(part == 1); xv = np.asarray(arr[100][va])
    for f in sorted((arch / "runs").glob("controlled_*/best.pt")):
        arm = "attention" if "attention_only" in f.parent.name else "gate_aux" if "gate_aux" in f.parent.name else "gate"; c = torch.load(f, map_location="cpu", weights_only=False); m = L.SharedEarly(arm); m.load_state_dict({ren(k): v for k, v in c["model_state_dict"].items()})
        rows.append(dict(run=f.parent.name, submitted=json.loads((f.parent / "complete.json").read_text())["best_validation_ap"], recomputed=float(L.ap_vector(Y[va], L.predict(m, xv)).mean()))); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "submitted_checkpoint_parity.csv", index=False); man = ROOT / "outputs/MANIFEST.md"; man.write_text(man.read_text() + f"| {OUT.name}/submitted_checkpoint_parity.csv | {nbn} | 5 | Validation AP of the submitted checkpoints in the new code vs the submitted value |\n")
    assert len(rows) == 9 and all(abs(r["submitted"] - r["recomputed"]) < 2e-3 for r in rows); print("SMOKE TEST PASSED")
