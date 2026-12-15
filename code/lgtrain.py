"""Worker: python lgtrain.py <device> <shard> <n_shards> <data_dir> <ckpt_dir> <deadline_unix> <smoke 0|1>"""
import os, sys, time, json, hashlib, traceback
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
import numpy as np, torch
import lglib as L

torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
device, shard, n, data_dir, ckpt, deadline, smoke = torch.device(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), float(sys.argv[6]), sys.argv[7] == "1"
Y = np.load(data_dir / "chapman_y.npy"); part = np.load(data_dir / "chapman_split.npy")   # 0 train, 1 validation, 2 test, -1 removed duplicate
tr, va = L.split_rows(Y, part, smoke); EPOCHS = 2 if smoke else 600
assert (part[tr] == 0).all() and (part[va] == 1).all()
runs = L.run_list(smoke)
hashes = json.loads(Path(os.environ["LG_DATA_FILES"]).read_text())
rows = hashlib.sha256(tr.astype(np.int64).tobytes() + va.astype(np.int64).tobytes() + Y[np.r_[tr, va]].tobytes()).hexdigest()
cache = {}; accepted = []


def accept(name):      # runs this worker trained or verified (configuration, data, mode, code, files); only these are reported
    accepted.append(name); t = ckpt / f"accepted_{shard}.tmp"; t.write_text(json.dumps(accepted)); os.replace(t, ckpt / f"accepted_{shard}.json")


def key(fs): return dict(array=hashes[f"chapman_{fs}.npy"]["sha256"], rows=rows, mode="smoke" if smoke else "production")


def data(fs):
    if fs not in cache:
        cache.clear(); torch.cuda.empty_cache() if device.type == "cuda" else None
        X = np.load(data_dir / f"chapman_{fs}.npy", mmap_mode="r"); scale = 1.0 if X.dtype == np.float32 else 1000.0      # 500 Hz stays int16 on the device and is scaled per batch
        cache[fs] = dict(xtr=torch.as_tensor(np.asarray(X[tr])).to(device), ytr=torch.as_tensor(Y[tr], dtype=torch.float32, device=device),
                         xva=torch.as_tensor(np.asarray(X[va], dtype=np.float32) / np.float32(scale)), yva=Y[va], scale=scale, key=key(fs))
    return cache[fs]


bad = 0
for r in sorted(runs[shard::n], key=lambda r: r["fs"]):
    try:
        if L.finished(ckpt / r["name"], L.config_key(r, dict(key=key(r["fs"])), EPOCHS)): accept(r["name"]); print("PRESENT", r["name"], flush=True); continue
        if time.time() > deadline: print("DEADLINE", r["name"], flush=True); continue
        if L.train_run(r, data(r["fs"]), ckpt / r["name"], device, max_epochs=EPOCHS, deadline=deadline, log=lambda s: print(s, flush=True)): accept(r["name"])
        if device.type == "cuda": print(f"gpu peak {torch.cuda.max_memory_allocated(device) / 1e9:.2f} GB", flush=True); torch.cuda.reset_peak_memory_stats(device)
    except Exception:
        bad += 1; traceback.print_exc(); sys.stderr.flush()
sys.exit(1 if bad else 0)
