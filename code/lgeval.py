"""Evaluation shared by notebooks 04 (Chapman, PTB-XL) and 05 (Georgia): predictions, lead weights, corruption detection, explanations."""
import json, re, hashlib
from pathlib import Path
import numpy as np, torch
from scipy.stats import rankdata
import lglib as L

REAL_DRAWS = L.DRAWS[:5]
FIELDS = ["weight_before", "weight_after", "weight_falls", "log_ratio", "c_before", "c_after", "weight_moved"]


def run_source(source, ns):
    """Run the code cells of a source file one after the other in the notebook. The hash of the file that is run is printed and kept in ns["SOURCE_SHA256"]."""
    raw = Path(source).read_bytes(); text = raw.decode("utf8").replace("\r\n", "\n"); ns["SOURCE_SHA256"] = hashlib.sha256(raw).hexdigest();      # the bytes that are run are the bytes that are hashed
    print(Path(source).name, ns["SOURCE_SHA256"], flush=True); k = 0
    for q in re.split(r"(?m)^# %%", text)[1:]:
        head, _, body = q.partition("\n")
        if "[markdown]" in head: continue
        k += 1; line = text[:text.index(body)].count("\n"); print(f"--- cell {k}", flush=True); exec(compile("\n" * line + body, str(source), "exec"), ns)


def target_metrics(y, p, thr):
    """Per-target metrics as in lglib, with F1 undefined (not zero) when there is neither a positive record nor a positive prediction."""
    rows = L.target_metrics(y, p, thr)
    for r in rows:
        if r["tp"] + r["fp"] + r["fn"] == 0: r["f1"] = np.nan
    return rows


def mounted(root_name):
    """Is a folder kept by an earlier kernel attached, whatever it contains?"""
    import glob
    return bool(glob.glob(f"/kaggle/input/**/{root_name}", recursive=True))


def check_files(folder, listed, skip=()):
    """The folder holds exactly the listed files, and their hashes agree (`skip`: name endings of large arrays that are not read and not hashed)."""
    here = {p.relative_to(folder).as_posix() for p in Path(folder).rglob("*") if p.is_file()}; assert here == set(listed), ("files and list differ", sorted(here ^ set(listed)))
    for f, v in listed.items(): assert f.endswith(tuple(skip)) or L.sha256(Path(folder) / f) == v["sha256"], ("a file was changed", f)


def freeze(root, extra):
    """Everything that could change the Georgia result: all Python sources (libraries and notebook sources), the plan, run list, thresholds, data and prediction lists."""
    files = sorted(Path(root).glob("*.py")) + [Path(root) / f for f in extra]; return {p.relative_to(root).as_posix(): L.sha256(p) for p in files}


def verify_freeze(root, path, amended=()):
    """Hashes of the freeze file still hold. `amended`: files corrected after the freeze, each recorded in section 10 of the plan. Returns the freeze record and the changed files."""
    fz = json.loads(Path(path).read_text()); new = {p.name for p in Path(root).glob("*.py")} - set(fz["files"]); changed = [f for f, h in fz["files"].items() if not (Path(root) / f).exists() or L.sha256(Path(root) / f) != h]
    assert set(changed) | new <= set(amended), ("changed after the freeze", changed, sorted(new)); return fz, changed


def lead_ranking(score, mask):
    """AUROC and average precision of a lead-level score for a binary lead mask (all leads of all ECGs pooled)."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    y = np.asarray(mask).ravel(); s = np.asarray(score, float).ravel()
    return (np.nan, np.nan) if y.all() or not y.any() else (float(roc_auc_score(y, s)), float(average_precision_score(y, s)))


def battery(models, x, conditions, draws, maker, device):
    """Every model on every corrupted copy. models: {name: model}. Returns
    P [model, condition, draw, ecg, 7]; W [model, condition, draw, ecg, FIELDS]: mean weight of the corrupted leads before and after, whether that mean falls (0/1),
    log(after / before) if both exceed 1e-6, mean c before and after, and half the summed absolute weight change over the 12 leads. NaN if no lead was corrupted or the model has no weights;
    fall and ratio are also NaN when all 12 leads are corrupted, because the mean weight is then always 1/12.
    Detection rows: lead-level AUROC and AP of c for the corrupted leads. Arm reversal has no random part: computed once and copied to the other draws."""
    names = list(models); n = len(x)
    P = np.zeros((len(names), len(conditions), len(draws), n, 7), np.float32); W = np.full((len(names), len(conditions), len(draws), n, len(FIELDS)), np.nan, np.float32); det = []
    xt = torch.as_tensor(x).to(device)
    clean = {k: L.predict(m, xt, details=True) for k, m in models.items() if hasattr(m, "weights")}
    for a, cond in enumerate(conditions):
        for b, d in enumerate(draws):
            if cond == "arm_reversal" and b: P[:, a, b] = P[:, a, 0]; W[:, a, b] = W[:, a, 0]; continue
            xx, mask = maker(x, cond, d); t = torch.as_tensor(xx).to(device); k = mask.sum(1)
            for i, name in enumerate(names):
                if name not in clean:
                    P[i, a, b] = L.predict(models[name], t); continue
                p, c, w, _ = L.predict(models[name], t, details=True); P[i, a, b] = p; _, c0, w0, _ = clean[name]
                avg = lambda v: np.where(k > 0, (v * mask).sum(1) / np.maximum(k, 1), np.nan); wb, wa = avg(w0), avg(w); some = (k > 0) & (k < 12)
                W[i, a, b] = np.stack([wb, wa, np.where(some, wa < wb, np.nan), np.where(some & (wa > 1e-6) & (wb > 1e-6), np.log(np.maximum(wa, 1e-6) / np.maximum(wb, 1e-6)), np.nan), avg(c0), avg(c), np.where(k > 0, 0.5 * np.abs(w - w0).sum(1), np.nan)], 1)
                au, ap = lead_ranking(c, mask); au_w, _ = lead_ranking(-w, mask)
                det.append(dict(name=name, condition=cond, draw=d, corrupted_share=float(mask.mean()), auroc_c=au, ap_c=ap, auroc_low_weight=au_w))
        print("battery", cond, flush=True)
    return P, W, det


def clean_details(models, x, device):
    """Clean probabilities for all models; c, w, alpha and gate-off probabilities where the model has lead weights."""
    xt = torch.as_tensor(x).to(device); out = {}
    for k, m in models.items():
        if hasattr(m, "weights"):
            p, c, w, a = L.predict(m, xt, details=True); out[k] = dict(p=p.astype(np.float32), c=c, w=w, a=a)
            if m.weights.arm != "attention": out[k]["p_gate_off"] = L.predict(m, xt, gate_off=True).astype(np.float32)
        else: out[k] = dict(p=L.predict(m, xt).astype(np.float32))
    return out


# ------------------------------------------------------------------ explanations
def grad_scores(model, x, target, steps=32, batch=64):
    """Lead scores [method, ecg, 12] for a list of target indices (one per ECG), computed on the logit.
    Methods: gradient x input (absolute, signed), integrated gradients from a zero baseline (absolute, signed)."""
    model.eval(); dev = next(model.parameters()).device; out = []
    for p in model.parameters(): p.requires_grad_(False)
    for s in range(0, len(x), batch):
        xb = torch.as_tensor(x[s:s + batch]).to(dev).float(); tb = torch.as_tensor(target[s:s + batch]).to(dev); r = torch.arange(len(xb), device=dev)
        def grad(z):
            z = z.detach().requires_grad_(True); return torch.autograd.grad(model(z)[0][r, tb].sum(), z)[0]
        gi = grad(xb) * xb; ig = torch.zeros_like(xb)
        for k in range(steps): ig += grad(xb * ((k + 0.5) / steps)) / steps
        ig = ig * xb; out.append(torch.stack([gi.abs().mean(2), gi.mean(2), ig.abs().mean(2), ig.mean(2)]).cpu().numpy())
    return np.concatenate(out, 1)


METHODS = ["gradxinput_abs", "gradxinput_signed", "intgrad_abs", "intgrad_signed", "aggregation_weight", "attention"]


def all_scores(model, x, target):
    g = grad_scores(model, x, target); _, _, w, a = L.predict(model, x, details=True, amp=False)
    return np.concatenate([g, w[None], a[None]])


def replacement(x, kind, target, pools, xtrain, noise, seed, fs=100):
    """Signals that replace each lead: zero, the same lead of a random training ECG without the target, or the same lead with real em noise added at -6 dB (the signal stays underneath)."""
    if kind == "zero": return np.zeros_like(x)
    rng = np.random.default_rng(seed)
    if kind == "donor":
        return np.stack([np.stack([xtrain[rng.choice(pools[j]), l] for l in range(12)]) for j in target]).astype(np.float32)
    return L.realistic(x, "em_12_-6", seed, noise, fs)[0]


def deletion_drops(model, x, target, rep):
    """Fall in the target probability when one lead is replaced: [ecg, 12]."""
    r = np.arange(len(x)); base = L.predict(model, x, amp=False)[r, target]; out = np.zeros((len(x), 12), np.float32)
    for l in range(12):
        z = x.copy(); z[:, l] = rep[:, l]; out[:, l] = base - L.predict(model, z, amp=False)[r, target]
    return out


def unit_ranks(a):
    """Centred ranks of the 12 lead scores with unit length, so that a product summed over leads is Spearman's correlation; NaN if all 12 scores are equal."""
    r = rankdata(a, axis=-1); r = r - r.mean(-1, keepdims=True); d = np.sqrt((r ** 2).sum(-1, keepdims=True)); return np.where(d > 0, r / np.where(d > 0, d, 1), np.nan)


def top_lead_drop(drop, score):
    """Fall in probability for the top-ranked lead; leads that share the top score count equally. drop, score: [..., 12]."""
    t = score == score.max(-1, keepdims=True); return (drop * t).sum(-1) / t.sum(-1)


def reinitialise(model, run, seed, parts):
    """Copy of a trained model in which the named parts carry fresh random weights (cascading randomisation)."""
    torch.manual_seed(seed); new = L.make_model(run); state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; rnd = new.state_dict()
    for k in state:
        if any(k.startswith(p) for p in parts): state[k] = rnd[k].clone()
    new.load_state_dict(state); return new.to(next(model.parameters()).device).eval()


def quality_indices(x, fs=100):
    """Two simple signal indices per lead: high-frequency residual (RMS of the second difference / RMS of the lead) and baseline power share below 0.5 Hz."""
    x = np.asarray(x, np.float32); z = x - x.mean(-1, keepdims=True); rms = np.sqrt((z ** 2).mean(-1)); hf = np.sqrt((np.diff(z, 2, axis=-1) ** 2).mean(-1)) / np.maximum(rms, 1e-6)
    F = np.abs(np.fft.rfft(z, axis=-1)) ** 2; f = np.fft.rfftfreq(x.shape[-1], 1 / fs); base = F[..., (f > 0) & (f < 0.5)].sum(-1) / np.maximum(F[..., f > 0].sum(-1), 1e-12)
    return hf, base, rms
