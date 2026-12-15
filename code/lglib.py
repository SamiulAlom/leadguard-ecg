"""Shared code for the LeadGuard experiments: models, corruptions, training, metrics and bootstrap."""
import hashlib, json, os, time, random
from pathlib import Path
import numpy as np
import torch
from torch import nn

TARGETS = ["sinus_bradycardia", "atrial_fibrillation", "sinus_tachycardia", "first_degree_av_block",
           "nonspecific_iv_conduction", "low_qrs_voltage", "q_wave_abnormality"]
SHORT = ["SB", "AF", "ST", "AVB1", "IVCD", "LQRSV", "Q-wave"]
SNOMED = ["426177001", "164889003", "427084000", "270492004", "698252002", "251146004", "164917005"]
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SEEDS10 = [17, 29, 41, 53, 67, 79, 97, 113, 131, 149]
SEEDS5 = SEEDS10[:5]
ARMS = ["attention", "gate", "gate_aux"]
STRESS = ["missing_1", "missing_3", "missing_6", "lead_noise", "lead_attenuation", "baseline_wander"]
DRAWS = list(range(31415, 31425))

# Codes that make the absence of a target code uncertain (analysis_plan.md sections 7 and 10). For the Q-wave target these are the named
# infarction codes; PTB-XL subendocardial-injury codes (INJ..) are not included.
MI_SNOMED = {"164865005", "57054005", "54329005", "164867002"}
UNCERTAIN_SNOMED = [{"426627000", "74615001"}, {"164890007", "195080001"},
                    {"426761007", "67198005", "713422000", "251166008", "233897008"},
                    {"164947007", "195042002", "426183003", "54016002", "27885002", "233917008", "204384007"},
                    {"6374002", "713427006", "59118001", "713426002", "164909002", "733534002", "251120003", "445118002",
                     "445211001", "74390002", "195060002", "82226007"}, set(), MI_SNOMED]
MI_SCP = {"IMI", "ASMI", "ILMI", "AMI", "ALMI", "LMI", "IPLMI", "IPMI", "PMI"}
UNCERTAIN_SCP = [set(), {"AFLT"}, {"SVTAC", "PSVT"}, {"LPR", "2AVB", "3AVB"},
                 {"CRBBB", "CLBBB", "IRBBB", "ILBBB", "LAFB", "LPFB", "WPW"}, set(), MI_SCP]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ models
def stem_args(fs):
    """First convolution: 150 ms span and 20 ms step at either sampling rate."""
    return {100: dict(kernel_size=15, stride=2, padding=7), 500: dict(kernel_size=75, stride=10, padding=37)}[fs]


class ResidualBlock1D(nn.Module):
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.convolutions = nn.Sequential(nn.Conv1d(a, b, 7, stride, 3, bias=False), nn.BatchNorm1d(b), nn.ReLU(inplace=True),
                                          nn.Conv1d(b, b, 7, 1, 3, bias=False), nn.BatchNorm1d(b))
        self.shortcut = nn.Identity() if a == b and stride == 1 else nn.Sequential(nn.Conv1d(a, b, 1, stride, bias=False), nn.BatchNorm1d(b))
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.activation(self.convolutions(x) + self.shortcut(x))


def trunk():
    R = ResidualBlock1D
    return nn.Sequential(R(32, 32), R(32, 32), R(32, 64, 2), R(64, 64), R(64, 128, 2), R(128, 128), R(128, 256, 2), R(256, 256))


def lead_encoder(fs):
    return nn.Sequential(nn.Conv1d(1, 16, bias=False, **stem_args(fs)), nn.BatchNorm1d(16), nn.ReLU(inplace=True),
                         nn.Conv1d(16, 32, 7, 2, 3, bias=False), nn.BatchNorm1d(32), nn.ReLU(inplace=True))


class LeadWeights(nn.Module):
    """Attention alpha, corruption score c and the final normalised weights w."""
    def __init__(self, dim, arm):
        super().__init__()
        self.arm = arm
        self.attention_head = nn.Linear(dim, 1)
        self.corruption_head = nn.Sequential(nn.Linear(dim, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, h, gate_off=False):
        a = torch.softmax(self.attention_head(h).squeeze(-1), dim=1)
        u = self.corruption_head(h).squeeze(-1).float()
        w = a if self.arm == "attention" or gate_off else a * (1 - torch.sigmoid(u))
        return w / w.sum(1, keepdim=True).clamp_min(1e-6), u, a


class SharedEarly(nn.Module):
    """LeadGuard: one encoder for all leads, temporal average pooling, then weighted lead fusion."""
    def __init__(self, arm="attention", fs=100):
        super().__init__()
        self.encoder = lead_encoder(fs)
        self.lead_identity = nn.Parameter(torch.zeros(1, 12, 32)); nn.init.normal_(self.lead_identity, 0.0, 0.02)
        self.weights = LeadWeights(32, arm)
        self.classifier = nn.Sequential(nn.Linear(32, 128), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(128, 7))

    def forward(self, x, details=False, gate_off=False):
        b, l, t = x.shape
        h = self.encoder(x.reshape(b * l, 1, t)).mean(-1).reshape(b, l, -1) + self.lead_identity
        w, u, a = self.weights(h, gate_off)
        y = self.classifier((h * w.unsqueeze(-1)).sum(1))
        return (y, u, w, a) if details else (y, u)


class SharedLate(nn.Module):
    """Same encoder and weights, but the leads are fused as time-resolved maps and pooled after a residual trunk."""
    def __init__(self, arm="attention", fs=100):
        super().__init__()
        self.encoder = lead_encoder(fs)
        self.lead_identity = nn.Parameter(torch.zeros(1, 12, 32)); nn.init.normal_(self.lead_identity, 0.0, 0.02)
        self.weights = LeadWeights(32, arm)
        self.trunk = trunk(); self.classifier = nn.Linear(256, 7)

    def forward(self, x, details=False, gate_off=False):
        b, l, t = x.shape
        f = self.encoder(x.reshape(b * l, 1, t)); f = f.reshape(b, l, f.shape[1], f.shape[2]) + self.lead_identity.unsqueeze(-1)
        w, u, a = self.weights(f.mean(-1), gate_off)
        y = self.classifier(self.trunk((f * w[:, :, None, None]).sum(1)).mean(-1))
        return (y, u, w, a) if details else (y, u)


class JointEarly(nn.Module):
    """All leads enter the first convolution together; temporal average pooling after two convolutions."""
    def __init__(self, arm=None, fs=100):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv1d(12, 16, bias=False, **stem_args(fs)), nn.BatchNorm1d(16), nn.ReLU(inplace=True),
                                     nn.Conv1d(16, 32, 7, 2, 3, bias=False), nn.BatchNorm1d(32), nn.ReLU(inplace=True))
        self.classifier = nn.Sequential(nn.Linear(32, 128), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(128, 7))

    def forward(self, x):
        return self.classifier(self.encoder(x).mean(-1)), None


class JointLate(nn.Module):
    """The 12-lead residual network of the submitted paper (B1 architecture)."""
    def __init__(self, arm=None, fs=100):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(12, 32, bias=False, **stem_args(fs)), nn.BatchNorm1d(32), nn.ReLU(inplace=True), nn.MaxPool1d(3, 2, 1))
        self.trunk = trunk(); self.classifier = nn.Linear(256, 7)

    def forward(self, x):
        return self.classifier(self.trunk(self.stem(x)).mean(-1)), None


class DeepPerLead(nn.Module):
    """Residual trunk on every lead separately; leads meet only after temporal pooling."""
    def __init__(self, arm="attention", fs=100):
        super().__init__()
        self.encoder = nn.Sequential(lead_encoder(fs), trunk())
        self.lead_identity = nn.Parameter(torch.zeros(1, 12, 256)); nn.init.normal_(self.lead_identity, 0.0, 0.02)
        self.weights = LeadWeights(256, arm); self.classifier = nn.Linear(256, 7)

    def forward(self, x, details=False, gate_off=False):
        b, l, t = x.shape
        h = self.encoder(x.reshape(b * l, 1, t)).mean(-1).reshape(b, l, -1) + self.lead_identity
        w, u, a = self.weights(h, gate_off)
        y = self.classifier((h * w.unsqueeze(-1)).sum(1))
        return (y, u, w, a) if details else (y, u)


KINDS = {"shared_early": SharedEarly, "shared_late": SharedLate, "joint_early": JointEarly, "joint_late": JointLate, "deep_per_lead": DeepPerLead}


def run_list(smoke=False):
    """Every training run of analysis_plan.md section 2, T1-T6, without duplicates; with smoke, one run per model type."""
    def r(block, kind, arm, fs, lam, seed, rule="extended"):
        return dict(block=block, kind=kind, arm=arm, fs=fs, lam=lam, seed=seed, rule=rule,
                    name=f"{kind}-{arm}-fs{fs}-lam{lam:g}-{rule}-s{seed}")
    runs = [r("T1", "shared_early", a, 100, 0.2 if a == "gate_aux" else 0.0, s) for s in SEEDS10 for a in ARMS]
    runs += [r("T4", "joint_late", "none", 100, 0.0, s) for s in SEEDS5]
    runs += [r("T2", "shared_early", a, 100, 0.2 if a == "gate_aux" else 0.0, s, "submitted") for s in SEEDS10[:3] for a in ARMS]
    runs += [r("T3", "shared_early", "gate_aux", 100, lam, s) for lam in (0.05, 0.1, 0.5, 1.0) for s in SEEDS5]
    runs += [r("T4", k, a, 100, 0.0, s) for k, a in (("shared_late", "attention"), ("joint_early", "none")) for s in SEEDS5]
    runs += [r("T4", k, a, 500, 0.0, s) for k, a in (("shared_early", "attention"), ("shared_late", "attention"), ("joint_early", "none"), ("joint_late", "none")) for s in SEEDS5]
    runs += [r("T6", "shared_late", a, 100, 0.2 if a == "gate_aux" else 0.0, s) for a in ("gate", "gate_aux") for s in SEEDS5]
    runs += [r("T5", "deep_per_lead", "attention", 100, 0.0, s) for s in SEEDS5]
    assert len({x["name"] for x in runs}) == len(runs)
    if smoke:
        seen = {}
        for x in runs:
            seen.setdefault((x["kind"], x["arm"], x["fs"]), x)
        runs = list(seen.values())
    return runs


# ------------------------------------------------------------------ corruption
def augment_train(x, g, fs, p):
    """Training corruption of the submitted protocol: one lead, four fault types, probability 0.70."""
    d = x.device; x = x.clone(); n, l, t = x.shape; rows = torch.arange(n, device=d)
    lead = torch.randint(l, (n,), device=d, generator=g); types = torch.randint(4, (n,), device=d, generator=g)
    active = torch.rand(n, device=d, generator=g) < p
    o = x[rows, lead].clone()
    noise = torch.randn((n, t), device=d, generator=g) * torch.clamp(o.std(1, keepdim=True) * 0.25, min=0.005)
    gain = 0.25 + 0.25 * torch.rand((n, 1), device=d, generator=g)
    phase = 2 * np.pi * torch.rand((n, 1), device=d, generator=g)
    freq = 0.1 + 0.4 * torch.rand((n, 1), device=d, generator=g)
    amp = 0.05 + 0.15 * torch.rand((n, 1), device=d, generator=g)
    wander = amp * torch.sin(2 * np.pi * freq * torch.arange(t, device=d)[None, :] / fs + phase)
    for k, v in enumerate([torch.zeros_like(o), o + noise, o * gain, o + wander]):
        use = active & (types == k); x[rows[use], lead[use]] = v[use]
    m = torch.zeros(n, l, device=d); m[rows[active], lead[active]] = 1
    return x, m


def stress(values, condition, seed, fs=100):
    """Submitted stress battery. Returns the corrupted copy and the mask of corrupted leads."""
    out = values.copy(); rng = np.random.default_rng(seed); n, l, t = out.shape; mask = np.zeros((n, l), bool)
    if condition.startswith("missing_"):
        k = int(condition.split("_")[1])
        for i in range(n):
            s = rng.choice(l, size=k, replace=False); out[i, s] = 0.0; mask[i, s] = True
        return out, mask
    time_s = np.arange(t, dtype=np.float32) / fs
    for i, j in enumerate(rng.integers(0, l, size=n)):
        mask[i, j] = True
        if condition == "lead_noise":
            out[i, j] += rng.normal(0, max(float(out[i, j].std()) * 0.25, 0.005), size=t).astype(np.float32)
        elif condition == "lead_attenuation":
            out[i, j] *= 0.35
        elif condition == "baseline_wander":
            out[i, j] += (0.2 * np.sin(2 * np.pi * 0.3 * time_s + rng.uniform(0, 2 * np.pi))).astype(np.float32)
        else:
            raise ValueError(condition)
    return out, mask


def realistic(values, condition, seed, noise, fs=100):
    """Faults absent from training. `noise` maps bw/em/ma to a [channel, time] array at `fs`.
    Conditions: '<bw|em|ma>_<leads>_<snr dB>', 'arm_reversal', 'contact_loss', 'saturation'."""
    out = values.copy(); rng = np.random.default_rng(seed); n, l, t = out.shape; mask = np.zeros((n, l), bool)
    if condition == "arm_reversal":                      # right and left arm electrodes exchanged
        out[:, 0] = -values[:, 0]; out[:, 1] = values[:, 2]; out[:, 2] = values[:, 1]; out[:, 3] = values[:, 4]; out[:, 4] = values[:, 3]
        mask[:, :5] = True
        return out, mask
    if condition in ("contact_loss", "saturation"):
        for i, j in enumerate(rng.integers(0, l, size=n)):
            mask[i, j] = True
            if condition == "saturation":
                lim = 0.25 * np.abs(out[i, j]).max(); out[i, j] = np.clip(out[i, j], -lim, lim)
            else:
                slots = rng.choice(t // fs, size=3, replace=False)
                for s in slots:
                    out[i, j, s * fs:(s + 1) * fs] = out[i, j, s * fs]
        return out, mask
    kind, k, snr = condition.split("_"); k = int(k); snr = float(snr); bank = noise[kind]
    for i in range(n):
        for j in rng.choice(l, size=k, replace=False):
            sig = out[i, j] - out[i, j].mean(); ps = float((sig ** 2).mean()); pn = 0.0
            for _ in range(1000):                        # a noise segment without power is drawn again
                c = rng.integers(bank.shape[0]); a = rng.integers(0, bank.shape[1] - t + 1)
                seg = bank[c, a:a + t] - bank[c, a:a + t].mean(); pn = float((seg ** 2).mean())
                if pn > 0:
                    break
            assert pn > 0, "noise bank without usable segments"
            if ps > 0:                                   # a flat lead has no defined signal-to-noise ratio: left unchanged and not marked
                mask[i, j] = True; out[i, j] += (seg * np.sqrt(ps / (pn * 10 ** (snr / 10)))).astype(np.float32)
    return out, mask


REALISTIC = [f"{k}_{n}_{s}" for k in ("em", "ma", "bw") for n in (1, 3, 12) for s in (12, 6, 0, -6)] + ["arm_reversal", "contact_loss", "saturation"]


# ------------------------------------------------------------------ prediction, metrics
@torch.no_grad()
def predict(model, x, batch=256, details=False, amp=True, gate_off=False):
    """Probabilities; with details also c, w and alpha. x: numpy array or tensor (n, 12, t)."""
    model.eval(); dev = next(model.parameters()).device; P, C, W, A = [], [], [], []
    for s in range(0, len(x), batch):
        b = torch.as_tensor(x[s:s + batch]).to(dev).float()
        with torch.amp.autocast("cuda", enabled=amp and dev.type == "cuda"):
            o = model(b, details=True, gate_off=gate_off) if details or gate_off else model(b)
        P.append(torch.sigmoid(o[0].float()).cpu().numpy())                  # float32 everywhere, so thresholds and scores share one representation
        if details:
            C.append(torch.sigmoid(o[1]).float().cpu().numpy()); W.append(o[2].float().cpu().numpy()); A.append(o[3].float().cpu().numpy())
    P = np.concatenate(P)
    return (P, np.concatenate(C), np.concatenate(W), np.concatenate(A)) if details else P


def ap_vector(y, p):
    from sklearn.metrics import average_precision_score
    return np.array([average_precision_score(y[:, j], p[:, j]) for j in range(y.shape[1])])


def f1_thresholds(y, p):
    from sklearn.metrics import precision_recall_curve
    out = []
    for j in range(y.shape[1]):
        pr, rc, t = precision_recall_curve(y[:, j], p[:, j]); f = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
        out.append(float(t[np.argmax(f)]))
    return np.array(out)


def target_metrics(y, p, thr):
    """Per-target metrics for one model: list of dicts."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    rows = []
    for j in range(y.shape[1]):
        yy = y[:, j] == 1; d = p[:, j] >= thr[j]
        tp, fp, fn, tn = int((d & yy).sum()), int((d & ~yy).sum()), int((~d & yy).sum()), int((~d & ~yy).sum())
        div = lambda a, b: a / b if b else np.nan
        rows.append(dict(target=SHORT[j], n=len(yy), n_pos=int(yy.sum()), auroc=roc_auc_score(yy, p[:, j]) if 0 < yy.sum() < len(yy) else np.nan, ap=average_precision_score(yy, p[:, j]) if yy.any() else np.nan,
                         accuracy=(tp + tn) / len(yy), sensitivity=div(tp, tp + fn), specificity=div(tn, tn + fp), ppv=div(tp, tp + fp), npv=div(tn, tn + fn),
                         f1=2 * tp / max(2 * tp + fp + fn, 1), brier=float(np.mean((p[:, j] - yy) ** 2)), tp=tp, fp=fp, fn=fn, tn=tn))
    return rows


class WeightedAP:
    """Average precision of one score vector under many integer record weights (bootstrap), ties handled as in scikit-learn."""
    def __init__(self, y, device="cpu"):
        self.y = torch.as_tensor(np.asarray(y) == 1, device=device).double(); self.device = device

    def __call__(self, score, W):
        s = torch.as_tensor(np.asarray(score, dtype=np.float64), device=self.device); o = torch.argsort(s, descending=True, stable=True); s = s[o]
        W = W[:, o]; tp = torch.cumsum(W * self.y[o], 1); tot = torch.cumsum(W, 1)
        last = torch.cat([s[1:] != s[:-1], torch.ones(1, dtype=torch.bool, device=self.device)])
        tp = tp[:, last]; tot = tot[:, last]
        prec = tp / tot.clamp_min(1e-12); rec = tp / tp[:, -1:].clamp_min(1e-12)
        return (torch.diff(rec, dim=1, prepend=torch.zeros_like(rec[:, :1])) * prec).sum(1)


def boot_weights(groups, B, seed, device="cpu"):
    """B x n integer weights: groups (records or patients) drawn with replacement, all their ECGs kept together."""
    _, inv = np.unique(np.asarray(groups), return_inverse=True); k = inv.max() + 1
    g = np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), size=B)
    return torch.as_tensor(g[:, inv], dtype=torch.float64, device=device)


# ------------------------------------------------------------------ training
def make_model(run):
    return KINDS[run["kind"]](arm=run["arm"], fs=run["fs"])


def initial_state(run):
    """Same initial tensors for all arms of one architecture within a seed."""
    torch.manual_seed(run["seed"]); np.random.seed(run["seed"]); random.seed(run["seed"])
    return {k: v.clone() for k, v in KINDS[run["kind"]](arm="attention", fs=run["fs"]).state_dict().items()}


def split_rows(Y, part, smoke=False):
    """Training and validation rows (never test rows); smoke: every 100th row plus at least three positives per target."""
    tr, va = np.flatnonzero(part == 0), np.flatnonzero(part == 1); assert (len(tr), len(va)) == (7167, 1534)
    if smoke:
        keep = lambda idx: np.unique(np.concatenate([idx[::100]] + [idx[Y[idx, j] == 1][:3] for j in range(7)])); tr, va = keep(tr), keep(va)
    return tr, va


def read_thresholds(path):
    """Frozen thresholds as float32, the type of the scores they were fitted on (exact round trip through CSV)."""
    import pandas as pd
    return pd.read_csv(path, float_precision="round_trip").set_index("name")[SHORT].astype(np.float32)


PROTOCOL = dict(batch=128, lr=1e-3, weight_decay=1e-4, corruption_probability=0.7, auxiliary_positive_weight=8.0, save_every=10)


def config_key(run, data, max_epochs=600):
    """What a finished run must match before it is reused: configuration, data rows, mode and training code."""
    here = Path(__file__).parent
    return dict(run=run, data=data["key"], max_epochs=max_epochs, protocol=PROTOCOL, code={f: sha256(here / f) for f in ("lglib.py", "lgtrain.py")})


RUN_FILES = {"best.pt": "checkpoint_sha256", "val.npz": "validation_sha256", "history.csv": "history_sha256"}


def intact(out):
    """All files of a completed run are there and have the hashes written when it finished."""
    out = Path(out)
    if not all((out / n).exists() for n in ("complete.json", *RUN_FILES)): return False
    try: res = json.loads((out / "complete.json").read_text())
    except ValueError: return False      # unreadable completion marker
    return isinstance(res, dict) and all(sha256(out / n) == res.get(k) for n, k in RUN_FILES.items())


def finished(out, key):
    """Result of a completed run, or None. A run made with another configuration, data set, mode or code is an error, not a result."""
    out = Path(out); f = out / "complete.json"
    if not f.exists():
        return None
    res = json.loads(f.read_text())
    assert res["key"] == key, f"{out.name}: a finished run with a different configuration, data set, mode or code is present"
    assert intact(out), f"{out.name}: files changed or missing"
    return res


def save_atomic(obj, path):
    torch.save(obj, str(path) + ".tmp"); os.replace(str(path) + ".tmp", path)


def losses(Y, device):
    """Diagnostic loss with positive weights from the training labels (negative / positive, limited to 1-20) and corruption loss."""
    pos = Y.sum(0); pw = ((len(Y) - pos) / pos.clamp_min(1)).clamp(1, 20)
    return nn.BCEWithLogitsLoss(pos_weight=pw), nn.BCEWithLogitsLoss(pos_weight=torch.tensor(PROTOCOL["auxiliary_positive_weight"], device=device))


def train_epoch(model, opt, scaler, X, Y, scale, run, crit, qcrit, epoch):
    """One pass over the training records. Returns the mean optimised, diagnostic and corruption loss and the number of steps skipped by the loss scaler."""
    device = X.device; cuda = device.type == "cuda"
    torch.manual_seed(run["seed"] * 10000 + epoch); g = torch.Generator(device=device).manual_seed(run["seed"] * 10000 + epoch)
    order = torch.randperm(len(X), generator=g, device=device); model.train(); tot = torch.zeros(3, device=device); nb = skipped = 0
    for s in range(0, len(order), PROTOCOL["batch"]):
        take = order[s:s + PROTOCOL["batch"]]; xb, m = augment_train(X[take].float() / scale, g, run["fs"], PROTOCOL["corruption_probability"]); opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=cuda):
            logit, u = model(xb)
        d = crit(logit.float(), Y[take]); q = qcrit(u, m) if u is not None else d.new_zeros(()); loss = d + run["lam"] * q if run["lam"] > 0 else d
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss in {run['name']} epoch {epoch}")
        before = scaler.get_scale(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); skipped += int(cuda and scaler.get_scale() < before)
        tot += torch.stack([loss.detach(), d.detach(), q.detach()]); nb += 1
    return (tot / nb).tolist(), skipped


def train_run(run, data, out, device, max_epochs=600, deadline=float("inf"), pause_after=None, log=print):
    """Train one run and write history.csv, best.pt, val.npz and complete.json. `data`: xtr, ytr on the device, xva, yva on the host, scale, key.
    The full state is saved every PROTOCOL["save_every"] epochs and at the deadline; a later call continues from it. Returns None when the deadline (or `pause_after` epochs, for testing) stops the run."""
    out = Path(out); key = config_key(run, data, max_epochs); res = finished(out, key)
    if res:
        return res
    out.mkdir(parents=True, exist_ok=True); stop, plateau = {"extended": (30, 10), "submitted": (10, 3)}[run["rule"]]; cuda = device.type == "cuda"
    model = make_model(run); model.load_state_dict(initial_state(run)); model.to(device)
    X, Y, scale = data["xtr"], data["ytr"], data["scale"]; crit, qcrit = losses(Y, device)
    opt = torch.optim.AdamW(model.parameters(), lr=PROTOCOL["lr"], weight_decay=PROTOCOL["weight_decay"])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=plateau)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda); st = dict(epoch=0, best=-1.0, best_epoch=0, stale=0, hist=[], best_state=None, best_vp=None, seconds=0.0)
    part = out / "state.pt"
    if part.exists():
        c = torch.load(part, map_location="cpu", weights_only=False); assert c["key"] == key, f"{out.name}: partial run with a different key"
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sch.load_state_dict(c["sch"]); scaler.load_state_dict(c["scaler"]); st = c["st"]; log(f"RESUMED {run['name']} at epoch {st['epoch']}")
    def keep():
        save_atomic(dict(key=key, model=model.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), scaler=scaler.state_dict(), st=st), part)
    t0 = time.time() - st["seconds"]
    while st["epoch"] < max_epochs and st["stale"] < stop:
        if time.time() > deadline or st["epoch"] == pause_after:
            keep(); log(f"PAUSED {run['name']} after epoch {st['epoch']}"); return None
        epoch = st["epoch"] + 1
        mean, skipped = train_epoch(model, opt, scaler, X, Y, scale, run, crit, qcrit, epoch)
        # The loss scaler may skip single steps while it finds its scale; more than 5 in an epoch, or at least one in 5 epochs in a row, is an error
        if skipped > 5 or (skipped and len(st["hist"]) >= 4 and all(h[-1] for h in st["hist"][-4:])):
            raise RuntimeError(f"persistent overflow in {run['name']} epoch {epoch}: {skipped} skipped steps")
        vp = predict(model, data["xva"]); assert np.isfinite(vp).all(), f"non-finite prediction in {run['name']} epoch {epoch}"
        score = float(ap_vector(data["yva"], vp).mean()); sch.step(score); st["hist"].append((epoch, *mean, score, opt.param_groups[0]["lr"], skipped)); st["epoch"] = epoch
        if score > st["best"]:
            st.update(best=score, best_epoch=epoch, stale=0, best_vp=vp, best_state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        else:
            st["stale"] += 1
        st["seconds"] = time.time() - t0
        if epoch % PROTOCOL["save_every"] == 0:
            keep()
    with open(out / "history.csv", "w") as f:
        f.write("epoch,optimised_loss,diagnostic_loss,corruption_loss,validation_ap,lr,skipped_steps\n"); f.writelines(",".join(map(str, h)) + "\n" for h in st["hist"])
    save_atomic({"state": st["best_state"], "run": run}, out / "best.pt"); np.savez_compressed(out / "val.npz", p=st["best_vp"], thresholds=f1_thresholds(data["yva"], st["best_vp"]))
    res = {**run, "best_epoch": st["best_epoch"], "best_validation_ap": st["best"], "epochs_run": st["epoch"], "stopped_early": bool(st["stale"] >= stop), "hit_cap": bool(st["epoch"] >= max_epochs),
           "skipped_steps": int(sum(h[-1] for h in st["hist"])), "seconds": round(st["seconds"], 1), "parameters": sum(p.numel() for p in model.parameters()),
           "cudnn_deterministic": bool(torch.backends.cudnn.deterministic), "device": torch.cuda.get_device_name(device) if cuda else "cpu", "torch": torch.__version__,
           "checkpoint_sha256": sha256(out / "best.pt"), "validation_sha256": sha256(out / "val.npz"), "history_sha256": sha256(out / "history.csv"), "key": key}
    tmp = out / "complete.json.tmp"; tmp.write_text(json.dumps(res)); os.replace(tmp, out / "complete.json"); part.unlink(missing_ok=True)
    log(f"DONE {run['name']} best {st['best']:.4f} at {st['best_epoch']}/{st['epoch']} in {st['seconds']:.0f} s"); return res


def load_run(ckpt_root, name, device):
    c = torch.load(Path(ckpt_root) / name / "best.pt", map_location="cpu", weights_only=True)
    m = make_model(c["run"]); m.load_state_dict(c["state"]); return m.to(device).eval()


def find_kept(root_name, must_have):
    """Folder kept by an earlier Kaggle kernel (attached as kernel source), located by a file it must contain."""
    import glob
    hits = [Path(p).parent for p in glob.glob(f"/kaggle/input/**/{root_name}/{must_have}", recursive=True)]
    assert len(hits) == 1, (root_name, hits)
    return hits[0]
