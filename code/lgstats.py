"""Statistics of analysis_plan.md section 3: two-level bootstrap (training seeds x ECGs or patients, and corruption draws), equivalence test, Holm."""
import numpy as np, torch
import lglib as L

B = 2000


class WeightedAUC:
    """AUROC of one score vector under many integer weights; ties count one half; NaN where a class has no weight."""
    def __init__(self, y):
        self.y = torch.as_tensor(np.asarray(y) == 1).double()

    def __call__(self, score, W):
        s = torch.as_tensor(np.asarray(score, dtype=np.float64)); _, inv = torch.unique(s, return_inverse=True); k = int(inv.max()) + 1
        pos = torch.zeros(len(W), k, dtype=torch.float64).index_add_(1, inv, W * self.y)
        neg = torch.zeros(len(W), k, dtype=torch.float64).index_add_(1, inv, W * (1 - self.y))
        below = torch.cumsum(neg, 1) - neg; d = pos.sum(1) * neg.sum(1)
        return torch.where(d > 0, (pos * (below + 0.5 * neg)).sum(1) / d.clamp_min(1e-12), torch.full_like(d, float("nan")))


def weights(groups, seed, B=B):
    """First row = observed data (all weights 1), then B bootstrap rows."""
    return torch.cat([torch.ones(1, len(groups), dtype=torch.float64), L.boot_weights(groups, B, seed)])


def ap_boot(y, p, W, valid=None):
    """AP per target under each weight row: [1+B, 7]; NaN where no positive record has weight. `valid` masks record-target pairs that are removed."""
    out = np.full((len(W), y.shape[1]), np.nan)
    for j in range(y.shape[1]):
        k = np.arange(len(y)) if valid is None else np.flatnonzero(valid[:, j]); w = W if valid is None else W[:, torch.as_tensor(k)]
        has = (w @ torch.as_tensor(y[k, j] == 1).double()).numpy() > 0
        if has[0]: out[:, j] = np.where(has, L.WeightedAP(y[k, j])(p[k, j], w).numpy(), np.nan)
    return out


def prevalence_boot(y, W):
    """Share of positive records per target under each weight row: [1+B, 7]."""
    return ((W @ torch.as_tensor(y == 1).double()) / W.sum(1, keepdim=True)).numpy()


def auc_boot(y, p, W):
    return np.stack([WeightedAUC(y[:, j])(p[:, j], W).numpy() for j in range(y.shape[1])], 1)


def threshold_boot(y, p, thr, W):
    """Accuracy, sensitivity, specificity, PPV, NPV, F1 and Brier score per target under each weight row: dict of [1+B, 7]."""
    Y = torch.as_tensor(y == 1).double(); D = torch.as_tensor(p >= np.asarray(thr)[None]).double(); n = W.sum(1, keepdim=True)
    tp, fp, fn, tn = W @ (Y * D), W @ ((1 - Y) * D), W @ (Y * (1 - D)), W @ ((1 - Y) * (1 - D))
    d = lambda a, b: torch.where(b > 0, a / b.clamp_min(1e-12), torch.full_like(a, float("nan"))).numpy()
    sq = (Y - torch.as_tensor(p, dtype=torch.float64)) ** 2
    return dict(accuracy=d(tp + tn, n.expand_as(tp)), sensitivity=d(tp, tp + fn), specificity=d(tn, tn + fp), ppv=d(tp, tp + fp), npv=d(tn, tn + fn),
                f1=d(2 * tp, 2 * tp + fp + fn), brier=((W @ sq) / n).numpy())


def seed_weights(n_seeds, seed, B=B):
    """[1+B, n_seeds] weights that average over a resample of the training seeds or draws (first row: plain mean)."""
    g = np.random.default_rng(seed).multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds), size=B) / n_seeds
    return np.concatenate([np.full((1, n_seeds), 1 / n_seeds), g])


def wmean(a, W):
    """Weighted mean over the records where `a` is defined, for every weight row; NaN if none of them has weight. a: [n] or [n, k]."""
    ok = np.isfinite(a); d = W @ ok.astype(float); return np.where(d > 0, (W @ np.where(ok, a, 0.0)) / np.where(d > 0, d, 1), np.nan)


def seed_pairs(V, S):
    """Mean over pairs of different seeds under seed resampling. V: [seed, seed, 1+B]. NaN if a replicate holds one distinct seed or uses an undefined pair."""
    off = 1 - np.eye(len(V)); bad = ~np.isfinite(V); w = np.einsum("bi,bj,ij->bij", S, S, off); t = w.sum((1, 2)); n = np.einsum("ijb,bij->b", bad.astype(float), (w > 0).astype(float))
    return np.where((t > 0) & (n == 0), np.einsum("ijb,bij->b", np.where(bad, 0.0, V), w) / np.where(t > 0, t, 1), np.nan)


def two_level(V, S, Dw=None):
    """V: [seed, 1+B] or [seed, draw, 1+B] = statistic per training seed (and corruption draw) and weight row.
    Returns the 1+B two-level bootstrap values; element 0 is the estimate. A replicate is NaN if a value it uses is undefined; unused values do not matter."""
    V = np.asarray(V, float); bad = ~np.isfinite(V); X = np.where(bad, 0.0, V); u = (S > 0).astype(float)
    if V.ndim == 2: out, n = np.einsum("sb,bs->b", X, S), np.einsum("sb,bs->b", bad.astype(float), u)
    else: out, n = np.einsum("sdb,bs,bd->b", X, S, Dw), np.einsum("sdb,bs,bd->b", bad.astype(float), u, (Dw > 0).astype(float))
    return np.where(n > 0, np.nan, out)


def macro(V):
    """Mean over the targets that are defined for every seed in the observed data. V: [seed, 1+B, target]. Returns ([seed, 1+B], number of targets)."""
    t = np.isfinite(V[:, 0]).all(0); return (V[:, :, t].mean(2) if t.any() else np.full(V.shape[:2], np.nan)), int(t.sum())


def summary(v, level=95):
    """Estimate and percentile interval; no interval if the estimate is undefined or fewer than 95% of the replicates are defined."""
    b = v[1:][np.isfinite(v[1:])]; a = (100 - level) / 2
    if not np.isfinite(v[0]) or len(b) < 0.95 * (len(v) - 1): return float(v[0]), np.nan, np.nan
    lo, hi = np.percentile(b, [a, 100 - a]); return float(v[0]), float(lo), float(hi)


def contrast(v, margin=None):
    """One paired difference: estimate, 95% and 90% intervals and p = twice the smaller bootstrap tail share, (count + 1) / (draws + 1).
    `margin` is given only for the primary contrast and adds the registered equivalence and benefit decisions."""
    e, lo, hi = summary(v); _, l90, h90 = summary(v, 90); b = v[1:][np.isfinite(v[1:])]; ok = np.isfinite(lo)
    r = dict(difference=e, ci_low=lo, ci_high=hi, ci90_low=l90, ci90_high=h90, p=min(1.0, 2 * min(np.sum(b <= 0) + 1, np.sum(b >= 0) + 1) / (len(b) + 1)) if ok else np.nan, bootstrap_sd=float(np.std(b)) if ok else np.nan, valid_replicates=len(b))
    if margin is not None:
        r.update(margin=margin, equivalent=bool(ok and l90 > -margin and h90 < margin), benefit=bool(ok and lo > 0))
    return r


def holm(p):
    """Holm adjustment over the planned family; a test that could not be made keeps its place in the family size and stays missing."""
    p = np.asarray(p, float); m = len(p); adj = np.full(m, np.nan); run = 0.0
    for r, i in enumerate([i for i in np.argsort(p) if np.isfinite(p[i])]):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def variance_split(D, S, Dw=None):
    """Bootstrap SD of a paired difference with all sources resampled together, and with one source resampled while the others stay as observed, using the same
    resamples. The one-source values are conditional. `variance_remainder` = joint variance minus the three one-source variances (signed; interactions and dependence)."""
    X = D[:, None] if D.ndim == 2 else D; full = X[..., 0]; d = X.shape[1]
    sd = dict(joint=np.nanstd(two_level(D, S, Dw)[1:]), records_only=np.nanstd(X.mean((0, 1))[1:]), seeds_only=(S[1:] @ full.mean(1)).std(), draws_only=(Dw[1:] @ full.mean(0)).std() if d > 1 else 0.0)
    return {**{f"sd_{k}": float(v) for k, v in sd.items()}, "variance_remainder": float(sd["joint"] ** 2 - sd["records_only"] ** 2 - sd["seeds_only"] ** 2 - sd["draws_only"] ** 2), "sd_between_single_seeds": float(full.mean(1).std(ddof=1))}


def logit(p):
    """Only exact 0 and 1 are moved, so no new ties appear among float32 scores."""
    p = np.clip(np.asarray(p, np.float64), 1e-38, 1 - 2.0 ** -25); return np.log(p) - np.log1p(-p)


def expit(z):
    return 1 / (1 + np.exp(-np.clip(z, -700, 700)))


def logistic(z, y, iters=200):
    """Unpenalised logistic regression of y on z (Newton with step halving): (intercept, slope), converged."""
    if y.min() == y.max() or np.ptp(z) == 0: return np.array([np.nan, np.nan]), False
    X = np.stack([np.ones_like(z), z], 1); b = np.array([logit(y.mean()), 0.0]); done = False
    ll = lambda c: np.sum(y * (X @ c) - np.logaddexp(0, X @ c))
    for _ in range(iters):
        q = expit(X @ b); g = X.T @ (y - q); H = X.T @ (X * (q * (1 - q))[:, None]) + 1e-9 * np.eye(2); step = np.linalg.solve(H, g); t = 1.0
        while ll(b + t * step) < ll(b) - 1e-12 and t > 1e-6: t /= 2
        b = b + t * step
        if np.abs(t * step).max() < 1e-7: done = True; break
    q = expit(X @ b); separated = z[y == 1].min() > z[y == 0].max() or z[y == 1].max() < z[y == 0].min()
    return b, bool(done and not separated and np.abs(b[1]) < 50)


def platt(z, y, minimum=10):
    """Increasing recalibration map fitted on adaptation records: (intercept, slope, status). Rule fixed before use: at least 10 records of each class, convergence and a
    positive slope, otherwise only the intercept is refitted (slope 1); with a single class the scores stay unchanged."""
    pos = int(y.sum()); neg = len(y) - pos
    if min(pos, neg) == 0: return 0.0, 1.0, "unchanged: one class only"
    b, ok = logistic(z, y)
    if min(pos, neg) >= minimum and ok and b[1] > 0: return float(b[0]), float(b[1]), "fitted"
    lo, hi = -100.0, 100.0
    for _ in range(100):
        m = (lo + hi) / 2; lo, hi = (m, hi) if expit(z + m).sum() < pos else (lo, m)
    return (lo + hi) / 2, 1.0, "intercept only"


def calibration(y, p):
    """Calibration intercept and slope (NaN if they cannot be estimated), expected calibration error in 10 equal bins, mean probability and prevalence."""
    y = y.astype(float); b, ok = logistic(logit(p), y); e = np.linspace(0, 1, 11); k = np.clip(np.digitize(p, e[1:-1]), 0, 9); n = np.bincount(k, minlength=10)
    ece = sum(abs(p[k == i].mean() - y[k == i].mean()) * n[i] for i in range(10) if n[i]) / len(p)
    return dict(intercept=float(b[0]) if ok else np.nan, slope=float(b[1]) if ok else np.nan, ece=float(ece), mean_probability=float(p.mean()), prevalence=float(y.mean()))


def prevalence_adjust(p, old, new):
    """Raw scores rescaled by the ratio of the new to the training prevalence odds. The scores come from a positively weighted loss, so this is an adjustment of the
    raw score, not a corrected posterior probability."""
    r = (new / (1 - new)) / (old / (1 - old)); return expit(logit(p) + np.log(r))
