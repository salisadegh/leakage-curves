
"""Purged learning curves and the label-agreement rank-step screen.

Detect replicate (subject-level) leakage between a validation set and its
training pool without subject IDs.  IDs are used only to build ground truth.
"""
import numpy as np

# ---------------------------------------------------------------- learner
def fit_eval(Xtr, ytr, evals, steps=300, lr=1.0, hidden=64, seed=0):
    """One-hidden-layer tanh MLP, logistic loss, full-batch gradient descent.
    Features standardised with training statistics.  `evals` is a list of
    (X, y); returns [(accuracy on each eval set)], train accuracy."""
    rng = np.random.default_rng(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Z = (Xtr - mu) / sd
    n, d = Z.shape
    W1 = rng.normal(0, 1 / np.sqrt(d), (d, hidden)); b1 = np.zeros(hidden)
    w2 = rng.normal(0, 1 / np.sqrt(hidden), hidden); b2 = 0.0
    y = ytr.astype(float)
    for _ in range(steps):
        H = np.tanh(Z @ W1 + b1)
        p = 1 / (1 + np.exp(-(H @ w2 + b2)))
        g = (p - y) / n
        gH = np.outer(g, w2) * (1 - H ** 2)
        W1 -= lr * (Z.T @ gH); b1 -= lr * gH.sum(0)
        w2 -= lr * (H.T @ g); b2 -= lr * g.sum()
    def acc(X, yy):
        H = np.tanh(((X - mu) / sd) @ W1 + b1)
        return float((((H @ w2 + b2) > 0).astype(int) == yy).mean())
    return [acc(X, yy) for X, yy in evals], acc(Xtr, ytr)

# ------------------------------------------------------------- neighbours
def neighbour_ranks(Xpool, Xval, kmax):
    """Indices (into Xpool) of the kmax nearest pool records of each val record,
    nearest first, Euclidean on pool-standardised features."""
    mu, sd = Xpool.mean(0), Xpool.std(0) + 1e-8
    P = (Xpool - mu) / sd; V = (Xval - mu) / sd
    out = np.empty((len(V), kmax), dtype=np.int64)
    pp = (P ** 2).sum(1)
    for s in range(0, len(V), 512):
        v = V[s:s + 512]
        D = (v ** 2).sum(1)[:, None] + pp[None, :] - 2 * v @ P.T
        idx = np.argpartition(D, kmax - 1, axis=1)[:, :kmax]
        o = np.take_along_axis(D, idx, 1).argsort(1)
        out[s:s + 512] = np.take_along_axis(idx, o, 1)
    return out

# ----------------------------------------------------------------- screen
def rank_step_screen(Xpool, ypool, Xval, yval, ks=(1, 2, 4, 8, 16), flips=2000, seed=0):
    """Label agreement of neighbour ranks 1..k minus ranks k+1..2k, per val record.
    Max-over-k sign-flip test.  Returns dict(z_max, p, per_k)."""
    nb = neighbour_ranks(Xpool, Xval, 2 * max(ks))
    agree = (ypool[nb] == yval[:, None]).astype(float)
    S = np.stack([agree[:, :k].mean(1) - agree[:, k:2 * k].mean(1) for k in ks], 1)  # n x K
    n = len(S)
    def zs(M):
        return M.mean(0) / (M.std(0, ddof=1) / np.sqrt(n) + 1e-12)
    z = zs(S); zmax = float(z.max())
    rng = np.random.default_rng(seed)
    nullmax = np.empty(flips)
    for f in range(flips):
        sg = rng.choice([-1.0, 1.0], n)[:, None]
        nullmax[f] = zs(S * sg).max()
    p = float((1 + (nullmax >= zmax).sum()) / (flips + 1))
    return dict(z_max=zmax, p=p, per_k={int(k): float(v) for k, v in zip(ks, z)})

# ----------------------------------------------------------------- purge
def purge_contrast(X, y, val_idx, k=4, steps=300, seed=0, hidden=64, lr=1.0):
    """Retrain from one seed on (full) the pool, (purged) the pool minus the union
    of ranks 1..k neighbours of the val records, (control) the pool minus the union
    of ranks k+1..2k, subsampled to the same size as the purged removal.
    contrast = acc(control) - acc(purged): accuracy that rests on near-duplicates."""
    n = len(y)
    pool = np.setdiff1d(np.arange(n), val_idx)
    nb = neighbour_ranks(X[pool], X[val_idx], 2 * k)
    d_pur = np.unique(nb[:, :k]); d_ctl = np.unique(nb[:, k:2 * k])
    d_ctl = np.setdiff1d(d_ctl, d_pur)
    rng = np.random.default_rng(seed + 12345)
    m = min(len(d_pur), len(d_ctl))
    d_pur_s = d_pur if len(d_pur) == m else rng.choice(d_pur, m, replace=False)
    d_ctl_s = d_ctl if len(d_ctl) == m else rng.choice(d_ctl, m, replace=False)
    ev = [(X[val_idx], y[val_idx])]
    res = {}
    for name, drop in (("full", np.array([], dtype=int)), ("purged", d_pur_s), ("control", d_ctl_s)):
        keep = np.setdiff1d(np.arange(len(pool)), drop)
        res[name] = fit_eval(X[pool][keep], y[pool][keep], ev, steps, lr, hidden, seed)[0][0]
    res["contrast"] = res["control"] - res["purged"]
    res["n_removed"] = int(m)
    return res

# ---------------------------------------------------------- ground truth
def make_split(subj, mode, frac, rng):
    """record-wise: random records; subject-wise: all records of random subjects.
    Returns (val_idx, train_idx) with train excluding val (and val subjects if subject-wise)."""
    n = len(subj)
    if mode == "record":
        v = rng.choice(n, max(2, int(round(frac * n))), replace=False)
        return np.sort(v), np.setdiff1d(np.arange(n), v)
    us = np.unique(subj); rng.shuffle(us)
    v, c = [], 0
    for s in us:
        idx = np.where(subj == s)[0]; v.extend(idx); c += len(idx)
        if c >= frac * n: break
    v = np.array(sorted(v))
    return v, np.where(~np.isin(subj, subj[v]))[0]

def true_inflation(X, y, subj, frac=0.05, steps=300, seed=0, hidden=64, lr=1.0):
    """acc(record-wise val) - acc(subject-wise val), each trained on its own pool."""
    rng = np.random.default_rng(seed)
    out = {}
    for mode in ("record", "subject"):
        v, tr = make_split(subj, mode, frac, rng)
        out[mode] = fit_eval(X[tr], y[tr], [(X[v], y[v])], steps, lr, hidden, seed)[0][0]
    out["inflation"] = out["record"] - out["subject"]
    return out

# ------------------------------------------------------------ simulation
def simulate(S=240, m=5, d=30, rho=0.8, mu_norm=0.5, seed=0):
    """Record = class mean (+-mu on a random direction) + subject fingerprint
    (variance rho) + record noise (variance 1-rho)."""
    rng = np.random.default_rng(seed)
    cls = rng.integers(0, 2, S)
    u = rng.normal(size=d); u /= np.linalg.norm(u)
    fp = rng.normal(size=(S, d)) * np.sqrt(rho)
    subj = np.repeat(np.arange(S), m)
    y = np.repeat(cls, m)
    X = (2 * y - 1)[:, None] * mu_norm * u[None, :] + fp[subj] + rng.normal(size=(S * m, d)) * np.sqrt(1 - rho)
    return X, y, subj


def purge_contrast_v2(X, y, val_idx, k=4, steps=300, seed=0, hidden=64, lr=1.0, control="random"):
    """Purge the union of the k nearest pool neighbours of every val record (no truncation).
    control='random': remove the same number of other pool records drawn at random
    (outside the purge set); control='rank': remove ranks k+1..2k (excluding the purge set),
    subsampled to the purge size when larger.  contrast = acc(control) - acc(purged)."""
    n = len(y)
    pool = np.setdiff1d(np.arange(n), val_idx)
    kk = 2 * k if control == "rank" else k
    nb = neighbour_ranks(X[pool], X[val_idx], kk)
    d_pur = np.unique(nb[:, :k])
    rng = np.random.default_rng(seed + 54321)
    if control == "random":
        rest = np.setdiff1d(np.arange(len(pool)), d_pur)
        d_ctl = rng.choice(rest, min(len(d_pur), len(rest)), replace=False)
    else:
        d_ctl = np.setdiff1d(np.unique(nb[:, k:2 * k]), d_pur)
        if len(d_ctl) > len(d_pur): d_ctl = rng.choice(d_ctl, len(d_pur), replace=False)
    ev = [(X[val_idx], y[val_idx])]
    res = {"n_purged": int(len(d_pur)), "n_control": int(len(d_ctl)), "n_pool": int(len(pool))}
    for name, drop in (("full", np.array([], dtype=int)), ("purged", d_pur), ("control", d_ctl)):
        keep = np.setdiff1d(np.arange(len(pool)), drop)
        res[name] = fit_eval(X[pool][keep], y[pool][keep], ev, steps, lr, hidden, seed)[0][0]
    res["contrast"] = res["control"] - res["purged"]
    return res


def purge_curve(X, y, val_idx, ks=(1, 2, 4, 8, 16, 32, 64), steps=300, seed=0, hidden=64, lr=1.0, min_frac=0.12):
    """Dose-response purge.  For each k, remove the union of the k nearest pool neighbours of
    the val records (purged arm) and, as control, the union of the k nearest pool neighbours of
    an equal number of decoy pool records (decoys stay in training; decoy neighbours exclude the
    decoys).  Both arms are topped up with random pool records to the same removal count, so
    training size and class mix are matched.  Returns acc_full and per-k acc_purged, acc_decoy.
    Stops at the first k whose purge would leave less than min_frac of the pool.
    inflation_hat(k) = acc_decoy(k) - acc_purged(k)."""
    n = len(y); pool = np.setdiff1d(np.arange(n), val_idx); P = len(pool)
    rng = np.random.default_rng(seed + 777)
    decoy = rng.choice(P, len(val_idx), replace=False)
    rest = np.setdiff1d(np.arange(P), decoy)
    kmax = max(ks)
    nb_v = neighbour_ranks(X[pool], X[val_idx], kmax)
    nb_d_local = neighbour_ranks(X[pool][rest], X[pool][decoy], kmax)   # indices into `rest`
    nb_d = rest[nb_d_local]
    ev = [(X[val_idx], y[val_idx])]
    def fit(drop):
        keep = np.setdiff1d(np.arange(P), drop)
        return fit_eval(X[pool][keep], y[pool][keep], ev, steps, lr, hidden, seed)[0][0]
    out = {"acc_full": fit(np.array([], dtype=int)), "ks": [], "n_removed": [], "acc_purged": [], "acc_decoy": []}
    for k in ks:
        dv = np.unique(nb_v[:, :k]); dd = np.unique(nb_d[:, :k])
        m = max(len(dv), len(dd))
        if P - m < min_frac * P: break
        def topup(d):
            if len(d) >= m: return d
            r = rng.choice(np.setdiff1d(np.arange(P), d), m - len(d), replace=False)
            return np.concatenate([d, r])
        dv, dd = topup(dv), topup(dd)
        out["ks"].append(int(k)); out["n_removed"].append(int(m))
        out["acc_purged"].append(fit(dv)); out["acc_decoy"].append(fit(dd))
    return out
