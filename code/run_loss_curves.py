"""Loss curves for the 42 network and logistic cells (criteria in prereg/PREREG_losscurves.md).

Every cell is run again with the code, record subsets, splits and seeds behind the tables. The fit functions below are
fit_curve of curvehealth_first.py and fit_track of curvehealth_new.py with one addition: at every 25 steps they also
record the mean logistic loss on the training and validation sets, and at step 300 the balanced accuracy.

Reads   .cache_gait_mitdb/*.npz, .cache_hrv/*.npz, results/sixth/ptb.npz, results/seventh/eegmat.npz
Writes  results/losscurves/losscurves_runs.json (one entry per run) and losscurves_cells.json (one entry per cell)
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import curvehealth_first as F
import curvehealth_new as N
from leakpurge import make_split

OUT = os.path.join(ROOT, "results", "losscurves")
FIRST = ("gaitpdb", "gaitndd", "mitdb")
NAMES = FIRST + ("fantasia", "nsrchf", "ptb", "eegmat")


def logloss(z, y):
    """Mean logistic loss from logits z and labels y: log(1 + exp(z)) - y z."""
    return float((np.logaddexp(0.0, z) - y * z).mean())


def bacc(z, y):
    """Balanced accuracy; a class that is absent from y is left out of the mean."""
    pred = z > 0; parts = []
    if (y == 1).any(): parts.append(pred[y == 1].mean())
    if (y == 0).any(): parts.append((~pred[y == 0]).mean())
    return float(np.mean(parts))


def _record(logit, Z, V, ytr, yva, out, last):
    zt, zv = logit(Z), logit(V)
    out["train"].append(float(((zt > 0).astype(int) == ytr).mean())); out["val"].append(float(((zv > 0).astype(int) == yva).mean()))
    out["ltrain"].append(logloss(zt, ytr)); out["lval"].append(logloss(zv, yva))
    if last: out["btrain"] = bacc(zt, ytr); out["bval"] = bacc(zv, yva)


def fit_first(Xtr, ytr, Xva, yva, hidden, seed, steps=300, lr=1.0, every=25):
    """fit_curve of curvehealth_first.py (logistic regression starts from zero weights)."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8; Z = (Xtr - mu) / sd; V = (Xva - mu) / sd; n, d = Z.shape; y = ytr.astype(float)
    rng = np.random.default_rng(seed)
    if hidden > 0:
        W1 = rng.normal(0, 1 / np.sqrt(d), (d, hidden)); b1 = np.zeros(hidden); w2 = rng.normal(0, 1 / np.sqrt(hidden), hidden); b2 = 0.0
        def logit(A): return np.tanh(A @ W1 + b1) @ w2 + b2
    else:
        w = np.zeros(d); b = 0.0
        def logit(A): return A @ w + b
    out = dict(train=[], val=[], ltrain=[], lval=[])
    for t in range(1, steps + 1):
        if hidden > 0:
            H = np.tanh(Z @ W1 + b1); p = 1 / (1 + np.exp(-(H @ w2 + b2))); g = (p - y) / n
            gH = np.outer(g, w2) * (1 - H ** 2); W1 -= lr * (Z.T @ gH); b1 -= lr * gH.sum(0); w2 -= lr * (H.T @ g); b2 -= lr * g.sum()
        else:
            p = 1 / (1 + np.exp(-(Z @ w + b))); g = (p - y) / n; w -= lr * (Z.T @ g); b -= lr * g.sum()
        if t % every == 0: _record(logit, Z, V, ytr, yva, out, t == steps)
    return out


def fit_new(Xtr, ytr, Xva, yva, hidden, seed, steps=300, lr=1.0, every=25):
    """fit_track of curvehealth_new.py (logistic regression starts from random weights)."""
    rng = np.random.default_rng(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Z = (Xtr - mu) / sd; V = (Xva - mu) / sd
    n, d = Z.shape; y = ytr.astype(float)
    if hidden > 0:
        W1 = rng.normal(0, 1 / np.sqrt(d), (d, hidden)); b1 = np.zeros(hidden)
        w2 = rng.normal(0, 1 / np.sqrt(hidden), hidden); b2 = 0.0
    else:
        w2 = rng.normal(0, 1 / np.sqrt(d), d); b2 = 0.0
    def logit(A):
        return (np.tanh(A @ W1 + b1) @ w2 + b2) if hidden > 0 else (A @ w2 + b2)
    out = dict(train=[], val=[], ltrain=[], lval=[])
    for t in range(1, steps + 1):
        if hidden > 0:
            H = np.tanh(Z @ W1 + b1); p = 1 / (1 + np.exp(-(H @ w2 + b2)))
            g = (p - y) / n; gH = np.outer(g, w2) * (1 - H ** 2)
            W1 -= lr * (Z.T @ gH); b1 -= lr * gH.sum(0); w2 -= lr * (H.T @ g); b2 -= lr * g.sum()
        else:
            p = 1 / (1 + np.exp(-(Z @ w2 + b2))); g = (p - y) / n
            w2 -= lr * (Z.T @ g); b2 -= lr * g.sum()
        if t % every == 0: _record(logit, Z, V, ytr, yva, out, t == steps)
    return out


def tables():
    C = os.path.join(ROOT, ".cache_gait_mitdb")
    T = {"gaitpdb": F.load(os.path.join(C, "pdb.npz")), "gaitndd": F.load(os.path.join(C, "ndd.npz")), "mitdb": F.load(os.path.join(C, "mitdb_beats.npz"))}
    for name in ("fantasia", "nsrchf"):
        z = np.load(os.path.join(ROOT, ".cache_hrv", name + ".npz")); T[name] = (z["X"], z["y"], z["s"])
    z = np.load(os.path.join(ROOT, "results", "sixth", "ptb.npz")); T["ptb"] = (z["X"], z["y"], z["s"])
    z = np.load(os.path.join(ROOT, "results", "seventh", "eegmat.npz")); T["eegmat"] = (z["X"], z["y"], z["s"])
    return T


def thin_new(X0, y0, s0, m):
    """Record subsets of curvehealth_new.config, run_sixth.py and run_seventh.py."""
    rng = np.random.default_rng(777); idx = []
    for u in np.unique(s0):
        ii = np.where(s0 == u)[0]
        if m == "all": idx.extend(ii)
        elif len(ii) >= m: idx.extend(rng.choice(ii, m, replace=False))
    idx = np.array(sorted(idx)); return X0[idx], y0[idx], s0[idx]


def main():
    os.makedirs(OUT, exist_ok=True)
    T = tables(); runs, cells, t0 = [], [], time.time()
    for name in NAMES:
        first = name in FIRST; X0, y0, s0 = T[name]
        for m in (4, 12, "all"):
            if first:
                X, y, s = F.thin(X0, y0, s0, None if m == "all" else m); rho = F.icc(X, s)
            else:
                X, y, s = thin_new(X0, y0, s0, m); rho = N.icc1(X, s)
            y = np.asarray(y).astype(int); nsub = len(np.unique(s)); mp = 0.8 * len(s) / nsub; c = mp * rho / (1 + (mp - 1) * rho)
            for learner, hidden in (("mlp", 64), ("logreg", 0)):
                cell = {"record": [], "subject": []}
                for seed in range(10):
                    rg = None if first else np.random.default_rng(seed)
                    for mode in ("record", "subject"):
                        if first:
                            v, t = F.split(s, mode, np.random.default_rng(seed * 7 + (0 if mode == "record" else 1)))
                            r = fit_first(X[t], y[t], X[v], y[v], hidden, seed)
                        else:
                            v, t = make_split(s, mode, 0.20, rg)
                            r = fit_new(X[t], y[t], X[v], y[v], hidden, seed)
                        r.update(dataset=name, m=str(m), learner=learner, seed=seed, mode=mode, n_train=int(len(t)), n_val=int(len(v)))
                        runs.append(r); cell[mode].append(r)
                fin = lambda mode, key: np.array([x[key][-1] for x in cell[mode]])
                rt, rv, st, sv = fin("record", "train"), fin("record", "val"), fin("subject", "train"), fin("subject", "val")
                cells.append(dict(dataset=name, m=str(m), learner=learner, n_subjects=int(nsub), n_records=int(len(s)), rho=float(rho), c=float(c),
                                  rtrain=float(rt.mean()), rval=float(rv.mean()), strain=float(st.mean()), sval=float(sv.mean()),
                                  rgap=float((rt - rv).mean()), sgap=float((st - sv).mean()), infl=float(rv.mean() - sv.mean()),
                                  infl_se=float(np.sqrt(rv.var(ddof=1) / len(rv) + sv.var(ddof=1) / len(sv)))))
                print(name, m, learner, "infl=%.4f rgap=%.4f sgap=%.4f" % (cells[-1]["infl"], cells[-1]["rgap"], cells[-1]["sgap"]), "t=%ds" % (time.time() - t0), flush=True)
        json.dump(runs, open(os.path.join(OUT, "losscurves_runs.json"), "w"))
        json.dump(dict(cells=cells), open(os.path.join(OUT, "losscurves_cells.json"), "w"), indent=1)
    print(len(runs), "runs,", len(cells), "cells saved", flush=True)


if __name__ == "__main__":
    main()
