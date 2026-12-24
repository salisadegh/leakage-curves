
"""First curve-health experiment (criteria in prereg/PREREG_curvehealth.md): 3 datasets x (4, 12, all records per subject) x 2 learners x 10 seeds.

Reads   .cache_gait_mitdb/pdb.npz, ndd.npz, mitdb_beats.npz
Writes  <out>/curvehealth_runs.json (default out: results/curvehealth_rerun, so the stored results/curvehealth files are not overwritten)
The learner, the splits and the seeds are those of the original run.
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load(p):
    d = np.load(p, allow_pickle=True); return d["X"].astype(float), d["y"].astype(int), np.asarray(d["subj"])

def thin(X, y, s, m):
    if m is None: return X, y, s
    rng = np.random.default_rng(777); keep = []
    for u in np.unique(s):
        idx = np.where(s == u)[0]
        if len(idx) >= m: keep.extend(rng.choice(idx, m, replace=False))
    keep = np.sort(np.array(keep)); return X[keep], y[keep], s[keep]

def icc(X, s):
    Z = (X - X.mean(0)) / (X.std(0) + 1e-8); us = np.unique(s); g = len(us); N = len(s)
    ni = np.array([(s == u).sum() for u in us]); n0 = (N - (ni ** 2).sum() / N) / (g - 1)
    gm = np.array([Z[s == u].mean(0) for u in us])
    msb = (ni[:, None] * (gm - Z.mean(0)) ** 2).sum(0) / (g - 1)
    msw = sum(((Z[s == u] - gm[i]) ** 2).sum(0) for i, u in enumerate(us)) / (N - g)
    r = (msb - msw) / (msb + (n0 - 1) * msw); return float(np.clip(r, 0, None).mean())

def fit_curve(Xtr, ytr, Xva, yva, hidden, seed, steps=300, lr=1.0, every=25):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8; Z = (Xtr - mu) / sd; V = (Xva - mu) / sd; n, d = Z.shape; y = ytr.astype(float)
    rng = np.random.default_rng(seed)
    if hidden > 0:
        W1 = rng.normal(0, 1 / np.sqrt(d), (d, hidden)); b1 = np.zeros(hidden); w2 = rng.normal(0, 1 / np.sqrt(hidden), hidden); b2 = 0.0
        def logit(A): return np.tanh(A @ W1 + b1) @ w2 + b2
    else:
        w = np.zeros(d); b = 0.0
        def logit(A): return A @ w + b
    tr, va = [], []
    for t in range(1, steps + 1):
        if hidden > 0:
            H = np.tanh(Z @ W1 + b1); p = 1 / (1 + np.exp(-(H @ w2 + b2))); g = (p - y) / n
            gH = np.outer(g, w2) * (1 - H ** 2); W1 -= lr * (Z.T @ gH); b1 -= lr * gH.sum(0); w2 -= lr * (H.T @ g); b2 -= lr * g.sum()
        else:
            p = 1 / (1 + np.exp(-(Z @ w + b))); g = (p - y) / n; w -= lr * (Z.T @ g); b -= lr * g.sum()
        if t % every == 0:
            tr.append(float(((logit(Z) > 0) == ytr).mean())); va.append(float(((logit(V) > 0) == yva).mean()))
    return tr, va

def split(s, mode, rng, frac=0.2):
    n = len(s)
    if mode == "record":
        v = np.sort(rng.choice(n, int(round(frac * n)), replace=False)); return v, np.setdiff1d(np.arange(n), v)
    us = rng.permutation(np.unique(s)); v = []; c = 0
    for u in us:
        v.extend(np.where(s == u)[0]); c += (s == u).sum()
        if c >= frac * n: break
    v = np.array(sorted(v)); return v, np.where(~np.isin(s, s[v]))[0]

def main(out=None):
    out = out or os.path.join(ROOT, "results", "curvehealth_rerun"); os.makedirs(out, exist_ok=True)
    C = os.path.join(ROOT, ".cache_gait_mitdb")
    DS = {"gaitpdb": load(os.path.join(C, "pdb.npz")), "gaitndd": load(os.path.join(C, "ndd.npz")), "mitdb": load(os.path.join(C, "mitdb_beats.npz"))}
    runs = []; cfgs = {}; t0 = time.time()
    for dn, (X0, y0, s0) in DS.items():
        for m in (4, 12, None):
            X, y, s = thin(X0, y0, s0, m); cid = "%s_m%s" % (dn, m if m else "all")
            mm = len(s) / len(np.unique(s)); rho = icc(X, s); mp = 0.8 * mm; c = mp * rho / (1 + (mp - 1) * rho)
            cfgs[cid] = dict(dataset=dn, n=len(s), subjects=int(len(np.unique(s))), rec_per_subj=mm, rho=rho, c=c)
            for lname, h in (("mlp", 64), ("linear", 0)):
                for seed in range(10):
                    for mode in ("record", "subject"):
                        rng = np.random.default_rng(seed * 7 + (0 if mode == "record" else 1))
                        v, t = split(s, mode, rng)
                        tr, va = fit_curve(X[t], y[t], X[v], y[v], h, seed)
                        runs.append(dict(cfg=cid, dataset=dn, learner=lname, seed=seed, mode=mode, train=tr, val=va))
            print(cid, round(time.time() - t0), "s", flush=True)
    json.dump(dict(cfgs=cfgs, runs=runs), open(os.path.join(out, "curvehealth_runs.json"), "w"))
    print(len(runs), "runs saved")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
