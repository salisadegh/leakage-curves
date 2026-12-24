
"""Curve-health experiment on two new datasets (pre-registered in prereg/PREREG_newdata.md)."""
import numpy as np, json, sys, time, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from leakpurge import make_split

def fit_track(Xtr, ytr, Xva, yva, hidden, seed, steps=300, lr=1.0, every=25):
    rng = np.random.default_rng(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
    Z = (Xtr - mu) / sd; V = (Xva - mu) / sd
    n, d = Z.shape; y = ytr.astype(float)
    if hidden > 0:
        W1 = rng.normal(0, 1/np.sqrt(d), (d, hidden)); b1 = np.zeros(hidden)
        w2 = rng.normal(0, 1/np.sqrt(hidden), hidden); b2 = 0.0
    else:
        w2 = rng.normal(0, 1/np.sqrt(d), d); b2 = 0.0
    def logit(A):
        return (np.tanh(A @ W1 + b1) @ w2 + b2) if hidden > 0 else (A @ w2 + b2)
    tr, va = [], []
    for t in range(1, steps + 1):
        if hidden > 0:
            H = np.tanh(Z @ W1 + b1); p = 1/(1+np.exp(-(H @ w2 + b2)))
            g = (p - y)/n; gH = np.outer(g, w2)*(1 - H**2)
            W1 -= lr*(Z.T @ gH); b1 -= lr*gH.sum(0); w2 -= lr*(H.T @ g); b2 -= lr*g.sum()
        else:
            p = 1/(1+np.exp(-(Z @ w2 + b2))); g = (p - y)/n
            w2 -= lr*(Z.T @ g); b2 -= lr*g.sum()
        if t % every == 0:
            tr.append(float(((logit(Z) > 0).astype(int) == ytr).mean()))
            va.append(float(((logit(V) > 0).astype(int) == yva).mean()))
    return tr, va

def icc1(X, subj):
    us, inv = np.unique(subj, return_inverse=True)
    S = len(us); N = len(subj); ni = np.bincount(inv)
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
    gm = np.zeros((S, X.shape[1])); np.add.at(gm, inv, Z); gm /= ni[:, None]
    msb = (ni[:, None] * gm**2).sum(0) / (S - 1)
    msw = ((Z - gm[inv])**2).sum(0) / (N - S)
    k0 = (N - (ni**2).sum()/N) / (S - 1)
    icc = (msb - msw) / (msb + (k0 - 1)*msw)
    return float(np.clip(icc, 0, None).mean())

def config(name, m):
    z = np.load(os.path.join(ROOT, ".cache_hrv", f"{name}.npz"))
    X, y, s = z["X"], z["y"], z["s"]
    rng = np.random.default_rng(777)
    idx = []
    for u in np.unique(s):
        ii = np.where(s == u)[0]
        if m == "all": idx.extend(ii)
        elif len(ii) >= m: idx.extend(rng.choice(ii, m, replace=False))
    idx = np.array(sorted(idx))
    return X[idx], y[idx], s[idx]

if __name__ == "__main__":
    out = os.path.join(ROOT, "results", "newdata")
    os.makedirs(out, exist_ok=True)
    runs, cells = [], []
    t0 = time.time()
    for name in ("fantasia", "nsrchf"):
        for m in (4, 12, "all"):
            X, y, s = config(name, m)
            nsub = len(np.unique(s)); mbar = len(s)/nsub
            rho = icc1(X, s); mp = 0.8*mbar; c = mp*rho/(1 + (mp - 1)*rho)
            for learner, hidden in (("mlp", 64), ("logreg", 0)):
                rec = {"record": [], "subject": []}
                for seed in range(10):
                    rg = np.random.default_rng(seed)
                    for mode in ("record", "subject"):
                        v, tr = make_split(s, mode, 0.20, rg)
                        a, b = fit_track(X[tr], y[tr], X[v], y[v], hidden, seed)
                        runs.append(dict(dataset=name, m=str(m), learner=learner, seed=seed, mode=mode, train=a, val=b))
                        rec[mode].append((a[-1], b[-1]))
                rv = np.mean([b for _, b in rec["record"]]); sv = np.mean([b for _, b in rec["subject"]])
                rgap = np.mean([a-b for a, b in rec["record"]]); sgap = np.mean([a-b for a, b in rec["subject"]])
                cells.append(dict(dataset=name, m=str(m), learner=learner, n_subjects=int(nsub), n_records=int(len(s)),
                                  rho=rho, c=c, infl=float(rv-sv), rec_val=float(rv), sub_val=float(sv), rgap=float(rgap), sgap=float(sgap)))
                print(name, m, learner, "n=%d/%d" % (nsub, len(s)), "rho=%.3f c=%.3f infl=%.3f rgap=%.3f sgap=%.3f" % (rho, c, rv-sv, rgap, sgap), "t=%ds" % (time.time()-t0), flush=True)
                json.dump(runs, open(out + "/newdata_runs.json", "w"))
                json.dump(dict(cells=cells), open(out + "/newdata_cells.json", "w"), indent=1)
