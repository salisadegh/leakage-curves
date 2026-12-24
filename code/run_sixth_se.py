"""Same as run_sixth.py, additionally stores the standard error of cell inflation over seeds (mean-difference SE as in the first experiment). Curve-health cells for the sixth dataset (prereg/PREREG_sixth.md). Uses the learner and reliability code of curvehealth_new.py unchanged."""
import os, sys, json, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from leakpurge import make_split
from curvehealth_new import fit_track, icc1
out = os.path.join(ROOT, "results", "sixth")
z = np.load(os.path.join(out, "ptb.npz")); X0, y0, s0 = z["X"], z["y"], z["s"]
def config(m):
    rng = np.random.default_rng(777); idx = []
    for u in np.unique(s0):
        ii = np.where(s0 == u)[0]
        if m == "all": idx.extend(ii)
        elif len(ii) >= m: idx.extend(rng.choice(ii, m, replace=False))
    idx = np.array(sorted(idx)); return X0[idx], y0[idx], s0[idx]
cells, t0 = [], time.time()
for m in (4, 12, "all"):
    X, y, s = config(m); nsub = len(np.unique(s))
    if nsub < 40: print("m", m, "not run: only", nsub, "patients"); cells.append(dict(dataset="ptb", m=str(m), not_run=True, n_subjects=int(nsub))); continue
    mbar = len(s) / nsub; rho = icc1(X, s); mp = 0.8 * mbar; c = mp * rho / (1 + (mp - 1) * rho)
    for learner, hidden in (("mlp", 64), ("logreg", 0)):
        rec = {"record": [], "subject": []}
        for seed in range(10):
            rg = np.random.default_rng(seed)
            for mode in ("record", "subject"):
                v, tr = make_split(s, mode, 0.20, rg)
                a, b = fit_track(X[tr], y[tr], X[v], y[v], hidden, seed); rec[mode].append((a[-1], b[-1]))
        rv = np.mean([b for _, b in rec["record"]]); sv = np.mean([b for _, b in rec["subject"]])
        va=np.array([b for _, b in rec['record']]); vb=np.array([b for _, b in rec['subject']]); se=float(np.sqrt(va.var(ddof=1)/len(va)+vb.var(ddof=1)/len(vb)))
        rgap = np.mean([a - b for a, b in rec["record"]]); sgap = np.mean([a - b for a, b in rec["subject"]])
        cells.append(dict(dataset="ptb", m=str(m), learner=learner, n_subjects=int(nsub), n_records=int(len(s)), rho=rho, c=c, infl=float(rv - sv), rec_val=float(rv), sub_val=float(sv), rgap=float(rgap), sgap=float(sgap), infl_se=se))
        print(cells[-1], "t=%ds" % (time.time() - t0), flush=True)
        json.dump(dict(cells=cells), open(os.path.join(out, "sixth_cells_se.json"), "w"), indent=1)
json.dump(dict(cells=cells), open(os.path.join(out, "sixth_cells_se.json"), "w"), indent=1)
