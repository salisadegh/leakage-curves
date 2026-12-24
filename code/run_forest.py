"""Random forest on all seven datasets (prereg/PREREG_seventh_forest.md, part R). Writes results/seventh/forest_cells_<tag>.json (usage: run_forest.py name1,name2 tag)."""
import os, sys, json, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import curvehealth_first as F
import curvehealth_new as N
from leakpurge import make_split
out = os.path.join(ROOT, "results", "seventh"); os.makedirs(out, exist_ok=True)
C = os.path.join(ROOT, ".cache_gait_mitdb")
def thin_cfg(X0, y0, s0, m):
    rng = np.random.default_rng(777); idx = []
    for u in np.unique(s0):
        ii = np.where(s0 == u)[0]
        if m == "all": idx.extend(ii)
        elif len(ii) >= m: idx.extend(rng.choice(ii, m, replace=False))
    idx = np.array(sorted(idx)); return X0[idx], y0[idx], s0[idx]
def table(name):
    if name in ("gaitpdb", "gaitndd", "mitdb"):
        f = {"gaitpdb": "pdb.npz", "gaitndd": "ndd.npz", "mitdb": "mitdb_beats.npz"}[name]; return F.load(os.path.join(C, f))
    if name in ("fantasia", "nsrchf"):
        z = np.load(os.path.join(ROOT, ".cache_hrv", name + ".npz")); return z["X"], z["y"], z["s"]
    z = np.load(os.path.join(ROOT, "results", "sixth" if name == "ptb" else "seventh", name + ".npz")); return z["X"], z["y"], z["s"]
def cfg(name, m):
    X0, y0, s0 = table(name)
    if name in ("gaitpdb", "gaitndd", "mitdb"):
        X, y, s = F.thin(X0, y0, s0, None if m == "all" else m); return X, y, s, F.icc(X, s)
    X, y, s = (N.config(name, m) if name in ("fantasia", "nsrchf") else thin_cfg(X0, y0, s0, m)); return X, y, s, N.icc1(X, s)
def run(Xtr, ytr, Xva, yva, seed):
    clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=seed, n_jobs=4).fit(Xtr, ytr)
    return clf.score(Xtr, ytr), clf.score(Xva, yva)
cells, t0 = [], time.time()
NAMES = sys.argv[1].split(",") if len(sys.argv) > 1 else ["gaitpdb", "gaitndd", "mitdb", "fantasia", "nsrchf", "ptb", "eegmat"]
TAG = sys.argv[2] if len(sys.argv) > 2 else "all"
for name in NAMES:
    for m in (4, 12, "all"):
        X, y, s, rho = cfg(name, m); nsub = len(np.unique(s))
        if nsub < 30: print(name, m, "not run"); continue
        mp = 0.8 * len(s) / nsub; c = mp * rho / (1 + (mp - 1) * rho); rec = {"record": [], "subject": []}
        for seed in range(10):
            for mode in ("record", "subject"):
                if name in ("gaitpdb", "gaitndd", "mitdb"): v, t = F.split(s, mode, np.random.default_rng(seed * 7 + (0 if mode == "record" else 1)))
                else:
                    rg = np.random.default_rng(seed) if mode == "record" else None
                    v, t = None, None
                rec[mode].append((seed, v, t))
        # new-style datasets draw both modes from one generator per seed, in the order record, subject
        res = {"record": [], "subject": []}
        for seed in range(10):
            if name in ("gaitpdb", "gaitndd", "mitdb"):
                for mode in ("record", "subject"):
                    _, v, t = rec[mode][seed]; res[mode].append(run(X[t], y[t], X[v], y[v], seed))
            else:
                rg = np.random.default_rng(seed)
                for mode in ("record", "subject"):
                    v, t = make_split(s, mode, 0.20, rg); res[mode].append(run(X[t], y[t], X[v], y[v], seed))
        rv = np.array([b for _, b in res["record"]]); sv = np.array([b for _, b in res["subject"]]); d = rv - sv
        cell = dict(dataset=name, m=str(m), learner="forest", n_subjects=int(nsub), n_records=int(len(s)), rho=rho, c=c, infl=float(d.mean()), infl_se=float(d.std(ddof=1) / np.sqrt(10)),
                    rec_val=float(rv.mean()), sub_val=float(sv.mean()), T_RW=float(np.mean([a for a, _ in res["record"]])), T_SW=float(np.mean([a for a, _ in res["subject"]])),
                    runs={k: [[float(a), float(b)] for a, b in v] for k, v in res.items()}, rgap=float(np.mean([a - b for a, b in res["record"]])), sgap=float(np.mean([a - b for a, b in res["subject"]])))
        cells.append(cell); print(cell, "t=%ds" % (time.time() - t0), flush=True)
        json.dump(dict(cells=cells), open(os.path.join(out, "forest_cells_%s.json" % TAG), "w"), indent=1)
