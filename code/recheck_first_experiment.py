
"""Run the replication code on the nine configurations of the first three datasets and compare with the stored cells.

Reads   .cache_gait_mitdb/pdb.npz, ndd.npz, mitdb_beats.npz (feature tables of the first experiment)
        results/curvehealth/curvehealth_cells.json (stored cells of the first experiment)
Writes  results/review/recheck_first_experiment.json
The learner and the split are those of code/curvehealth_new.py; only the data differ from the replication.
This check was added after the results were seen.
"""
import json, os, sys
import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from leakpurge import make_split
from curvehealth_new import fit_track

FILES = {"gaitpdb": "pdb.npz", "gaitndd": "ndd.npz", "mitdb": "mitdb_beats.npz"}

def load(name):
    z = np.load(os.path.join(ROOT, ".cache_gait_mitdb", FILES[name]), allow_pickle=True)
    return z["X"].astype(float), z["y"].astype(int), np.asarray(z["subj"])

def config(name, m):
    X, y, s = load(name); rng = np.random.default_rng(777); idx = []
    for u in np.unique(s):
        ii = np.where(s == u)[0]
        if m == "all": idx.extend(ii)
        elif len(ii) >= m: idx.extend(rng.choice(ii, m, replace=False))
    idx = np.array(sorted(idx)); return X[idx], y[idx], s[idx]

def main():
    cells, runs = [], []
    for name in ("gaitpdb", "gaitndd", "mitdb"):
        for m in (4, 12, "all"):
            X, y, s = config(name, m)
            for learner, hidden in (("mlp", 64), ("logreg", 0)):
                rec = {"record": [], "subject": []}
                for seed in range(10):
                    rg = np.random.default_rng(seed)
                    for mode in ("record", "subject"):
                        v, tr = make_split(s, mode, 0.20, rg)
                        a, b = fit_track(X[tr], y[tr], X[v], y[v], hidden, seed)
                        rec[mode].append((a[-1], b[-1])); runs.append(dict(dataset=name, m=str(m), learner=learner, seed=seed, mode=mode, train=a, val=b))
                rv = np.array([b for _, b in rec["record"]]); sv = np.array([b for _, b in rec["subject"]])
                cells.append(dict(dataset=name, m=str(m), learner=learner, infl=float(rv.mean() - sv.mean()),
                                  infl_se=float(np.sqrt(rv.var(ddof=1) / 10 + sv.var(ddof=1) / 10)),
                                  rgap=float(np.mean([a - b for a, b in rec["record"]])), sgap=float(np.mean([a - b for a, b in rec["subject"]]))))
    old = {(c["cfg"].split("_m")[0], c["cfg"].split("_m")[1], "mlp" if c["learner"] == "mlp" else "logreg"): c
           for c in json.load(open(os.path.join(ROOT, "results", "curvehealth", "curvehealth_cells.json")))["cells"]}
    diff = np.array([c["infl"] - old[(c["dataset"], c["m"], c["learner"])]["infl"] for c in cells])
    mlp = [c for c in cells if c["learner"] == "mlp"]; cs = [old[(c["dataset"], c["m"], "mlp")]["c"] for c in mlp]
    summary = dict(inflation_difference_mean=float(diff.mean()), inflation_difference_mean_abs=float(np.abs(diff).mean()),
                   inflation_difference_max_abs=float(np.abs(diff).max()),
                   spearman_c_inflation_stored=float(spearmanr(cs, [old[(c["dataset"], c["m"], "mlp")]["infl"] for c in mlp]).correlation),
                   spearman_c_inflation_recheck=float(spearmanr(cs, [c["infl"] for c in mlp]).correlation),
                   dominance_cells=int(sum(c["rgap"] <= c["sgap"] + 0.01 for c in cells)), cells=len(cells))
    out = os.path.join(ROOT, "results", "review"); os.makedirs(out, exist_ok=True)
    json.dump(dict(summary=summary, cells=cells, runs=runs), open(os.path.join(out, "recheck_first_experiment.json"), "w"))
    print(json.dumps(summary, indent=1))

if __name__ == "__main__":
    main()
