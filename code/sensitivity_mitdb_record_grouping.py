"""Sensitivity check for MIT-BIH: grouping by record, as pre-specified, instead of by patient.

Records 201 and 202 come from one patient. The main analyses group them as one patient. The pre-specification named the
record as the grouping unit; here the nine MIT-BIH cells (network, logistic regression and random forest; 4, 12 and all
beats per unit) are repeated with the record as the unit, for both splits, with the same seeds. Subject-wise runs in this
variant can place the two records on opposite sides, so they are not leak-free; the number of such splits is reported.

Reads   .cache_gait_mitdb/mitdb_beats.npz, results/tables/cells_network_logistic.csv, results/tables/cells_forest.csv
Writes  results/sensitivity/mitdb_record_grouping.json
"""
import csv, json, os, sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import curvehealth_first as F
from run_loss_curves import fit_first


def stored():
    out = {}
    for name in ("cells_network_logistic.csv", "cells_forest.csv"):
        for r in csv.DictReader(open(os.path.join(ROOT, "results", "tables", name))):
            if r["dataset"] == "mitdb": out[(r["m"], r["learner"])] = {k: float(r[k]) for k in ("rval", "rgap", "strain", "sval", "sgap", "infl")}
    return out


def fit(learner, Xtr, ytr, Xva, yva, seed):
    if learner == "forest":
        clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=seed, n_jobs=4).fit(Xtr, ytr); return clf.score(Xtr, ytr), clf.score(Xva, yva)
    r = fit_first(Xtr, ytr, Xva, yva, 64 if learner == "mlp" else 0, seed); return r["train"][-1], r["val"][-1]


def main():
    z = np.load(os.path.join(ROOT, ".cache_gait_mitdb", "mitdb_beats.npz"), allow_pickle=True)
    X0, y0, rec = z["X"].astype(float), z["y"].astype(int), np.asarray(z["record"]); ref = stored(); cells = []
    for m in (4, 12, "all"):
        X, y, s = F.thin(X0, y0, rec, None if m == "all" else m)
        for learner in ("mlp", "logreg", "forest"):
            st = ref[(str(m), learner)]; runs = {"record": [], "subject": []}; apart = 0
            for seed in range(10):
                for mode in ("record", "subject"):
                    v, t = F.split(s, mode, np.random.default_rng(seed * 7 + (0 if mode == "record" else 1)))
                    if mode == "subject": apart += int(np.isin(201, s[v]) != np.isin(202, s[v]))
                    runs[mode].append(fit(learner, X[t], y[t], X[v], y[v], seed))
            r = np.array(runs["record"]); q = np.array(runs["subject"])
            c = dict(m=str(m), learner=learner, patient_rval=st["rval"], patient_sval=st["sval"], patient_infl=st["infl"],
                     record_rval=float(r[:, 1].mean()), record_sval=float(q[:, 1].mean()), record_infl=float(r[:, 1].mean() - q[:, 1].mean()),
                     record_rgap=float((r[:, 0] - r[:, 1]).mean()), record_sgap=float((q[:, 0] - q[:, 1]).mean()), splits_with_pair_apart=apart)
            cells.append(c); print(c, flush=True)
    d = lambda k: [c["record_" + k] - c["patient_" + k] for c in cells]
    summary = dict(change_sval_range=[min(d("sval")), max(d("sval"))], change_infl_range=[min(d("infl")), max(d("infl"))],
                   splits_with_pair_apart=[c["splits_with_pair_apart"] for c in cells])
    out = os.path.join(ROOT, "results", "sensitivity"); os.makedirs(out, exist_ok=True)
    json.dump(dict(cells=cells, summary=summary), open(os.path.join(out, "mitdb_record_grouping.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
