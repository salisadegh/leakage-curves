"""Sensitivity check for MIT-BIH: records 201 and 202 come from one patient.

The experiments treat each record as a subject, so a subject-wise split can put one of the two records in validation
and the other in training. Here the subject-wise runs of the nine MIT-BIH cells (network, logistic regression and
random forest; 4, 12 and all beats per record) are repeated with the same record subsets, seeds and subject order in
two variants:
  removed   the validation set is unchanged; when exactly one of the two records is in validation, the other one is
            removed from the training set;
  together  the two records are always drawn into validation together (the validation set then changes as well).
Record-wise runs do not use the subject labels and are unchanged.

Reads   .cache_gait_mitdb/mitdb_beats.npz, results/tables/cells_network_logistic.csv, results/tables/cells_forest.csv
Writes  results/sensitivity/mitdb_same_patient.json
"""
import csv, json, os, sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import curvehealth_first as F
from run_loss_curves import fit_first

PAIR = (201, 202)


def split_subject(s, rng, variant, frac=0.2):
    """Subject-wise split of curvehealth_first.split ('stored'), or one of the two variants described above."""
    n = len(s); us = rng.permutation(np.unique(s)); chosen = []; c = 0
    for u in us:
        if u in chosen: continue
        group = [u] + ([q for q in PAIR if q != u] if variant == "together" and u in PAIR else [])
        for g in group:
            chosen.append(g); c += int((s == g).sum())
        if c >= frac * n: break
    out = list(chosen)
    if variant == "removed" and len(set(chosen) & set(PAIR)) == 1: out += [q for q in PAIR if q not in chosen]
    return np.where(np.isin(s, chosen))[0], np.where(~np.isin(s, out))[0], len(set(chosen) & set(PAIR)) == 1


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
    X0, y0, s0 = F.load(os.path.join(ROOT, ".cache_gait_mitdb", "mitdb_beats.npz")); ref = stored(); cells = []
    for m in (4, 12, "all"):
        X, y, s = F.thin(X0, y0, s0, None if m == "all" else m)
        for learner in ("mlp", "logreg", "forest"):
            st = ref[(str(m), learner)]; cell = dict(m=str(m), learner=learner, stored_sval=st["sval"], stored_sgap=st["sgap"], stored_infl=st["infl"], record_gap=st["rgap"])
            for variant in ("stored", "removed", "together"):
                res, apart = [], 0
                for seed in range(10):
                    v, t, ap = split_subject(s, np.random.default_rng(seed * 7 + 1), variant); apart += int(ap)
                    res.append(fit(learner, X[t], y[t], X[v], y[v], seed))
                tr = np.array([a for a, _ in res]); va = np.array([b for _, b in res])
                cell[variant] = dict(sval=float(va.mean()), sgap=float((tr - va).mean()), infl=float(st["rval"] - va.mean()), dominance=bool(st["rgap"] <= (tr - va).mean()), sval_by_seed=[float(b) for b in va])
                if variant == "stored": cell["splits_with_pair_apart"] = apart
            cells.append(cell)
            print(m, learner, "apart in %d of 10 | SW val stored %.4f removed %.4f together %.4f | inflation %.4f %.4f %.4f" % (
                cell["splits_with_pair_apart"], cell["stored"]["sval"], cell["removed"]["sval"], cell["together"]["sval"], cell["stored"]["infl"], cell["removed"]["infl"], cell["together"]["infl"]), flush=True)
    d = lambda var, key: [c[var][key] - c["stored"][key] for c in cells]
    summary = dict(max_abs_rerun_minus_stored_table=max(abs(c["stored"]["sval"] - c["stored_sval"]) for c in cells),
                   removed=dict(change_sval_range=[min(d("removed", "sval")), max(d("removed", "sval"))], change_infl_range=[min(d("removed", "infl")), max(d("removed", "infl"))],
                                dominance_cells=[int(sum(c["removed"]["dominance"] for c in cells)), len(cells)]),
                   together=dict(change_sval_range=[min(d("together", "sval")), max(d("together", "sval"))], change_infl_range=[min(d("together", "infl")), max(d("together", "infl"))],
                                 dominance_cells=[int(sum(c["together"]["dominance"] for c in cells)), len(cells)]))
    out = os.path.join(ROOT, "results", "sensitivity"); os.makedirs(out, exist_ok=True)
    json.dump(dict(cells=cells, summary=summary), open(os.path.join(out, "mitdb_same_patient.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
