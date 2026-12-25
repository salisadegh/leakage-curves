"""Sensitivity of the network results to the learning rate (exploratory; no criteria were set in advance).

All 21 network cells are run again with the record subsets, splits and seeds of the main experiments, with a learning
rate of 0.3 for 1,000 full-batch steps in place of 1.0 for 300 steps (the same product of learning rate and steps).

Reads   the feature tables (see run_loss_curves.tables), results/tables/cells_network_logistic.csv,
        results/losscurves/losscurves_runs.json
Writes  results/sensitivity/learning_rate.json
"""
import csv, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import curvehealth_first as F
from leakpurge import make_split
import run_loss_curves as L
from evaluate_all import auroc

LR, STEPS = 0.3, 1000
OUT = os.path.join(ROOT, "results", "sensitivity")


def main():
    os.makedirs(OUT, exist_ok=True); T = L.tables(); cells, runs, t0 = [], [], time.time()
    for name in L.NAMES:
        first = name in L.FIRST; X0, y0, s0 = T[name]
        for m in (4, 12, "all"):
            X, y, s = (F.thin(X0, y0, s0, None if m == "all" else m) if first else L.thin_new(X0, y0, s0, m)); y = np.asarray(y).astype(int)
            cell = {"record": [], "subject": []}
            for seed in range(10):
                rg = None if first else np.random.default_rng(seed)
                for mode in ("record", "subject"):
                    if first:
                        v, t = F.split(s, mode, np.random.default_rng(seed * 7 + (0 if mode == "record" else 1)))
                        r = L.fit_first(X[t], y[t], X[v], y[v], 64, seed, steps=STEPS, lr=LR)
                    else:
                        v, t = make_split(s, mode, 0.20, rg)
                        r = L.fit_new(X[t], y[t], X[v], y[v], 64, seed, steps=STEPS, lr=LR)
                    r.update(dataset=name, m=str(m), seed=seed, mode=mode); cell[mode].append(r); runs.append(r)
            fin = lambda mode, key: np.array([x[key][-1] for x in cell[mode]])
            rise = lambda mode: float(np.mean([x["lval"][-1] - min(x["lval"]) > 0.01 for x in cell[mode]]))
            rt, rv, st, sv = fin("record", "train"), fin("record", "val"), fin("subject", "train"), fin("subject", "val")
            cells.append(dict(dataset=name, m=str(m), rtrain=float(rt.mean()), rval=float(rv.mean()), strain=float(st.mean()), sval=float(sv.mean()),
                              rgap=float((rt - rv).mean()), sgap=float((st - sv).mean()), infl=float(rv.mean() - sv.mean()),
                              rlgap=float((fin("record", "lval") - fin("record", "ltrain")).mean()), slgap=float((fin("subject", "lval") - fin("subject", "ltrain")).mean()),
                              rrise_share=rise("record"), srise_share=rise("subject")))
            print(name, m, "infl=%.4f rgap=%.4f sgap=%.4f" % (cells[-1]["infl"], cells[-1]["rgap"], cells[-1]["sgap"]), "t=%ds" % (time.time() - t0), flush=True)
    ref = {(r["dataset"], r["m"]): r for r in csv.DictReader(open(os.path.join(ROOT, "results", "tables", "cells_network_logistic.csv"))) if r["learner"] == "mlp"}
    a = np.array([c["infl"] for c in cells]); b = np.array([float(ref[(c["dataset"], c["m"])]["infl"]) for c in cells])
    gd = np.array([c["sgap"] - c["rgap"] for c in cells]); tt = np.array([c["strain"] - c["rtrain"] for c in cells])
    gaps = np.array([x["train"][-1] - x["val"][-1] for x in runs]); isrec = np.array([x["mode"] == "record" for x in runs])
    inf = [c for c in cells if c["infl"] >= 0.05]
    saw = lambda rr: float(np.mean([np.mean(np.abs(np.diff(x["val"]))) for x in rr]))
    base = [x for x in json.load(open(os.path.join(ROOT, "results", "losscurves", "losscurves_runs.json"))) if x["learner"] == "mlp" and x["dataset"] == "eegmat" and x["m"] == "all" and x["mode"] == "subject"]
    here = [x for x in runs if x["dataset"] == "eegmat" and x["m"] == "all" and x["mode"] == "subject"]
    summary = dict(learning_rate=LR, steps=STEPS, n_cells=len(cells), n_runs=len(runs),
                   ordering_strict=int(sum(c["rgap"] <= c["sgap"] for c in cells)), ordering_tolerance=int(sum(c["rgap"] <= c["sgap"] + 0.01 for c in cells)),
                   ordering_exceptions=["%s_m%s infl=%.3f" % (c["dataset"], c["m"], c["infl"]) for c in cells if c["rgap"] > c["sgap"]],
                   loss_gap_ordering=int(sum(c["rlgap"] <= c["slgap"] for c in cells)),
                   inflation_range=[float(a.min()), float(a.max())], cells_inflation_ge_0p05=len(inf),
                   training_term_range=[float(tt.min()), float(tt.max())], training_term_within_0p03=int((np.abs(tt) <= 0.03).sum()),
                   r_gap_difference_inflation=float(np.corrcoef(gd, a)[0, 1]),
                   r_inflation_with_main_setting=float(np.corrcoef(a, b)[0, 1]), max_abs_change_inflation=float(np.abs(a - b).max()), mean_abs_change_inflation=float(np.abs(a - b).mean()),
                   auroc_gap_record_runs=float(auroc(gaps, isrec.astype(int))), flag10_record=float((gaps[isrec] > 0.10).mean()), flag10_subject=float((gaps[~isrec] > 0.10).mean()),
                   rise_share_record_informative=float(np.mean([c["rrise_share"] for c in inf])), rise_share_subject_informative=float(np.mean([c["srise_share"] for c in inf])),
                   eegmat_all_subject_mean_abs_change_between_checkpoints=dict(main_setting=saw(base), this_setting=saw(here)))
    json.dump(dict(cells=cells, summary=summary), open(os.path.join(OUT, "learning_rate.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
