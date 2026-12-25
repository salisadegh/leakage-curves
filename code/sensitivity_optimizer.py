"""Sensitivity of the network results to the optimiser and the architecture (exploratory; no criteria were set in advance).

All 21 configurations are run again with the record subsets, splits and seeds of the main experiments and a different
recipe: a network with two hidden layers (128 and 64 rectified linear units) trained by Adam (learning rate 0.001,
mini-batches of 64, L2 penalty 0.0001) for 100 epochs, as implemented in scikit-learn (MLPClassifier.partial_fit, one
call per epoch). Features are standardised with training-set statistics. Accuracy and mean logistic loss on the
training and validation sets are recorded after every epoch.

Reads   the feature tables (see run_loss_curves.tables) and results/tables/cells_network_logistic.csv
Writes  results/sensitivity/optimizer.json (cells and summary) and results/sensitivity/optimizer_runs.json (one entry per run)
"""
import csv, json, os, sys, time
import numpy as np
from sklearn.neural_network import MLPClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import curvehealth_first as F
from leakpurge import make_split
import run_loss_curves as L
from evaluate_all import auroc

EPOCHS, HIDDEN, LR, BATCH, ALPHA = 100, (128, 64), 1e-3, 64, 1e-4
OUT = os.path.join(ROOT, "results", "sensitivity")


def fit_adam(Xtr, ytr, Xva, yva, seed, epochs=EPOCHS):
    """Train for a number of epochs and record accuracy and mean logistic loss after each."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8; Z = (Xtr - mu) / sd; V = (Xva - mu) / sd
    net = MLPClassifier(hidden_layer_sizes=HIDDEN, activation="relu", solver="adam", learning_rate_init=LR,
                        batch_size=min(BATCH, len(Z)), alpha=ALPHA, shuffle=True, random_state=seed)
    out = dict(train=[], val=[], ltrain=[], lval=[])
    for _ in range(epochs):
        net.partial_fit(Z, ytr, classes=[0, 1])
        for A, y, ka, kl in ((Z, ytr, "train", "ltrain"), (V, yva, "val", "lval")):
            p = np.clip(net.predict_proba(A)[:, 1], 1e-12, 1 - 1e-12)
            out[ka].append(round(float(((p > 0.5).astype(int) == y).mean()), 6))
            out[kl].append(round(float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), 6))
    return out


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
                    if first: v, t = F.split(s, mode, np.random.default_rng(seed * 7 + (0 if mode == "record" else 1)))
                    else: v, t = make_split(s, mode, 0.20, rg)
                    r = fit_adam(X[t], y[t], X[v], y[v], seed)
                    r.update(dataset=name, m=str(m), seed=seed, mode=mode, n_train=int(len(t)), n_val=int(len(v))); cell[mode].append(r); runs.append(r)
            fin = lambda mode, key: np.array([x[key][-1] for x in cell[mode]])
            rise = lambda mode: float(np.mean([x["lval"][-1] - min(x["lval"]) > 0.01 for x in cell[mode]]))
            rt, rv, st, sv = fin("record", "train"), fin("record", "val"), fin("subject", "train"), fin("subject", "val")
            cells.append(dict(dataset=name, m=str(m), rtrain=float(rt.mean()), rval=float(rv.mean()), strain=float(st.mean()), sval=float(sv.mean()),
                              rgap=float((rt - rv).mean()), sgap=float((st - sv).mean()), infl=float(rv.mean() - sv.mean()),
                              infl_se=float(np.sqrt(rv.var(ddof=1) / len(rv) + sv.var(ddof=1) / len(sv))),
                              rlgap=float((fin("record", "lval") - fin("record", "ltrain")).mean()), slgap=float((fin("subject", "lval") - fin("subject", "ltrain")).mean()),
                              rrise_share=rise("record"), srise_share=rise("subject")))
            print(name, m, "infl=%.4f rgap=%.4f sgap=%.4f" % (cells[-1]["infl"], cells[-1]["rgap"], cells[-1]["sgap"]), "t=%ds" % (time.time() - t0), flush=True)
    ref = {(r["dataset"], r["m"]): r for r in csv.DictReader(open(os.path.join(ROOT, "results", "tables", "cells_network_logistic.csv"))) if r["learner"] == "mlp"}
    a = np.array([c["infl"] for c in cells]); b = np.array([float(ref[(c["dataset"], c["m"])]["infl"]) for c in cells])
    gd = np.array([c["sgap"] - c["rgap"] for c in cells]); tt = np.array([c["strain"] - c["rtrain"] for c in cells])
    gaps = np.array([x["train"][-1] - x["val"][-1] for x in runs]); isrec = np.array([x["mode"] == "record" for x in runs])
    inf = [c for c in cells if c["infl"] >= 0.05]
    summary = dict(epochs=EPOCHS, hidden_layers=list(HIDDEN), learning_rate=LR, batch_size=BATCH, l2_penalty=ALPHA, n_cells=len(cells), n_runs=len(runs),
                   ordering_strict=int(sum(c["rgap"] <= c["sgap"] for c in cells)), ordering_tolerance=int(sum(c["rgap"] <= c["sgap"] + 0.01 for c in cells)),
                   ordering_exceptions=["%s_m%s infl=%.3f" % (c["dataset"], c["m"], c["infl"]) for c in cells if c["rgap"] > c["sgap"]],
                   loss_gap_ordering=int(sum(c["rlgap"] <= c["slgap"] for c in cells)),
                   inflation_range=[float(a.min()), float(a.max())], cells_inflation_ge_0p05=len(inf), cells_inflation_positive=int((a > 0).sum()),
                   training_accuracy_final_range=dict(record=[float(min(c["rtrain"] for c in cells)), float(max(c["rtrain"] for c in cells))],
                                                      subject=[float(min(c["strain"] for c in cells)), float(max(c["strain"] for c in cells))]),
                   training_term_range=[float(tt.min()), float(tt.max())], training_term_mean_abs=float(np.abs(tt).mean()), training_term_within_0p03=int((np.abs(tt) <= 0.03).sum()),
                   r_gap_difference_inflation=float(np.corrcoef(gd, a)[0, 1]), median_abs_gap_difference_minus_inflation=float(np.median(np.abs(gd - a))),
                   r_inflation_with_main_setting=float(np.corrcoef(a, b)[0, 1]), max_abs_change_inflation=float(np.abs(a - b).max()), mean_abs_change_inflation=float(np.abs(a - b).mean()),
                   mean_change_inflation=float((a - b).mean()),
                   auroc_gap_record_runs=float(auroc(gaps, isrec.astype(int))),
                   flag10_record=float((gaps[isrec] > 0.10).mean()), flag10_subject=float((gaps[~isrec] > 0.10).mean()),
                   flag20_record=float((gaps[isrec] > 0.20).mean()), flag20_subject=float((gaps[~isrec] > 0.20).mean()),
                   mean_gap_record=float(gaps[isrec].mean()), mean_gap_subject=float(gaps[~isrec].mean()),
                   rise_share_record_informative=float(np.mean([c["rrise_share"] for c in inf])), rise_share_subject_informative=float(np.mean([c["srise_share"] for c in inf])),
                   seconds=round(time.time() - t0))
    json.dump(dict(cells=cells, summary=summary), open(os.path.join(OUT, "optimizer.json"), "w"), indent=1)
    json.dump(runs, open(os.path.join(OUT, "optimizer_runs.json"), "w"))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
