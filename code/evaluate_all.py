
"""Recompute every reported number of the curve-health experiment and its replication from the stored runs.

Reads   results/curvehealth/curvehealth_runs.json (18 cells, first experiment)
        results/newdata/newdata_runs.json and newdata_cells.json (12 cells, replication)
Writes  results/review/evaluate_all.json and results/review/cells_all.csv
Sections A and B follow the pre-specified criteria (prereg/PREREG_curvehealth.md, prereg/PREREG_newdata.md).
Section C holds analyses added after the results were seen; they are exploratory.
"""
import json, os, sys, csv
import numpy as np
from scipy.stats import spearmanr, rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "review")

def auroc(score, pos):
    score = np.asarray(score, float); pos = np.asarray(pos, int)
    r = rankdata(score); n1 = pos.sum(); n0 = len(pos) - n1
    return float((r[pos == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def curve_features(run):
    g = np.array(run["train"]) - np.array(run["val"]); v = np.array(run["val"])
    return np.concatenate([g, [(v[-1] - v[-5]) / 100.0]])

def logreg(Xt, yt, steps=3000, lr=0.1, l2=1e-2):
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-8; Z = (Xt - mu) / sd; w = np.zeros(Z.shape[1]); b = 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w + b))); g = p - yt; w -= lr * (Z.T @ g / len(yt) + l2 * w); b -= lr * g.mean()
    return lambda A: ((A - mu) / sd) @ w + b

def lodo_classifier(runs, **fit):
    F = np.array([curve_features(r) for r in runs]); ds = np.array([r["dataset"] for r in runs])
    pos = np.array([r["mode"] == "record" for r in runs]).astype(int); score = np.zeros(len(runs))
    for d in np.unique(ds):
        te = ds == d; f = logreg(F[~te], pos[~te], **fit); score[te] = f(F[te])
    return auroc(score, pos), {str(d): auroc(score[ds == d], pos[ds == d]) for d in np.unique(ds)}

def load():
    J = json.load(open(os.path.join(ROOT, "results", "curvehealth", "curvehealth_runs.json")))
    runs = []
    for r in J["runs"]:
        cf = J["cfgs"][r["cfg"]]
        runs.append(dict(dataset=r["dataset"], m=r["cfg"].split("_m")[1], learner="mlp" if r["learner"] == "mlp" else "logreg",
                         seed=r["seed"], mode=r["mode"], train=r["train"], val=r["val"], rho=cf["rho"], c=cf["c"],
                         nsub=cf["subjects"], nrec=cf["n"], new=False))
    NC = {(c["dataset"], c["m"]): c for c in json.load(open(os.path.join(ROOT, "results", "newdata", "newdata_cells.json")))["cells"]}
    for r in json.load(open(os.path.join(ROOT, "results", "newdata", "newdata_runs.json"))):
        cf = NC[(r["dataset"], r["m"])]
        runs.append(dict(dataset=r["dataset"], m=r["m"], learner=r["learner"], seed=r["seed"], mode=r["mode"], train=r["train"],
                         val=r["val"], rho=cf["rho"], c=cf["c"], nsub=cf["n_subjects"], nrec=cf["n_records"], new=True))
    for r in runs:
        r["gap"] = r["train"][-1] - r["val"][-1]; r["tfin"] = r["train"][-1]; r["vfin"] = r["val"][-1]
    return runs

def cells_from(runs, pick=None):
    """Cell table. pick maps (cell key, mode) -> array of run indices to use (for resampling seeds)."""
    groups = {}
    for r in runs:
        groups.setdefault((r["dataset"], r["m"], r["learner"]), {"record": [], "subject": []})[r["mode"]].append(r)
    out = []
    for key, d in groups.items():
        rec, sub = d["record"], d["subject"]
        if pick is not None:
            rec = [rec[i] for i in pick[(key, "record")]]; sub = [sub[i] for i in pick[(key, "subject")]]
        rt = np.array([x["tfin"] for x in rec]); rv = np.array([x["vfin"] for x in rec])
        st = np.array([x["tfin"] for x in sub]); sv = np.array([x["vfin"] for x in sub])
        a = rec[0]
        out.append(dict(dataset=key[0], m=key[1], learner=key[2], new=a["new"], nsub=a["nsub"], nrec=a["nrec"], rho=a["rho"], c=a["c"],
                        rtrain=rt.mean(), rval=rv.mean(), strain=st.mean(), sval=sv.mean(), rgap=(rt - rv).mean(), sgap=(st - sv).mean(),
                        infl=rv.mean() - sv.mean(),
                        infl_se=float(np.sqrt(rv.var(ddof=1) / len(rv) + sv.var(ddof=1) / len(sv))) if pick is None else float("nan")))
    return out

def sp(x, y):
    r = spearmanr(x, y); return float(r.correlation), float(r.pvalue)

def main():
    os.makedirs(OUT, exist_ok=True)
    runs = load(); cells = cells_from(runs); res = {}
    old = [c for c in cells if not c["new"]]; new = [c for c in cells if c["new"]]
    oruns = [r for r in runs if not r["new"]]; nruns = [r for r in runs if r["new"]]
    P = lambda *a: print(*a, flush=True)

    # ---------------- A. first experiment, pre-specified criteria ----------------
    A = {}
    A["H1a_cells_pass"] = int(sum(c["rgap"] <= c["sgap"] + 0.01 for c in old)); A["H1a_cells"] = len(old)
    A["H1b_spearman_rgap_infl"] = sp([c["rgap"] for c in old], [c["infl"] for c in old])
    gap = np.array([r["gap"] for r in oruns]); pos = np.array([r["mode"] == "record" for r in oruns]).astype(int)
    A["H1c_auroc_gap"] = auroc(gap, pos)
    A["H1d_10pt"] = [float((gap[pos == 1] > 0.10).mean()), float((gap[pos == 0] > 0.10).mean())]
    A["H1d_20pt"] = [float((gap[pos == 1] > 0.20).mean()), float((gap[pos == 0] > 0.20).mean())]
    A["H1e_lodo"] = lodo_classifier(oruns)
    mlp_old = [c for c in old if c["learner"] == "mlp"]
    A["H2_spearman_c_infl"] = sp([c["c"] for c in mlp_old], [c["infl"] for c in mlp_old])
    big = {(c["dataset"], c["m"], c["learner"]) for c in old if c["infl"] >= 0.05}
    A["reported_cells_infl_ge_0.05"] = len(big)
    A["reported_healthy_rec"] = float(np.mean([r["gap"] < 0.10 for r in oruns if r["mode"] == "record" and (r["dataset"], r["m"], r["learner"]) in big]))
    A["reported_healthy_sub"] = float(np.mean([r["gap"] < 0.10 for r in oruns if r["mode"] == "subject" and (r["dataset"], r["m"], r["learner"]) in big]))
    A["max_rgap"] = float(max(c["rgap"] for c in old)); A["mlp_infl_range"] = [float(min(c["infl"] for c in mlp_old)), float(max(c["infl"] for c in mlp_old))]
    res["A_first_experiment"] = A

    # ---------------- B. replication, pre-specified criteria ----------------
    B = {}
    mlp_new = [c for c in new if c["learner"] == "mlp"]
    maxinfl = {d: float(max(c["infl"] for c in mlp_new if c["dataset"] == d)) for d in sorted({c["dataset"] for c in new})}
    informative = [d for d, v in maxinfl.items() if v >= 0.05]
    B["N0_max_mlp_inflation"] = maxinfl; B["N0_informative"] = informative
    B["N1_cells_pass"] = int(sum(c["rgap"] <= c["sgap"] + 0.01 for c in new))
    B["N1_margins_rgap_minus_sgap"] = {"%s_m%s_%s" % (c["dataset"], c["m"], c["learner"]): float(c["rgap"] - c["sgap"]) for c in new}
    gap = np.array([r["gap"] for r in nruns]); pos = np.array([r["mode"] == "record" for r in nruns]).astype(int)
    B["N2_auroc_gap"] = auroc(gap, pos)
    B["N2_10pt"] = [float((gap[pos == 1] > 0.10).mean()), float((gap[pos == 0] > 0.10).mean())]
    B["N2_20pt"] = [float((gap[pos == 1] > 0.20).mean()), float((gap[pos == 0] > 0.20).mean())]
    X = np.array([[1.0, c["c"]] for c in mlp_old]); yv = np.array([c["infl"] for c in mlp_old]); beta = np.linalg.lstsq(X, yv, rcond=None)[0]
    inf_new = [c for c in mlp_new if c["dataset"] in informative]
    pred = [float(beta[0] + beta[1] * c["c"]) for c in inf_new]
    B["N3a_ols"] = [float(beta[0]), float(beta[1])]; B["N3a_pred"] = pred; B["N3a_obs"] = [float(c["infl"]) for c in inf_new]
    B["N3a_mae"] = float(np.mean(np.abs(np.array(pred) - np.array(B["N3a_obs"]))))
    law = mlp_old + inf_new
    B["N3b_spearman"] = sp([c["c"] for c in law], [c["infl"] for c in law]); B["N3b_n"] = len(law)
    B["N3c_leave_one_dataset_out"] = {d: sp([c["c"] for c in law if c["dataset"] != d], [c["infl"] for c in law if c["dataset"] != d])[0] for d in sorted({c["dataset"] for c in law})}
    B["N4_lodo"] = lodo_classifier(runs)
    big = {(c["dataset"], c["m"], c["learner"]) for c in cells if c["infl"] >= 0.05}
    B["reported_cells_infl_ge_0.05"] = len(big)
    B["reported_healthy_rec"] = float(np.mean([r["gap"] < 0.10 for r in runs if r["mode"] == "record" and (r["dataset"], r["m"], r["learner"]) in big]))
    B["reported_healthy_sub"] = float(np.mean([r["gap"] < 0.10 for r in runs if r["mode"] == "subject" and (r["dataset"], r["m"], r["learner"]) in big]))
    res["B_replication"] = B

    # ---------------- C. exploratory, added after the results were seen ----------------
    Cx = {}
    resid = [abs((c["sgap"] - c["rgap"]) - (c["infl"] + c["strain"] - c["rtrain"])) for c in cells]
    dtr = np.array([c["strain"] - c["rtrain"] for c in cells])
    Cx["identity_max_residual"] = float(max(resid))
    Cx["train_diff_sub_minus_rec"] = dict(mean=float(dtr.mean()), min=float(dtr.min()), max=float(dtr.max()), mean_abs=float(np.abs(dtr).mean()))
    Cx["gap_diff_minus_infl_max_abs"] = float(np.max(np.abs(dtr)))
    Cx["infl_se_range"] = [float(min(c["infl_se"] for c in cells)), float(max(c["infl_se"] for c in cells))]
    Cx["cells_with_negative_inflation"] = ["%s_m%s_%s" % (c["dataset"], c["m"], c["learner"]) for c in cells if c["infl"] < 0]
    gapall = np.array([r["gap"] for r in runs]); posall = np.array([r["mode"] == "record" for r in runs]).astype(int)
    Cx["auroc_gap_all_runs"] = auroc(gapall, posall)
    Cx["rules_all_runs_10pt"] = [float((gapall[posall == 1] > 0.10).mean()), float((gapall[posall == 0] > 0.10).mean())]
    Cx["dominance_all_cells"] = [int(sum(c["rgap"] <= c["sgap"] + 0.01 for c in cells)), len(cells)]
    Cx["dominance_strict_all_cells"] = int(sum(c["rgap"] <= c["sgap"] for c in cells))
    mlp15 = [c for c in cells if c["learner"] == "mlp"]; lr15 = [c for c in cells if c["learner"] == "logreg"]
    mbar = lambda c: c["nrec"] / c["nsub"]
    for name, S in (("mlp_9", mlp_old), ("mlp_12", law), ("mlp_15", mlp15), ("logreg_9", [c for c in old if c["learner"] == "logreg"]), ("logreg_15", lr15)):
        Cx["spearman_infl_vs_c_" + name] = sp([c["c"] for c in S], [c["infl"] for c in S])
        Cx["spearman_infl_vs_rho_" + name] = sp([c["rho"] for c in S], [c["infl"] for c in S])
        Cx["spearman_infl_vs_m_" + name] = sp([mbar(c) for c in S], [c["infl"] for c in S])
    Cx["lodo_spearman_mlp_15"] = {d: sp([c["c"] for c in mlp15 if c["dataset"] != d], [c["infl"] for c in mlp15 if c["dataset"] != d])[0] for d in sorted({c["dataset"] for c in mlp15})}
    Cx["within_dataset_spearman_mlp"] = {d: sp([c["c"] for c in mlp15 if c["dataset"] == d], [c["infl"] for c in mlp15 if c["dataset"] == d])[0] for d in sorted({c["dataset"] for c in mlp15})}
    Cx["saturation_c_at_all_records_mlp"] = {c["dataset"]: [float(c["c"]), float(c["infl"])] for c in mlp15 if c["m"] == "all"}
    # sensitivity of the leave-one-dataset-out classifier to how it is fitted (5 datasets)
    grid = [(st, l2) for st in (300, 1000, 3000, 5000) for l2 in (0.0, 1e-3, 1e-2, 1e-1)]
    sens = {"steps=%d,l2=%g" % (st, l2): lodo_classifier(runs, steps=st, l2=l2)[0] for st, l2 in grid}
    Cx["N4_classifier_sensitivity"] = sens
    Cx["N4_classifier_sensitivity_range"] = [float(min(sens.values())), float(max(sens.values())), len(sens)]
    sens3 = {"steps=%d,l2=%g" % (st, l2): lodo_classifier(oruns, steps=st, l2=l2)[0] for st, l2 in grid}
    Cx["H1e_classifier_sensitivity_range"] = [float(min(sens3.values())), float(max(sens3.values())), len(sens3)]
    # all-records configurations: gaps and inflation
    Cx["all_records_cells"] = {"%s_%s" % (c["dataset"], c["learner"]): dict(c=float(c["c"]), rtrain=float(c["rtrain"]), rval=float(c["rval"]), strain=float(c["strain"]),
                               sval=float(c["sval"]), rgap=float(c["rgap"]), sgap=float(c["sgap"]), infl=float(c["infl"]), sgap_minus_infl=float(c["sgap"] - c["infl"]))
                               for c in cells if c["m"] == "all"}
    # hidden share of the subject-wise gap
    hs = lambda c: (c["sgap"] - c["rgap"]) / c["sgap"]
    for name, S in (("mlp_15", mlp15), ("logreg_15", lr15)):
        Cx["hidden_share_" + name] = {"%s_m%s" % (c["dataset"], c["m"]): [float(c["c"]), float(hs(c)), float(c["sgap"])] for c in S}
        Cx["spearman_hidden_share_vs_c_" + name] = sp([c["c"] for c in S], [hs(c) for c in S])
        Cx["lodo_spearman_hidden_share_" + name] = {d: sp([c["c"] for c in S if c["dataset"] != d], [hs(c) for c in S if c["dataset"] != d])[0] for d in sorted({c["dataset"] for c in S})}
    # resampling seeds within cells
    rng = np.random.default_rng(20261218); keys = sorted({(r["dataset"], r["m"], r["learner"]) for r in runs})
    draws = {k: [] for k in ("mlp_9", "mlp_12", "mlp_15", "hs_mlp_15", "hs_logreg_15", "infl_logreg_15")}
    info = set(informative) | {c["dataset"] for c in old}
    for b in range(4000):
        pick = {(k, mode): rng.integers(0, 10, 10) for k in keys for mode in ("record", "subject")}
        cb = cells_from(runs, pick); m15 = [c for c in cb if c["learner"] == "mlp"]; l15 = [c for c in cb if c["learner"] == "logreg"]
        m9 = [c for c in m15 if not c["new"]]; m12 = [c for c in m15 if c["dataset"] in info]
        draws["mlp_9"].append(sp([c["c"] for c in m9], [c["infl"] for c in m9])[0])
        draws["mlp_12"].append(sp([c["c"] for c in m12], [c["infl"] for c in m12])[0])
        draws["mlp_15"].append(sp([c["c"] for c in m15], [c["infl"] for c in m15])[0])
        draws["infl_logreg_15"].append(sp([c["c"] for c in l15], [c["infl"] for c in l15])[0])
        draws["hs_mlp_15"].append(sp([c["c"] for c in m15], [hs(c) for c in m15])[0])
        draws["hs_logreg_15"].append(sp([c["c"] for c in l15], [hs(c) for c in l15])[0])
    Cx["seed_resampling_95pct"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 50)), float(np.percentile(v, 97.5))] for k, v in draws.items()}
    Cx["seed_resampling_share_above_0.6"] = {k: float(np.mean(np.array(v) > 0.6)) for k, v in draws.items()}
    res["C_exploratory"] = Cx

    json.dump(res, open(os.path.join(OUT, "evaluate_all.json"), "w"), indent=1)
    cols = ["dataset", "m", "learner", "nsub", "nrec", "rho", "c", "rtrain", "rval", "strain", "sval", "rgap", "sgap", "infl", "infl_se"]
    with open(os.path.join(OUT, "cells_all.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for c in cells: w.writerow([c[k] if isinstance(c[k], (str, int)) else round(float(c[k]), 6) for k in cols])
    P("written:", os.path.join(OUT, "evaluate_all.json"))

if __name__ == "__main__":
    main()
