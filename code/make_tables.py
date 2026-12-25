"""Tables of the article and the pooled statistics quoted in its text, built from the stored result files.

Reads   results/review/cells_all.csv, results/losscurves/losscurves_cell_table.csv and losscurves_cells.json,
        results/seventh/forest_cells_a.json and forest_cells_b.json, the feature tables
Writes  results/tables/*.csv and results/tables/summary_stats.json
"""
import csv, json, os, sys
import numpy as np
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from run_loss_curves import tables as feature_tables

OUT = os.path.join(ROOT, "results", "tables")
ORDER = ["gaitpdb", "gaitndd", "mitdb", "fantasia", "nsrchf", "ptb", "eegmat"]
NAME = {"gaitpdb": "gaitpdb", "gaitndd": "gaitndd", "mitdb": "MIT-BIH", "fantasia": "Fantasia", "nsrchf": "NSR vs CHF", "ptb": "PTB", "eegmat": "EEGMAT"}
MKEY = {"4": 0, "12": 1, "all": 2}


def write(name, rows, cols):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows: w.writerow([r[c] for c in cols])


def main():
    os.makedirs(OUT, exist_ok=True); S = {}
    # ---------------- datasets
    T = feature_tables(); rows = []
    for d in ORDER:
        X, y, s = T[d]; y = np.asarray(y).astype(int); us, cnt = np.unique(s, return_counts=True)
        ysub = np.array([y[s == u].mean() for u in us]); mixed = int(((ysub > 0) & (ysub < 1)).sum())
        rows.append(dict(dataset=NAME[d], subjects=len(us), records=len(y), per_subject_min=int(cnt.min()), per_subject_median=float(np.median(cnt)), per_subject_max=int(cnt.max()),
                         features=X.shape[1], share_label1_records=round(float(y.mean()), 4), majority_rate_records=round(float(max(y.mean(), 1 - y.mean())), 4),
                         subjects_all_label1=int((ysub == 1).sum()), subjects_all_label0=int((ysub == 0).sum()), subjects_mixed_label=mixed))
    write("table_datasets.csv", rows, list(rows[0].keys())); S["datasets"] = rows
    # ---------------- network and logistic cells (the runs behind the tables)
    first = {(c["dataset"], c["m"], c["learner"]): c for c in csv.DictReader(open(os.path.join(ROOT, "results", "review", "cells_all.csv")))}
    new = {(c["dataset"], c["m"], c["learner"]): c for c in csv.DictReader(open(os.path.join(ROOT, "results", "losscurves", "losscurves_cell_table.csv")))}
    rc = {(c["dataset"], c["m"]): c for c in json.load(open(os.path.join(ROOT, "results", "losscurves", "losscurves_cells.json")))["cells"]}
    cells = []
    for d in ORDER:
        for m in ("4", "12", "all"):
            for l in ("mlp", "logreg"):
                k = (d, m, l); src = first[k] if k in first else new[k]
                c = {q: float(src[q]) for q in ("rtrain", "rval", "strain", "sval", "rgap", "sgap", "infl", "infl_se")}
                c.update(dataset=d, m=m, learner=l, rho=float(first[k]["rho"]) if k in first else rc[(d, m)]["rho"],
                         c=float(first[k]["c"]) if k in first else rc[(d, m)]["c"],
                         nsub=int(float(first[k]["nsub"])) if k in first else rc[(d, m)]["n_subjects"],
                         nrec=int(float(first[k]["nrec"])) if k in first else rc[(d, m)]["n_records"])
                cells.append(c)
    cols = ["dataset", "m", "learner", "nsub", "nrec", "rho", "c", "rtrain", "rval", "strain", "sval", "rgap", "sgap", "infl", "infl_se"]
    write("cells_network_logistic.csv", [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.items()} for c in cells], cols)
    # ---------------- forest cells, standard error from the two arms (unpaired)
    fo = []
    for f in ("forest_cells_a.json", "forest_cells_b.json"): fo += json.load(open(os.path.join(ROOT, "results", "seventh", f)))["cells"]
    forest = []
    for c in sorted(fo, key=lambda c: (ORDER.index(c["dataset"]), MKEY[c["m"]])):
        rv = np.array([b for _, b in c["runs"]["record"]]); sv = np.array([b for _, b in c["runs"]["subject"]])
        forest.append(dict(dataset=c["dataset"], m=c["m"], learner="forest", nsub=c["n_subjects"], nrec=c["n_records"], rho=c["rho"], c=c["c"], rtrain=c["T_RW"], rval=c["rec_val"],
                           strain=c["T_SW"], sval=c["sub_val"], rgap=c["rgap"], sgap=c["sgap"], infl=c["infl"], infl_se=float(np.sqrt(rv.var(ddof=1) / len(rv) + sv.var(ddof=1) / len(sv)))))
    write("cells_forest.csv", [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in c.items()} for c in forest], cols)
    # ---------------- pooled statistics
    def block(C):
        o = {}
        dT = np.array([c["strain"] - c["rtrain"] for c in C]); D = np.array([c["sgap"] - c["rgap"] for c in C]); infl = np.array([c["infl"] for c in C])
        o["n_cells"] = len(C)
        o["dominance_strict"] = int(sum(c["rgap"] <= c["sgap"] for c in C)); o["dominance_tolerance"] = int(sum(c["rgap"] <= c["sgap"] + 0.01 for c in C))
        o["dominance_exceptions_strict"] = ["%s_m%s_%s infl=%.3f" % (c["dataset"], c["m"], c["learner"], c["infl"]) for c in C if c["rgap"] > c["sgap"]]
        o["train_diff_sub_minus_rec_range"] = [float(dT.min()), float(dT.max())]; o["train_diff_mean_abs"] = float(np.abs(dT).mean())
        o["train_diff_within_0.03"] = int((np.abs(dT) <= 0.03).sum())
        o["train_diff_exceptions"] = ["%s_m%s_%s %.3f" % (c["dataset"], c["m"], c["learner"], c["strain"] - c["rtrain"]) for c in C if abs(c["strain"] - c["rtrain"]) > 0.03]
        o["r_gapdiff_inflation"] = float(np.corrcoef(D, infl)[0, 1]); o["median_abs_gapdiff_minus_inflation"] = float(np.median(np.abs(D - infl)))
        o["inflation_range"] = [float(infl.min()), float(infl.max())]; o["cells_inflation_ge_0.05"] = int((infl >= 0.05).sum())
        o["rgap_range"] = [float(min(c["rgap"] for c in C)), float(max(c["rgap"] for c in C))]; o["sgap_range"] = [float(min(c["sgap"] for c in C)), float(max(c["sgap"] for c in C))]
        o["infl_se_range"] = [float(min(c["infl_se"] for c in C)), float(max(c["infl_se"] for c in C))]
        o["largest_inflation_among_strict_dominance_failures"] = float(max([c["infl"] for c in C if c["rgap"] > c["sgap"]] + [float("-inf")]))
        return o
    S["network_logistic_42"] = block(cells); S["network_21"] = block([c for c in cells if c["learner"] == "mlp"]); S["logistic_21"] = block([c for c in cells if c["learner"] == "logreg"])
    S["first_36"] = block([c for c in cells if c["dataset"] != "eegmat"]); S["forest_21"] = block(forest); S["all_63"] = block(cells + forest)
    # reliability and inflation over all seven datasets (exploratory summaries)
    net = [c for c in cells if c["learner"] == "mlp"]; lg = [c for c in cells if c["learner"] == "logreg"]
    allrec = lambda C: {c["dataset"]: dict(c=c["c"], infl=c["infl"], rgap=c["rgap"], sgap=c["sgap"], sgap_minus_infl=c["sgap"] - c["infl"]) for c in C if c["m"] == "all"}
    S["reliability"] = {
        "spearman_network_21": list(map(float, spearmanr([c["c"] for c in net], [c["infl"] for c in net]))),
        "spearman_logistic_21": list(map(float, spearmanr([c["c"] for c in lg], [c["infl"] for c in lg]))),
        "spearman_forest_21": list(map(float, spearmanr([c["c"] for c in forest], [c["infl"] for c in forest]))),
        "all_records_network": allrec(net), "all_records_logistic": allrec(lg), "all_records_forest": allrec(forest),
        "c_range_all_records": [float(min(c["c"] for c in net if c["m"] == "all")), float(max(c["c"] for c in net if c["m"] == "all"))],
        "c_range_all": [float(min(c["c"] for c in net)), float(max(c["c"] for c in net))],
        "within_dataset_spearman_network": {d: float(spearmanr([c["c"] for c in net if c["dataset"] == d], [c["infl"] for c in net if c["dataset"] == d])[0]) for d in ORDER}}
    # lines fitted on the nine configurations of the first three datasets, and their errors on the 12 later configurations
    lines = {}
    for l, C in (("mlp", net), ("logreg", lg)):
        fit = [c for c in C if c["dataset"] in ("gaitpdb", "gaitndd", "mitdb")]; A = np.array([[1.0, c["c"]] for c in fit]); b = np.linalg.lstsq(A, np.array([c["infl"] for c in fit]), rcond=None)[0]
        later = [c for c in C if c["dataset"] not in ("gaitpdb", "gaitndd", "mitdb")]
        err = {"%s_m%s" % (c["dataset"], c["m"]): float(b[0] + b[1] * c["c"] - c["infl"]) for c in later}
        null = float(np.mean([c["infl"] for c in fit]))
        lines[l] = {"intercept": float(b[0]), "slope": float(b[1]), "null": null, "errors_pred_minus_obs": err, "within_0.05": int(sum(abs(v) <= 0.05 for v in err.values())), "n": len(err),
                    "mae_line": float(np.mean(np.abs(list(err.values())))), "mae_null": float(np.mean([abs(null - c["infl"]) for c in later]))}
    S["lines_first_three"] = lines
    # all records per subject, network
    rows = [dict(dataset=NAME[c["dataset"]], c=round(c["c"], 3), rtrain=round(c["rtrain"], 3), rval=round(c["rval"], 3), strain=round(c["strain"], 3), sval=round(c["sval"], 3),
                 rgap=round(c["rgap"], 3), sgap=round(c["sgap"], 3), infl=round(c["infl"], 3)) for c in net if c["m"] == "all"]
    write("table_all_records_network.csv", rows, list(rows[0].keys()))
    # loss summary, all 21 network cells
    rows = []
    for d in ORDER:
        for m in ("4", "12", "all"):
            n = new[(d, m, "mlp")]
            rows.append(dict(dataset=NAME[d], m=m, infl=round(float(n["infl"]), 3), rltrain=round(float(n["rltrain"]), 3), rlval=round(float(n["rlval"]), 3), sltrain=round(float(n["sltrain"]), 3), slval=round(float(n["slval"]), 3),
                             rlgap=round(float(n["rlgap"]), 3), slgap=round(float(n["slgap"]), 3), loss_infl=round(float(n["loss_infl"]), 3), rrise=round(float(n["rrise"]), 3), srise=round(float(n["srise"]), 3),
                             rrise_share=float(n["rrise_share"]), srise_share=float(n["srise_share"]), rstep=float(n["rstep"]), sstep=float(n["sstep"])))
    write("table_loss_network.csv", rows, list(rows[0].keys()))
    json.dump(S, open(os.path.join(OUT, "summary_stats.json"), "w"), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == "__main__":
    main()
