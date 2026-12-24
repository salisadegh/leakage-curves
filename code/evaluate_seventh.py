"""Evaluate prereg/PREREG_seventh_forest.md (parts E and R). Writes results/seventh/seventh_evaluation.json."""
import os, json, numpy as np, pandas as pd
from scipy.stats import spearmanr
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = os.path.join(ROOT, "results", "seventh")
E = pd.DataFrame(json.load(open(os.path.join(S, "seventh_cells.json")))["cells"])
Fo = pd.concat([pd.DataFrame(json.load(open(os.path.join(S, f)))["cells"]) for f in ("forest_cells_a.json", "forest_cells_b.json")], ignore_index=True)
six = json.load(open(os.path.join(ROOT, "results", "sixth", "sixth_evaluation.json")))["lines"]
sixc = pd.DataFrame(json.load(open(os.path.join(ROOT, "results", "sixth", "sixth_cells.json")))["cells"])
net = pd.read_csv(os.path.join(ROOT, "results", "sixth", "train_invariance_cells.csv"))
o = {}
# E
o["E0"] = bool((E[E.learner == "mlp"].infl >= 0.05).any()); o["E0_values"] = E[E.learner == "mlp"].infl.round(4).tolist()
o["E1_count"] = int((E.rgap <= E.sgap + 0.01).sum()); o["E1_pass"] = o["E1_count"] >= 5
pred = E.apply(lambda r: six[r.learner]["slope"] * r.c + six[r.learner]["intercept"], axis=1); err = (pred - E.infl).abs()
null = E.learner.map(lambda l: six[l]["null"]); nerr = (null - E.infl).abs()
o["E2a_count"] = int((err <= 0.05).sum()); o["E2b_line_mae"] = float(err.mean()); o["E2b_null_mae"] = float(nerr.mean())
o["E2_pass"] = bool(o["E2a_count"] >= 4 and o["E2b_line_mae"] < o["E2b_null_mae"])
o["E3_c_range"] = [float(E.c.min()), float(E.c.max())]
both = pd.concat([sixc[["learner", "c", "infl"]], E[["learner", "c", "infl"]]])
o["E3_spearman_within_learner"] = {l: float(spearmanr(g.c, g.infl)[0]) for l, g in both.groupby("learner")}
# R
Fo["dom"] = Fo.rgap <= Fo.sgap + 0.01; Fo["dT"] = (Fo.T_RW - Fo.T_SW).abs(); Fo["D"] = Fo.sgap - Fo.rgap
inf = Fo.groupby("dataset").infl.max(); infds = inf[inf >= 0.05].index.tolist(); o["R_informative_datasets"] = infds
sub = Fo[Fo.dataset.isin(infds)]
o["R1_share"] = float(sub.dom.mean()); o["R1_pass"] = o["R1_share"] >= 0.8; o["R1_all_cells"] = [int(Fo.dom.sum()), len(Fo)]
o["R2_share"] = float((Fo.dT <= 0.03).mean()); o["R2_pass"] = o["R2_share"] >= 0.8; o["R2_range_TSW_minus_TRW"] = [float((Fo.T_SW - Fo.T_RW).min()), float((Fo.T_SW - Fo.T_RW).max())]
o["R3_r"] = float(np.corrcoef(Fo.D, Fo.infl)[0, 1]); o["R3_median_abs"] = float((Fo.D - Fo.infl).abs().median()); o["R3_pass"] = o["R3_r"] >= 0.9 and o["R3_median_abs"] <= 0.02
o["R4_spearman"] = float(spearmanr(sub.c, sub.infl)[0]); o["R4_n"] = int(len(sub)); o["R4_pass"] = o["R4_spearman"] > 0.6
netc = pd.concat([net[(net.learner == "mlp")][["dataset", "m", "infl"]], E[E.learner == "mlp"][["dataset", "m", "infl"]]])
netc["m"] = netc.m.astype(str); Fo["m"] = Fo.m.astype(str)
mm = Fo.merge(netc, on=["dataset", "m"], suffixes=("_forest", "_net")); o["R5_spearman_net_forest"] = float(spearmanr(mm.infl_forest, mm.infl_net)[0]); o["R5_n"] = int(len(mm))
gaps = []
for _, r in Fo.iterrows():
    for mode in ("record", "subject"):
        for a, b in r.runs[mode]: gaps.append((mode == "record", a - b))
g = np.array(gaps); lab = g[:, 0]; sc = g[:, 1]
from scipy.stats import rankdata
rk = rankdata(sc); n1 = lab.sum(); n0 = len(lab) - n1
o["R5_AUROC_gap_scores_record_wise"] = float((rk[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
o["R5_10pt_rule_share_gap_below_0.10"] = {"record": float((sc[lab == 1] < 0.10).mean()), "subject": float((sc[lab == 0] < 0.10).mean())}
json.dump(o, open(os.path.join(S, "seventh_evaluation.json"), "w"), indent=1); print(json.dumps(o, indent=1))
