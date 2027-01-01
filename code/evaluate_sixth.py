"""Evaluate the pre-specified criteria of the sixth dataset (S0-S3, prereg/PREREG_sixth.md) and of the
training-accuracy analysis (B1-B3, prereg/PREREG_trainInvariance.md). Needs results/sixth/sixth_cells.json
and results/sixth/train_invariance_cells.csv (36 cells: T_RW, T_SW, dT, D, infl)."""
import json, os, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results", "sixth")
cells = pd.DataFrame(json.load(open(os.path.join(R, "sixth_cells.json")))["cells"])
t = pd.read_csv(os.path.join(R, "train_invariance_cells.csv"))
out = {}
mlp = cells[cells.learner == "mlp"]; lg = cells[cells.learner == "logreg"]
out["S0"] = bool((mlp.infl >= 0.05).any())
out["S1_count"] = int((cells.rgap <= cells.sgap + 0.01).sum()); out["S1_pass"] = out["S1_count"] >= 5
print("S0", out["S0"], "S1", out["S1_count"], "of", len(cells))
from scipy.stats import spearmanr
A = pd.read_csv(os.path.join(ROOT, "results", "review", "cells_all.csv"))
A = A[A.dataset.isin(["gaitpdb", "gaitndd", "mitdb"])]
lines = {}
for learner, g in (("mlp", mlp), ("logreg", lg)):
    f = A[A.learner == learner]
    slope, icpt = np.polyfit(f.c, f.infl, 1)
    lines[learner] = dict(slope=float(slope), intercept=float(icpt), null=float(f.infl.mean()), crange=[float(f.c.min()), float(f.c.max())])
err = np.array([abs(lines[r.learner]["slope"] * r.c + lines[r.learner]["intercept"] - r.infl) for r in cells.itertuples()])
nerr = np.array([abs(lines[r.learner]["null"] - r.infl) for r in cells.itertuples()])
out["S2a_count"] = int((err <= 0.05).sum()); out["S2a_pass"] = out["S2a_count"] >= 4
out["S2b_line_mae"] = float(err.mean()); out["S2b_null_mae"] = float(nerr.mean()); out["S2b_pass"] = bool(err.mean() < nerr.mean())
out["S2_pass"] = bool(out["S2a_pass"] and out["S2b_pass"])
rs = spearmanr(cells.c, cells.infl)
out["S3_spearman"] = float(rs[0]); out["S3_p"] = float(rs[1]); out["c_range"] = [float(cells.c.min()), float(cells.c.max())]
out["lines"] = lines
out["B1_share"] = float((t.dT.abs() <= 0.03).mean())
out["B1_pass"] = out["B1_share"] >= 0.80
out["B2_r"] = float(np.corrcoef(t.D, t.infl)[0, 1]); out["B2_median_abs"] = float((t.D - t.infl).abs().median())
out["B2_pass"] = out["B2_r"] >= 0.90 and out["B2_median_abs"] <= 0.02
out["B3_dT_mean"] = {k: float(v) for k, v in t.groupby("learner").dT.mean().items()}
out["B3_dT_range"] = [float(t.dT.min()), float(t.dT.max())]
json.dump({k: v for k, v in out.items() if k[0] != "B"}, open(os.path.join(R, "sixth_evaluation.json"), "w"), indent=1)
json.dump({"B1_share": out["B1_share"], "B1_pass": out["B1_pass"], "B2_r": out["B2_r"], "B2_median_abs": out["B2_median_abs"], "B2_pass": out["B2_pass"],
           "dT_mean_by_learner": out["B3_dT_mean"]}, open(os.path.join(R, "train_invariance_eval.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
