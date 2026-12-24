"""Evaluate the pre-specified criteria of the sixth dataset (S0-S3, prereg/PREREG_sixth.md) and of the
training-accuracy analysis (B1-B3, prereg/PREREG_trainInvariance.md). Needs results/sixth/sixth_cells.json
and results/sixth/train_invariance_cells.csv (36 cells: T_RW, T_SW, dT, D, infl)."""
import json, os, numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results", "sixth")
cells = pd.DataFrame(json.load(open(os.path.join(R, "sixth_cells.json")))["cells"])
t = pd.read_csv(os.path.join(R, "train_invariance_cells.csv"))
old = t[t.dataset != "ptb"]
out = {}
mlp = cells[cells.learner == "mlp"]; lg = cells[cells.learner == "logreg"]
out["S0"] = bool((mlp.infl >= 0.05).any())
out["S1_count"] = int((cells.rgap <= cells.sgap + 0.01).sum()); out["S1_pass"] = out["S1_count"] >= 5
print("S0", out["S0"], "S1", out["S1_count"], "of", len(cells))
print("S2 needs the 18 earlier cells (c, inflation) of gaitpdb, gaitndd and mitdb: see results/review/ (evaluate_all.py);")
print("the stored result is in results/sixth/sixth_evaluation.json")
out["B1_share"] = float((old.assign(a=t.dT.abs()).dT.abs() <= 0.03).mean()) if False else float((t.dT.abs() <= 0.03).mean())
out["B1_pass"] = out["B1_share"] >= 0.80
out["B2_r"] = float(np.corrcoef(t.D, t.infl)[0, 1]); out["B2_median_abs"] = float((t.D - t.infl).abs().median())
out["B2_pass"] = out["B2_r"] >= 0.90 and out["B2_median_abs"] <= 0.02
out["B3_dT_mean"] = {k: float(v) for k, v in t.groupby("learner").dT.mean().items()}
out["B3_dT_range"] = [float(t.dT.min()), float(t.dT.max())]
print(json.dumps(out, indent=1))
