"""Build two small tables that other scripts read, from results/review/cells_all.csv.

Writes  results/sixth/train_invariance_cells.csv (36 cells: accuracies, gaps, T_RW, T_SW, dT, D, infl)
        results/curvehealth/curvehealth_cells.json (the 18 cells of the first experiment)
"""
import csv, json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
rows = list(csv.DictReader(open(os.path.join(R, "review", "cells_all.csv"))))
six = json.load(open(os.path.join(R, "sixth", "sixth_cells.json")))["cells"]
keys = ["rval", "sval", "rgap", "sgap", "infl"]
cells = [dict(dataset=r["dataset"], m=r["m"], learner=r["learner"], **{k: float(r[k]) for k in keys}) for r in rows]
have = {(c["dataset"], c["m"], c["learner"]) for c in cells}
cells += [dict(dataset="ptb", m=str(c["m"]), learner=c["learner"], **{k: float(c[{"rval": "rec_val", "sval": "sub_val"}.get(k, k)]) for k in keys}) for c in six
          if not c.get("not_run") and ("ptb", str(c["m"]), c["learner"]) not in have]
for c in cells:
    c["T_RW"] = c["rval"] + c["rgap"]; c["T_SW"] = c["sval"] + c["sgap"]
    c["dT"] = c["T_RW"] - c["T_SW"]; c["D"] = c["sgap"] - c["rgap"]; c["resid"] = c["D"] - c["infl"] + c["dT"]
assert len(cells) == 36, len(cells)
with open(os.path.join(R, "sixth", "train_invariance_cells.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["dataset", "m", "learner"] + keys + ["T_RW", "T_SW", "dT", "D", "resid"]); w.writeheader(); w.writerows(cells)
first = [dict(cfg=r["dataset"] + "_m" + r["m"], dataset=r["dataset"], learner="mlp" if r["learner"] == "mlp" else "linear",
              c=float(r["c"]), rho=float(r["rho"]), rgap=float(r["rgap"]), sgap=float(r["sgap"]), infl=float(r["infl"]))
         for r in rows if r["dataset"] in ("gaitpdb", "gaitndd", "mitdb")]
assert len(first) == 18, len(first)
json.dump(dict(cells=first), open(os.path.join(R, "curvehealth", "curvehealth_cells.json"), "w"), indent=1)
print("written", len(cells), "cells and", len(first), "first-experiment cells")
