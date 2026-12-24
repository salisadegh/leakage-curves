"""Draw Figure 2 (two panels).
(a) record-wise gap against subject-wise gap for all 42 network and logistic cells (first 30 + PTB 6 + EEGMAT 6);
(b) network inflation against replicate reliability c for the nine configurations of the first experiment.

Reads   results/review/cells_all.csv   (written by code/evaluate_all.py), results/sixth/sixth_cells.json, results/seventh/seventh_cells.json
Writes  results/figures/figure2_gap_dominance.png
"""
import csv, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
                     "axes.titleweight": "regular", "savefig.dpi": 400, "savefig.bbox": "tight"})
rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "review", "cells_all.csv"))))
first_rows = list(rows)  # the 30 cells of the first experiment and the replication
for pth in ("sixth/sixth_cells.json", "seventh/seventh_cells.json"):
    d = json.load(open(os.path.join(ROOT, "results", pth))); d = d["cells"] if isinstance(d, dict) else d
    rows += [{k: str(x[k]) for k in ("dataset", "learner", "c", "infl", "rgap", "sgap")} | {"infl_se": str(x.get("infl_se", 0))} for x in d]
names = sorted({r["dataset"] for r in rows})
palette = ["#1b6ca8", "#d98e04", "#8c564b", "#2a9d8f", "#9b5de5", "#c0392b", "#555555"]
col = dict(zip(names, palette)); mk = {"mlp": "o", "logreg": "^", "linear": "^"}
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.15, 1]}, constrained_layout=True)

# (a) gap dominance, all 30 cells
ax.plot([-0.02, 0.5], [-0.02, 0.5], color="#9a9a9a", lw=0.8, zorder=1)
for r in rows:
    ax.scatter(float(r["sgap"]), float(r["rgap"]), s=30, marker=mk.get(r["learner"], "o"), color=col[r["dataset"]], edgecolor="white", linewidth=0.5, zorder=3)
ax.axhline(0.10, color="#9a9a9a", lw=0.6, ls=":"); ax.text(0.49, 0.112, "10-point rule", ha="right", va="bottom", fontsize=7, color="#6B6B6B")
for d in names: ax.scatter([], [], s=30, color=col[d], label=d)
ax.scatter([], [], s=30, marker="o", color="black", label="MLP"); ax.scatter([], [], s=30, marker="^", color="black", label="logistic regression")
ax.legend(loc="upper left", ncol=2, handletextpad=0.2, labelspacing=0.2)
ax.set_xlabel("Subject-wise gap (train minus validation accuracy)"); ax.set_ylabel("Record-wise gap")
below = sum(float(r["rgap"]) <= float(r["sgap"]) for r in rows)
ax.set_title(f"Leaky runs show the smaller gap in {below} of {len(rows)} cells")
ax.set_xlim(-0.02, 0.5); ax.set_ylim(-0.03, 0.5)
ax.text(-0.2, 1.02, "a", transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")

# (b) inflation against replicate reliability, network, first experiment (nine configurations)
first = [r for r in first_rows if r["learner"] == "mlp" and r["dataset"] in ("gaitpdb", "gaitndd", "mitdb")]
for d in ("gaitpdb", "gaitndd", "mitdb"):
    s = [r for r in first if r["dataset"] == d]
    x = [float(r["c"]) for r in s]; y = [float(r["infl"]) for r in s]; e = [float(r["infl_se"]) for r in s]
    bx.errorbar(x, y, yerr=e, fmt="none", ecolor=col[d], elinewidth=0.8, capsize=1.5, zorder=2)
    bx.scatter(x, y, s=30, color=col[d], edgecolor="white", linewidth=0.5, zorder=3, label=d)
rs = spearmanr([float(r["c"]) for r in first], [float(r["infl"]) for r in first])[0]
bx.axhline(0, color="#BBBBBB", lw=0.6, zorder=0)
bx.set_xlabel("Replicate reliability c"); bx.set_ylabel("Network inflation")
bx.set_title(f"Inflation rises with reliability (Spearman {rs:.2f})"); bx.margins(0.08)
bx.legend(loc="upper left", handletextpad=0.2, labelspacing=0.2)
bx.text(-0.2, 1.02, "b", transform=bx.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")

print("record-wise gap at or below subject-wise gap in", below, "of", len(rows), "cells; Spearman", round(rs, 3))
os.makedirs(os.path.join(ROOT, "results", "figures"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "results", "figures", "figure2_gap_dominance.png"))
