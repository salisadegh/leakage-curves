
"""Draw Figure 1 (purge contrast by k) and Figure 3 (inflation against replicate reliability) from the stored results.

Reads   results/gate/curve_real.json, results/mitdb/curves_mitdb.json, results/review/cells_all.csv
Writes  results/figures/figure1_purge_curves.png, results/figures/figure3_law_replication.png
Run code/evaluate_all.py first: it writes cells_all.csv.
"""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STYLE = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
         "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
         "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "regular",
         "savefig.dpi": 400, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42}

def letter(ax, s):
    ax.text(-0.18, 1.02, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")

def figure1():
    g = json.load(open(os.path.join(ROOT, "results", "gate", "curve_real.json")))
    m = json.load(open(os.path.join(ROOT, "results", "mitdb", "curves_mitdb.json")))
    def gait(d): return np.array(d["decoy"]) - np.array(d["purged"]), d["ks"], 1.96 * np.array(d["infl_se"])
    def mit(key):
        rows = m[key]; c = np.array([np.array(r["acc_decoy"]) - np.array(r["acc_purged"]) for r in rows])
        return rows[0]["ks"], c.mean(0), 1.96 * c.std(0, ddof=1) / np.sqrt(len(c))
    col = {"rw": "#1b6ca8", "sw": "#6b6b6b"}
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), constrained_layout=True)
    for ax, (name, rk, sk, lab) in zip(axs[:2], [("gaitpdb", "pdb_record", "pdb_subject", "a"), ("gaitndd", "ndd_record", "ndd_subject", "b")]):
        cr, k, hr = gait(g[rk]); cs, _, hs = gait(g[sk])
        ax.errorbar(k, cr, yerr=hr, fmt="o-", color=col["rw"], lw=1.6, ms=4, capsize=2, label="record-wise")
        ax.errorbar(k, cs, yerr=hs, fmt="s--", color=col["sw"], lw=1.2, ms=4, capsize=2, label="subject-wise")
        ax.axhline(0, color="#9a9a9a", lw=0.6)
        ax.set_xscale("log", base=2); ax.set_xticks(k); ax.set_xticklabels([str(x) for x in k]); ax.minorticks_off()
        ax.set_title(name); ax.set_xlabel("Neighbours removed (k)"); letter(ax, lab)
    axs[0].set_ylabel("Contrast (accuracy)")
    ax = axs[2]
    ks, mr, hr = mit("mlp_record"); _, ms, hs = mit("mlp_subject")
    ax.errorbar(ks, mr, yerr=hr, fmt="o-", color=col["rw"], lw=1.6, ms=4, capsize=2)
    ax.errorbar(ks, ms, yerr=hs, fmt="s--", color=col["sw"], lw=1.2, ms=4, capsize=2)
    ax.axhline(0, color="#9a9a9a", lw=0.6); ax.set_xscale("log", base=2); ax.set_xticks(ks); ax.set_xticklabels([str(x) for x in ks]); ax.minorticks_off()
    ax.set_title("MIT-BIH"); ax.set_xlabel("Neighbours removed (k)"); letter(ax, "c")
    axs[0].legend(loc="upper left", fontsize=7, handlelength=1.8)
    for a in axs: a.margins(0.06)
    return fig

def figure3():
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "results", "review", "cells_all.csv"))) if r["learner"] == "mlp"]
    old = [r for r in rows if r["dataset"] in ("gaitpdb", "gaitndd", "mitdb")]
    A = np.array([[1.0, float(r["c"])] for r in old]); b = np.array([float(r["infl"]) for r in old]); beta = np.linalg.lstsq(A, b, rcond=None)[0]
    style = {"gaitpdb": ("gaitpdb", "o", "#1b6ca8", True), "gaitndd": ("gaitndd", "s", "#d17a00", True), "mitdb": ("MIT-BIH", "^", "#4a8f3c", True),
             "fantasia": ("Fantasia", "D", "#a8326a", True), "nsrchf": ("NSR vs CHF (inflation below 0.05)", "D", "#a8326a", False)}
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    xs = np.linspace(0.58, 1.0, 50)
    ax.plot(xs, beta[0] + beta[1] * xs, color="#6B6B6B", lw=1, ls="--", label="Line fitted on first three datasets", zorder=1)
    ax.axhline(0, color="#BBBBBB", lw=0.6, zorder=0)
    for key, (lab, mk, col, filled) in style.items():
        d = [r for r in rows if r["dataset"] == key]
        x = [float(r["c"]) for r in d]; y = [float(r["infl"]) for r in d]; e = [float(r["infl_se"]) for r in d]
        ax.errorbar(x, y, yerr=e, fmt="none", ecolor=col, elinewidth=0.8, capsize=1.5, zorder=2)
        ax.scatter(x, y, marker=mk, s=26, facecolor=col if filled else "white", edgecolor=col, linewidth=1.1, label=lab, zorder=3)
    ax.set_xlabel("Replicate reliability c"); ax.set_ylabel("Network inflation"); ax.margins(0.06)
    ax.legend(loc="upper left", fontsize=7, handletextpad=0.3, borderaxespad=0.2)
    return fig, beta

if __name__ == "__main__":
    plt.rcParams.update(STYLE)
    out = os.path.join(ROOT, "results", "figures"); os.makedirs(out, exist_ok=True)
    f1 = figure1(); f1.savefig(os.path.join(out, "figure1_purge_curves.png")); plt.close(f1)
    f3, _ = figure3(); f3.savefig(os.path.join(out, "figure3_law_replication.png")); plt.close(f3)
