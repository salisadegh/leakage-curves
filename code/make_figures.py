"""Figures of the article and of its supplementary material, drawn from the stored results.

Reads   results/losscurves/losscurves_runs.json (code/run_loss_curves.py)
        results/tables/cells_network_logistic.csv and cells_forest.csv (code/make_tables.py)
        results/gate/curve_real.json and results/mitdb/curves_mitdb.json (code/run_purge_curves.py)
Writes  results/figures/figure1_learning_curves.png, figure2_gaps.png, figure3_reliability.png, figureS1_purge_curves.png (600 dpi)
"""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "results", "figures")
STYLE = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
         "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
         "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "regular",
         "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42, "ps.fonttype": 42}
ORDER = ["gaitpdb", "gaitndd", "mitdb", "fantasia", "nsrchf", "ptb", "eegmat"]
NAME = {"gaitpdb": "gaitpdb", "gaitndd": "gaitndd", "mitdb": "MIT-BIH", "fantasia": "Fantasia", "nsrchf": "NSR vs CHF", "ptb": "PTB", "eegmat": "EEGMAT"}
DS = {"gaitpdb": ("o", "#332288"), "gaitndd": ("s", "#117733"), "mitdb": ("^", "#999933"), "fantasia": ("D", "#AA4499"),
      "nsrchf": ("v", "#777777"), "ptb": ("P", "#CC6677"), "eegmat": ("h", "#000000")}
RW, SW = "#D55E00", "#0072B2"          # record-wise (leaky) and subject-wise (leak-free) arms
EDGE = "#222222"


def letter(ax, s, dx=-0.2):
    ax.text(dx, 1.04, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def tint(col, w=0.62):
    r, g, b = (int(col[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(int(round(v + (255 - v) * w)) for v in (r, g, b))


def cells(name):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results", "tables", name))))
    for r in rows:
        for k in ("rho", "c", "rtrain", "rval", "strain", "sval", "rgap", "sgap", "infl", "infl_se"): r[k] = float(r[k])
    return rows


def mark(ax, x, y, dataset, kind, s=26, z=3):
    """kind: 'filled' (network), 'open' (logistic regression) or 'tinted' (random forest)."""
    mk, col = DS[dataset]
    if kind == "filled": ax.scatter(x, y, marker=mk, s=s, facecolor=col, edgecolor=EDGE, linewidths=0.5, zorder=z)
    elif kind == "open": ax.scatter(x, y, marker=mk, s=s, facecolor="white", edgecolor=col, linewidths=1.1, zorder=z)
    else: ax.scatter(x, y, marker=mk, s=s, facecolor=tint(col), edgecolor=col, linewidths=1.1, zorder=z)


def dataset_handles():
    return [Line2D([], [], ls="none", marker=DS[d][0], ms=5, mfc=DS[d][1], mec=EDGE, mew=0.5, label=NAME[d]) for d in ORDER]


def figure1():
    """Mean learning curves of the network with all records per subject, seven datasets."""
    runs = [r for r in json.load(open(os.path.join(ROOT, "results", "losscurves", "losscurves_runs.json"))) if r["learner"] == "mlp" and r["m"] == "all"]
    steps = np.arange(25, 301, 25)
    get = lambda d, mode, key: np.array([r[key] for r in runs if r["dataset"] == d and r["mode"] == mode])
    fig = plt.figure(figsize=(7.2, 6.3), layout="constrained")
    gs = fig.add_gridspec(4, 4)
    first = {}
    for i, d in enumerate(ORDER):
        block, col = divmod(i, 4)
        for part, key_t, key_v in ((0, "train", "val"), (1, "ltrain", "lval")):
            row = 2 * block + part
            ax = fig.add_subplot(gs[row, col], sharey=first.get(row))
            first.setdefault(row, ax)
            for mode, colr, mk in (("subject", SW, "s"), ("record", RW, "o")):
                V = get(d, mode, key_v); T = get(d, mode, key_t)
                for v in V: ax.plot(steps, v, color=colr, lw=0.5, alpha=0.22, zorder=1)
                ax.plot(steps, T.mean(0), color=colr, lw=1.0, ls=(0, (4, 2)), zorder=2)
                ax.plot(steps, V.mean(0), color=colr, lw=1.5, marker=mk, ms=2.6, zorder=3)
            ax.set_xticks([0, 100, 200, 300]); ax.set_xlim(0, 312)
            if part == 0:
                ax.set_title(NAME[d]); ax.tick_params(labelbottom=False); ax.margins(y=0.06); letter(ax, "abcdefg"[i], dx=-0.3 if col == 0 else -0.16)
            else:
                ax.set_yscale("log"); ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0))); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v)); ax.minorticks_off(); ax.margins(y=0.06); ax.set_xlabel("Training step")
            if col == 0: ax.set_ylabel("Accuracy" if part == 0 else "Loss")
            else: ax.tick_params(labelleft=False)
    lax = fig.add_subplot(gs[2:4, 3]); lax.axis("off")
    h = [Line2D([], [], color=RW, lw=1.5, marker="o", ms=3, label="Validation, record-wise split"),
         Line2D([], [], color=RW, lw=1.0, ls=(0, (4, 2)), label="Training, record-wise split"),
         Line2D([], [], color=SW, lw=1.5, marker="s", ms=3, label="Validation, subject-wise split"),
         Line2D([], [], color=SW, lw=1.0, ls=(0, (4, 2)), label="Training, subject-wise split"),
         Line2D([], [], color="#777777", lw=0.5, alpha=0.6, label="Single validation runs")]
    lax.legend(handles=h, loc="center left", handlelength=2.6, fontsize=7.5, borderaxespad=0)
    return fig


def figure2():
    """Record-wise against subject-wise gap, and gap difference against inflation."""
    nl = cells("cells_network_logistic.csv"); fo = cells("cells_forest.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.15), layout="constrained")
    lim = (-0.035, 0.48)
    for ax, rows, title, lab in ((axs[0], nl, "Network and logistic", "a"), (axs[1], fo, "Random forest", "b")):
        ax.plot(lim, lim, color="#9A9A9A", lw=0.8, zorder=1); ax.axhline(0.10, color="#9A9A9A", lw=0.7, ls=":", zorder=1)
        for r in rows: mark(ax, r["sgap"], r["rgap"], r["dataset"], {"mlp": "filled", "logreg": "open", "forest": "tinted"}[r["learner"]])
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal"); ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4]); ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
        ax.set_xlabel("Subject-wise gap"); ax.set_title(title); letter(ax, lab, dx=-0.26)
    axs[0].set_ylabel("Record-wise gap")
    axs[0].text(0.47, 0.108, "10-point rule", fontsize=7, color="#6B6B6B", ha="right", va="bottom")
    ax = axs[2]; lim2 = (-0.07, 0.48); xs = np.array(lim2)
    ax.fill_between(xs, xs - 0.03, xs + 0.03, color="#E3E3E3", lw=0, zorder=0); ax.plot(xs, xs, color="#9A9A9A", lw=0.8, zorder=1)
    for r in nl + fo: mark(ax, r["infl"], r["sgap"] - r["rgap"], r["dataset"], {"mlp": "filled", "logreg": "open", "forest": "tinted"}[r["learner"]])
    ax.set_xlim(lim2); ax.set_ylim(lim2); ax.set_aspect("equal"); ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4]); ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.set_xlabel("Inflation"); ax.set_ylabel("Subject-wise gap minus\nrecord-wise gap"); ax.set_title("All three learners"); letter(ax, "c", dx=-0.36)
    blank = Line2D([], [], ls="none", label=" ")
    h = dataset_handles() + [blank, Line2D([], [], ls="none", marker="o", ms=5, mfc="#555555", mec=EDGE, mew=0.5, label="Network"),
                             Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec="#555555", mew=1.1, label="Logistic regression"),
                             Line2D([], [], ls="none", marker="o", ms=5, mfc=tint("#555555"), mec="#555555", mew=1.1, label="Random forest"), blank]
    fig.legend(handles=h, loc="outside lower center", ncols=6, fontsize=7.5, handletextpad=0.2, columnspacing=1.2)
    return fig


def figure3():
    """Inflation against replicate reliability for the three learners."""
    nl = cells("cells_network_logistic.csv"); fo = cells("cells_forest.csv")
    fitted = ("gaitpdb", "gaitndd", "mitdb")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.95), layout="constrained")
    for ax, rows, title, lab, line in ((axs[0], [r for r in nl if r["learner"] == "mlp"], "Network", "a", True),
                                       (axs[1], [r for r in nl if r["learner"] == "logreg"], "Logistic regression", "b", True),
                                       (axs[2], fo, "Random forest", "c", False)):
        ax.axhline(0, color="#BBBBBB", lw=0.6, zorder=0)
        if line:
            fit = [r for r in rows if r["dataset"] in fitted]
            b = np.linalg.lstsq(np.array([[1.0, r["c"]] for r in fit]), np.array([r["infl"] for r in fit]), rcond=None)[0]
            xs = np.linspace(0.6, 1.0, 50); ax.plot(xs, b[0] + b[1] * xs, color="#6B6B6B", lw=1.0, ls="--", zorder=1)
        for r in rows:
            ax.errorbar(r["c"], r["infl"], yerr=r["infl_se"], fmt="none", ecolor=DS[r["dataset"]][1], elinewidth=0.8, capsize=1.5, zorder=2)
            mark(ax, r["c"], r["infl"], r["dataset"], "filled" if r["dataset"] in fitted else "open")
        ax.set_xlim(0.59, 1.02); ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0]); ax.margins(y=0.08)
        ax.set_xlabel("Replicate reliability c"); ax.set_title(title); letter(ax, lab, dx=-0.24)
    axs[0].set_ylabel("Inflation")
    h = dataset_handles() + [Line2D([], [], color="#6B6B6B", lw=1.0, ls="--", label="Line fitted on the first three datasets")]
    fig.legend(handles=h, loc="outside lower center", ncols=4, fontsize=7.5, handletextpad=0.2, columnspacing=1.2)
    return fig


def figureS1():
    """Purge contrast against the number of neighbours removed."""
    g = json.load(open(os.path.join(ROOT, "results", "gate", "curve_real.json")))
    m = json.load(open(os.path.join(ROOT, "results", "mitdb", "curves_mitdb.json")))
    def gait(d): return d["ks"], np.array(d["decoy"]) - np.array(d["purged"]), 1.96 * np.array(d["infl_se"])
    def mit(key):
        rows = m[key]; c = np.array([np.array(r["acc_decoy"]) - np.array(r["acc_purged"]) for r in rows])
        return rows[0]["ks"], c.mean(0), 1.96 * c.std(0, ddof=1) / np.sqrt(len(c))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), layout="constrained")
    data = [("gaitpdb", gait(g["pdb_record"]), gait(g["pdb_subject"]), "a"), ("gaitndd", gait(g["ndd_record"]), gait(g["ndd_subject"]), "b"),
            ("MIT-BIH", mit("mlp_record"), mit("mlp_subject"), "c")]
    for ax, (name, (k, cr, hr), (_, cs, hs), lab) in zip(axs, data):
        ax.axhline(0, color="#9A9A9A", lw=0.6)
        ax.errorbar(k, cs, yerr=hs, fmt="s--", color=SW, lw=1.2, ms=4, capsize=2, label="Subject-wise validation (leak-free)")
        ax.errorbar(k, cr, yerr=hr, fmt="o-", color=RW, lw=1.6, ms=4, capsize=2, label="Record-wise validation (leaky)")
        ax.set_xscale("log", base=2); ax.set_xticks(k); ax.set_xticklabels([str(x) for x in k]); ax.minorticks_off(); ax.margins(0.06)
        ax.set_title(name); ax.set_xlabel("Neighbours removed (k)"); letter(ax, lab, dx=-0.22)
    axs[0].set_ylabel("Contrast (accuracy)")
    hd, lb = axs[0].get_legend_handles_labels()
    fig.legend(hd[::-1], lb[::-1], loc="outside lower center", ncols=2, fontsize=7.5)
    return fig


FIGURES = {"figure1_learning_curves.png": figure1, "figure2_gaps.png": figure2, "figure3_reliability.png": figure3, "figureS1_purge_curves.png": figureS1}

if __name__ == "__main__":
    plt.rcParams.update(STYLE); os.makedirs(FIG, exist_ok=True)
    for name, f in FIGURES.items():
        fig = f(); fig.savefig(os.path.join(FIG, name)); plt.close(fig); print("written", name)
