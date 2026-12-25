"""Evaluate prereg/PREREG_losscurves.md (analysis L) and the pooled accuracy-gap statistics (P).

Reads   results/losscurves/losscurves_runs.json (code/run_loss_curves.py), the stored runs and cells of the earlier analyses
Writes  results/losscurves/losscurves_evaluation.json, losscurves_cell_table.csv
"""
import csv, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from evaluate_all import auroc, logreg, curve_features, load as load_first30

L = os.path.join(ROOT, "results", "losscurves")
ORDER = ["gaitpdb", "gaitndd", "mitdb", "fantasia", "nsrchf", "ptb", "eegmat"]


def cell_table(runs):
    G = {}
    for r in runs: G.setdefault((r["dataset"], r["m"], r["learner"]), {"record": [], "subject": []})[r["mode"]].append(r)
    out = []
    for (d, m, l), g in G.items():
        f = lambda mode, key: np.array([x[key][-1] for x in g[mode]])
        rt, rv, st, sv = f("record", "train"), f("record", "val"), f("subject", "train"), f("subject", "val")
        rlt, rlv, slt, slv = f("record", "ltrain"), f("record", "lval"), f("subject", "ltrain"), f("subject", "lval")
        rise = lambda mode: np.array([x["lval"][-1] - min(x["lval"]) for x in g[mode]])
        amin = lambda mode: np.array([25 * (int(np.argmin(x["lval"])) + 1) for x in g[mode]])
        bg = lambda mode: np.array([x["btrain"] - x["bval"] for x in g[mode]])
        out.append(dict(dataset=d, m=m, learner=l, rtrain=rt.mean(), rval=rv.mean(), strain=st.mean(), sval=sv.mean(),
                        rgap=(rt - rv).mean(), sgap=(st - sv).mean(), infl=rv.mean() - sv.mean(),
                        infl_se=float(np.sqrt(rv.var(ddof=1) / len(rv) + sv.var(ddof=1) / len(sv))),
                        rltrain=rlt.mean(), rlval=rlv.mean(), sltrain=slt.mean(), slval=slv.mean(),
                        rlgap=(rlv - rlt).mean(), slgap=(slv - slt).mean(), loss_infl=slv.mean() - rlv.mean(),
                        rrise=rise("record").mean(), srise=rise("subject").mean(),
                        rrise_share=float((rise("record") > 0.01).mean()), srise_share=float((rise("subject") > 0.01).mean()),
                        rstep=amin("record").mean(), sstep=amin("subject").mean(),
                        rbgap=bg("record").mean(), sbgap=bg("subject").mean(),
                        rbval=np.mean([x["bval"] for x in g["record"]]), sbval=np.mean([x["bval"] for x in g["subject"]])))
    key = lambda c: (ORDER.index(c["dataset"]), {"4": 0, "12": 1, "all": 2}[c["m"]], c["learner"] != "mlp")
    return sorted(out, key=key)


def criteria(cells, runs, learner):
    C = [c for c in cells if c["learner"] == learner]; R = [r for r in runs if r["learner"] == learner]; o = {}
    dom = [c["rlgap"] <= c["slgap"] for c in C]
    o["L1_cells"] = [int(sum(dom)), len(C)]; o["L1_share"] = float(np.mean(dom)); o["L1_pass"] = bool(np.mean(dom) >= 0.8)
    o["L1_exceptions"] = ["%s_m%s" % (c["dataset"], c["m"]) for c, d in zip(C, dom) if not d]
    D = np.array([c["slgap"] - c["rlgap"] for c in C]); li = np.array([c["loss_infl"] for c in C])
    o["L2_r"] = float(np.corrcoef(D, li)[0, 1]); o["L2_pass"] = bool(o["L2_r"] >= 0.90)
    o["L2_median_abs_difference"] = float(np.median(np.abs(D - li))); o["L2_train_loss_diff_range_sub_minus_rec"] = [float(min(c["sltrain"] - c["rltrain"] for c in C)), float(max(c["sltrain"] - c["rltrain"] for c in C))]
    o["loss_inflation_range"] = [float(li.min()), float(li.max())]
    inf = [c for c in C if c["infl"] >= 0.05]; keys = {(c["dataset"], c["m"]) for c in inf}
    o["informative_cells"] = ["%s_m%s" % k for k in sorted(keys, key=lambda k: (ORDER.index(k[0]), k[1]))]
    ri = [r for r in R if (r["dataset"], r["m"]) in keys]
    rr = np.array([r["lval"][-1] - min(r["lval"]) for r in ri]); rec = np.array([r["mode"] == "record" for r in ri])
    if len(ri):
        o["L3a_share_rise_record"] = float((rr[rec] > 0.01).mean()); o["L3a_share_rise_subject"] = float((rr[~rec] > 0.01).mean())
        o["L3a_pass"] = bool(o["L3a_share_rise_record"] < o["L3a_share_rise_subject"])
        b = [c["rrise"] <= c["srise"] for c in inf]; o["L3b_cells"] = [int(sum(b)), len(inf)]; o["L3b_pass"] = bool(np.mean(b) >= 0.8)
        o["L3_pass"] = bool(o["L3a_pass"] and o["L3b_pass"])
        o["L3_mean_rise_record"] = float(rr[rec].mean()); o["L3_mean_rise_subject"] = float(rr[~rec].mean())
        st = np.array([25 * (int(np.argmin(r["lval"])) + 1) for r in ri])
        o["L8_mean_step_min_val_loss"] = {"record": float(st[rec].mean()), "subject": float(st[~rec].mean())}
        o["L8_share_min_at_last_checkpoint"] = {"record": float((st[rec] == 300).mean()), "subject": float((st[~rec] == 300).mean())}
    lg = np.array([r["lval"][-1] - r["ltrain"][-1] for r in R]); pos = np.array([r["mode"] == "record" for r in R]).astype(int)
    o["L4_auroc_loss_gap"] = auroc(lg, pos); o["L4_pass"] = bool(o["L4_auroc_loss_gap"] <= 0.5)
    return o


def feats(r, with_loss):
    f = curve_features(r)
    if with_loss:
        f = np.concatenate([f, np.array(r["lval"]) - np.array(r["ltrain"]), [r["lval"][-1] - min(r["lval"])]])
    return f


def lodo(runs, with_loss):
    Fm = np.array([feats(r, with_loss) for r in runs]); ds = np.array([r["dataset"] for r in runs])
    pos = np.array([r["mode"] == "record" for r in runs]).astype(int); score = np.zeros(len(runs))
    for d in np.unique(ds):
        te = ds == d; f = logreg(Fm[~te], pos[~te]); score[te] = f(Fm[te])
    return auroc(score, pos), {str(d): auroc(score[ds == d], pos[ds == d]) for d in ORDER}


def pooled(table_runs, big):
    """Accuracy-gap statistics over a list of runs; big = set of (dataset, m, learner) with inflation >= 0.05."""
    gap = np.array([r["train"][-1] - r["val"][-1] for r in table_runs]); rec = np.array([r["mode"] == "record" for r in table_runs])
    inb = np.array([(r["dataset"], r["m"], r["learner"]) in big for r in table_runs])
    s = dict(auroc_gap=auroc(gap, rec.astype(int)),
             flag10_record=float((gap[rec] > 0.10).mean()), flag10_subject=float((gap[~rec] > 0.10).mean()),
             flag20_record=float((gap[rec] > 0.20).mean()), flag20_subject=float((gap[~rec] > 0.20).mean()))
    if (inb & rec).any() and (inb & ~rec).any():
        s["pass10_record_infl_ge_0.05"] = float((gap[inb & rec] < 0.10).mean()); s["pass10_subject_infl_ge_0.05"] = float((gap[inb & ~rec] < 0.10).mean())
    return s


def main():
    runs = json.load(open(os.path.join(L, "losscurves_runs.json"))); cells = cell_table(runs); res = {}
    # ---- C0: reproduction of the stored cell means
    stored = {}
    for c in csv.DictReader(open(os.path.join(ROOT, "results", "review", "cells_all.csv"))): stored[(c["dataset"], c["m"], c["learner"])] = {k: float(c[k]) for k in ("infl", "rgap", "sgap")}
    for f, sub in (("sixth_cells.json", "sixth"), ("seventh_cells.json", "seventh")):
        for c in json.load(open(os.path.join(ROOT, "results", sub, f)))["cells"]: stored[(c["dataset"], c["m"], c["learner"])] = {k: float(c[k]) for k in ("infl", "rgap", "sgap")}
    C0 = {}
    for name, group in (("first_three", ("gaitpdb", "gaitndd", "mitdb")), ("fantasia_nsrchf", ("fantasia", "nsrchf")), ("ptb", ("ptb",)), ("eegmat", ("eegmat",))):
        C0[name] = {k: float(max(abs(c[k] - stored[(c["dataset"], c["m"], c["learner"])][k]) for c in cells if c["dataset"] in group)) for k in ("infl", "rgap", "sgap")}
    res["C0_max_abs_difference_from_stored_cells"] = C0
    exact_later = all(v <= 1e-9 for name in ("ptb", "eegmat") for v in C0[name].values()); res["C0_ptb_eegmat_reproduced_to_1e-9"] = bool(exact_later)
    # ---- L1-L4, L5, L8
    res["network"] = criteria(cells, runs, "mlp"); res["logistic"] = criteria(cells, runs, "logreg")
    # ---- L6
    a, per = lodo(runs, False); res["L6_classifier_accuracy_features"] = dict(pooled=a, per_dataset=per)
    a, per = lodo(runs, True); res["L6_classifier_accuracy_and_loss_features"] = dict(pooled=a, per_dataset=per)
    # ---- L7
    b = [c["rbgap"] <= c["sbgap"] + 0.01 for c in cells]; res["L7_balanced_accuracy_dominance"] = [int(sum(b)), len(cells)]
    res["L7_exceptions"] = ["%s_m%s_%s" % (c["dataset"], c["m"], c["learner"]) for c, x in zip(cells, b) if not x]
    res["L7_balanced_inflation_range"] = [float(min(c["rbval"] - c["sbval"] for c in cells)), float(max(c["rbval"] - c["sbval"] for c in cells))]
    # ---- P: runs behind the tables
    table_runs = [dict(dataset=r["dataset"], m=r["m"], learner=r["learner"], mode=r["mode"], train=r["train"], val=r["val"]) for r in load_first30()]
    table_runs += [r for r in runs if r["dataset"] in ("ptb", "eegmat")]
    big = {k for k, v in stored.items() if v["infl"] >= 0.05}
    P = pooled(table_runs, big); P["n_runs"] = len(table_runs); P["cells_infl_ge_0.05"] = len(big)
    rng = np.random.default_rng(20261224); by = {d: [r for r in table_runs if r["dataset"] == d] for d in ORDER}; draws = {}
    for _ in range(4000):
        pick = rng.integers(0, len(ORDER), len(ORDER)); bs = [r for i in pick for r in by[ORDER[i]]]
        for k, v in pooled(bs, big).items(): draws.setdefault(k, []).append(v)
    P["bootstrap_datasets_95pct"] = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), len(v)] for k, v in draws.items()}
    tc = {}
    for r in table_runs: tc.setdefault((r["dataset"], r["m"], r["learner"], r["mode"]), []).append(r["train"][-1] - r["val"][-1])
    ds = {}
    for d in ORDER:
        rg = np.mean([np.mean(v) for k, v in tc.items() if k[0] == d and k[3] == "record"]); sg = np.mean([np.mean(v) for k, v in tc.items() if k[0] == d and k[3] == "subject"])
        ds[d] = [float(rg), float(sg)]
    P["dataset_mean_gap_record_subject"] = ds; P["datasets_record_gap_smaller"] = [int(sum(v[0] < v[1] for v in ds.values())), len(ds)]
    cellgap = {}
    for (d, m, l, mode), v in tc.items(): cellgap.setdefault((d, m, l), {})[mode] = float(np.mean(v))
    P["dominance_cells_strict"] = [int(sum(v["record"] <= v["subject"] for v in cellgap.values())), len(cellgap)]
    P["dominance_cells_tolerance"] = [int(sum(v["record"] <= v["subject"] + 0.01 for v in cellgap.values())), len(cellgap)]
    res["P_pooled_accuracy_gap"] = P
    json.dump(res, open(os.path.join(L, "losscurves_evaluation.json"), "w"), indent=1)
    cols = list(cells[0].keys())
    with open(os.path.join(L, "losscurves_cell_table.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for c in cells: w.writerow([c[k] if isinstance(c[k], str) else round(float(c[k]), 6) for k in cols])
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
