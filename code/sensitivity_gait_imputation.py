"""Sensitivity analysis: gaitpdb stride features imputed with training-fold medians instead of whole-table medians.

The stored gaitpdb table (build_gait_features.py) replaces missing stride features by the median over all windows.
Here the windows are rebuilt from the PhysioNet files with the missing values kept, and the nine gaitpdb cells
(network, logistic regression, random forest x 4, 12, all records per subject x 10 seeds) are run twice with the same
record subsets, splits and seeds: once with the whole-table medians and once with medians of the training windows only.

Usage: python code/sensitivity_gait_imputation.py [--raw DIR] [--out FILE]
Defaults: raw files in ~/physionet_raw, output results/sensitivity/gait_imputation.json.
"""
import argparse, glob, json, os, re, sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import curvehealth_first as F
from build_gait_features import edges, EXCLUDE_PDB


def build(raw):
    """build_pdb of build_gait_features.py, without the imputation step."""
    X, y, subj = [], [], []
    pat = re.compile(r"^(Ga|Ju|Si)(Co|Pt)(\d+)_(\d+)\.txt$")
    W = 1000
    for f in sorted(glob.glob(os.path.join(raw, "gaitpdb", "*.txt"))):
        m = pat.match(os.path.basename(f))
        if not m or os.path.basename(f) in EXCLUDE_PDB:
            continue
        A = np.loadtxt(f)
        if A.ndim != 2 or A.shape[1] != 19 or len(A) < W:
            continue
        sid = m.group(1) + m.group(2) + m.group(3)
        thrL = 0.1 * np.percentile(A[:, 17], 99); thrR = 0.1 * np.percentile(A[:, 18], 99)
        eL, eR = edges(A[:, 17], thrL), edges(A[:, 18], thrR)
        for s in range(0, len(A) - W + 1, W):
            w = A[s:s + W]

            def stride(e):
                ee = e[(e >= s) & (e < s + W)]; d = np.diff(ee) / 100.0
                d = d[(d > 0.4) & (d < 3)]
                return (d.mean(), d.std() / d.mean()) if len(d) >= 3 else (np.nan, np.nan)

            sL, sR = stride(eL), stride(eR)
            X.append(list(w[:, 1:17].mean(0)) + [w[:, 17].mean(), w[:, 18].mean(), w[:, 17].std(), w[:, 18].std(),
                     w[:, 17].mean() / (w[:, 18].mean() + 1e-6), *sL, *sR])
            y.append(int(m.group(2) == "Pt")); subj.append(sid)
    return np.array(X, float), np.array(y), np.array(subj)


def fill(A, rows):
    """Replace missing values by the column medians of A[rows]."""
    return np.where(np.isnan(A), np.nanmedian(A[rows], 0), A)


def forest(Xtr, ytr, Xva, yva, seed):
    clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=seed, n_jobs=4).fit(Xtr, ytr)
    return clf.score(Xtr, ytr), clf.score(Xva, yva)


def net(hidden):
    def fit(Xtr, ytr, Xva, yva, seed):
        tr, va = F.fit_curve(Xtr, ytr, Xva, yva, hidden, seed)
        return tr[-1], va[-1]
    return fit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(os.path.expanduser("~"), "physionet_raw"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "sensitivity", "gait_imputation.json"))
    a = ap.parse_args()

    Xn, y, s = build(a.raw)
    n_all = len(y); missing_all = np.isnan(Xn).any(1)
    whole = fill(Xn, np.arange(n_all))
    ok = (whole[:, 16] > 50) & (whole[:, 17] > 50)
    Xn, y, s, whole = Xn[ok], y[ok], s[ok], whole[ok]
    missing = np.isnan(Xn).any(1)

    stored = np.load(os.path.join(ROOT, ".cache_gait_mitdb", "pdb.npz"), allow_pickle=True)
    info = dict(windows_built=int(n_all), windows_with_missing_built=int(missing_all.sum()),
                windows_kept=int(len(y)), windows_with_missing_kept=int(missing.sum()),
                subjects_with_missing=sorted(set(s[missing].tolist())),
                max_abs_difference_from_stored_table=float(np.abs(whole - stored["X"]).max()),
                same_labels_and_subjects=bool((y == stored["y"]).all() and (s == stored["subj"]).all()))
    print(info)

    cells = []
    for m in (4, 12, None):
        ix = F.thin(np.arange(len(y))[:, None], y, s, m)[0][:, 0]
        yy, ss = y[ix], s[ix]
        for learner, fit in (("network", net(64)), ("logistic", net(0)), ("forest", forest)):
            res = {k: {md: [] for md in ("record", "subject")} for k in ("whole", "train")}
            for seed in range(10):
                for mode in ("record", "subject"):
                    v, t = F.split(ss, mode, np.random.default_rng(seed * 7 + (0 if mode == "record" else 1)))
                    for k in res:
                        A = whole[ix] if k == "whole" else fill(Xn[ix], t)
                        res[k][mode].append(fit(A[t], yy[t], A[v], yy[v], seed))
            cell = dict(m=str(m or "all"), learner=learner)
            for k, r in res.items():
                rw, sw = np.array(r["record"]), np.array(r["subject"])
                cell[k] = dict(record_val=float(rw[:, 1].mean()), subject_val=float(sw[:, 1].mean()),
                               inflation=float(rw[:, 1].mean() - sw[:, 1].mean()),
                               gap_record=float((rw[:, 0] - rw[:, 1]).mean()), gap_subject=float((sw[:, 0] - sw[:, 1]).mean()))
            cells.append(cell); print(cell["m"], learner, flush=True)

    keys = ("record_val", "subject_val", "inflation", "gap_record", "gap_subject")
    summary = {"max_abs_change_" + k: max(abs(c["train"][k] - c["whole"][k]) for c in cells) for k in keys}
    summary["cells"] = len(cells)
    summary["gap_ordering_holds_train_medians"] = sum(c["train"]["gap_record"] <= c["train"]["gap_subject"] for c in cells)
    print(summary)
    with open(a.out, "w") as fh:
        json.dump(dict(data=info, summary=summary, cells=cells), fh, indent=1)


if __name__ == "__main__":
    main()
