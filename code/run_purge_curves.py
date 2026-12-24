"""Purge curves with decoy control and the 20-fold reference inflation (gaitpdb, gaitndd, MIT-BIH, simulation).

Writes (default folder results/rebuild/):
  curve_sim.json      purge curves on the simulation (rho 0.8, 0.5, 0.0), 8 repetitions
  curve_real.json     purge curves on gaitpdb and gaitndd, record-wise and subject-wise validation, 12 repetitions
  true_inflation_cv20.json   record-wise minus subject-wise 20-fold accuracy, gaitpdb and gaitndd
  curves_mitdb.json   MIT-BIH purge curves (MLP and linear, record-wise and subject-wise, 30 repetitions)
  truth_cv20.json     MIT-BIH 20-fold reference inflation
Usage: python code/run_purge_curves.py [--data DIR] [--out DIR] [--reps-scale F] [--only sim,gait,cv20,mitdb]
--reps-scale 0.1 runs about a tenth of the repetitions for a quick check (the seeds are those of the full run).
Needs pdb.npz, ndd.npz (build_gait_features.py) and mitdb_beats.npz (build_mitdb_features.py); default DIR = .cache_gait_mitdb/.
"""
import argparse, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import leakpurge as lp

def curve_reps(X, y, s, mode, reps, seed0, frac=0.05):
    rows = []
    for r in range(reps):
        rng = np.random.default_rng(seed0 + r)
        v, tr = lp.make_split(s, mode, frac, rng)
        sub = np.concatenate([tr, v]); vi = np.arange(len(tr), len(sub))
        rows.append(lp.purge_curve(X[sub], y[sub], vi, seed=seed0 + r))
    return rows

def agg(rows):
    K = min(len(r["ks"]) for r in rows); ks = rows[0]["ks"][:K]
    pur = np.array([r["acc_purged"][:K] for r in rows]); dec = np.array([r["acc_decoy"][:K] for r in rows]); full = np.array([r["acc_full"] for r in rows])
    diff = dec - pur; se = diff.std(0, ddof=1) / np.sqrt(len(rows))
    return dict(ks=ks, full=float(full.mean()), purged=pur.mean(0).tolist(), decoy=dec.mean(0).tolist(), infl_hat=diff.mean(0).tolist(),
                infl_se=se.tolist(), removed=float(np.mean([r["n_removed"][K - 1] for r in rows])))

def load(data, name):
    d = np.load(os.path.join(data, name + ".npz"), allow_pickle=True)
    return d["X"].astype(float), d["y"].astype(int), np.asarray(d["subj"])

def lin_fit(Xtr, ytr, evals, steps=300, lr=1.0, hidden=0, seed=0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8; Z = (Xtr - mu) / sd; n, d = Z.shape
    w = np.zeros(d); b = 0.0; yy = ytr.astype(float)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w + b))); g = (p - yy) / n
        w -= lr * (Z.T @ g); b -= lr * g.sum()
    acc = lambda A, t: float((((((A - mu) / sd) @ w + b) > 0).astype(int) == t).mean())
    return [acc(A, t) for A, t in evals], acc(Xtr, ytr)

def run_sim(out, scale):
    res = {}
    for rho in (0.8, 0.5, 0.0):
        Xs, ys, ss = lp.simulate(rho=rho, seed=1)
        res[f"sim{rho}"] = agg(curve_reps(Xs, ys, ss, "record", max(2, round(8 * scale)), 2000)); print("sim", rho, flush=True)
    json.dump(res, open(os.path.join(out, "curve_sim.json"), "w"))

def run_gait_curves(data, out, scale):
    real = {}
    for name in ("pdb", "ndd"):
        X, y, s = load(data, name)
        for mode in ("record", "subject"):
            real[f"{name}_{mode}"] = agg(curve_reps(X, y, s, mode, max(2, round(12 * scale)), 3000)); print(name, mode, flush=True)
    json.dump(real, open(os.path.join(out, "curve_real.json"), "w"))

def run_gait_cv20(data, out):
    cv = {}
    for name in ("pdb", "ndd"):
        X, y, s = load(data, name); n = len(y); rng = np.random.default_rng(2024)
        perm = rng.permutation(n); rf = np.array_split(perm, 20)
        rec = [lp.fit_eval(X[np.setdiff1d(np.arange(n), f)], y[np.setdiff1d(np.arange(n), f)], [(X[f], y[f])], 300, 1.0, 64, i)[0][0] for i, f in enumerate(rf)]
        us = np.unique(s); lab = {u: y[s == u][0] for u in us}
        folds = [[] for _ in range(20)]
        for c in (0, 1):
            g = [u for u in us if lab[u] == c]; rng.shuffle(g)
            for i, u in enumerate(g): folds[i % 20].append(u)
        sub = []
        for i, f in enumerate(folds):
            if not f: continue
            te = np.where(np.isin(s, f))[0]; trn = np.where(~np.isin(s, f))[0]
            sub.append((lp.fit_eval(X[trn], y[trn], [(X[te], y[te])], 300, 1.0, 64, i)[0][0], len(te)))
        acc_sub = float(np.sum([a * m for a, m in sub]) / np.sum([m for _, m in sub])); acc_rec = float(np.mean(rec))
        cv[name] = dict(record_cv=acc_rec, subject_cv=acc_sub, inflation=acc_rec - acc_sub, majority=float(max(y.mean(), 1 - y.mean()))); print(name, cv[name], flush=True)
    json.dump(cv, open(os.path.join(out, "true_inflation_cv20.json"), "w"), indent=1)

def run_mitdb(data, out, scale, do_cv, do_curves):
    X, y, subj = load(data, "mitdb_beats"); mlp_fit = lp.fit_eval
    def cv20(fitter, mode, seed=0):
        rng = np.random.default_rng(seed); n = len(y)
        if mode == "record":
            folds = np.array_split(rng.permutation(n), 20)
        else:
            us = rng.permutation(np.unique(subj)); folds = [np.where(np.isin(subj, gg))[0] for gg in np.array_split(us, 20)]
        correct = 0
        for f in folds:
            tr = np.setdiff1d(np.arange(n), f)
            if mode == "subject": tr = np.where(~np.isin(subj, subj[f]))[0]
            a, _ = fitter(X[tr], y[tr], [(X[f], y[f])], 300, 1.0, 64 if fitter is mlp_fit else 0, seed)
            correct += a[0] * len(f)
        return correct / n
    if do_cv:
        truth = {}
        for name, fitter in (("mlp", mlp_fit), ("linear", lin_fit)):
            r = cv20(fitter, "record"); s_ = cv20(fitter, "subject"); truth[name] = dict(record=r, subject=s_, inflation=r - s_); print("mitdb cv20", name, truth[name], flush=True)
        json.dump(truth, open(os.path.join(out, "truth_cv20.json"), "w"), indent=1)
    if do_curves:
        res = {}
        for name, fitter, hid in (("mlp", mlp_fit, 64), ("linear", lin_fit, 0)):
            lp.fit_eval = fitter
            for mode in ("record", "subject"):
                runs = []
                for r in range(max(2, round(30 * scale))):
                    rng = np.random.default_rng(r); val, _ = lp.make_split(subj, mode, 0.05, rng)
                    runs.append(lp.purge_curve(X, y, val, ks=(1, 2, 4, 8, 16, 32), seed=r, hidden=hid))
                res[f"{name}_{mode}"] = runs; print("mitdb", name, mode, flush=True)
        lp.fit_eval = mlp_fit
        json.dump(res, open(os.path.join(out, "curves_mitdb.json"), "w"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, ".cache_gait_mitdb"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "rebuild"))
    ap.add_argument("--reps-scale", type=float, default=1.0)
    ap.add_argument("--only", default="sim,gait,cv20,mitdb")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); only = set(a.only.split(","))
    t0 = time.time()
    if "sim" in only: run_sim(a.out, a.reps_scale)
    if "gait" in only: run_gait_curves(a.data, a.out, a.reps_scale)
    if "cv20" in only: run_gait_cv20(a.data, a.out)
    if "mitdb" in only: run_mitdb(a.data, a.out, a.reps_scale, True, True)
    print("done", round(time.time() - t0), "s")
