"""Step-by-step stability of full-batch gradient descent (exploratory).

For the network with all records per subject, in each dataset and for both splits, the training loss is computed at
every step and the share of steps on which it increased is reported, at the main setting (learning rate 1.0, 300
steps) and at the setting of the sensitivity analysis (learning rate 0.3, 1,000 steps). Record subsets, splits, seeds
and starting weights are those of the main experiments.

Writes  results/sensitivity/training_stability.json
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
import curvehealth_first as F
from leakpurge import make_split
import run_loss_curves as L


def train_losses(Xtr, ytr, seed, steps, lr):
    """Network of fit_first and fit_new (identical for the network); returns the training loss before every step."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8; Z = (Xtr - mu) / sd; n, d = Z.shape; y = ytr.astype(float); rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 1 / np.sqrt(d), (d, 64)); b1 = np.zeros(64); w2 = rng.normal(0, 1 / np.sqrt(64), 64); b2 = 0.0; out = []
    for t in range(steps):
        H = np.tanh(Z @ W1 + b1); z = H @ w2 + b2; out.append(float((np.logaddexp(0.0, z) - y * z).mean()))
        p = 1 / (1 + np.exp(-z)); g = (p - y) / n; gH = np.outer(g, w2) * (1 - H ** 2)
        W1 -= lr * (Z.T @ gH); b1 -= lr * gH.sum(0); w2 -= lr * (H.T @ g); b2 -= lr * g.sum()
    return np.array(out)


def main():
    T = L.tables(); rows, t0 = [], time.time()
    for name in L.NAMES:
        first = name in L.FIRST; X0, y0, s0 = T[name]
        X, y, s = (F.thin(X0, y0, s0, None) if first else L.thin_new(X0, y0, s0, "all")); y = np.asarray(y).astype(int)
        res = {(mode, lr): [] for mode in ("record", "subject") for lr in (1.0, 0.3)}
        for seed in range(10):
            rg = None if first else np.random.default_rng(seed)
            for mode in ("record", "subject"):
                if first: v, t = F.split(s, mode, np.random.default_rng(seed * 7 + (0 if mode == "record" else 1)))
                else: v, t = make_split(s, mode, 0.20, rg)
                for lr, steps in ((1.0, 300), (0.3, 1000)):
                    loss = train_losses(X[t], y[t], seed, steps, lr); res[(mode, lr)].append(float((np.diff(loss) > 0).mean()))
        row = dict(dataset=name, **{"%s_lr%s" % (mode, lr): float(np.mean(v)) for (mode, lr), v in res.items()})
        rows.append(row); print(row, "t=%ds" % (time.time() - t0), flush=True)
    out = os.path.join(ROOT, "results", "sensitivity"); os.makedirs(out, exist_ok=True)
    json.dump(dict(note="share of steps on which the training loss increased; network, all records per subject, mean over 10 seeds", rows=rows), open(os.path.join(out, "training_stability.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
