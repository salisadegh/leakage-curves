"""How far the gaitndd network results depend on the BLAS kernel and the number of threads.

Each variant runs in its own process with OPENBLAS_CORETYPE and the thread count set before NumPy is loaded.
Same data, splits and seeds as curvehealth_first.py.

Writes results/sensitivity/blas_backend.json
"""
import json, os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHILD = """
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(sys.argv[1], "code"))
import curvehealth_first as F
X0, y0, s0 = F.load(os.path.join(sys.argv[1], ".cache_gait_mitdb", "ndd.npz"))
out = {}
for m in (4, 12, None):
    X, y, s = F.thin(X0, y0, s0, m)
    res = {"record": [], "subject": []}
    for seed in range(10):
        for mode in ("record", "subject"):
            v, t = F.split(s, mode, np.random.default_rng(seed * 7 + (0 if mode == "record" else 1)))
            tr, va = F.fit_curve(X[t], y[t], X[v], y[v], 64, seed)
            res[mode].append((tr[-1], va[-1]))
    r, q = np.mean(res["record"], 0), np.mean(res["subject"], 0)
    out[str(m or "all")] = dict(infl=float(r[1] - q[1]), rgap=float(r[0] - r[1]), sgap=float(q[0] - q[1]))
print(json.dumps(out))
"""

if __name__ == "__main__":
    rows = []
    for kernel in ("Haswell", "Sandybridge", "Nehalem", "Prescott"):
        for threads in ("1", "4"):
            env = dict(os.environ, OPENBLAS_CORETYPE=kernel, OPENBLAS_NUM_THREADS=threads, OMP_NUM_THREADS=threads)
            p = subprocess.run([sys.executable, "-c", CHILD, ROOT], env=env, capture_output=True, text=True, check=True)
            rows.append(dict(kernel=kernel, threads=int(threads), cells=json.loads(p.stdout)))
            print(kernel, threads, {k: {a: round(b, 4) for a, b in v.items()} for k, v in rows[-1]["cells"].items()}, flush=True)
    os.makedirs(os.path.join(ROOT, "results", "sensitivity"), exist_ok=True)
    json.dump(rows, open(os.path.join(ROOT, "results", "sensitivity", "blas_backend.json"), "w"), indent=1)
