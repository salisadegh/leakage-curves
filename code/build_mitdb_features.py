"""Build the MIT-BIH beat table (normal vs ventricular ectopic beats) from PhysioNet mitdb 1.0.0.

Needs the wfdb package. Records 102, 104, 107 and 217 (paced rhythm) are excluded. Per record 40 beats are drawn
with a fixed seed: up to 20 ventricular beats (V) and the rest normal (N, L, R, e, j); records with too few normal
beats are dropped. Each beat is the 180-sample window around the R peak, mean-removed and averaged by 4 (45 values),
plus previous RR, next RR and their ratio (48 features).
Usage: python code/build_mitdb_features.py [--raw DIR] [--out DIR]   writes <out>/mitdb_beats.npz
"""
import argparse, concurrent.futures as cf, os, re, time, urllib.request
import numpy as np
import wfdb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "https://physionet.org/files/mitdb/1.0.0/"

def main(raw, out):
    os.makedirs(raw, exist_ok=True); os.makedirs(out, exist_ok=True)
    t = urllib.request.urlopen(BASE, timeout=60).read().decode()
    recs = sorted({m.group(1) for m in re.finditer(r'href="([0-9]+)\.hea"', t)})
    recs = [r for r in recs if r not in {"102", "104", "107", "217"}]
    def get(job):
        r, ext = job; f = f"{raw}/{r}.{ext}"
        if os.path.exists(f) and os.path.getsize(f) > 0: return
        for attempt in range(8):
            try:
                open(f, "wb").write(urllib.request.urlopen(f"{BASE}{r}.{ext}", timeout=120).read()); return
            except Exception:
                time.sleep(2 + 2 * attempt)
        raise RuntimeError("download failed: " + f)
    with cf.ThreadPoolExecutor(8) as ex: list(ex.map(get, [(r, e) for r in recs for e in ("dat", "hea", "atr")]))
    rng = np.random.default_rng(20261218)
    X, y, sub, counts = [], [], [], {}
    NORM = set("NLRej")
    for r in recs:
        rec = wfdb.rdrecord(f"{raw}/{r}", channels=[0]); ann = wfdb.rdann(f"{raw}/{r}", "atr")
        sig = rec.p_signal[:, 0]; fs = rec.fs
        idx = np.array(ann.sample); sym = np.array(ann.symbol)
        ok = [i for i in range(len(idx)) if sym[i] in NORM or sym[i] == "V"]
        good = []
        for i in ok:
            if i < 9 or i + 1 >= len(idx): continue
            s = idx[i]
            if s - 90 < 0 or s + 90 > len(sig): continue
            good.append(i)
        lab = np.array([1 if sym[i] == "V" else 0 for i in good]); good = np.array(good)
        v = good[lab == 1]; n = good[lab == 0]
        nv = min(20, len(v)); chosen_v = rng.choice(v, nv, replace=False) if nv > 0 else np.array([], dtype=int)
        nn = 40 - nv
        if len(n) < nn: counts[r] = "dropped"; continue
        chosen_n = rng.choice(n, nn, replace=False)
        for i in np.concatenate([chosen_v, chosen_n]).astype(int):
            s = idx[i]; w = sig[s - 90:s + 90]; w = w - w.mean(); w = w.reshape(45, 4).mean(1)
            rp = (idx[i] - idx[i - 1]) / fs; rn = (idx[i + 1] - idx[i]) / fs
            X.append(np.concatenate([w, [rp, rn, rp / rn]])); y.append(1 if sym[i] == "V" else 0); sub.append(int(r))
        counts[r] = "ok"
    X = np.array(X); y = np.array(y); record = np.array(sub)
    sub = np.where(record == 202, 201, record)   # records 201 and 202 come from one patient
    np.savez(os.path.join(out, "mitdb_beats.npz"), X=X, y=y, subj=sub, record=record)
    print(X.shape, "subjects", len(set(sub)), "dropped", [k for k, v in counts.items() if v == "dropped"])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(os.path.expanduser("~"), "physionet_raw", "mitdb"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "rebuild"))
    a = ap.parse_args(); main(a.raw, a.out)
