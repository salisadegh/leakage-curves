"""Build the PTB diagnostic ECG feature table for the sixth-dataset test (prereg/PREREG_sixth.md).
Writes results/sixth/ptb.npz (X, y, s, rec). Raw files go to --raw (scratch)."""
import os, re, sys, argparse, urllib.request, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy.signal import welch
from scipy.stats import skew, kurtosis
import wfdb
BASE = "https://physionet.org/files/ptbdb/1.0.0/"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--raw", default=os.path.join(os.path.expanduser("~"), "ptb_raw")); ap.add_argument("--out", default=os.path.join(ROOT, "results", "sixth"))
a = ap.parse_args(); os.makedirs(a.raw, exist_ok=True); os.makedirs(a.out, exist_ok=True)

def fetch(rel, tries=8):
    dst = os.path.join(a.raw, rel.replace("/", "__"))
    if os.path.exists(dst) and os.path.getsize(dst) > 0: return dst
    for t in range(tries):
        try:
            data = urllib.request.urlopen(BASE + rel, timeout=60).read()
            if data: open(dst, "wb").write(data); return dst
        except Exception: time.sleep(1.5 * (t + 1))
    raise RuntimeError("download failed: " + rel)

rec = urllib.request.urlopen(BASE + "RECORDS", timeout=30).read().decode().split()
with ThreadPoolExecutor(8) as ex: heads = list(ex.map(lambda r: fetch(r + ".hea"), rec))
lab = {}
for r, h in zip(rec, heads):
    txt = open(h, errors="ignore").read()
    m = re.search(r"Reason for admission:\s*(.*)", txt); d = m.group(1).strip() if m else ""
    lab.setdefault(r.split("/")[0], []).append((r, d))
keep = {}
for p, lst in lab.items():
    ds = {d for _, d in lst}
    if len(ds) != 1: continue
    d = ds.pop()
    if d == "Healthy control": keep[p] = (0, lst)
    elif d == "Myocardial infarction": keep[p] = (1, lst)
print("patients kept", len(keep), "healthy", sum(v[0] == 0 for v in keep.values()), flush=True)
recs = [r for _, (y, lst) in keep.items() for r, _ in lst]
with ThreadPoolExecutor(8) as ex: list(ex.map(lambda r: fetch(r + ".dat"), recs))
print("downloaded", len(recs), flush=True)

BANDS = [(0.5, 4), (4, 15), (15, 40), (40, 100)]
def feats(w, fs):
    w = w - w.mean(); sd = w.std()
    f, P = welch(w, fs=fs, nperseg=1000)
    bp = [np.log(P[(f >= lo) & (f < hi)].sum() + 1e-12) for lo, hi in BANDS]
    q75, q25 = np.percentile(w, [75, 25])
    zc = np.mean(np.diff(np.signbit(w).astype(int)) != 0)
    return [sd, skew(w), kurtosis(w), q75 - q25, np.mean(np.abs(np.diff(w))), zc] + bp
X, y, s, rr = [], [], [], []
for p, (lab_, lst) in sorted(keep.items()):
    for r, _ in lst:
        loc = os.path.join(a.raw, r.replace("/", "__"))
        for ext in (".hea", ".dat"):
            tgt = os.path.join(a.raw, "w_" + r.replace("/", "__")); os.makedirs(os.path.dirname(tgt) or ".", exist_ok=True)
        wd = os.path.join(a.raw, "w_" + r.replace("/", "__")); os.makedirs(wd, exist_ok=True)
        name = r.split("/")[1]
        for ext in (".hea", ".dat"):
            src = loc + ext; dst = os.path.join(wd, name + ext)
            if not os.path.exists(dst): os.link(src, dst) if hasattr(os, "link") else None
        hdr = wfdb.rdheader(os.path.join(wd, name))
        j = hdr.sig_name.index("ii")
        sig = wfdb.rdrecord(os.path.join(wd, name), channels=[j])  # lead II only; the .xyz (Frank-lead) file is not needed
        x = sig.p_signal[:, 0].astype(float); fs = sig.fs
        L = int(5 * fs)
        for k in range(len(x) // L):
            w = x[k * L:(k + 1) * L]
            if not np.isfinite(w).all() or w.std() < 1e-6: continue
            X.append(feats(w, fs)); y.append(lab_); s.append(p); rr.append(r)
X = np.array(X); y = np.array(y); s = np.array(s); rr = np.array(rr)
np.savez(os.path.join(a.out, "ptb.npz"), X=X, y=y, s=s, rec=rr)
print("table", X.shape, "patients", len(set(s)), "windows per patient min/median/max", np.bincount(np.unique(s, return_inverse=True)[1]).min(), int(np.median(np.bincount(np.unique(s, return_inverse=True)[1]))), np.bincount(np.unique(s, return_inverse=True)[1]).max())
