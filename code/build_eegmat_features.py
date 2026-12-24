"""EEGMAT feature table for the seventh-dataset test (prereg/PREREG_seventh_forest.md). Writes results/seventh/eegmat.npz (X, y, s, rec).
Raw EDF files are read from --raw (downloaded beforehand from https://physionet.org/files/eegmat/1.0.0/, plus subject-info.csv)."""
import os, argparse, csv
import numpy as np
from scipy.signal import welch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--raw", default=os.path.join(os.path.expanduser("~"), "eegmat_raw")); a = ap.parse_args()
out = os.path.join(ROOT, "results", "seventh"); os.makedirs(out, exist_ok=True)
CH = "Fp1 Fp2 F3 F4 F7 F8 T3 T4 C3 C4 T5 T6 P3 P4 O1 O2 Fz Cz Pz".split()
GROUPS = [["Fp1","Fp2","F3","F4","F7","F8","Fz"], ["T3","T4","C3","C4","Cz"], ["T5","T6","P3","P4","O1","O2","Pz"]]
BANDS = [(1,4),(4,8),(8,13),(13,30),(30,45)]
def read_edf(path):
    h = open(path, "rb").read(); ns = int(h[252:256]); nrec = int(h[236:244]); dur = float(h[244:252])
    off = 256; lab = [h[off+16*i:off+16*i+16].decode().strip() for i in range(ns)]
    p = off + ns*(16+80)  # transducer, physdim follow; compute offsets by field widths
    w = [16,80,8,8,8,8,8,80,8]; o = 256; fields = []
    for fw in w: fields.append([h[o+fw*i:o+fw*(i+1)].decode().strip() for i in range(ns)]); o += fw*ns
    pmin, pmax, dmin, dmax = [np.array(fields[k], float) for k in (3,4,5,6)]; spr = np.array(fields[8], int)
    hdr_len = 256*(ns+1); raw = np.frombuffer(h[hdr_len:hdr_len + 2*spr.sum()*nrec], dtype="<i2").reshape(nrec, spr.sum())
    sig = {}; c = 0
    for i in range(ns):
        d = raw[:, c:c+spr[i]].reshape(-1).astype(float); c += spr[i]
        sig[lab[i]] = (d - dmin[i]) / (dmax[i]-dmin[i]) * (pmax[i]-pmin[i]) + pmin[i]
    return sig, int(spr[0]/dur)
lab = {r["Subject"]: int(r["Count quality"]) for r in csv.DictReader(open(os.path.join(a.raw, "subject-info.csv")))}
X, y, s, rr = [], [], [], []
for subj in sorted(lab):
    for k in (1, 2):
        name = "%s_%d" % (subj, k); sig, fs = read_edf(os.path.join(a.raw, name + ".edf")); L = int(5*fs)
        data = {c: sig["EEG " + c] for c in CH}; n = len(data["Fz"]) // L
        for j in range(n):
            ws = {c: data[c][j*L:(j+1)*L] for c in CH}
            if not all(np.isfinite(w).all() and w.std() >= 1e-6 for w in ws.values()): continue
            f, P = welch(np.stack([ws[c] for c in CH]) - np.stack([ws[c] for c in CH]).mean(1, keepdims=True), fs=fs, nperseg=1000, axis=1)
            feat = []
            for g in GROUPS:
                idx = [CH.index(c) for c in g]
                for lo, hi in BANDS: feat.append(np.log(P[idx][:, (f >= lo) & (f < hi)].sum(1) + 1e-12).mean())
            X.append(feat); y.append(lab[subj]); s.append(subj); rr.append(name)
X = np.array(X); y = np.array(y); s = np.array(s); rr = np.array(rr)
np.savez(os.path.join(out, "eegmat.npz"), X=X, y=y, s=s, rec=rr)
cnt = np.bincount(np.unique(s, return_inverse=True)[1])
print("table", X.shape, "subjects", len(set(s)), "windows per subject min/median/max", cnt.min(), int(np.median(cnt)), cnt.max(), "label share", y.mean())
