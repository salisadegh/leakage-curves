"""Build the gaitpdb and gaitndd feature tables from the PhysioNet files.

Downloads gaitpdb 1.0.0 and gaitndd 1.0.0 (https://physionet.org) when missing, then writes
    <out>/pdb.npz   10 s windows of insole force (100 Hz), 25 features, label 1 = Parkinson's disease
    <out>/ndd.npz   windows of 5 consecutive strides, 14 features, label 1 = any neurodegenerative disease
Usage: python code/build_gait_features.py [--raw DIR] [--out DIR]
Defaults: raw files in ~/physionet_raw, tables in results/rebuild/ (the stored tables in .cache_gait_mitdb/ are not touched).
"""
import argparse, concurrent.futures as cf, glob, hashlib, os, re, time, urllib.request
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def download(raw):
    for ds in ("gaitpdb", "gaitndd"):
        url = f"https://physionet.org/files/{ds}/1.0.0/"
        page = urllib.request.urlopen(url, timeout=30).read().decode("utf8", "ignore")
        names = [h for h in re.findall(r'href="([^"?#]+)"', page) if not h.startswith(("..", "/", "http", "mailto"))]
        d = os.path.join(raw, ds); os.makedirs(d, exist_ok=True)
        def get(f):
            p = os.path.join(d, f)
            if os.path.exists(p) and os.path.getsize(p) > 0: return
            for attempt in range(8):
                try:
                    open(p, "wb").write(urllib.request.urlopen(url + f, timeout=60).read()); return
                except Exception:
                    time.sleep(2 + 2 * attempt)
            raise RuntimeError("download failed: " + url + f)
        with cf.ThreadPoolExecutor(8) as ex: list(ex.map(get, names))
        print(ds, len(names), "files")

def edges(sig, thr):
    on = sig > thr
    return np.where(~on[:-1] & on[1:])[0] + 1

# gaitpdb 1.0.0 contains byte-identical recordings. Recordings stored under two identifiers are removed from both
# (JuCo26_01 = JuPt01_01, one labelled control and one Parkinson's disease; GaPt17_02 = GaPt18_01); of the pair
# stored twice under one identifier (JuPt29_02 = JuPt29_03) the first copy is kept.
EXCLUDE_PDB = {"JuCo26_01.txt", "JuPt01_01.txt", "GaPt17_02.txt", "GaPt18_01.txt", "JuPt29_03.txt"}

def check_unique(raw):
    """Stop if two retained gaitpdb recordings have identical content."""
    seen = {}
    for f in sorted(glob.glob(os.path.join(raw, "gaitpdb", "*.txt"))):
        name = os.path.basename(f)
        if name in EXCLUDE_PDB or not re.match(r"^(Ga|Ju|Si)(Co|Pt)\d+_\d+\.txt$", name): continue
        h = hashlib.sha256(open(f, "rb").read()).hexdigest()
        assert h not in seen, f"identical recordings: {seen.get(h)} and {name}"
        seen[h] = name
    return len(seen)

def build_pdb(raw, out):
    X, y, subj, grp = [], [], [], []
    pat = re.compile(r"^(Ga|Ju|Si)(Co|Pt)(\d+)_(\d+)\.txt$")
    W = 1000
    for f in sorted(glob.glob(os.path.join(raw, "gaitpdb", "*.txt"))):
        m = pat.match(os.path.basename(f))
        if not m or os.path.basename(f) in EXCLUDE_PDB: continue
        A = np.loadtxt(f)
        if A.ndim != 2 or A.shape[1] != 19 or len(A) < W: continue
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
            feat = list(w[:, 1:17].mean(0)) + [w[:, 17].mean(), w[:, 18].mean(), w[:, 17].std(), w[:, 18].std(),
                    w[:, 17].mean() / (w[:, 18].mean() + 1e-6), *sL, *sR]
            X.append(feat); y.append(int(m.group(2) == "Pt")); subj.append(sid); grp.append(m.group(1))
    X = np.array(X, float); y = np.array(y); subj = np.array(subj); grp = np.array(grp)
    col_med = np.nanmedian(X, 0); X = np.where(np.isnan(X), col_med, X)
    ok = (X[:, 16] > 50) & (X[:, 17] > 50)          # drop windows with no walking on a foot
    X, y, subj, grp = X[ok], y[ok], subj[ok], grp[ok]
    np.savez(os.path.join(out, "pdb.npz"), X=X, y=y, subj=subj, grp=grp)
    print("pdb", X.shape, "subjects", len(np.unique(subj)))

def build_ndd(raw, out):
    Xs, ys, ss, gs = [], [], [], []
    for f in sorted(glob.glob(os.path.join(raw, "gaitndd", "*.ts"))):
        name = os.path.basename(f)[:-3]; A = np.loadtxt(f)
        if A.shape[1] != 13: continue
        F = A[:, [1, 2, 3, 4, 7, 8, 11]]            # L/R stride, L/R swing, L/R stance, double support
        cls = re.match(r"[a-z]+", name).group(0)
        Wn = 5
        for s in range(0, len(F) - Wn + 1, Wn):
            w = F[s:s + Wn]; Xs.append(np.r_[w.mean(0), w.std(0)]); ys.append(int(cls != "control")); ss.append(name); gs.append(cls)
    np.savez(os.path.join(out, "ndd.npz"), X=np.array(Xs), y=np.array(ys), subj=np.array(ss), grp=np.array(gs))
    print("ndd", np.array(Xs).shape, "subjects", len(set(ss)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(os.path.expanduser("~"), "physionet_raw"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "rebuild"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    download(a.raw)                      # skips files already present, so an interrupted run can be repeated
    print("distinct gaitpdb recordings retained:", check_unique(a.raw))
    build_pdb(a.raw, a.out); build_ndd(a.raw, a.out)
