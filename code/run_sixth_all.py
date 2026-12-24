import subprocess, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for s in ("build_ptb_features.py", "run_sixth.py"):
    r = subprocess.call([sys.executable, os.path.join(ROOT, "code", s)])
    if r: sys.exit(r)
