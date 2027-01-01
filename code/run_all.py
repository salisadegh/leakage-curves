"""Run the analysis pipeline in order, one script at a time, and log the wall-clock time of every step.

Usage: python code/run_all.py STAGE   (STAGE is core or rest)
BLAS and OpenMP are limited to one thread and the OpenBLAS kernel is fixed (x86-64 with AVX2), so that runs are repeatable.
"""
import json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENV = dict(os.environ, OPENBLAS_CORETYPE="Haswell", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
RAW = os.environ.get("PHYSIONET_RAW", os.path.join(os.path.expanduser("~"), "physionet_raw"))
STAGES = {
    "core": [["curvehealth_first.py", "results/curvehealth"], ["curvehealth_new.py"], ["run_sixth.py"], ["run_sixth_se.py"], ["run_seventh.py"],
             ["run_forest.py", "gaitpdb,gaitndd,mitdb,fantasia,nsrchf,ptb", "a"], ["run_forest.py", "eegmat", "b"], ["run_loss_curves.py"]],
    "rest": [["evaluate_all.py"], ["make_derived_tables.py"], ["evaluate_sixth.py"], ["evaluate_seventh.py"], ["evaluate_losscurves.py"],
             ["make_tables.py"], ["recheck_first_experiment.py"], ["sensitivity_mitdb_record_grouping.py"], ["sensitivity_learning_rate.py"],
             ["sensitivity_optimizer.py"], ["sensitivity_early_stopping.py"], ["check_training_stability.py"],
             ["sensitivity_gait_imputation.py", "--raw", RAW], ["run_purge_curves.py", "--only", "sim,gait,cv20,mitdb"], ["check_blas_backend.py"]],
}

if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "results", "logs"), exist_ok=True)
    times = {}
    for step in STAGES[sys.argv[1]]:
        tag = "_".join([step[0][:-3]] + step[2:]) if step[0] == "run_forest.py" else step[0][:-3]
        t0 = time.time()
        with open(os.path.join(ROOT, "results", "logs", tag + ".txt"), "w") as log:
            r = subprocess.call([sys.executable, os.path.join(ROOT, "code", step[0])] + step[1:], cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT)
        times[tag] = round(time.time() - t0, 1)
        json.dump(times, open(os.path.join(ROOT, "results", "logs", "times_" + sys.argv[1] + ".json"), "w"), indent=1)
        print(tag, r, times[tag], flush=True)
        if r: sys.exit(r)
