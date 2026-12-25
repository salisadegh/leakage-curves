"""Early stopping read off the recorded curves (exploratory; no criteria were set in advance).

For every network run, the checkpoint with the lowest validation loss is taken as the model that early stopping with
restoration of the best checkpoint would have kept, and training accuracy, validation accuracy and their gap are read
at that checkpoint. This is done for the main recipe (12 checkpoints, 25 steps apart) and for the recipe of
sensitivity_optimizer.py (100 epochs). No model is trained.

Reads   results/losscurves/losscurves_runs.json and results/sensitivity/optimizer_runs.json
Writes  results/sensitivity/early_stopping.json
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))
from evaluate_all import auroc

NAMES = ("gaitpdb", "gaitndd", "mitdb", "fantasia", "nsrchf", "ptb", "eegmat")


def readout(runs, unit):
    """Cell table and summary; unit is the number of steps (or epochs) between checkpoints."""
    groups = {}
    for r in runs: groups.setdefault((r["dataset"], r["m"]), {"record": [], "subject": []})[r["mode"]].append(r)
    cells, rec, gk, gf, n = [], [], [], [], len(runs[0]["lval"])
    for name in NAMES:
        for m in ("4", "12", "all"):
            c = groups[(name, m)]; row = dict(dataset=name, m=m)
            for mode, tag in (("record", "r"), ("subject", "s")):
                k = np.array([int(np.argmin(x["lval"])) for x in c[mode]])
                tk = np.array([x["train"][i] for x, i in zip(c[mode], k)]); vk = np.array([x["val"][i] for x, i in zip(c[mode], k)])
                tf = np.array([x["train"][-1] for x in c[mode]]); vf = np.array([x["val"][-1] for x in c[mode]])
                row.update({tag + "train_kept": float(tk.mean()), tag + "val_kept": float(vk.mean()), tag + "gap_kept": float((tk - vk).mean()),
                            tag + "train_final": float(tf.mean()), tag + "val_final": float(vf.mean()), tag + "gap_final": float((tf - vf).mean()),
                            tag + "kept_at": float(((k + 1) * unit).mean()), tag + "kept_last_share": float((k == n - 1).mean())})
                rec += [mode == "record"] * len(k); gk += list(tk - vk); gf += list(tf - vf)
            row["infl_kept"] = row["rval_kept"] - row["sval_kept"]; row["infl_final"] = row["rval_final"] - row["sval_final"]
            cells.append(row)
    rec, gk, gf = np.array(rec), np.array(gk), np.array(gf)
    col = lambda key: np.array([c[key] for c in cells])
    ik, jf = col("infl_kept"), col("infl_final"); tt = col("strain_kept") - col("rtrain_kept"); gd = col("sgap_kept") - col("rgap_kept")
    inf = jf >= 0.05
    summary = dict(n_cells=len(cells), n_runs=len(runs), checkpoints=n, checkpoint_spacing=unit, informative_cells=int(inf.sum()),
                   ordering_kept_strict=int((col("rgap_kept") <= col("sgap_kept")).sum()), ordering_kept_tolerance=int((col("rgap_kept") <= col("sgap_kept") + 0.01).sum()),
                   ordering_kept_exceptions=["%s_m%s infl_kept=%.3f" % (c["dataset"], c["m"], c["infl_kept"]) for c in cells if c["rgap_kept"] > c["sgap_kept"]],
                   ordering_final_strict=int((col("rgap_final") <= col("sgap_final")).sum()), ordering_final_tolerance=int((col("rgap_final") <= col("sgap_final") + 0.01).sum()),
                   training_term_final_range=[float((col("strain_final") - col("rtrain_final")).min()), float((col("strain_final") - col("rtrain_final")).max())],
                   inflation_kept_range=[float(ik.min()), float(ik.max())], inflation_final_range=[float(jf.min()), float(jf.max())],
                   cells_inflation_kept_ge_0p05=int((ik >= 0.05).sum()), cells_inflation_kept_positive=int((ik > 0).sum()),
                   r_inflation_kept_final=float(np.corrcoef(ik, jf)[0, 1]), mean_change_inflation=float((ik - jf).mean()),
                   mean_abs_change_inflation=float(np.abs(ik - jf).mean()), max_abs_change_inflation=float(np.abs(ik - jf).max()),
                   training_term_kept_range=[float(tt.min()), float(tt.max())], training_term_kept_mean=float(tt.mean()), training_term_kept_within_0p03=int((np.abs(tt) <= 0.03).sum()),
                   training_term_kept_mean_informative=float(tt[inf].mean()),
                   r_gap_difference_inflation_kept=float(np.corrcoef(gd, ik)[0, 1]), mean_gap_difference_minus_inflation_kept=float((gd - ik).mean()),
                   mean_gap_difference_kept_informative=float(gd[inf].mean()), mean_inflation_kept_informative=float(ik[inf].mean()),
                   flag10_kept_record=float((gk[rec] > 0.10).mean()), flag10_kept_subject=float((gk[~rec] > 0.10).mean()),
                   flag20_kept_record=float((gk[rec] > 0.20).mean()), flag20_kept_subject=float((gk[~rec] > 0.20).mean()),
                   flag10_final_record=float((gf[rec] > 0.10).mean()), flag10_final_subject=float((gf[~rec] > 0.10).mean()),
                   flag20_final_record=float((gf[rec] > 0.20).mean()), flag20_final_subject=float((gf[~rec] > 0.20).mean()),
                   auroc_gap_kept=float(auroc(gk, rec.astype(int))), auroc_gap_final=float(auroc(gf, rec.astype(int))),
                   mean_gap_kept_record=float(gk[rec].mean()), mean_gap_kept_subject=float(gk[~rec].mean()),
                   mean_gap_final_record=float(gf[rec].mean()), mean_gap_final_subject=float(gf[~rec].mean()),
                   kept_at_record=float(col("rkept_at").mean()), kept_at_subject=float(col("skept_at").mean()),
                   kept_at_record_informative=float(col("rkept_at")[inf].mean()), kept_at_subject_informative=float(col("skept_at")[inf].mean()),
                   kept_last_share_record=float(col("rkept_last_share").mean()), kept_last_share_subject=float(col("skept_last_share").mean()),
                   kept_last_share_record_informative=float(col("rkept_last_share")[inf].mean()), kept_last_share_subject_informative=float(col("skept_last_share")[inf].mean()),
                   mean_change_validation_accuracy_record=float((col("rval_kept") - col("rval_final")).mean()), mean_change_validation_accuracy_subject=float((col("sval_kept") - col("sval_final")).mean()),
                   mean_change_training_accuracy_record=float((col("rtrain_kept") - col("rtrain_final")).mean()), mean_change_training_accuracy_subject=float((col("strain_kept") - col("strain_final")).mean()))
    return dict(cells=cells, summary=summary)


def main():
    main_runs = [x for x in json.load(open(os.path.join(ROOT, "results", "losscurves", "losscurves_runs.json"))) if x["learner"] == "mlp"]
    adam_runs = json.load(open(os.path.join(ROOT, "results", "sensitivity", "optimizer_runs.json")))
    out = dict(main_recipe=readout(main_runs, 25), adam_recipe=readout(adam_runs, 1))
    json.dump(out, open(os.path.join(ROOT, "results", "sensitivity", "early_stopping.json"), "w"), indent=1)
    for k in out: print(k, json.dumps(out[k]["summary"], indent=1), flush=True)


if __name__ == "__main__":
    main()
