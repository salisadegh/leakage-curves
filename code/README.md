# Code

Run from the project folder with Python 3.10 or later (see `requirements.txt`).

## Feature tables (from PhysioNet files)
| Script | Output | Stored copy |
| --- | --- | --- |
| `build_gait_features.py` | `results/rebuild/pdb.npz`, `ndd.npz` | `.cache_gait_mitdb/` |
| `build_mitdb_features.py` | `results/rebuild/mitdb_beats.npz` | `.cache_gait_mitdb/` |
| `build_ptb_features.py` | `results/sixth/ptb.npz` (PTB Diagnostic ECG, lead II; downloads from PhysioNet) | none |
| (HRV windows, Fantasia and NSR/CHF) | no builder script | `.cache_hrv/` (11 features per window; distributed as stored, see prereg/HASHES.txt) |

The rebuilt gait and MIT-BIH tables are identical to the stored ones (maximum absolute difference 0.0; same labels and subject identifiers).

## Experiments
- `leakpurge.py`: learner, split, purge-curve functions.
- `run_purge_curves.py`: purge curves with decoy control, simulation, 20-fold reference inflation. Check run (`--reps-scale 0.1 --only sim,gait,mitdb`): MIT-BIH purge curves and the 20-fold reference reproduce the stored results exactly.
- `curvehealth_first.py`, `curvehealth_new.py`: curve-health experiments (first three datasets; all five datasets).
- `run_sixth.py`, `run_sixth_all.py`: the six cells of the sixth dataset (PTB), writing `results/sixth/sixth_cells.json`; `run_sixth_se.py` repeats them and also stores the standard error of the inflation (`sixth_cells_se.json`, Table 6).
- `recheck_first_experiment.py`: replication learner on the first three datasets.

## Analysis and figures
- `evaluate_sixth.py`: criteria S0, S1 and B1 to B3 for the sixth dataset and the 36-cell training-accuracy analysis (S2 is stored in `results/sixth/sixth_evaluation.json`).
- `evaluate_all.py`: recomputes every reported number (writes `results/review/`).
- `make_figures.py` (Figures 1 and 3), `make_figure2.py` (Figure 2: panel a, all 42 network and logistic cells; panel b, the nine configurations of the first experiment).

## Pre-specification files
`prereg/` holds `PREREG_mitdb.md`, `PREREG_curvehealth.md`, `PREREG_newdata.md`, `PREREG_sixth.md`, `PREREG_trainInvariance.md` and `PREREG_seventh_forest.md`; `prereg/HASHES.txt` gives each file's SHA-256, the time it was logged and whether that was before the run it governs.


## Seventh dataset and random forest (prereg/PREREG_seventh_forest.md)
- `build_eegmat_features.py --raw <dir>`: reads the 72 EDF files and subject-info.csv of PhysioNet EEGMAT 1.0.0 (download beforehand) and writes results/seventh/eegmat.npz.
- `run_seventh.py`: the six EEGMAT network/logistic cells -> results/seventh/seventh_cells.json.
- `run_forest.py <dataset1,dataset2> <tag>`: random forest (100 trees, depth 6) cells; used as `gaitpdb,gaitndd,mitdb,fantasia,nsrchf,ptb a` and `eegmat b` -> results/seventh/forest_cells_<tag>.json.
- `evaluate_seventh.py` (run with `python -I`): criteria E0-E3 and R1-R5 -> results/seventh/seventh_evaluation.json.

## Note on one stored value
`results/newdata/newdata_criteria.json` is kept as first written: it gives 0.684 for the pooled AUROC of the curve classifier. The value recomputed by `evaluate_all.py` is 0.690 (`results/review/evaluate_all.json`); the criterion (at most 0.60) is not met in either case.
