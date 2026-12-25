# Code

Run from the project folder with Python 3.10 or later (see `requirements.txt`).

## Feature tables (from PhysioNet files)
| Script | Output | Stored copy |
| --- | --- | --- |
| `build_gait_features.py` | `results/rebuild/pdb.npz`, `ndd.npz` | `.cache_gait_mitdb/` |
| `build_mitdb_features.py` | `results/rebuild/mitdb_beats.npz` | `.cache_gait_mitdb/` |
| `build_ptb_features.py` | `results/sixth/ptb.npz` (PTB Diagnostic ECG, lead II; downloads from PhysioNet) | `results/sixth/ptb.npz` |
| `build_eegmat_features.py --raw <dir>` | `results/seventh/eegmat.npz` (reads the 72 EDF files and `subject-info.csv` of EEGMAT 1.0.0, downloaded beforehand) | `results/seventh/eegmat.npz` |
| (windows of RR intervals, Fantasia and NSR vs CHF) | no builder script | `.cache_hrv/` (11 features per window, distributed as stored) |

The rebuilt gait and MIT-BIH tables are identical to the stored ones (maximum absolute difference 0.0; same labels and subject identifiers).

## Experiments
- `leakpurge.py`: learner, split and purge-curve functions.
- `run_purge_curves.py`: purge curves with a decoy arm, simulation and 20-fold reference inflation (analysis A1 and Supplementary File S1). Check run (`--reps-scale 0.1 --only sim,gait,mitdb`): the MIT-BIH purge curves and the 20-fold reference reproduce the stored results exactly.
- `curvehealth_first.py`: first paired experiment on gaitpdb, gaitndd and MIT-BIH (A2).
- `curvehealth_new.py`: second implementation, used for Fantasia and NSR vs CHF (A3) and for the later datasets; `recheck_first_experiment.py` runs it on the first three datasets.
- `run_sixth.py`, `run_sixth_all.py`: the six PTB cells (A4), writing `results/sixth/sixth_cells.json`; `run_sixth_se.py` repeats them and also stores the standard error of the inflation.
- `run_seventh.py`: the six EEGMAT cells; `run_forest.py <dataset1,dataset2> <tag>`: random forest cells, used as `gaitpdb,gaitndd,mitdb,fantasia,nsrchf,ptb a` and `eegmat b` (A6).
- `run_loss_curves.py`: all 42 network and logistic cells again, with the loss recorded at every checkpoint (A7).

## Evaluation, tables and figures
- `evaluate_all.py`: criteria of A2 and A3 and the checks on the first 30 cells (writes `results/review/`).
- `evaluate_sixth.py`: criteria S0, S1 and B1 to B3 for PTB and the training-term analysis on 36 cells (A4 and A5; S2 is stored in `results/sixth/sixth_evaluation.json`).
- `evaluate_seventh.py` (run with `python -I`): criteria of A6.
- `evaluate_losscurves.py`: criteria of A7, the pooled statistics with the bootstrap over datasets, and the reproduction check.
- `make_tables.py`: the cell tables and summary statistics in `results/tables/`.
- `make_figures.py`: Figures 1 to 3 and Figure S1 in `results/figures/` (600 dpi).

## Sensitivity analyses (exploratory; no criteria were set in advance)
- `sensitivity_mitdb_same_patient.py`: MIT-BIH records 201 and 202 (one patient); the record of the same patient is removed from training when the other is in validation.
- `check_training_stability.py`: share of steps on which the full-batch training loss increased, at learning rates of 1.0 and 0.3.
- `sensitivity_learning_rate.py`: the 21 network cells at a learning rate of 0.3 for 1,000 steps.
- `sensitivity_optimizer.py`: the 21 network cells with a second recipe (two hidden layers of 128 and 64 rectified linear units, Adam, mini-batches of 64, 100 epochs, scikit-learn); about 10 minutes. Writes `results/sensitivity/optimizer.json` and the curves of every run in `optimizer_runs.json`.
- `sensitivity_early_stopping.py`: reads the recorded curves of both recipes at the checkpoint with the lowest validation loss, the model that early stopping with restoration of the best checkpoint would keep. Trains no model.

## Pre-specification files
`prereg/` holds `PREREG_mitdb.md` (A1), `PREREG_curvehealth.md` (A2), `PREREG_newdata.md` (A3), `PREREG_sixth.md` (A4), `PREREG_trainInvariance.md` (A5), `PREREG_seventh_forest.md` (A6) and `PREREG_losscurves.md` (A7). `prereg/HASHES.txt` gives each file's SHA-256 and the time it was logged; for `PREREG_newdata.md` the hash was computed after its run.

## Note on one stored value
`results/newdata/newdata_criteria.json` is kept as first written: it gives 0.684 for the pooled AUROC of the curve classifier in A3. The value recomputed by `evaluate_all.py` is 0.690 (`results/review/evaluate_all.json`); the criterion (at most 0.60) is not met in either case.

- `sensitivity_gait_imputation.py`: gaitpdb cells with stride-feature medians taken from the training windows only (needs the gaitpdb files) -> results/sensitivity/gait_imputation.json.
