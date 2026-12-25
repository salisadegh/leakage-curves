# Subject leakage and learning curves

Code, pre-specification files, feature tables and result files for the article "Subject leakage makes learning curves look healthy: paired tests on seven physiological datasets". The study compares record-wise (leaky) and subject-wise (leak-free) validation on seven public PhysioNet datasets with three learners, and asks whether learning curves can reveal the difference.

## Layout
- `code/`: feature builders, experiments, evaluation, tables and figures (see `code/README.md`)
- `prereg/`: success criteria written before the analyses they govern, with SHA-256 hashes (`prereg/HASHES.txt` states when each was logged)
- `results/`: result files; `results/tables/` holds the cell tables of the article and `results/figures/` its figures
- `.cache_gait_mitdb/`, `.cache_hrv/`: stored feature tables of the first five datasets (the PTB and EEGMAT tables are in `results/sixth/` and `results/seventh/`)

## Where the tables and figures of the article come from
| Item | File | Script |
| --- | --- | --- |
| Table 1 | `results/tables/table_datasets.csv` | `code/make_tables.py` |
| Table 3, Table S3 | `results/tables/cells_network_logistic.csv` | `code/make_tables.py` |
| Table 4 | `results/losscurves/losscurves_evaluation.json` | `code/evaluate_losscurves.py` |
| Table 5 | `results/tables/table_all_records_network.csv` | `code/make_tables.py` |
| Tables 6 and S11 | `prereg/` and the evaluation files in `results/review/`, `results/sixth/`, `results/seventh/`, `results/losscurves/`, `results/mitdb/` | `code/evaluate_all.py`, `code/evaluate_sixth.py`, `code/evaluate_seventh.py`, `code/evaluate_losscurves.py` |
| Tables S1 and S2, Figure S1 | `results/gate/`, `results/mitdb/` | `code/run_purge_curves.py`, `code/make_figures.py` |
| Table S4 | `results/tables/cells_forest.csv` | `code/make_tables.py` |
| Table S5 | `results/tables/table_loss_network.csv` | `code/make_tables.py` |
| Table S6 | `results/sensitivity/mitdb_same_patient.json` | `code/sensitivity_mitdb_same_patient.py` |
| Table S7 | `results/sensitivity/training_stability.json` | `code/check_training_stability.py` |
| Table S8 | `results/sensitivity/learning_rate.json` | `code/sensitivity_learning_rate.py` |
| Table S9 | `results/sensitivity/optimizer.json` | `code/sensitivity_optimizer.py` |
| Table S10 | `results/sensitivity/early_stopping.json` | `code/sensitivity_early_stopping.py` |
| Section 2.2 (gaitpdb imputation check) | `results/sensitivity/gait_imputation.json` | `code/sensitivity_gait_imputation.py` |
| Figures 1 to 3 | `results/figures/` | `code/make_figures.py` |

## Setup
Python 3.10 or later, then `pip install -r requirements.txt`. Run scripts from the project root. The analyses were last reproduced with Python 3.10.12, NumPy 2.2.6, SciPy 1.15.3, scikit-learn 1.7.2, WFDB 4.3.1 and Matplotlib 3.10.9. Runs are deterministic on one machine; across machines three cells differ in the third decimal place (see the article).

## Data
The feature tables are derived from PhysioNet databases (gaitpdb, gaitndd, mitdb, fantasia, nsr2db, chf2db, ptbdb, eegmat), which are distributed under the Open Data Commons Attribution License v1.0. No new data were collected. Please cite each database as its PhysioNet page asks.
