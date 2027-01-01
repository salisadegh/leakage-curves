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
| Table 2, Table S3 | `results/tables/cells_network_logistic.csv` | `code/make_tables.py` |
| Table 3 | `results/losscurves/losscurves_evaluation.json` | `code/evaluate_losscurves.py` |
| Table 4 | `results/tables/table_all_records_network.csv` | `code/make_tables.py` |
| Tables S11 and S12 | `prereg/` and the evaluation files in `results/review/`, `results/sixth/`, `results/seventh/`, `results/losscurves/`, `results/mitdb/` | `code/evaluate_all.py`, `code/evaluate_sixth.py`, `code/evaluate_seventh.py`, `code/evaluate_losscurves.py` |
| Tables S1 and S2, Figure S1 | `results/gate/`, `results/mitdb/` | `code/run_purge_curves.py`, `code/make_figures.py` |
| Table S4 | `results/tables/cells_forest.csv` | `code/make_tables.py` |
| Table S5 | `results/tables/table_loss_network.csv` | `code/make_tables.py` |
| Table S6 | `results/sensitivity/mitdb_record_grouping.json` | `code/sensitivity_mitdb_record_grouping.py` |
| Table S7 | `results/sensitivity/training_stability.json` | `code/check_training_stability.py` |
| Table S8 | `results/sensitivity/learning_rate.json` | `code/sensitivity_learning_rate.py` |
| Table S9 | `results/sensitivity/optimizer.json` | `code/sensitivity_optimizer.py` |
| Table S10 | `results/sensitivity/early_stopping.json` | `code/sensitivity_early_stopping.py` |
| Section 2.8 (numerical backend) | `results/sensitivity/blas_backend.json` | `code/check_blas_backend.py` |
| Gaitpdb imputation check (Supplementary S2) | `results/sensitivity/gait_imputation.json` | `code/sensitivity_gait_imputation.py` |
| Figures 1 to 3 | `results/figures/` | `code/make_figures.py` |

## Data corrections
- gaitpdb 1.0.0 contains three pairs of byte-identical files (JuCo26_01 and JuPt01_01; GaPt17_02 and GaPt18_01; JuPt29_02 and JuPt29_03). The first two pairs and one file of the third are excluded.
- MIT-BIH records 201 and 202 come from one patient and share one subject code, so that every subject-wise split has no patient on both sides.

## Environment and reproduction
Python 3.10.12 on Linux x86-64 with AVX2, no GPU. Install the exact versions with `pip install -r requirements.lock`. Then run `python code/run_all.py core` followed by `python code/run_all.py rest` from the project root (about 1.1 hours on 4 CPU cores). The runner fixes `OPENBLAS_CORETYPE=Haswell` and one thread. Random draws are seeded in the code (split seeds 0 to 9; record subsets 777). The gait imputation check needs the raw gaitpdb files in `PHYSIONET_RAW` (default `~/physionet_raw`).

Results depend on the numerical backend: other OpenBLAS kernels or thread counts change some network results in the third decimal place or more (inflation of the gaitndd network cells by up to 0.021).

## Data
The feature tables are derived from PhysioNet databases (gaitpdb, gaitndd, mitdb, fantasia, nsr2db, chf2db, ptbdb, eegmat), which are distributed under the Open Data Commons Attribution License v1.0. No new data were collected. Please cite each database as its PhysioNet page asks.
