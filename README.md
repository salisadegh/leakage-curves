# Replicate leakage in learning curves

Code, pre-specification files, feature tables and result files for a study of how record-wise validation with repeated records per subject affects learning curves, on seven public PhysioNet datasets.

## Layout
- `code/`: feature builders, experiments, evaluation and figures (see `code/README.md`)
- `prereg/`: success criteria written before the analyses they govern, with SHA-256 hashes (`prereg/HASHES.txt` states which were logged before their run)
- `results/`: result files and figures
- `.cache_gait_mitdb/`, `.cache_hrv/`: stored feature tables of the first five datasets

## Setup
Python 3.10 or later, then `pip install -r requirements.txt`. Run scripts from the project root.

## Data
The feature tables are derived from PhysioNet databases (gaitpdb, gaitndd, mitdb, fantasia, nsr2db, chf2db, ptbdb, eegmat). No new data were collected. Each database remains under the licence and citation requirements stated on its PhysioNet page.
