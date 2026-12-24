# Pre-specification: seventh dataset (EEGMAT) and a third learner family
Written 2026-12-24 before any feature, accuracy or reliability value of EEGMAT was computed and before the third learner was run on any dataset.
What had been seen before writing: the file list, one EDF header (channel names, sampling rate), the subject table (age, sex, count quality; 26 good, 10 poor counters), and all earlier results of the project.

## Part E: seventh dataset
Data: PhysioNet EEG During Mental Arithmetic Tasks 1.0.0 (36 subjects, two recordings each: rest and task). Label: Count quality in subject-info.csv (1 good, 0 poor), a subject-level label; both recordings of a subject carry it.
Windows: non-overlapping 5 s, 19 EEG channels (Fp1 Fp2 F3 F4 F7 F8 T3 T4 C3 C4 T5 T6 P3 P4 O1 O2 Fz Cz Pz), 500 Hz, no filtering; windows with any non-finite value or sd < 1e-6 dropped.
Features (15): Welch spectrum (nperseg 1000, 500 Hz); log power in delta 1-4, theta 4-8, alpha 8-13, beta 13-30, gamma 30-45 Hz, averaged within three channel groups: frontal (Fp1 Fp2 F3 F4 F7 F8 Fz), central-temporal (T3 T4 C3 C4 Cz), posterior (T5 T6 P3 P4 O1 O2 Pz).
Cells: windows per subject m = 4, 12, all; both learners of the earlier experiments (network with 64 tanh units, logistic regression), 10 seeds, 20% validation, the code of curvehealth_new.py unchanged. A configuration is run if it keeps at least 30 subjects.
E0: the dataset is informative if at least one network configuration has inflation of at least 0.05.
E1: dominance (record-wise gap <= subject-wise gap + 0.01) in at least 5 of 6 cells.
E2: lines fitted on the earlier nine network and nine logistic configurations (gaitpdb, gaitndd, MIT-BIH) predict the inflation of the six cells, and both hold: (a) absolute error <= 0.05 in at least 4 of 6 cells; (b) mean absolute error below that of a constant equal to the mean inflation of the earlier nine cells of the same learner.
E3 (reported only): range of c; Spearman correlation between c and inflation over the 12 cells of the sixth and seventh datasets, within learner.
If E0 fails, E1 to E3 are reported but the dataset counts as uninformative for the reliability question.

## Part R: random forest on all seven datasets
Learner: random forest (scikit-learn RandomForestClassifier, 100 trees, max_depth 6, other settings default, random_state = seed), features not standardised. Same record subsets and splits as the earlier cells of each dataset (thin/split of curvehealth_first.py for gaitpdb, gaitndd, MIT-BIH; config/make_split of curvehealth_new.py for Fantasia, NSR vs CHF, PTB, EEGMAT), seeds 0-9, three configurations each: 21 cells. Gap = training accuracy minus validation accuracy of the final model; inflation = record-wise minus subject-wise validation accuracy.
R1: dominance (record-wise gap <= subject-wise gap + 0.01) in at least 80% of the cells whose dataset has forest inflation of at least 0.05 in some configuration; the count over all 21 cells is reported.
R2: absolute difference in training accuracy between the record-wise and subject-wise run of a cell is at most 0.03 in at least 80% of the 21 cells (the identity of the first analysis applied to a third learner).
R3: Pearson correlation between the gap difference (subject-wise gap minus record-wise gap) and the forest inflation over the 21 cells is at least 0.90 and the median absolute difference between them is at most 0.02.
R4: Spearman correlation between replicate reliability c and forest inflation over the forest configurations of informative datasets (some forest configuration with inflation >= 0.05) is above 0.6.
R5 (reported only): Spearman correlation between network inflation and forest inflation over the 21 cells; the forest versions of the gap detector (AUROC of record-wise against subject-wise runs by gap, 10-point rule).
Failed criteria are reported as failed.
