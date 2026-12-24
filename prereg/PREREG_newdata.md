# Pre-registration: curve-health and law, two new datasets (Fantasia, NSR-vs-CHF)

Written before any gap, accuracy or inflation of these datasets was computed. Only the availability of the
annotation files (record lists and one test read each) was checked. Dated 18 Dec 2026.

## Why
The earlier experiment rests on 9 configurations nested in 3 datasets (two of them gait). This extension adds two
datasets from another modality (heart-rate variability from beat annotations) with subject-level labels, to test
whether the dominance result, the gap rules and the reliability law hold outside the original datasets.

## Datasets (PhysioNet, beat annotation files only)
- fantasia: 40 subjects, label = elderly (f?o*) vs young (f?y*). RR intervals between consecutive normal beats,
  non-overlapping 60 s windows. A window needs at least 30 valid intervals (0.3 s <= RR <= 2.0 s).
- nsrchf: nsr2db (label 0) and chf2db (label 1), 5-minute non-overlapping windows, at least 150 valid intervals.
- Features per window (11): mean RR, SDNN, RMSSD, pNN50, median RR, IQR of RR, skewness, kurtosis, and the log
  power in VLF (0.003-0.04 Hz), LF (0.04-0.15 Hz) and HF (0.15-0.4 Hz) from a Welch spectrum of the RR series
  resampled at 4 Hz.
- Label is a property of the subject. Records are windows.

## Design (identical to PREREG_curvehealth.md except where stated)
Per dataset: m = 4, 12 and all windows per subject (drawn with default_rng(777); subjects with fewer than m windows
dropped from that configuration); learners MLP (tanh, 64 units) and logistic regression (same full-batch gradient
descent without the hidden layer); 300 steps, learning rate 1.0, standardised features; seeds 0..9; record-wise
(20% of records) and subject-wise (20% of subjects) validation; accuracy at every 25 steps; gap = final train minus
final validation accuracy; inflation = mean record-wise minus mean subject-wise validation accuracy over 10 seeds.
Replicate reliability c as before (mean one-way ANOVA ICC over standardised features, negatives set to 0,
m' = 0.8 x mean windows per subject). This gives 12 new cells (6 MLP configurations). The earlier 18 cells are
taken as they are from curvehealth_cells.json and curvehealth_runs.json. The learner code is rewritten for this
run; it follows the same recipe but was not re-validated against the earlier cells.

## Criteria (fixed now)
- N0 informative dataset: a dataset is informative if at least one of its MLP configurations has inflation >= 0.05.
  An uninformative dataset is reported as such and is excluded from N3 (not counted as confirmation or refutation).
- N1 dominance: in at least 10 of the 12 new cells the mean record-wise gap is no larger than the mean
  subject-wise gap plus 0.01.
- N2 gap rules (new runs only): AUROC of gap as a detector of record-wise runs at or below 0.5; the 10-point rule
  flags a smaller share of record-wise than of subject-wise runs.
- N3 law, out of sample: ordinary least squares of inflation on c, fitted on the 9 earlier MLP configurations only,
  predicts the new informative MLP configurations with mean absolute error at most 0.10; and Spearman(c, inflation)
  over all MLP configurations (earlier 9 plus new informative ones) above 0.6; and the smallest
  leave-one-dataset-out Spearman (each of the datasets left out in turn) above 0.5.
- N4 curve classifier: the logistic regression on curve features (gaps at the 12 checkpoints, mean slope of
  validation accuracy over the last 100 steps), trained leave-one-dataset-out over all 5 datasets, with pooled
  AUROC at most 0.60 (the earlier version failed this bound at 0.703; it is reported again, not redefined).

## Not allowed after seeing results
Changing datasets, window lengths, feature set, m values, learners, seeds, thresholds, splits or definitions above.
Further analyses are labelled exploratory. A failed criterion stays failed in every report and in the manuscript.
