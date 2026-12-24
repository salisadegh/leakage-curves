# Pre-registration: sixth dataset (PTB diagnostic ECG), out-of-sample test of the reliability relation

Written before any feature, gap, accuracy or inflation of this dataset was computed. Only the record list and the
diagnosis field of the first 25 headers (counts only) were read to check availability. Dated 22 Dec 2026.

## Why
In the first five datasets the size of inflation was explored, not pre-specified, and a line fitted on the first
three overpredicted inflation on new data. This dataset is a further out-of-sample test with a criterion fixed
before the data are processed.

## Dataset (PhysioNet ptbdb 1.0.0)
- 549 records of 290 patients. Label is a property of the patient: healthy control (0) vs myocardial infarction (1),
  read from "Reason for admission" in the header of each patient's records. Patients with any other diagnosis are
  excluded. A patient whose records disagree is excluded.
- Signal: lead II only, 1000 Hz. Non-overlapping 5 s windows from the start of each record, windows of one record
  never mixed with another record's; a window with a flat segment (standard deviation below 1e-6) is dropped.
- Features per window (10), after subtracting the window mean: standard deviation, skewness, kurtosis, interquartile
  range, mean absolute first difference, zero-crossing rate, and the log power in 0.5-4, 4-15, 15-40 and 40-100 Hz
  from a Welch spectrum (nperseg = 1000).
- Records are windows. The label belongs to the patient.

## Design (identical to PREREG_newdata.md except where stated)
m = 4, 12 and all windows per patient (default_rng(777); patients with fewer than m windows dropped from that
configuration; a configuration with fewer than 40 patients is reported as not run). Learners: MLP (tanh, 64 units)
and logistic regression, 300 full-batch steps, learning rate 1.0, standardised features, seeds 0..9, record-wise
(20% of records) and subject-wise (20% of subjects) validation, gap, inflation and replicate reliability c as in
code/curvehealth_new.py (the learner and the reliability code are used unchanged).

## Criteria (fixed now)
- S0 informative: at least one MLP configuration has inflation of 0.05 or more. If not, the dataset is reported as
  uninformative and S1 and S2 are not evaluated (neither confirmation nor refutation).
- S1 dominance: the mean record-wise gap is no larger than the mean subject-wise gap plus 0.01 in at least 5 of the
  6 cells.
- S2 relation, out of sample, both required:
  (a) Lines: ordinary least squares of inflation on c, fitted on the earlier 9 MLP configurations for the MLP and on
      the earlier 9 logistic-regression configurations for logistic regression (gaitpdb, gaitndd, MIT-BIH; values
      from results/review/cells_all.csv). In at least 4 of the 6 new cells the absolute error of the fitted line's
      prediction of inflation is 0.05 or less.
  (b) Against a null: the mean absolute error of the line over the 6 cells is lower than that of the null prediction
      (the mean inflation of the earlier 9 configurations of the same learner).
  A cell whose c lies outside the range of c in the fitting data is counted, and flagged in the report.
- S3 (report only): the c range of the six cells and Spearman(c, inflation) over the six new cells.

## Not allowed after seeing results
Changing the dataset, label rule, lead, window length, feature set, m values, learners, seeds, thresholds, splits or
definitions above. Further analyses are labelled exploratory. A failed criterion stays failed in every report and
in the manuscript.
