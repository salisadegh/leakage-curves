# Pre-registration: confirmation of the dose-response purge estimator on MIT-BIH

Written before any MIT-BIH beat, label or feature was loaded or analysed. The only look at the data was a
directory listing (144 files: 48 records x .dat/.hea/.atr).

## Question
Does the dose-response purge with a decoy arm (leakpurge.purge_curve) estimate subject-level leakage inflation
without subject identifiers (a) with no false inflation when there is no leakage and (b) with at least half of
the true inflation recovered when there is leakage?

## Data
MIT-BIH Arrhythmia Database 1.0.0, PhysioNet. Records 100-124 and 200-234 that exist, excluding the paced
records 102, 104, 107, 217. Subject = record number (records 201 and 202 are one patient and are treated as two
subjects; this is a stated limitation). Lead = first signal channel. Sampling rate 360 Hz.

## Records (units of analysis)
Beats from the annotation file. Label 0: symbols N, L, R, e, j. Label 1: symbol V. Other symbols ignored.
Per subject, 40 beats chosen with numpy default_rng(20261218): up to 20 label-1 beats, the rest label 0
(all label-1 beats if fewer than 20). Subjects with fewer than 40 usable beats are dropped.
Features (48): the window from 90 samples before to 90 samples after the R peak, mean-pooled in blocks of 4
(45 values) after subtracting the window mean; RR interval before, RR interval after, and their ratio.

## Learners
Primary: one-hidden-layer tanh MLP, 64 units, full-batch gradient descent, 300 steps, learning rate 1.0,
logistic loss, standardised features (leakpurge.fit_eval).
Secondary: the same procedure with no hidden layer (logistic regression, 300 steps, learning rate 1.0).

## Ground truth
Record-wise and subject-wise 20-fold cross-validation with the same learner. True inflation = record-wise
accuracy minus subject-wise accuracy. The dataset is informative only if true inflation is at least 0.10.
If not, the outcome is "inconclusive" and no go decision is made.

## Estimator runs
5% validation set, ks = 1, 2, 4, 8, 16, 32, stop where fewer than 12% of the pool would remain,
30 repetitions with seeds 0..29, record-wise validation draws and subject-wise (leak-free) validation draws
(leakpurge.make_split). Contrast(k) = decoy accuracy minus purged accuracy. Mean and standard error over
repetitions; 95% interval = mean +/- 1.96 SE.

## Criteria (all fixed now)
- S, specificity: on subject-wise (leak-free) runs the 95% interval of Contrast(k) lies inside [-0.03, +0.03]
  at k = 16 and at k = 32.
- R, recovery: on record-wise runs Contrast(32) is at least 0.5 x true inflation and its 95% interval
  excludes zero.
- P, plateau (reported, not required): |Contrast(32) - Contrast(16)| < 0.02 on record-wise runs.
- GO for the primary learner: S and R both hold. The secondary learner is reported with the same criteria; if
  S fails for it, the claim is limited to the primary learner.
- If S holds and R fails: the estimator is a conservative lower bound only. If S fails: the estimator is
  not specific on this dataset and the paper reports it as a failure case.

## Not allowed after seeing results
Changing the label rule, the number of beats per subject, the features, k values, repetitions or thresholds.
Any extra analysis is labelled exploratory.
