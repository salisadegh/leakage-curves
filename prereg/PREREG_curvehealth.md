# Pre-registration: curve-health experiment (paired record-wise and subject-wise runs)

Written before any run of this experiment. The three datasets and the learner code already exist from earlier
steps; no curve, gap or inflation of this design has been computed.

## Question
Do healthy-looking learning curves (a small train-validation gap) certify that a validation set is independent?
Prediction: record-wise (leaky) runs have gaps no larger than their subject-wise twins, so a small gap is not
evidence of independence and gap rules flag clean runs more than leaky ones.

## Data configurations (9)
gaitpdb, gaitndd (PhysioNet, features as built earlier, `.cache/gait/pdb.npz`, `ndd.npz`) and the MIT-BIH beats
(`.cache/mitdb_beats.npz`). Each is used with m = 4 records per subject, m = 12 records per subject, and all
records. Records per subject are drawn with numpy default_rng(777); subjects with fewer than m records are
dropped from that configuration.

## Runs
Learners: one-hidden-layer tanh MLP (64 units) and logistic regression (no hidden layer); full-batch gradient
descent, 300 steps, learning rate 1.0, standardised features. For each configuration x learner (18 cells), seeds
0..9: a record-wise run (20% of records random validation) and a subject-wise run (20% of subjects whole as
validation). Train and validation accuracy are recorded every 25 steps. Gap = final train accuracy minus final
validation accuracy. Inflation of a cell = mean record-wise validation accuracy minus mean subject-wise validation
accuracy over the 10 seeds.

## Replicate reliability
For each configuration, the mean over standardised features of the one-way ANOVA intraclass correlation by subject
(negative values set to 0), rho. With m' = 0.8 x (mean records per subject), c = m' rho / (1 + (m' - 1) rho).

## Criteria (fixed now)
- H1 paired dominance: in at least 90% of the 18 cells the mean record-wise gap is no larger than the mean
  subject-wise gap plus 0.01. Across cells, Spearman correlation between record-wise gap and inflation below -0.5.
- H1b curve rules fail: using gap as a detector of leaky runs (score = gap, positive class = record-wise run),
  AUROC at or below 0.5 pooled over all runs; the 10-point rule (gap > 0.10 flags) and the 20-point rule
  (gap > 0.20 flags) each flag a smaller share of record-wise runs than of subject-wise runs. A logistic
  regression on curve features (gaps at the 12 checkpoints, mean slope of validation accuracy over the last
  100 steps), trained leave-one-dataset-out, reaches pooled AUROC of at most 0.60.
- H2 the law: across the 9 configurations (MLP), Spearman correlation between c and inflation above 0.6.
- Also reported, not required: the share of record-wise runs in cells with inflation >= 0.05 that the 10-point
  rule certifies as healthy (gap < 0.10).

## Not allowed after seeing results
Changing datasets, m values, learners, seeds, thresholds, splits or the definitions above. Extra analyses are
labelled exploratory.
