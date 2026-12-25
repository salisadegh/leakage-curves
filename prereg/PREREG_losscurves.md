# Pre-specification: loss curves and pooled curve-health statistics (analysis L)
Written 2026-12-24 before any loss value of any run was computed. The training code of the earlier analyses recorded accuracy only; no training or validation loss had been computed, stored or printed at any point of the project.
What had been seen before writing: every accuracy-based result of the earlier analyses (all 42 network and logistic cells and all 21 forest cells, their gaps, inflation and replicate reliability).

## Why
The earlier analyses read the learning curve through accuracy at fixed checkpoints. Learning-dynamics analysis is usually read from loss curves as well: a parallel decline of training and validation loss is taken as healthy, and a validation loss that turns upward while the training loss keeps falling is taken as overfitting. This analysis asks whether subject leakage hides that pattern too.

## Runs
All 42 network and logistic cells are run again with the code, record subsets, splits and seeds behind the tables: thin, split and fit_curve of code/curvehealth_first.py for gaitpdb, gaitndd and MIT-BIH; the thinning, make_split and fit_track of code/curvehealth_new.py for Fantasia, NSR vs CHF, PTB and EEGMAT. The only change is that the fit functions also record, at every 25 steps (12 checkpoints), the mean logistic loss on the training set and on the validation set, computed from the logit z and the label y as log(1 + exp(z)) - y z (natural logarithm, no clipping), and at step 300 the balanced accuracy (mean of sensitivity and specificity) on both sets. Network: 64 tanh units; logistic regression: no hidden layer; 300 full-batch steps; learning rate 1.0; seeds 0-9; 20% validation.
C0 (check, not a criterion): the cell means of accuracy, gap and inflation are compared with the stored values (results/review/cells_all.csv, results/sixth/sixth_cells.json, results/seventh/seventh_cells.json) and the largest absolute differences are reported.

## Definitions
Loss gap of a run: validation loss minus training loss at step 300.
Loss-gap difference of a cell: mean loss gap of the subject-wise runs minus mean loss gap of the record-wise runs.
Loss inflation of a cell: mean final validation loss of the subject-wise runs minus that of the record-wise runs.
Validation-loss rise of a run: validation loss at step 300 minus the smallest validation loss over the 12 checkpoints (zero when the last checkpoint is the smallest). A run shows a rise when this exceeds 0.01.
Informative cell: a cell whose accuracy inflation in this run is at least 0.05.

## Criteria (the 21 network cells; fixed now)
L1 loss-gap dominance: the mean loss gap of the record-wise runs is no larger than that of the subject-wise runs in at least 80% of the 21 network cells.
L2 accounting: the Pearson correlation between the loss-gap difference and the loss inflation over the 21 network cells is at least 0.90.
L3 hidden overfitting signature, both parts required: (a) pooled over the runs of the informative network cells, the share of record-wise runs that show a rise is lower than the share of subject-wise runs that show a rise; (b) the mean rise of the record-wise runs is no larger than that of the subject-wise runs in at least 80% of the informative network cells.
L4 loss gap as a detector: pooled over all network runs, the area under the ROC curve of the loss gap as a score for record-wise runs (a larger gap counted as evidence of a record-wise run) is at most 0.5.

## Reported without a threshold
L5: L1 to L4 for the 21 logistic cells (informative cells defined by the logistic inflation).
L6: the leave-one-dataset-out classifier of code/evaluate_all.py (logistic regression, 3000 steps, learning rate 0.1, L2 penalty 0.01), trained over the seven datasets on the runs of this analysis, (i) with the features of the earlier analyses (the 12 accuracy gaps and the slope of validation accuracy over the last 100 steps) and (ii) with these plus the 12 loss gaps and the validation-loss rise: pooled and per-dataset area under the ROC curve. The earlier bound of 0.60 was exceeded twice and is not set again.
L7: dominance with balanced accuracy in place of accuracy (record-wise gap no larger than subject-wise gap plus 0.01) in the 42 cells.
L8: the step of the smallest validation loss (the early-stopping point), averaged over the record-wise and over the subject-wise runs of the informative network cells.
P (pooled statistics of the accuracy gap over the runs behind the tables: the stored runs of the first 30 cells and the runs of this analysis for the 12 PTB and EEGMAT cells, if C0 shows that these reproduce the stored cell means to within 1e-9; if not, the difference is stated beside the result): the area under the ROC curve of the gap as a score for record-wise runs; the shares of record-wise and subject-wise runs flagged by the 10-point and 20-point rules; the shares of record-wise and subject-wise runs that pass the 10-point rule in the cells with inflation of at least 0.05; each with a 95% interval from 4,000 bootstrap resamples of the seven datasets (datasets drawn with replacement, all runs of a drawn dataset kept); and the number of datasets, out of seven, in which the mean record-wise gap over the dataset's six cells is smaller than the mean subject-wise gap.
Figure: the learning-curve figure shows the mean accuracy and loss curves over the ten seeds of each arm for the network with all records per subject, for all seven datasets (no selection of datasets).

Failed criteria are reported as failed. No threshold is changed after the results. Analyses added later are labelled exploratory.
