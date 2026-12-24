# Pre-specification: training-curve invariance (analysis B)
Fixed before any training-accuracy difference was computed for the 30 earlier cells. For the 6 PTB cells the validation and
gap values were already seen (and so, implicitly, the training accuracies); this is disclosed and those cells are not treated
as an independent test.

Data: all 36 paired cells (results/review/cells_all.csv, 30 cells; results/sixth/sixth_cells.json, 6 cells).
Training accuracy under each split: T_RW = rval + rgap, T_SW = sval + sgap (CSV: rtrain, strain).
Quantities: Delta_T = T_RW - T_SW; D = G_SW - G_RW; infl = rval - sval.
Identity (checked numerically, tolerance 1e-9): D = infl - Delta_T.

Claim: the training curve does not depend on the split, so the gap shrinks by the inflation and by nothing else.
B1 (invariance): |Delta_T| <= 0.03 in at least 80% of the 36 cells.
B2 (accounting): Pearson correlation of D with infl over the 36 cells is at least 0.90, and the median of |D - infl| is at most 0.02.
B3 (report only): the mean and range of Delta_T by learner; the cells with |Delta_T| > 0.03.
A failed criterion stays failed in every report and in the manuscript. No threshold is changed after the results.
