# RQ1: raw-brightness copy

Status: complete.

log10(brightness) for peaks and Minis in train, validation and test; other labels unchanged; original record IDs and manifests retained; added rows use new frozen manifests.

Original report: [scaled RQ1](../peak_matrix_expanded_seed42_46/REPORT.md).

MLP, seeds 42–46. No new architecture or hyperparameter search. Existing source-only fits with unchanged training/validation labels are reused; their test metrics are recalculated. All other rows are retrained.

| Matrix | Train per row | Validation per row | Rows |
|---|---:|---:|---:|
| 1 | 2,508 | 836 | 68 |
| 2 | 5,068* | 1,689* | 65 |
| 3 | 7,899 | 2,634 | 56 |

## Source combinations

- All combinations of WT, four artificial peaks and pooled Minis; the original matrices 1/2/3 start with singles/pairs/triples. Matrix 2 now also includes cgre1338 and cgre4111 singles; matrix 3 includes all eight feasible pairs.
- Minis are one allocation group, with random records sampled from the pooled 11 Minis. Counts per individual Mini are saved.
- Both WT + four peaks + Minis and four peaks + Minis occur among the combinations; each also has a version adding cgre black dots.
- cgreGFP, avGFP, amacGFP and ppluGFP single-species controls appear first in every matrix.
- Capped equal allocation per source group; shortages are redistributed. Black dots are an additional group in the two megamixes.

## Held-out evaluation

Original test partitions remain frozen. No test sequence may appear in any training or validation set, even under another source name. One overlapping amac training record was removed. Source-containing columns evaluate independent held-out records from that source; source-absent columns evaluate transfer. Validation can contain a test landscape only when it is also a training source.

| Test column | Sequences |
|---|---:|
| cgreGFP | 4,904 |
| cgre132 | 854 |
| cgre1338 | 1,787 |
| cgre4111 | 1,643 |
| cgre9708 | 836 |
| cgre_black_dots | 17 |
| Minis | 949 |
| avGFP | 10,343 |
| amacGFP | 6,703 |
| ppluGFP | 6,281 |

Black dots use only the 17 original held-out cgre records; the 50 train and 17 validation records remain separate. Their small test size makes correlations less precise. Minis metrics pool all held-out Mini records. avGFP lacks shared WT-control fluorescence calibration: interpret its absolute-error metrics accordingly.

Cross-species encoding uses the existing reference alignment projected onto 235 cgre positions. Training settings are unchanged. Spearman, Pearson and R² cells show mean ± SD, black text and bold column leaders.

895 task/seed evaluations completed: 60 unchanged-source fits reused; 835 fits retrained.

[Protocol](protocol.json) · [Per-source counts](sample_counts.csv) · [Split audit](split_audit.csv)

[Previous five-column matrices](../peak_combination_matrix_seed42_46/REPORT.md)


## Slurm extension: additional singles and feasible pairs

50 additional MLP fits completed through Slurm (10 rows × seeds 42–46). The 895 original task/seed evaluations are retained, giving 945 total. Architecture, hyperparameters, raw-log labels, and all ten held-out tests are unchanged.

Matrix 2 adds **cgre1338** at 5,068 train / 1,689 validation and **cgre4111*** at **4,928 train / 1,643 validation**, its full available frozen splits. The starred cgre4111 row is an explicitly approved unequal-budget exception and is labeled in every matrix 2 figure. No test records are borrowed and no records are duplicated to fill a budget.

Matrix 3 adds the following pairs, each meeting **7,899 train / 2,634 validation** independently:

- cgreGFP + cgre132
- cgreGFP + cgre1338
- cgreGFP + cgre4111
- cgreGFP + cgre9708
- cgreGFP + Minis
- cgre132 + cgre1338
- cgre1338 + cgre4111
- cgre1338 + Minis

All 15 pairs of the six original source groups were checked; seven fail at least one budget and are excluded. Minis remain one pooled allocation group. Sampling retains capped equal allocation with shortage redistribution.

[Extension protocol](extension_protocol.json) · [Pair eligibility and capacities](extension_eligibility.csv) · [Extension counts](extension_sample_counts.csv) · [Extension split audit](extension_split_audit.csv) · [Training QC](extension_training_qc.csv) · [Slurm provenance](extension_slurm.json)

## Matrices

### Matrix 1

![Spearman](matrix_1_spearman.png)

[Pearson](matrix_1_pearson.png) · [R²](matrix_1_r2.png) · [PDF](matrix_1_spearman.pdf)

### Matrix 2

![Spearman](matrix_2_spearman.png)

[Pearson](matrix_2_pearson.png) · [R²](matrix_2_r2.png) · [PDF](matrix_2_spearman.pdf)

### Matrix 3

![Spearman](matrix_3_spearman.png)

[Pearson](matrix_3_pearson.png) · [R²](matrix_3_r2.png) · [PDF](matrix_3_spearman.pdf)

## Raw minus scaled: rows containing peaks or Minis

These differences cover only the original matched raw/scaled rows; the added rows have no scaled counterpart and are excluded. Test IDs are identical. Peak/Minis test labels also change; Pearson and R² differences therefore combine training and evaluation-scale effects. No claim of statistical significance is made from the heatmaps.

### Matrix 1: differences

![Spearman change](delta_1_spearman.png)

[Pearson](delta_1_pearson.png) · [R²](delta_1_r2.png)

### Matrix 2: differences

![Spearman change](delta_2_spearman.png)

[Pearson](delta_2_pearson.png) · [R²](delta_2_r2.png)

### Matrix 3: differences

![Spearman change](delta_3_spearman.png)

[Pearson](delta_3_pearson.png) · [R²](delta_3_r2.png)
