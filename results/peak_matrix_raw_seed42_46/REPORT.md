# RQ1: raw-brightness copy

Status: complete.

log10(brightness) for peaks and Minis in train, validation and test; other labels unchanged; identical record IDs and manifests.

Original report: [scaled RQ1](../peak_matrix_expanded_seed42_46/REPORT.md).

MLP, seeds 42–46. No new architecture or hyperparameter search. Existing source-only fits with unchanged training/validation labels are reused; their test metrics are recalculated. All other rows are retrained.

| Matrix | Train per row | Validation per row | Rows |
|---|---:|---:|---:|
| 1 | 2,508 | 836 | 68 |
| 2 | 5,068 | 1,689 | 63 |
| 3 | 7,899 | 2,634 | 48 |

## Source combinations

- All combinations of WT, four artificial peaks and pooled Minis; matrices 1/2/3 start with singles/pairs/triples.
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

Test IDs are identical. Peak/Minis test labels also change; Pearson and R² differences therefore combine training and evaluation-scale effects. No claim of statistical significance is made from the heatmaps.

### Matrix 1: differences

![Spearman change](delta_1_spearman.png)

[Pearson](delta_1_pearson.png) · [R²](delta_1_r2.png)

### Matrix 2: differences

![Spearman change](delta_2_spearman.png)

[Pearson](delta_2_pearson.png) · [R²](delta_2_r2.png)

### Matrix 3: differences

![Spearman change](delta_3_spearman.png)

[Pearson](delta_3_pearson.png) · [R²](delta_3_r2.png)
