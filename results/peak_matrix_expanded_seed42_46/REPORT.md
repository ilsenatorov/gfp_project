# RQ1 expanded: ten test groups and Minis combinations

[Follow-up: rank-normalized targets versus matched fluorescence baselines](../peak_rank_normalized_seed42_44/REPORT.md) — single sources, smallest budget, seeds 42–44.

**[Completed 13-column matrices: all landscapes and black dots from cgre, amac and pplu](black_dot_all_species/REPORT.md)** — includes separate species and pooled black-dot scores using the same fitted models.

Status: complete.

Condor DAG **125775**: 895 task/seed evaluations, up to 40 concurrent CPU jobs, no GPUs. Includes 310 compatible checkpoint evaluations and 585 new fits. All split audits passed. The finalizer generates the matrices after all jobs finish.

MLP, five seeds (42–46). Rows train one model per seed; columns evaluate the same model on each frozen test.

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

895 task/seed evaluations: 310 compatible saved fits can be reused; 585 require training.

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
