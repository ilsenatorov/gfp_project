# RQ1: black-dot tests across three species

Status: complete.

Condor DAG **126039** completed successfully after expanded RQ1. All 179 training settings × five seeds have results for all 13 test columns (11,635 metric rows). No additional training was required.

Same MLP checkpoints, five seeds, training mixtures and budgets as the [expanded RQ1 experiment](../REPORT.md). No additional training.

| Test | Held-out sequences |
|---|---:|
| Black cgre | 17 |
| Black amac | 60 |
| Black pplu | 108 |
| All black dots (pooled) | 185 |

The amac/pplu black dots are absent from every parent dataset record. Fitness is the `rescaled` experimental column. The cgre test retains its original 17 held-out records; training/validation cgre black dots are excluded from evaluation.

The pooled score is calculated over all 185 predictions, not the mean of three species scores. It is affected by differences between species and their unequal counts; separate species columns are provided alongside it. Every training row uses the same tests.

PNG/PDF matrices retain all existing test columns, with three new columns: Black amac, Black pplu and All black dots. Cells show mean ± SD, with black text and bold column leaders.

[Per-seed metrics](per_seed_metrics.csv) · [Mean and SD](summary.csv)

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
