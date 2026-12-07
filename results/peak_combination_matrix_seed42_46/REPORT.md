# Equal-budget MLP landscape matrices

[Fluorescence-scale ablation: rank-normalized single-source MLP](../peak_rank_normalized_seed42_44/REPORT.md) — 2,508 train, three matched seeds.

**[Completed expanded matrices: 13 test columns, including all-species black dots](../peak_matrix_expanded_seed42_46/black_dot_all_species/REPORT.md)** — 179 training settings, five seeds each, with Spearman, Pearson and R² figures and tables.

**[Expanded RQ1 design and ten-column matrices](../peak_matrix_expanded_seed42_46/REPORT.md)** — complete. Includes Minis combinations and mixtures without WT. The original matrices remain below.

Status: complete.

All five landscape test partitions excluded globally from training and validation. Only original train records used for fitting. Same maximum feasible training and validation budgets across every row within each matrix. Capped equal allocation per source. Five seeds vary sampling and initialization. One fit per row predicts all five tests; target-included rows are in-domain mixtures, target-absent rows measure transfer.

| Matrix | Training per row | Validation per row | Rows |
|---|---:|---:|---:|
| 1+ source landscapes | 2,508 | 836 | 36 |
| 2+ source landscapes | 5,068 | 1,689 | 32 |
| 3+ source landscapes | 9,996 | 3,332 | 22 |

All combinations through five landscapes are included, plus WT + four peaks + 11 Minis and Megamix (also cgre black dots). Target-containing cells do not use test records; their source validation may contain independent records from that landscape.

Test sizes: cgreGFP: 4,904, cgre132: 854, cgre1338: 1,787, cgre4111: 1,643, cgre9708: 836.

MLP on positional OHE; seeds 42–46; existing training settings unchanged. Each row is fitted once per seed and evaluated on all five columns. Heatmap cells show mean ± sample SD across five seeds (ddof=1); CSV includes exact per-seed values and SD. All cell values are black. **Bold values mark the best score in each test-landscape column within that matrix, including ties at two decimal places.** Bold indicates the highest displayed mean, not statistical significance. Pearson, Spearman and R² PNG/PDF versions are generated automatically; R² color scale is limited to [−1, 1], annotations retain actual values.

[Protocol](protocol.json) · [Source counts](sample_counts.csv) · [Split audit](split_audit.csv).

## Submission

Condor DAG **124374**: 395 CPU fits, no GPU requested, maximum 40 concurrent fits. All 395 task/seed split audits passed. Finalizer produces three matrices for each metric automatically.

Heavy artifacts: `/data/users/akolchina/gfp_project/peak_combination_matrix_seed42_46/`.

## Matrix 1

![Spearman](matrix_1_spearman_reordered.png)

[Pearson](matrix_1_pearson_reordered.png) · [R²](matrix_1_r2_reordered.png) · [PDF](matrix_1_spearman_reordered.pdf)

## Matrix 2

![Spearman](matrix_2_spearman_reordered.png)

[Pearson](matrix_2_pearson_reordered.png) · [R²](matrix_2_r2_reordered.png) · [PDF](matrix_2_spearman_reordered.pdf)

## Matrix 3

![Spearman](matrix_3_spearman_reordered.png)

[Pearson](matrix_3_pearson_reordered.png) · [R²](matrix_3_r2_reordered.png) · [PDF](matrix_3_spearman_reordered.pdf)

## Additional controls

[WT controls for matrices 2/3 and avGFP, amacGFP, ppluGFP controls for all matrices](../peak_matrix_species_controls_seed42_46/REPORT.md) are complete and included in all figures above at the same training/validation budgets, with five seeds and unchanged tests (55 additional fits). Single-species controls are included even in matrices 2 and 3. Cross-species sequences use reference alignment projected onto cgre positions. avGFP lacks shared WT-control fluorescence calibration.

[Source contributions](SOURCE_COUNTS.md): training/validation counts from each large peak, Minis and black dots; exact Mini counts in CSV.
