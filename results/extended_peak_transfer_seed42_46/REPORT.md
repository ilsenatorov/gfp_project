# Extended artificial-peak transferability

Completed: 270 fits; MLP and CNN on OHE, five seeds (42–46).

WT means the natural cgreGFP landscape. Each artificial peak rotates as central; other means the pooled remaining three artificial peaks, balanced 1:1:1 in training and approximately equally in validation.

Training budgets: 1,000, 2,000 and 2,508 records per fit. The maximum is limited by cgre9708 after preserving the original 60/20/20 partitions. Validation is fixed at 836 source-only records at every budget. Cross-domain target landscapes never contribute to validation. All original 20% tests are frozen.

Bars show mean ± SD over seeds. Lower-row central → central repeats the same fit as the upper row. Pooled other-peak evaluation uses all three original tests (not equal-sized subsamples). R² below −1 is clipped only in plots and marked with triangles; tables retain full values.

This experiment uses the original processed fluorescence values, without the exploratory WT-control rescaling.

![n=1000, pearson](extended_transfer_n1000_pearson.png)

![n=1000, spearman](extended_transfer_n1000_spearman.png)

![n=1000, r2](extended_transfer_n1000_r2.png)

![n=2000, pearson](extended_transfer_n2000_pearson.png)

![n=2000, spearman](extended_transfer_n2000_spearman.png)

![n=2000, r2](extended_transfer_n2000_r2.png)

![n=2508, pearson](extended_transfer_n2508_pearson.png)

![n=2508, spearman](extended_transfer_n2508_spearman.png)

![n=2508, r2](extended_transfer_n2508_r2.png)

[Per-seed metrics](per_seed_metrics.csv) · [Summary](summary.csv) · [Protocol](protocol.json)
