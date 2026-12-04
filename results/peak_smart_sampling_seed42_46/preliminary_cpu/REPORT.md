# Preliminary results: completed non-CNN models

**Aubin, Linear and MLP: all five seeds complete. CNN excluded because its full grid is still running.**

1230 verified fits. All five seeds are retained. Figures show mean ± SD.

[Per-seed metrics](per_seed_metrics.csv) · [Summary](summary.csv) · [Source counts](../SOURCE_COUNTS.md).

Nearest-target selection uses target sequences, including test covariates, but never target fluorescence. It is a sequence-aware/transductive setting. WT-reference selection uses only the target reference.

[Matched differences versus WT](deltas_vs_wt.csv).

## Aubin

![Aubin](aubin_1_10_1_spearman.png)

[Pearson](aubin_1_10_1_pearson.png) · [R²](aubin_1_10_1_r2.png) · [PDF](aubin_1_10_1_spearman.pdf)

## Linear

![Linear](aubin_linear_spearman.png)

[Pearson](aubin_linear_pearson.png) · [R²](aubin_linear_r2.png) · [PDF](aubin_linear_spearman.pdf)

## MLP

![MLP](mlp_small_spearman.png)

[Pearson](mlp_small_pearson.png) · [R²](mlp_small_r2.png) · [PDF](mlp_small_spearman.pdf)
