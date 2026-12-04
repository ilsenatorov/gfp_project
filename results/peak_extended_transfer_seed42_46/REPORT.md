# Extended WT vs mixture transfer (no black dots)

[Slide-ready WT-versus-mixture comparison tables](../peak_black_dots_transfer_seed42_46/WT_VS_MIXTURE_TABLES.md)

Status: complete. All 160 fits available in metrics.csv.

Equal training and validation budgets within each target/comparison. No black dots. Mixture contains other three large peaks and all 11 Minis. Target test unchanged; no target data in WT/mixture training or validation. No active learning.

Four models; seeds 42–46. CNN: 120 epochs maximum, minimum 60, patience 20. Other models: unchanged previous settings.

| Experiment | Target | Training per arm | Validation per arm | Test |
|---|---|---:|---:|---:|
| max_matched | cgre132 | 19613 | 4903 | 854 |
| max_matched | cgre1338 | 17109 | 4277 | 1787 |
| max_matched | cgre4111 | 17685 | 4421 | 1643 |
| max_matched | cgre9708 | 19613 | 4903 | 836 |

## Submission

Condor DAG **122913**: 160 fits (40 CNN GPU, 120 CPU), submitted 3 December 2026. All 40 task/seed split audits passed.

19,613 is the available WT source-training budget outside validation. cgre1338 and cgre4111 comparisons are limited by the smaller eligible mixture; validation records are not borrowed. Source sampling is capped equal allocation across other peaks and Minis, then random within each source.

[Protocol](protocol.json) · [Per-source sample counts](sample_counts.csv) · [Split audit](split_audit.csv).

Artifacts: `/data/users/akolchina/gfp_project/peak_extended_transfer_seed42_46/`.

[Source contributions](SOURCE_COUNTS.md): training/validation counts from each large peak, Minis and black dots; exact Mini counts in CSV.

[Completed result tables](RESULT_TABLES.md): Pearson, Spearman and R² by source, target and model.

## Main result

At the maximum matched budget, mixture training does not consistently beat WT. CNN Spearman (WT vs mixture): cgre132 **0.839 vs 0.853**; cgre1338 **0.641 vs 0.560**; cgre4111 **0.683 vs 0.660**; cgre9708 **0.712 vs 0.744**. These are five-seed means; result tables include SD and the other models.
