# Extended WT vs mixture transfer (no black dots)

Status: prepared; submission recorded separately.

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
