# Transfer with cgre black dots

[Slide-ready WT-versus-mixture tables](WT_VS_MIXTURE_TABLES.md) · [CPU preliminary report](preliminary_cpu/REPORT.md)

Status: prepared; submission recorded separately.

Equal training and validation budgets within each target/comparison. Black dots added only to mixture. Target test unchanged; no target data in WT/mixture training or validation. Peak control uses target train/validation only. No active learning.

Four models; seeds 42–46. CNN: 120 epochs maximum, minimum 60, patience 20. Other models: unchanged previous settings.

Black dots: 84 unique added; 12 overlaps excluded. Fitness: `rescaled`.

| Experiment | Target | Training per arm | Validation per arm | Test |
|---|---|---:|---:|---:|
| max_matched | cgre132 | 19613 | 4903 | 854 |
| with_peak_matched | cgre132 | 2560 | 853 | 854 |
| max_matched | cgre1338 | 17176 | 4294 | 1787 |
| with_peak_matched | cgre1338 | 5360 | 1787 | 1787 |
| max_matched | cgre4111 | 17752 | 4438 | 1643 |
| with_peak_matched | cgre4111 | 4928 | 1643 | 1643 |
| max_matched | cgre9708 | 19613 | 4903 | 836 |
| with_peak_matched | cgre9708 | 2508 | 836 | 836 |

[Source contributions](SOURCE_COUNTS.md): training/validation counts from each large peak, Minis and black dots; exact Mini counts in CSV.

**[Preliminary non-CNN results](preliminary_cpu/REPORT.md)** — complete five-seed Aubin, Linear and MLP comparisons; CNN pending.
