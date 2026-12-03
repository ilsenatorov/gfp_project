# WT vs mixture vs target-peak training (no black dots)

Status: prepared; submission recorded separately.

**Submitted to Condor: DAG 122706.** 240 fits: 60 CNN GPU and 180 CPU fits.

Equal training and validation budgets within each target/comparison. No black dots. Mixture contains other three large peaks and all 11 Minis. Target test unchanged; no target data in WT/mixture training or validation. Peak control uses target train/validation only. No active learning.

Four models; seeds 42–46. CNN: 120 epochs maximum, minimum 60, patience 20. Other models: unchanged previous settings.

| Experiment | Target | Training per arm | Validation per arm | Test |
|---|---|---:|---:|---:|
| with_peak_matched | cgre132 | 2560 | 853 | 854 |
| with_peak_matched | cgre1338 | 5360 | 1787 | 1787 |
| with_peak_matched | cgre4111 | 4928 | 1643 | 1643 |
| with_peak_matched | cgre9708 | 2508 | 836 | 836 |
