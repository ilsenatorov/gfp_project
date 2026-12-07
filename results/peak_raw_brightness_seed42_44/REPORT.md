> **Superseded: incorrect target transformation for the intended comparison.** This run used brightness directly. A matched rerun using **log10(brightness)** is being prepared; see [corrected report](../peak_log_raw_brightness_seed42_44/REPORT.md). Do not use the conclusions below for the log-scale comparison.

# Does fluorescence scaling affect transfer?

Status: complete — 15/15 MLP fits, seeds 42–44.

## Design

2,508 training and 836 validation sequences per source. Same frozen splits and MLP settings as the baseline. For artificial peaks and Minis, training/validation use the uploaded **unscaled `brightness` directly (no logarithm or rank normalization)**. Test labels stay unchanged; Spearman evaluates ranking, so it does not require matching numerical units. Manually added WT controls are excluded.

**cgre WT is already on its original (raw) scale, as confirmed by the data owner.** Its matched existing fits are reused. The four artificial peaks and pooled Minis were refitted using unscaled brightness. Rows and columns both contain cgre WT, four peaks and pooled Minis (6×6). The cgre WT difference is zero because its training labels are unchanged. Existing WT targets retain their original numerical representation; no additional transform is applied.

![Raw Spearman](raw_spearman.png)

![Paired difference](delta_spearman.png)

## WT versus transfer from other artificial peaks

Target peak itself and Minis are excluded when selecting the best other artificial peak. Best-source selection is descriptive, not independent validation.

| Test | WT baseline | Best other peak: baseline | Best other peak: raw |
|---|---:|---:|---:|
| cgre132 | 0.708 | 0.599 (cgre9708) | 0.638 (cgre9708) |
| cgre1338 | 0.523 | 0.532 (cgre4111) | 0.571 (cgre4111) |
| cgre4111 | 0.556 | 0.483 (cgre1338) | 0.516 (cgre1338) |
| cgre9708 | 0.553 | 0.513 (cgre132) | 0.558 (cgre132) |

## Interpretation

**Target scaling affects predictive ranking under this training protocol. Raw labels improve average transfer, but do not remove the WT advantage consistently: WT remains ahead on cgre132 and cgre4111. The raw cgre132-to-cgre9708 advantage over WT is only about 0.005 and should not be treated as decisive.**

Across 25 off-diagonal source/test comparisons (including Minis), mean raw-minus-baseline Spearman is +0.055; range -0.069 to +0.175.

WT beats the best other artificial source on 3/4 peaks with baseline labels and 2/4 with raw training labels. This is a fixed-training-protocol sensitivity experiment: changing target scale also changes MSE gradients and optimization. Three seeds do not establish a general causal explanation or statistical significance.

[Per-seed results](per_seed_comparison.csv) · [Means and SD](summary.csv) · [Baseline heatmap](baseline_spearman.png) · [Protocol](protocol.json)
