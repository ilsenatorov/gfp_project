# Does fluorescence scaling affect transfer?

Status: complete — 15/15 MLP fits, seeds 42–44.

## Design

2,508 training and 836 validation sequences per source. Same frozen splits and MLP settings as the baseline. For artificial peaks and Minis, training/validation use the uploaded **log10(raw brightness), with no rank normalization**. Test labels stay unchanged; Spearman evaluates ranking, so it does not require matching numerical units. Manually added WT controls are excluded.

**cgre WT is already on its original (raw) scale, as confirmed by the data owner.** Its matched existing fits are reused. The four artificial peaks and pooled Minis were refitted using log10(raw brightness). Rows and columns both contain cgre WT, four peaks and pooled Minis (6×6). The cgre WT difference is zero because its training labels are unchanged. Existing WT targets retain their original numerical representation; no additional transform is applied.

Bold cells mark the highest mean in each test column (including within-landscape fits); in the difference heatmap, bold marks the largest increase. Table bold marks the highest mean in each row.

![Raw Spearman](raw_spearman_column_best.png)

![Paired difference](delta_spearman.png)

## WT versus transfer from other artificial peaks

Target peak itself and Minis are excluded when selecting the best other artificial peak. Best-source selection is descriptive, not independent validation.

| Test | WT baseline | Best other peak: baseline | Best other peak: raw |
|---|---:|---:|---:|
| cgre132 | **0.708** | 0.599 (cgre9708) | 0.617 (cgre9708) |
| cgre1338 | 0.523 | 0.532 (cgre4111) | **0.548** (cgre4111) |
| cgre4111 | **0.556** | 0.483 (cgre1338) | 0.486 (cgre1338) |
| cgre9708 | **0.553** | 0.513 (cgre132) | 0.519 (cgre132) |

## Interpretation

**Corrected comparison: peaks and Minis are trained on log10(raw brightness). The earlier direct-brightness results are superseded. The paired differences below quantify the effect under the fixed training protocol; they do not establish that scaling alone explains transferability.**

Across 25 off-diagonal source/test comparisons (including Minis), mean raw-minus-baseline Spearman is +0.011; range -0.009 to +0.048.

WT beats the best other artificial source on 3/4 peaks with baseline labels and 3/4 with raw training labels. This is a fixed-training-protocol sensitivity experiment: changing target scale also changes MSE gradients and optimization. Three seeds do not establish a general causal explanation or statistical significance.

[Per-seed results](per_seed_comparison.csv) · [Means and SD](summary.csv) · [Baseline heatmap](baseline_spearman_column_best.png) · [Protocol](protocol.json)
