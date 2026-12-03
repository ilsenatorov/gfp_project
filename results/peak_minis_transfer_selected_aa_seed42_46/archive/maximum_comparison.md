# Artificial-peak prediction from WT or all other peaks

> **Corrected AA-data rerun.** Natural cgreGFP comes from `amacGFP_cgreGFP_ppluGFP2__final_aminoacid_genotypes_to_brightness.csv`; the four peaks and 11 Minis come from `240228_aadata_new-cgres-err1.csv` using its supplied `log_brightness`. No NT-derived peak target is used.

**Status: complete. All predefined fits passed QC; no collapsed CNN seed is displayed.**

Each large artificial peak is predicted from either natural cgreGFP WT or the other three large artificial peaks plus all 11 Minis. The target is absent from training and validation; evaluation uses its original frozen test. Models are Aubin, Linear, MLP and CNN on OHE; seeds are 42–46.

## Designs

**Maximum data:** each source retains 20% for source-only validation and contributes all remaining records to training. Source sizes therefore differ and are printed on the x-axis.

**Matched budget:** every condition uses 14,709 training and 4,277 source-validation records. The diverse mixture uses capped equal water-filling so all eligible large and Mini landscapes contribute. WT → WT is the in-domain reference.

CNN training uses 60 mandatory epochs, up to 120 epochs, with 20-epoch patience counted only after epoch 60. Checkpoints use source-validation MSE only.

## Conclusions

The diverse source mixture is not uniformly better than natural cgreGFP WT. The clearest gain is for **cgre9708**: in the matched-size comparison, Pearson r increases from 0.665 (CNN, WT source) to 0.796 (diverse source), and from 0.718 to 0.781 (MLP). cgre132 shows a smaller CNN gain (0.776 → 0.807) and essentially no MLP gain (0.788 → 0.808).

For **cgre1338**, WT is clearly better: matched CNN Pearson r is 0.821 versus 0.616 for the mixture, and matched MLP is 0.743 versus 0.696. The mixture also underperforms for **cgre4111** with CNN and MLP in Pearson r (0.773 → 0.723 and 0.840 → 0.749), although Aubin benefits in R². These target-specific differences show that sequence diversity alone does not guarantee transfer; the relationship between the source landscapes and the held-out peak matters.

The matched-size results support the same conclusion as the maximum-data results, so the pattern is not explained only by the larger source pool. Pearson and Spearman are the main transfer metrics; R² is reported as a calibration/error metric and can become very negative when a model predicts the target range poorly. The four models therefore do not identify one universally best source strategy.

This benchmark tests **source composition**, not similarity-based selection or active learning. The next comparison, if needed, should hold the source composition fixed and test similarity-aware sampling separately.

### Spearman comparison: matched source budget

Both source conditions contain 14,709 training sequences.

| Target | CNN: WT vs mixture | MLP: WT vs mixture |
|---|---:|---:|
| cgre132 | 0.829 vs **0.840** | 0.849 vs **0.853** |
| cgre1338 | 0.640 vs 0.563 | 0.640 vs 0.611 |
| cgre4111 | 0.688 vs 0.651 | 0.673 vs 0.638 |
| cgre9708 | 0.691 vs **0.739** | 0.728 vs **0.737** |

### Spearman comparison: maximum available source data

Each condition uses all available source records; source sizes therefore differ slightly.

| Target | CNN: WT vs mixture | MLP: WT vs mixture |
|---|---:|---:|
| cgre132 | 0.839 vs **0.853** | 0.851 vs 0.850 |
| cgre1338 | 0.639 vs 0.565 | 0.645 vs 0.607 |
| cgre4111 | 0.680 vs 0.660 | 0.671 vs 0.648 |
| cgre9708 | 0.716 vs **0.739** | 0.736 vs **0.750** |

## Maximum-data comparison

![Maximum pearson](../maximum_pearson.png)

![Maximum spearman](../maximum_spearman.png)

![Maximum r2](../maximum_r2.png)

## Matched-budget comparison

![Matched pearson](../matched_pearson.png)

![Matched spearman](../matched_spearman.png)

![Matched r2](../matched_r2.png)

▼ marks mean R² below −1; tables retain exact values.

[Per-seed metrics](per_seed_metrics.csv) · [Summary](summary.csv) · [Training QC](training_qc.csv) · [Sample counts](sample_counts.csv) · [Split audit](split_audit.csv) · [Protocols](protocol.json)
